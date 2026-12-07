"""Dump golden activations of the HF LFM3-Omni-2B vision path (image processor, ViT tower, projector; CPU).

Usage: python -I golden_vision.py <snapshot_dir> <out_dir> [--no-generate]
Writes one .npy per array into <out_dir> (float32 C order unless noted), the reference the hix2 vision path is
gated against:
  image.ppm, image_rgb_u8.npy (uint8 [168,200,3])     seeded synthetic input, deliberately not a multiple of 32
  resized_rgb_u8.npy (uint8 [h,w,3])                   the processor's resize (smart_resize + bicubic) on uint8
  pixel_values.npy [N,1536], grid_thw.npy (int64 [1,3]) as the real Lfm3VlImageProcessor returns them
  v_position_ids.npy (int64 [N,2]), v_rope_cos.npy / v_rope_sin.npy [N,64]
  v_embed.npy [N,1024] (patchifier + embedding_norm = layer-0 input), v_layerNN.npy [N,1024] (14 layers)
  v_proj.npy [N/4,2048] (multi_modal_projector on the tower's last_hidden_state, fp32)
  input_ids.npy (int64), answer.txt (greedy text answer of the full fp32 model; skipped with --no-generate)
The tower and projector run fp32 (eager attention) from the bf16 checkpoint weights; a bf16 run of the same modules
reports the per-layer relative L2 floor.
"""
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.image_utils import SizeDict
from transformers.vision_utils import get_vision_position_ids

snap, out = sys.argv[1], sys.argv[2]
do_generate = "--no-generate" not in sys.argv[3:]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)


def save(name, a, dtype=np.float32):
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu()
        a = (a.float() if dtype == np.float32 else a).numpy()
    np.save(f"{out}/{name}.npy", np.ascontiguousarray(np.asarray(a).astype(dtype)))


def rel_l2(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


# 1. deterministic synthetic image: gradients + rectangles + mild noise
W, H = 200, 168
rng = np.random.default_rng(20261206)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
img = np.stack([255 * xx / (W - 1), 255 * yy / (H - 1), 255 * (0.5 + 0.5 * np.sin((xx + yy) / 23.0))], -1)
for _ in range(5):
    x0, y0 = int(rng.integers(0, W - 40)), int(rng.integers(0, H - 40))
    w, h = int(rng.integers(20, 70)), int(rng.integers(20, 60))
    img[y0:y0 + h, x0:x0 + w] = rng.integers(0, 256, size=3)
img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).round().astype(np.uint8)
save("image_rgb_u8", img, np.uint8)
with open(f"{out}/image.ppm", "wb") as f:
    f.write(f"P6\n{W} {H}\n255\n".encode() + img.tobytes())

# 2. the real processor (omni processor wraps Lfm3VlImageProcessor with processor_config.json's settings)
proc = AutoProcessor.from_pretrained(snap, trust_remote_code=True)
ip = proc.image_processor
print("image_processor:", type(ip).__name__, "size", dict(ip.size), "patch", ip.patch_size, "merge", ip.merge_size,
      "temporal", ip.temporal_patch_size, "resample", ip.resample, "mean", ip.image_mean, "std", ip.image_std)
from PIL import Image  # noqa: E402

pil = Image.fromarray(img)
feat = ip(images=[pil], return_tensors="pt")
pv, grid = feat["pixel_values"], feat["image_grid_thw"]
save("pixel_values", pv)
save("grid_thw", grid, np.int64)
# resize exactly as _preprocess does (uint8 CHW tensor, factor patch*merge)
u8 = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).contiguous()
size = SizeDict(shortest_edge=ip.size["shortest_edge"], longest_edge=ip.size["longest_edge"])
resized = ip.resize(images=u8, size=size, resample=ip.resample, factor=ip.patch_size * ip.merge_size)
print("resized dtype", resized.dtype, "shape", tuple(resized.shape))
save("resized_rgb_u8", resized[0].permute(1, 2, 0).contiguous().numpy(), np.uint8)
# self-check: normalize + patchify the dumped resize and compare with the processor's pixel_values
chk = ip.rescale_and_normalize(resized, True, ip.rescale_factor, True, ip.image_mean, ip.image_std)
chk, gh, gw = ip.patchify(chk, ip.patch_size, ip.merge_size, ip.temporal_patch_size)
print("resize self-check max|diff| vs pixel_values:", float((chk[0].float() - pv.float()).abs().max()),
      "grid", (gh, gw))

# 3. vision tower + projector only, from model.safetensors
cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
vcfg = cfg.vision_config
vcfg._attn_implementation = "eager"
cfg._attn_implementation = "eager"
VisionModel = get_class_from_dynamic_module("modeling_lfm3_vl.Lfm3VlVisionModel", snap)
Projector = get_class_from_dynamic_module("modeling_lfm3_omni.Lfm3OmniMultiModalProjector", snap)
TP, PP = "model.vision_tower.", "model.multi_modal_projector."
sd_t, sd_p = {}, {}
with safe_open(f"{snap}/model.safetensors", "pt") as f:
    for k in f.keys():
        if k.startswith(TP):
            sd_t[k[len(TP):]] = f.get_tensor(k)
        elif k.startswith(PP):
            sd_p[k[len(PP):]] = f.get_tensor(k)
print(f"weights: {len(sd_t)} tensors under {TP!r}, {len(sd_p)} under {PP!r}, dtypes",
      sorted({str(t.dtype) for t in list(sd_t.values()) + list(sd_p.values())}))


def build(dtype):
    tower = VisionModel(vcfg)
    proj = Projector(cfg)
    tower.load_state_dict({k: v.to(dtype) for k, v in sd_t.items()}, strict=True)
    proj.load_state_dict({k: v.to(dtype) for k, v in sd_p.items()}, strict=True)
    return tower.to(dtype).eval(), proj.to(dtype).eval()


def run(tower, proj, x):
    acts = {}
    hooks = [tower.embedding_norm.register_forward_hook(lambda m, i, o: acts.__setitem__("embed", o)),
             tower.rotary_pos_emb.register_forward_hook(lambda m, i, o: acts.__setitem__("rope", o))]
    for i, layer in enumerate(tower.layers):
        hooks.append(layer.register_forward_hook(lambda m, inp, o, i=i: acts.__setitem__(i, o)))
    with torch.no_grad():
        last = tower(x, grid_thw=grid, return_dict=True).last_hidden_state
        acts["proj"] = proj(last)  # exactly Lfm3OmniModel.get_image_features
    for h in hooks:
        h.remove()
    acts["last"] = last
    return acts


tower32, proj32 = build(torch.float32)
t0 = time.time()
a32 = run(tower32, proj32, pv)
print(f"fp32 tower+projector {time.time() - t0:.1f}s")
assert torch.equal(a32["last"], a32[13])
pos = get_vision_position_ids(grid, vcfg.spatial_merge_size, kwargs={})
pos = pos.T if pos.shape[0] == 2 and pos.shape[-1] != 2 else pos
save("v_position_ids", pos.contiguous(), np.int64)
cos, sin = a32["rope"]
save("v_rope_cos", cos)
save("v_rope_sin", sin)
save("v_embed", a32["embed"])
for i in range(len(tower32.layers)):
    save(f"v_layer{i:02d}", a32[i])
save("v_proj", a32["proj"])

# 4. bf16 floor
tower16, proj16 = build(torch.bfloat16)
a16 = run(tower16, proj16, pv)
print("bf16 vs fp32 relative L2:")
print(f"  embed    {rel_l2(a16['embed'].float(), a32['embed']):.3e}")
for i in range(len(tower32.layers)):
    print(f"  layer{i:02d}  {rel_l2(a16[i].float(), a32[i]):.3e}  ({vcfg.layer_types[i]})")
print(f"  v_proj   {rel_l2(a16['proj'].float(), a32['proj']):.3e}")
del tower16, proj16

# 5. prompt + end-to-end oracle
N = pv.shape[0]
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}]
text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = proc(text=text, images=[pil], return_tensors="pt")
ids = inputs["input_ids"]
assert torch.equal(inputs["pixel_values"], pv) and torch.equal(inputs["image_grid_thw"], grid)
save("input_ids", ids[0], np.int64)
tok = proc.tokenizer
img_id = cfg.image_token_id
pos_img = (ids[0] == img_id).nonzero().flatten()
print("template:", repr(text))
print(f"N={N} patches, grid={grid.tolist()}, image tokens={int(pos_img.numel())} (N/4={N // 4}), image_token_id={img_id}")
first, lastp = int(pos_img[0]), int(pos_img[-1])
print("tokens before image:", [tok.convert_ids_to_tokens(int(t)) for t in ids[0, :first]])
print("tokens after image:", [tok.convert_ids_to_tokens(int(t)) for t in ids[0, lastp + 1:]])
print("expanded prompt:", repr(tok.decode(ids[0]).replace("<|image|>" * int(pos_img.numel()), f"<|image|>x{pos_img.numel()}")))

if do_generate:
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(snap, trust_remote_code=True, dtype=torch.float32,
                                                        attn_implementation="eager").eval()
    with torch.no_grad():
        feats = model.model.get_image_features(pv, grid)
    print(f"full-model get_image_features vs v_proj max|diff|: {float((feats - a32['proj']).abs().max()):.3e}")
    t0 = time.time()
    with torch.no_grad():
        o = model.generate(input_ids=ids, attention_mask=inputs.get("attention_mask"), pixel_values=pv,
                           image_grid_thw=grid, generation_mode="text", max_new_tokens=40, do_sample=False,
                           repetition_penalty=1.0)
    seq = o.sequences if hasattr(o, "sequences") else o
    new = seq[0, ids.shape[1]:]
    ans = tok.decode(new, skip_special_tokens=False)
    print(f"generate {time.time() - t0:.1f}s, {new.numel()} tokens: {ans!r}")
    with open(f"{out}/answer.txt", "w") as f:
        f.write(f"prompt: {text!r}\nnew_ids: {new.tolist()}\nanswer: {ans}\n")
print("files:", sorted(os.listdir(out)))
