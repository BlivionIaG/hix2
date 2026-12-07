"""Dump golden activations of the HF LFM3-Omni-2B audio INPUT path (log-mel, downsampler, LFM2 encoder, projector; CPU).

Usage: python golden_audio.py <snapshot_dir> <out_dir> [--no-generate]
Writes one .npy per array into <out_dir> (float32 C order unless noted), the reference the hix2 audio-in path is
gated against. Pipeline order (modeling_lfm3_omni.py): log-mel -> Lfm3OmniDownsampler (3 stride-2 convs, 8 frames
-> 1 token) -> Lfm2Model (17 layers, sliding causal window 32) + final RMSNorm -> Lfm3OmniProjector -> LLM embeddings.
  clip.wav (16 kHz mono s16), clip_f32.npy [n]          seeded synthetic clip (sweeps + tones + noise), = s16/32768
  hann.npy [400], mel_fb.npy [201,128]                   periodic Hann window, slaney mel filterbank (extractor's own)
  mel.npy [128,F]                                        Lfm3OmniFeatureExtractor input_features[0] (mel-major)
  a_mask.npy (int64 [F])                                 feature_attention_mask[0] (all ones for one clip)
  a_ds_in.npy [256,64,ceil(F/2)], a_ds_mid.npy [256,32,.], a_ds_end.npy [256,16,N]   downsampler stages (after SiLU)
  a_down.npy [N,768]                                     downsampler output (lin_out), transposed = encoder layer-0 input
  a_embed.npy [N,768]                                    identical to a_down (the LFM2 encoder has no input norm)
  a_rope_cos.npy / a_rope_sin.npy [N,96]                 encoder RoPE tables (positions 0..N-1)
  a_attn_allowed.npy (uint8 [N,N])                       1 where query row may attend key column
  a_layerNN.npy [N,768]                                  hidden after encoder layer NN (17 layers, residual stream)
  a_enc_out.npy [N,768]                                  after the encoder's final RMSNorm (`lfm.embedding_norm`)
  a_proj.npy [N,2048]                                    Lfm3OmniProjector output = embeddings scattered at <|audio|>
  input_ids.npy (int64), answer.txt                      chat prompt and greedy text answer (skipped with --no-generate)
The encoder and projector run fp32 (eager attention) from the bf16 checkpoint weights; a bf16 run reports the floor.
"""
import os
import sys
import time
import wave

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.masking_utils import create_sliding_window_causal_mask

snap, out = sys.argv[1], sys.argv[2]
do_generate = "--no-generate" not in sys.argv[3:]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
SR = 16000


def save(name, a, dtype=np.float32):
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu()
        a = (a.float() if dtype == np.float32 else a).numpy()
    np.save(f"{out}/{name}.npy", np.ascontiguousarray(np.asarray(a).astype(dtype)))


def rel_l2(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


# 1. deterministic 3.2 s clip: up-sweep, two-tone chord, down-sweep, AM tone, low-level seeded noise
n = int(3.2 * SR)
t = np.arange(n) / SR
rng = np.random.default_rng(20261206)
x = np.zeros(n)
seg = [(0.0, 1.0), (1.0, 1.8), (1.8, 2.8), (2.8, 3.2)]


def window(a, b):
    m = (t >= a) & (t < b)
    tt = t - a
    env = np.minimum(1.0, np.minimum(tt, b - t) / 0.02)  # 20 ms ramps
    return m, tt, env


m, tt, env = window(*seg[0])
x[m] += (0.35 * env * np.sin(2 * np.pi * (200 * tt + 0.5 * 1000 * tt**2)))[m]  # 200 -> 1200 Hz
m, tt, env = window(*seg[1])
x[m] += (env * (0.2 * np.sin(2 * np.pi * 440 * tt) + 0.15 * np.sin(2 * np.pi * 660 * tt)))[m]
m, tt, env = window(*seg[2])
x[m] += (0.3 * env * np.sin(2 * np.pi * (3000 * tt - 0.5 * 2700 * tt**2)))[m]  # 3000 -> 300 Hz
m, tt, env = window(*seg[3])
x[m] += (0.25 * env * (0.5 + 0.5 * np.sin(2 * np.pi * 6 * tt)) * np.sin(2 * np.pi * 330 * tt))[m]
x += rng.normal(0, 0.003, n)
pcm = np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)
with wave.open(f"{out}/clip.wav", "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
clip = pcm.astype(np.float32) / 32768.0
save("clip_f32", clip)
print(f"clip: {n} samples, {n / SR:.3f} s, peak {np.abs(clip).max():.3f}")

# 2. the real feature extractor (+ a numpy re-derivation of it)
proc = AutoProcessor.from_pretrained(snap, trust_remote_code=True)
fe = proc.feature_extractor
feat = fe(clip, sampling_rate=SR, return_tensors="pt")
mel, fmask = feat["input_features"], feat["feature_attention_mask"]
F = int(fmask.sum())
print("feature_extractor:", type(fe).__name__, "n_fft", fe.n_fft, "hop", fe.hop_length, "win", fe.win_length,
      "floor", fe.log_floor, "off/div", fe.normalization_offset, fe.normalization_divisor,
      f"pad_length({n})={fe.pad_length(n)} frames={fe.num_frames(n)} tokens={fe.num_encoder_tokens(F)}")
print("input_features", tuple(mel.shape), mel.dtype, "mask", tuple(fmask.shape), "sum", F)
save("mel", mel[0])
save("a_mask", fmask[0], np.int64)
hann = torch.hann_window(fe.win_length).numpy()
save("hann", hann)
save("mel_fb", fe.mel_filters)
print("mel_fb", fe.mel_filters.shape, "nonzero per filter min/max",
      int((fe.mel_filters > 0).sum(0).min()), int((fe.mel_filters > 0).sum(0).max()))
padded = np.pad(clip.astype(np.float64), (0, fe.pad_length(n) - n))
frames = np.stack([padded[i * fe.hop_length:i * fe.hop_length + fe.n_fft] for i in range(F)])
power = np.abs(np.fft.rfft(frames * hann.astype(np.float64), n=fe.n_fft, axis=-1)) ** 2  # [F,201]
ref = (np.maximum(np.log10(power @ fe.mel_filters.astype(np.float64)), fe.log_floor) + 4.0) / 4.0  # [F,128]
print(f"numpy re-derivation max|diff| vs mel: {np.abs(ref.T - mel[0].double().numpy()).max():.3e}")

# 3. audio encoder + projector only, from model.safetensors
cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
acfg = cfg.audio_encoder_config
acfg.text_config._attn_implementation = "eager"
cfg._attn_implementation = "eager"
Encoder = get_class_from_dynamic_module("modeling_lfm3_omni.Lfm3OmniEncoder", snap)
Projector = get_class_from_dynamic_module("modeling_lfm3_omni.Lfm3OmniProjector", snap)
EP, PP = "model.audio_encoder.", "model.audio_projector."
sd_e, sd_p = {}, {}
with safe_open(f"{snap}/model.safetensors", "pt") as f:
    for k in f.keys():
        if k.startswith(EP):
            sd_e[k[len(EP):]] = f.get_tensor(k)
        elif k.startswith(PP):
            sd_p[k[len(PP):]] = f.get_tensor(k)
with open(f"{out}/audio_keys.txt", "w") as kf:
    for pre, sd in ((EP, sd_e), (PP, sd_p)):
        for k in sorted(sd):
            kf.write(f"{pre}{k} {list(sd[k].shape)} {str(sd[k].dtype).replace('torch.', '')}\n")
print(f"weights: {len(sd_e)} tensors under {EP!r}, {len(sd_p)} under {PP!r}, dtypes",
      sorted({str(t.dtype) for t in list(sd_e.values()) + list(sd_p.values())}))
w = sd_e["lfm.layers.0.operator_norm.weight"].float()
print(f"RMSNorm weight stats (layer0 operator_norm): mean {w.mean():.3f} min {w.min():.3f} max {w.max():.3f}")


def build(dtype):
    enc = Encoder(acfg)
    proj = Projector(cfg)
    enc.load_state_dict({k: v.to(dtype) for k, v in sd_e.items()}, strict=True)
    proj.load_state_dict({k: v.to(dtype) for k, v in sd_p.items()}, strict=True)
    return enc.to(dtype).eval(), proj.to(dtype).eval()


def run(enc, proj, feats, mask):
    acts = {}
    ds = enc.downsample
    hooks = [ds.register_forward_hook(lambda m, i, o: acts.__setitem__("down", o)),
             ds.conv_in.register_forward_hook(lambda m, i, o: acts.__setitem__("ds_in", ds.act(o))),
             ds.lin_mid.register_forward_hook(lambda m, i, o: acts.__setitem__("ds_mid", ds.act(o))),
             ds.lin_end.register_forward_hook(lambda m, i, o: acts.__setitem__("ds_end", ds.act(o))),
             enc.lfm.rotary_emb.register_forward_hook(lambda m, i, o: acts.__setitem__("rope", o)),
             enc.lfm.layers[0].register_forward_pre_hook(lambda m, a: acts.__setitem__("embed", a[0]))]
    for i, layer in enumerate(enc.lfm.layers):
        hooks.append(layer.register_forward_hook(lambda m, inp, o, i=i: acts.__setitem__(i, o)))
    with torch.no_grad():
        lengths = mask.sum(-1)
        x = feats.to(enc.downsample.conv_in.weight.dtype)
        encoded, enc_len = enc(x, lengths)  # exactly Lfm3OmniModel.get_audio_features
        valid = torch.arange(encoded.shape[1])[None, :] < enc_len[:, None]
        acts["enc_out"] = encoded[valid]
        acts["proj"] = proj(encoded[valid])
        acts["enc_len"] = enc_len
    for h in hooks:
        h.remove()
    return acts


enc32, proj32 = build(torch.float32)
t0 = time.time()
a32 = run(enc32, proj32, mel, fmask)
print(f"fp32 encoder+projector {time.time() - t0:.2f}s; encoded_lengths {a32['enc_len'].tolist()}")
N = int(a32["enc_len"][0])
print("downsampler stages:", tuple(a32["ds_in"].shape), tuple(a32["ds_mid"].shape), tuple(a32["ds_end"].shape),
      "-> lin_out", tuple(a32["down"].shape))
save("a_ds_in", a32["ds_in"][0])
save("a_ds_mid", a32["ds_mid"][0])
save("a_ds_end", a32["ds_end"][0])
down = a32["down"][0].transpose(0, 1)
save("a_down", down)
assert torch.equal(a32["embed"][0], down)
save("a_embed", a32["embed"][0])
cos, sin = a32["rope"]
save("a_rope_cos", cos[0])
save("a_rope_sin", sin[0])
for i in range(len(enc32.lfm.layers)):
    save(f"a_layer{i:02d}", a32[i][0])
save("a_enc_out", a32["enc_out"])
save("a_proj", a32["proj"])
# the encoder's mask, rebuilt exactly as Lfm3OmniEncoder.forward does
enc32.lfm.config.sliding_window = acfg.sliding_window
am = create_sliding_window_causal_mask(config=enc32.lfm.config, inputs_embeds=a32["embed"], attention_mask=None,
                                       past_key_values=None, position_ids=None)
allowed = (am[0, 0] == 0) if am.dtype != torch.bool else am[0, 0]
save("a_attn_allowed", allowed, np.uint8)
row = allowed[N - 1].nonzero().flatten()
print(f"attention mask dtype {am.dtype} shape {tuple(am.shape)}; last row attends keys {int(row[0])}..{int(row[-1])} "
      f"({row.numel()} keys); row 0 attends {allowed[0].nonzero().flatten().tolist()}")

# 4. bf16 floor
enc16, proj16 = build(torch.bfloat16)
a16 = run(enc16, proj16, mel, fmask)
print("bf16 vs fp32 relative L2:")
print(f"  a_down   {rel_l2(a16['down'][0].float().T, down):.3e}")
for i in range(len(enc32.lfm.layers)):
    print(f"  layer{i:02d}  {rel_l2(a16[i][0].float(), a32[i][0]):.3e}  ({acfg.text_config.layer_types[i]})")
print(f"  enc_out  {rel_l2(a16['enc_out'].float(), a32['enc_out']):.3e}")
print(f"  a_proj   {rel_l2(a16['proj'].float(), a32['proj']):.3e}")
del enc16, proj16

# 5. prompt + end-to-end oracle
msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Transcribe this audio."}]}]
text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
for typ in ("input_audio", "audio_url"):
    alt = [{"role": "user", "content": [{"type": typ}, {"type": "text", "text": "Transcribe this audio."}]}]
    print(f"template with type={typ!r} identical:", proc.apply_chat_template(alt, tokenize=False,
                                                                           add_generation_prompt=True) == text)
inputs = proc(text=text, audio=[clip], return_tensors="pt")
ids = inputs["input_ids"]
assert torch.equal(inputs["input_features"], mel) and torch.equal(inputs["feature_attention_mask"], fmask)
save("input_ids", ids[0], np.int64)
tok = proc.tokenizer
aid = cfg.audio_token_id
pos = (ids[0] == aid).nonzero().flatten()
print("template:", repr(text))
print(f"F={F} frames, audio tokens={int(pos.numel())} (ceil(F/8)={-(F // -8)}), audio_token_id={aid}, "
      f"contiguous={bool((pos.diff() == 1).all())}")
first, last = int(pos[0]), int(pos[-1])
print("ids before audio:", ids[0, :first].tolist(), [tok.convert_ids_to_tokens(int(i)) for i in ids[0, :first]])
print("ids after audio:", ids[0, last + 1:].tolist(), [tok.convert_ids_to_tokens(int(i)) for i in ids[0, last + 1:]])

if do_generate:
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(snap, trust_remote_code=True, dtype=torch.float32,
                                                        attn_implementation="eager").eval()
    with torch.no_grad():
        feats = model.model.get_audio_features(mel, fmask)
    print(f"full-model get_audio_features vs a_proj max|diff|: {float((feats - a32['proj']).abs().max()):.3e}")
    t0 = time.time()
    with torch.no_grad():
        o = model.generate(input_ids=ids, attention_mask=inputs.get("attention_mask"), input_features=mel,
                           feature_attention_mask=fmask, generation_mode="text", max_new_tokens=32,
                           do_sample=False, repetition_penalty=1.0)
    seq = o.sequences if hasattr(o, "sequences") else o
    new = seq[0, ids.shape[1]:]
    ans = tok.decode(new, skip_special_tokens=False)
    print(f"generate {time.time() - t0:.1f}s, {new.numel()} tokens: {ans!r}")
    with open(f"{out}/answer.txt", "w") as f:
        f.write(f"prompt: {text!r}\nnew_ids: {new.tolist()}\nanswer: {ans}\n")
print("files:", sorted(os.listdir(out)))
