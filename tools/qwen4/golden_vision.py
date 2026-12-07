"""Dump HF Qwen3_5VisionModel + M-RoPE golden activations from a Qwen4 snapshot.

Usage: python3 tools/qwen4/golden_vision.py <snapshot_dir> <out_dir>

Writes into <out_dir>:
  - config.json, model.safetensors (`model.visual.*` BF16 subset)
  - image.ppm, image.jpg, image_rgb_u8.npy ([168, 200, 3])
  - pixel_values.npy (float32 [N, 1536]), grid_thw.npy (int64 [1, 3])
  - after_patch_embed.npy, after_block0.npy, after_blocks.npy (float32 [N, H])
  - after_merger.npy (float32 [N/4, out_hidden_size])
  - mrope_token_ids.npy (int32 [S]), mrope_pos.npy (int32 [S, 3]), rope_delta.txt
"""
import json
import os
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model, Qwen3_5VisionModel


def save_npy(out_dir: str, name: str, arr, dtype=np.float32) -> None:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu()
        arr = (arr.float() if dtype == np.float32 else arr).numpy()
    np.save(f"{out_dir}/{name}.npy", np.ascontiguousarray(np.asarray(arr).astype(dtype)))


def load_visual_state_dict(snap_dir: str):
    idx_path = os.path.join(snap_dir, "model.safetensors.index.json")
    raw_vis = {}
    if os.path.exists(idx_path):
        with open(idx_path, "r") as f:
            wm = json.load(f)["weight_map"]
        shards = {}
        for k, shard in wm.items():
            if k.startswith("model.visual."):
                shards.setdefault(shard, []).append(k)
        for shard, keys in sorted(shards.items()):
            with safe_open(os.path.join(snap_dir, shard), framework="pt") as sf:
                for k in keys:
                    raw_vis[k] = sf.get_tensor(k)
    else:
        with safe_open(os.path.join(snap_dir, "model.safetensors"), framework="pt") as sf:
            for k in sf.keys():
                if k.startswith("model.visual."):
                    raw_vis[k] = sf.get_tensor(k)
    return raw_vis


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(f"Usage: {sys.argv[0]} <snapshot_dir> <out_dir>")
    snap_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(0)

    with open(os.path.join(snap_dir, "config.json"), "r") as f:
        cfg_json = json.load(f)
    vis_only_cfg = dict(cfg_json)
    vis_only_cfg.pop("quantization_config", None)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vis_only_cfg, f, indent=2)

    raw_vis = load_visual_state_dict(snap_dir)
    if not raw_vis:
        raise RuntimeError(f"No model.visual.* tensors found in {snap_dir}")
    save_file(raw_vis, os.path.join(out_dir, "model.safetensors"))
    stripped = {k[len("model.visual."):]: v.float() for k, v in raw_vis.items()}

    vcfg_dict = dict(cfg_json["vision_config"])
    vcfg_dict["_attn_implementation"] = "eager"
    vcfg = Qwen3_5VisionConfig(**vcfg_dict)
    vcfg._attn_implementation = "eager"
    vis = Qwen3_5VisionModel(vcfg).float().eval()
    missing, unexpected = vis.load_state_dict(stripped, strict=True)
    assert not missing and not unexpected, (missing, unexpected)

    # Synthetic image: 200x168 -> smart_resize -> 192x160 -> 10x12 patches (non-square 5x6 merged)
    W, H = 200, 168
    rng = np.random.default_rng(20261207)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.stack([255 * xx / (W - 1), 255 * yy / (H - 1), 255 * (0.5 + 0.5 * np.sin((xx + yy) / 23.0))], -1)
    for _ in range(5):
        x0, y0 = int(rng.integers(0, W - 40)), int(rng.integers(0, H - 40))
        bw, bh = int(rng.integers(20, 70)), int(rng.integers(20, 60))
        img[y0:y0 + bh, x0:x0 + bw] = rng.integers(0, 256, size=3)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).round().astype(np.uint8)
    save_npy(out_dir, "image_rgb_u8", img, np.uint8)
    with open(os.path.join(out_dir, "image.ppm"), "wb") as f:
        f.write(f"P6\n{W} {H}\n255\n".encode() + img.tobytes())
    Image.fromarray(img).save(os.path.join(out_dir, "image.jpg"), format="JPEG", quality=95, subsampling=2)

    ip = Qwen2VLImageProcessor(
        min_pixels=65536,
        max_pixels=16777216,
        patch_size=vcfg.patch_size,
        temporal_patch_size=vcfg.temporal_patch_size,
        merge_size=vcfg.spatial_merge_size,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    feat = ip(images=[Image.fromarray(img)], return_tensors="pt")
    pv = feat["pixel_values"].float()
    grid_thw = feat["image_grid_thw"].long()
    save_npy(out_dir, "pixel_values", pv)
    save_npy(out_dir, "grid_thw", grid_thw, np.int64)

    taps = {}

    def pre_blk0(_mod, args):
        taps["after_patch_embed"] = args[0].detach().clone()

    def post_blk0(_mod, _args, out):
        t = out[0] if isinstance(out, tuple) else out
        taps["after_block0"] = t.detach().clone()

    def post_last(_mod, _args, out):
        t = out[0] if isinstance(out, tuple) else out
        taps["after_blocks"] = t.detach().clone()

    h0 = vis.blocks[0].register_forward_pre_hook(pre_blk0)
    h1 = vis.blocks[0].register_forward_hook(post_blk0)
    h2 = vis.blocks[-1].register_forward_hook(post_last)
    with torch.no_grad():
        merged = vis(pv, grid_thw=grid_thw)
        if hasattr(merged, "pooler_output"):
            merged = merged.pooler_output
        elif isinstance(merged, tuple):
            merged = merged[0]
    h0.remove()
    h1.remove()
    h2.remove()

    save_npy(out_dir, "after_patch_embed", taps["after_patch_embed"])
    save_npy(out_dir, "after_block0", taps["after_block0"])
    save_npy(out_dir, "after_blocks", taps["after_blocks"])
    save_npy(out_dir, "after_merger", merged)

    img_id = int(cfg_json.get("image_token_id", 248056))
    vid_id = int(cfg_json.get("video_token_id", 248057))
    vs_id = int(cfg_json.get("vision_start_token_id", 248053))
    ve_id = int(cfg_json.get("vision_end_token_id", 248054))
    n_vis = int(merged.shape[0])
    toks = [10, vs_id] + [img_id] * n_vis + [ve_id, 99]
    mm_types = [0, 0] + [1] * n_vis + [0, 0]
    input_ids = torch.tensor([toks], dtype=torch.long)
    mm_token_type_ids = torch.tensor([mm_types], dtype=torch.int32)
    attn_mask = torch.ones_like(input_ids)
    dummy = SimpleNamespace(
        config=SimpleNamespace(
            image_token_id=img_id,
            video_token_id=vid_id,
            vision_config=SimpleNamespace(spatial_merge_size=vcfg.spatial_merge_size),
        )
    )
    dummy.get_vision_position_ids = Qwen3_5Model.get_vision_position_ids.__get__(dummy)
    pos_ids, deltas = Qwen3_5Model.get_rope_index(
        dummy,
        input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=grid_thw,
        attention_mask=attn_mask,
    )
    mrope_pos = pos_ids[:, 0, :].transpose(0, 1).contiguous()
    rope_delta = int(deltas.item())
    save_npy(out_dir, "mrope_token_ids", np.array(toks, dtype=np.int32), np.int32)
    save_npy(out_dir, "mrope_pos", mrope_pos, np.int32)
    with open(os.path.join(out_dir, "rope_delta.txt"), "w") as f:
        f.write(f"{rope_delta}\n")

    print(
        f"[golden_vision] grid={grid_thw.tolist()} patches={pv.shape[0]} vis_toks={n_vis} "
        f"out_dim={merged.shape[1]} rope_delta={rope_delta} saved to {out_dir}"
    )


if __name__ == "__main__":
    main()
