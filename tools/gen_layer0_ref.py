#!/usr/bin/env python3
"""Generate PyTorch/NumPy eager reference outputs for hix2 Phase 1B (--torch-ref).

Uses the exact same SplitMix64 integer-fraction generator as src/model/inkling2_layer0.zig
and the normative Inkling-2-Mini math from vllm/models/inkling2_loop/amd/{blocks,attention,moe,model}.py.
Writes a compact HIX2TOR1 binary fixture containing expected FP32 layer outputs for:
  1. Layer 0 (TP=1, M=2, pos=12, sliding W=1024, StaticSconv, is_block_boundary=True, HI2 MoE)
  2. Layer 11 Pass-1 (TP=1, M=1, pos=12000, Full+LogScale, AttnRes Q=3, MessageGate, DynamicSconv, HI2 MoE)
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MASK64 = (1 << 64) - 1
H = 2304
NH = 24
NKV = 8
D = 128
D_REL = 16
REL_EXTENT = 1024
LOG_N_FLOOR = 8192
LOG_ALPHA = 0.1
WINDOW = 1024
EPS = 1.0e-6
INTER = 1152
N_EXPERTS = 128
TOP_K = 8
ROUTE_SCALE = 8.0
GATE_RANK = 64
QK_CLIP = 22.627416997969522
REL_CLIP = 8.0
GATE_CAP = 4.0
UP_CAP = 25.0
SEED_COL = 0x12345678
HASH_MUL = 2654435761

GAUSS_LM_2 = torch.tensor([-1.5104175709800253, -0.4527800399546342, 0.4527800399546342, 1.5104175709800253], dtype=torch.float16).float()
GAUSS_LM_3 = torch.tensor([-2.151945581467717, -1.3439092708437673, -0.7560052490315236, -0.24509416340072017, 0.24509416340072017, 0.7560052490315236, 1.3439092708437673, 2.151945581467717], dtype=torch.float16).float()
GAUSS_LM_4 = torch.tensor([-2.732589186818548, -2.069026120952527, -1.6180482361844874, -1.2562211927271618, -0.9423370826108384, -0.6567565783024001, -0.38804778379590924, -0.1283979871834597, 0.1283979871834597, 0.38804778379590924, 0.6567565783024001, 0.9423370826108384, 1.2562211927271618, 1.6180482361844874, 2.069026120952527, 2.732589186818548], dtype=torch.float16).float()


def splitmix64_vec(seed: int, count: int) -> np.ndarray:
    idx = np.arange(1, count + 1, dtype=np.uint64)
    z = (np.uint64(seed) + idx * np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def det_f32(seed: int, count: int, step: float, shape: tuple[int, ...]) -> torch.Tensor:
    u = splitmix64_vec(seed, count)
    centered = (u & np.uint64(0xFF)).astype(np.int32) - 128
    arr = centered.astype(np.float32) * np.float32(step)
    return torch.from_numpy(arr.reshape(shape))


def det_f16(seed: int, count: int, step: float, shape: tuple[int, ...]) -> torch.Tensor:
    return det_f32(seed, count, step, shape).to(torch.float16)


def hadamard_128_matrix() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(128.0)).float()


H128 = hadamard_128_matrix()


def fwht128_col(x: torch.Tensor, col_scale: torch.Tensor) -> torch.Tensor:
    # x: [M, K] fp16 -> [M, K] fp16 rotated
    M, K = x.shape
    cidx = np.arange(K, dtype=np.uint32)
    h = (np.uint32(SEED_COL) ^ cidx) * np.uint32(HASH_MUL)
    sgn = torch.from_numpy(np.where((h & np.uint32(0x80000000)) != 0, -1.0, 1.0).astype(np.float32))
    xt = (x.float() / col_scale.float()) * sgn
    xt = xt.view(M, K // 128, 128) @ H128.T
    return xt.view(M, K).to(torch.float16)


def dequant_hi2_expert(rows: int, cols: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r_idx = np.arange(rows)
    mod7 = (r_idx + (seed & 0xFF)) % 7
    nbits = np.where(mod7 < 4, 3, np.where(mod7 < 6, 4, 2))
    rs = torch.tensor(1.0 / 64.0, dtype=torch.float32) + det_f32(seed + 11, rows, 1.0 / 4096.0, (rows,))
    rscale = rs.to(torch.float16).float()
    cs = torch.tensor(1.0, dtype=torch.float32) + det_f32(seed + 23, cols, 1.0 / 1024.0, (cols,))
    cscale = cs.to(torch.float16)

    w = torch.empty(rows, cols, dtype=torch.float16)
    cbs = {2: GAUSS_LM_2.to(torch.float16), 3: GAUSS_LM_3.to(torch.float16), 4: GAUSS_LM_4.to(torch.float16)}
    for r in range(rows):
        nb = int(nbits[r])
        mask = (1 << nb) - 1
        u = splitmix64_vec(seed + r * 131, cols)
        codes = torch.from_numpy((u & np.uint64(mask)).astype(np.int64))
        w[r] = cbs[nb][codes]
    return w, rscale, cscale


def unweighted_rms_norm(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + EPS)


def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (unweighted_rms_norm(x) * w.float()).to(torch.float16)


def attn_res(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    # block_states: [M, n_blocks, H], partial: [M, H], query: [Q, H]
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    normed = unweighted_rms_norm(stacked)
    sc = torch.matmul(query.float(), normed.transpose(-2, -1)) * (H ** -0.5)
    p = torch.softmax(sc, dim=-1)
    return torch.matmul(p, normed)


def msg_gate(hidden: torch.Tensor, msg: torch.Tensor, wd: torch.Tensor, wf: torch.Tensor, wg: torch.Tensor) -> torch.Tensor:
    h = hidden.float()
    m = msg.float()
    cat = torch.cat([unweighted_rms_norm(h), unweighted_rms_norm(m)], dim=-1).to(torch.float16)
    g = F.linear(cat.float(), wd.float())
    fg = torch.tanh(F.linear(g, wf))
    mg = torch.tanh(F.linear(g, wg))
    return (1.0 - fg) * h + mg * m


def sconv_step(x: torch.Tensor, state_in: torch.Tensor, weight: torch.Tensor, dyn_w: torch.Tensor | None, is_dyn: bool, seq_pos: int, num_heads: int = 1) -> torch.Tensor:
    # x: [M, C], state_in: [3, C] (h1=t-1, h2=t-2, h3=t-3)
    M, C = x.shape
    h1 = state_in[0].clone() if seq_pos >= 1 else torch.zeros(C)
    h2 = state_in[1].clone() if seq_pos >= 2 else torch.zeros(C)
    h3 = state_in[2].clone() if seq_pos >= 3 else torch.zeros(C)
    outs = []
    hd = C // num_heads if num_heads > 0 else C
    for t in range(M):
        pos = seq_pos + t
        x0 = x[t].float()
        t1 = h1 if pos >= 1 else torch.zeros_like(x0)
        t2 = h2 if pos >= 2 else torch.zeros_like(x0)
        t3 = h3 if pos >= 3 else torch.zeros_like(x0)
        if not is_dyn:
            # weight: [C, 4]
            acc = x0 * weight[:, 3] + t1 * weight[:, 2] + t2 * weight[:, 1] + t3 * weight[:, 0] + x0
            outs.append(acc / math.sqrt(5.0))
        else:
            # weight: [4, C], dyn_w: [M, num_heads, 4]
            dw = dyn_w[t].repeat_interleave(hd, dim=0)  # [C, 4]
            acc = (x0 * (weight[0] + dw[:, 0]) + t1 * (weight[1] + dw[:, 1]) +
                   t2 * (weight[2] + dw[:, 2]) + t3 * (weight[3] + dw[:, 3]) + x0)
            outs.append(acc / 3.0)
        h3 = h2
        h2 = h1
        h1 = x0
    return torch.stack(outs, dim=0)


def l2_clip(x: torch.Tensor, thr: float) -> torch.Tensor:
    xf = x.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (thr / (n + 1e-6)).clamp(max=1.0)).to(torch.float16)


def log_scale(x: torch.Tensor, pos: int) -> torch.Tensor:
    tau = 1.0 + LOG_ALPHA * math.log(max((pos + 1) / LOG_N_FLOOR, 1.0))
    return (x.float() * tau).to(torch.float16)


def eval_layer_ref(is_sliding: bool, seq_pos: int, M: int, seed: int) -> np.ndarray:
    kv_ch = NKV * D
    q_ch = NH * D
    n_blocks_in = 0 if is_sliding else 2
    g_qkv = 1 if is_sliding else 3

    hidden_in = det_f32(seed + 1, M * H, 1.0 / 128.0, (M, H))
    if n_blocks_in == 0:
        block_states_in = torch.zeros((M, 0, H), dtype=torch.float32)
    else:
        block_states_in = det_f32(seed + 2, M * n_blocks_in * H, 1.0 / 128.0, (M, n_blocks_in, H))
    messages = det_f32(seed + 3, M * 4 * H, 1.0 / 128.0, (M, 4, H))
    kv_history = det_f16(seed + 4, (seq_pos + M) * NKV * 2 * D, 1.0 / 256.0, (seq_pos + M, NKV, 2 * D))
    k_state_in = det_f32(seed + 5, 3 * kv_ch, 1.0 / 128.0, (3, kv_ch))
    v_state_in = det_f32(seed + 6, 3 * kv_ch, 1.0 / 128.0, (3, kv_ch))
    attn_state_in = det_f32(seed + 7, 3 * H, 1.0 / 128.0, (3, H))
    mlp_state_in = det_f32(seed + 8, 3 * H, 1.0 / 128.0, (3, H))

    attn_ar_q = det_f32(seed + 9, g_qkv * H, 1.0 / 256.0, (g_qkv, H))
    mlp_ar_q = det_f32(seed + 10, H, 1.0 / 256.0, (1, H))
    qkv_msg_wd = det_f16(seed + 11, 3 * GATE_RANK * 2 * H, 1.0 / 4096.0, (3, GATE_RANK, 2 * H))
    qkv_msg_wf = det_f32(seed + 12, 3 * H * GATE_RANK, 1.0 / 512.0, (3, H, GATE_RANK))
    qkv_msg_wg = det_f32(seed + 13, 3 * H * GATE_RANK, 1.0 / 512.0, (3, H, GATE_RANK))
    mlp_msg_wd = det_f16(seed + 14, GATE_RANK * 2 * H, 1.0 / 4096.0, (GATE_RANK, 2 * H))
    mlp_msg_wf = det_f32(seed + 15, H * GATE_RANK, 1.0 / 512.0, (H, GATE_RANK))
    mlp_msg_wg = det_f32(seed + 16, H * GATE_RANK, 1.0 / 512.0, (H, GATE_RANK))
    attn_norm_w = 1.0 + det_f32(seed + 17, g_qkv * H, 1.0 / 512.0, (g_qkv, H))
    post_attn_norm_w = 1.0 + det_f32(seed + 18, H, 1.0 / 512.0, (H,))

    w_q = det_f16(seed + 19, q_ch * H, 1.0 / 4096.0, (q_ch, H))
    w_k = det_f16(seed + 20, kv_ch * H, 1.0 / 4096.0, (kv_ch, H))
    w_v = det_f16(seed + 21, kv_ch * H, 1.0 / 4096.0, (kv_ch, H))
    w_gate = det_f16(seed + 22, q_ch * H, 1.0 / 4096.0, (q_ch, H))
    w_rel = det_f16(seed + 23, NH * D_REL * H, 1.0 / 4096.0, (NH * D_REL, H))
    w_sink = det_f16(seed + 24, NH * H, 1.0 / 4096.0, (NH, H))
    w_o = det_f16(seed + 25, H * q_ch, 1.0 / 4096.0, (H, q_ch))
    w_dyn_k = det_f16(seed + 26, NKV * 4 * H, 1.0 / 4096.0, (NKV * 4, H))
    w_dyn_v = det_f16(seed + 27, NKV * 4 * H, 1.0 / 4096.0, (NKV * 4, H))

    q_scale = 1.0 + det_f32(seed + 28, q_ch, 1.0 / 512.0, (NH, D))
    rel_scale = 1.0 + det_f32(seed + 29, NH * D_REL, 1.0 / 512.0, (NH, D_REL))
    rel_proj_t = det_f16(seed + 30, REL_EXTENT * D_REL, 1.0 / 512.0, (REL_EXTENT, D_REL))
    k_conv_w = det_f32(seed + 31, 4 * kv_ch, 1.0 / 256.0, (kv_ch, 4) if is_sliding else (4, kv_ch))
    v_conv_w = det_f32(seed + 32, 4 * kv_ch, 1.0 / 256.0, (kv_ch, 4) if is_sliding else (4, kv_ch))
    post_attn_conv_w = det_f32(seed + 33, 4 * H, 1.0 / 256.0, (H, 4))
    post_mlp_conv_w = det_f32(seed + 34, 4 * H, 1.0 / 256.0, (H, 4))

    w_router = det_f32(seed + 35, N_EXPERTS * H, 1.0 / 2048.0, (N_EXPERTS, H))
    router_bias = det_f32(seed + 36, N_EXPERTS, 1.0 / 256.0, (N_EXPERTS,))

    if is_sliding:
        hq = hk = hv = rms_norm(hidden_in, attn_norm_w[0])
    else:
        ar = attn_res(block_states_in, hidden_in, attn_ar_q)  # [M, 3, H]
        hq = rms_norm(msg_gate(ar[:, 0], messages[:, 0], qkv_msg_wd[0], qkv_msg_wf[0], qkv_msg_wg[0]), attn_norm_w[0])
        hk = rms_norm(msg_gate(ar[:, 1], messages[:, 1], qkv_msg_wd[1], qkv_msg_wf[1], qkv_msg_wg[1]), attn_norm_w[1])
        hv = rms_norm(msg_gate(ar[:, 2], messages[:, 2], qkv_msg_wd[2], qkv_msg_wf[2], qkv_msg_wg[2]), attn_norm_w[2])

    q_raw = F.linear(hq.float(), w_q.float()).to(torch.float16).view(M, NH, D)
    k_raw = F.linear(hk.float(), w_k.float()).to(torch.float16)
    v_raw = F.linear(hv.float(), w_v.float()).to(torch.float16)
    gate_raw = F.linear(hq.float(), w_gate.float()).to(torch.float16).view(M, NH, D)
    rel_raw = F.linear(hq.float(), w_rel.float()).to(torch.float16).view(M, NH, D_REL)
    sinks = F.linear(hq.float(), w_sink.float())  # [M, NH] fp32

    dyn_k = F.linear(hk.float(), w_dyn_k.float()).view(M, NKV, 4) if not is_sliding else None
    dyn_v = F.linear(hv.float(), w_dyn_v.float()).view(M, NKV, 4) if not is_sliding else None

    k_c = sconv_step(k_raw.float(), k_state_in, k_conv_w, dyn_k, not is_sliding, seq_pos, NKV).view(M, NKV, D)
    v_c = sconv_step(v_raw.float(), v_state_in, v_conv_w, dyn_v, not is_sliding, seq_pos, NKV).view(M, NKV, D)
    k_c = l2_clip(k_c, QK_CLIP)
    v_c = unweighted_rms_norm(v_c).to(torch.float16)
    kv_history[seq_pos : seq_pos + M, :, :D] = k_c
    kv_history[seq_pos : seq_pos + M, :, D:] = v_c

    groups = NH // NKV
    attn_out = torch.empty((M, NH, D), dtype=torch.float16)
    for t in range(M):
        pos = seq_pos + t
        qt = l2_clip(q_raw[t].float() * q_scale, QK_CLIP)
        rt = l2_clip(rel_raw[t].float() * rel_scale, REL_CLIP)
        if not is_sliding:
            qt = log_scale(qt, pos)
            rt = log_scale(rt, pos)
        lo = max(0, pos - WINDOW + 1) if is_sliding else 0
        kk = kv_history[lo : pos + 1, :, :D].repeat_interleave(groups, dim=1).float()   # [L, NH, D]
        vv = kv_history[lo : pos + 1, :, D:].repeat_interleave(groups, dim=1).float()   # [L, NH, D]
        sc = torch.einsum("hd,lhd->hl", qt.float(), kk) * (D ** -0.5)
        dist = torch.arange(pos - lo, -1, -1)
        rb_all = torch.einsum("hd,rd->hr", rt.float(), rel_proj_t.float())  # [NH, R]
        mask_r = dist < REL_EXTENT
        if mask_r.any():
            sc[:, mask_r] += rb_all[:, dist[mask_r]]
        logits = torch.cat([sc, sinks[t, :, None]], dim=-1)
        p = torch.softmax(logits, dim=-1)[..., :-1]
        o = torch.einsum("hl,lhd->hd", p, vv)
        attn_out[t] = (o * torch.sigmoid(gate_raw[t].float())).to(torch.float16)

    o_out = F.linear(attn_out.reshape(M, q_ch).float(), w_o.float()).to(torch.float16)
    post_attn = sconv_step(o_out.float(), attn_state_in, post_attn_conv_w, None, False, seq_pos)

    if is_sliding:
        blocks_mlp = torch.cat([block_states_in, hidden_in.unsqueeze(1)], dim=1)
        residual = post_attn
    else:
        blocks_mlp = block_states_in
        residual = hidden_in + post_attn

    mlp_ar = attn_res(blocks_mlp, residual, mlp_ar_q)[:, 0, :]
    if not is_sliding:
        mlp_ar = msg_gate(mlp_ar, messages[:, 3], mlp_msg_wd, mlp_msg_wf, mlp_msg_wg)
    ln2 = rms_norm(mlp_ar, post_attn_norm_w)

    r_logits = F.linear(ln2.float(), w_router)
    r_scores = torch.sigmoid(r_logits)
    ids = torch.topk(r_scores + router_bias, TOP_K, dim=-1, sorted=True).indices
    wts = r_scores.gather(1, ids)
    wts = (wts / (wts.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTE_SCALE

    experts = {eid: (dequant_hi2_expert(2 * INTER, H, seed + 100 + eid * 7),
                     dequant_hi2_expert(H, INTER, seed + 500 + eid * 11))
               for eid in sorted({int(x) % 16 for x in ids.flatten().tolist()})}

    expert_outs = torch.empty((M, TOP_K, H), dtype=torch.float16)
    for t in range(M):
        for k_idx in range(TOP_K):
            eid = int(ids[t, k_idx].item()) % 16
            (w13, rs13, cs13), (w2, rs2, cs2) = experts[eid]
            x_r = fwht128_col(ln2[t : t + 1], cs13)
            gu = (F.linear(x_r.float(), w13.float()) * rs13).to(torch.float16)
            g, u = gu[:, :INTER].float(), gu[:, INTER:].float()
            swi = ((torch.tanh(g / GATE_CAP) * GATE_CAP) * torch.sigmoid(g) * (torch.tanh(u / UP_CAP) * UP_CAP)).to(torch.float16)
            s_r = fwht128_col(swi, cs2)
            expert_outs[t, k_idx] = (F.linear(s_r.float(), w2.float()) * rs2).to(torch.float16)[0]

    moe_acc = (expert_outs.float() * wts[:, :, None]).sum(dim=1)
    post_mlp = sconv_step(moe_acc, mlp_state_in, post_mlp_conv_w, None, False, seq_pos)
    return (residual + post_mlp).contiguous().numpy().astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out0 = eval_layer_ref(is_sliding=True, seq_pos=12, M=2, seed=0x10_2026).reshape(-1)
    out1 = eval_layer_ref(is_sliding=False, seq_pos=12000, M=1, seed=0x20_2026).reshape(-1)

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.write(b"HIX2TOR1")
        f.write(struct.pack("<I", out0.size))
        f.write(out0.tobytes())
        f.write(struct.pack("<I", out1.size))
        f.write(out1.tobytes())
    print(f"[gen_layer0_ref] wrote {p} (layer0={out0.size} f32, layer11_p1={out1.size} f32)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
