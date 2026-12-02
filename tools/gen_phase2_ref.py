#!/usr/bin/env python3
"""Generate PyTorch eager reference outputs for hix2 Phase 2 (--torch-phase2-ref).

Matches the exact 48-visit Inkling-2-Mini (inkling2_loop) architecture from
vllm/models/inkling2_loop/amd/model.py and the exact SplitMix64 deterministic PRNG
weight synthesis from src/model/inkling2_decode.zig.

Runs 4 autoregressive greedy decode steps (FP16 KV mode, starting at token_id=42,
seq_pos=0..3) and writes HIX2P2R1:
  - magic: b"HIX2P2R1" (8B)
  - num_steps (u32=4), vocab_size (u32=4096), hidden_size (u32=2304), num_taps (u32=4)
  - per step 0..3:
      in_token_id (u32), out_token_id (u32),
      logits[vocab_size] (f32), taps_bf16[num_taps * hidden_size] (u16)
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

SEED_BASE = 0x5048_3200_0000_0000

H = 2304
NH = 24
NKV = 8
D = 128
Q_CH = NH * D
KV_CH = NKV * D
D_REL = 16
REL_EXTENT = 1024
LOG_N_FLOOR = 8192
LOG_ALPHA = 0.1
WINDOW = 1024
EPS = 1.0e-6
INTER = 1152
N_EXPERTS = 128
TOP_K = 8
EXPERT_MOD = 16
ROUTE_SCALE = 8.0
GATE_RANK = 64
QK_CLIP = 22.627416997969522
REL_CLIP = 8.0
GATE_CAP = 4.0
UP_CAP = 25.0
VOCAB_SIZE = 4096
SOFTCAP = 30.0
NUM_LAYERS = 24
LOOP_START = 6
LOOP_END = 18
LOOP_PASSES = 3
N_PER_BLOCK = 6
AUX_TAP_VISITS = {5: 0, 23: 1, 41: 2}
INIT_TOKEN_ID = 42
NUM_STEPS = 4

SEED_COL = 0x12345678
HASH_MUL = 2654435761

GAUSS_LM_2 = torch.tensor(
    [-1.5104175709800253, -0.4527800399546342, 0.4527800399546342, 1.5104175709800253],
    dtype=torch.float16,
)
GAUSS_LM_3 = torch.tensor(
    [
        -2.151945581467717, -1.3439092708437673, -0.7560052490315236, -0.24509416340072017,
        0.24509416340072017, 0.7560052490315236, 1.3439092708437673, 2.151945581467717,
    ],
    dtype=torch.float16,
)
GAUSS_LM_4 = torch.tensor(
    [
        -2.732589186818548, -2.069026120952527, -1.6180482361844874, -1.2562211927271618,
        -0.9423370826108384, -0.6567565783024001, -0.38804778379590924, -0.1283979871834597,
        0.1283979871834597, 0.38804778379590924, 0.6567565783024001, 0.9423370826108384,
        1.2562211927271618, 1.6180482361844874, 2.069026120952527, 2.732589186818548,
    ],
    dtype=torch.float16,
)


def splitmix64_vec(seed: int, count: int) -> np.ndarray:
    idx = np.arange(1, count + 1, dtype=np.uint64)
    z = np.uint64(seed) + idx * np.uint64(0x9E3779B97F4A7C15)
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
    cbs = {2: GAUSS_LM_2, 3: GAUSS_LM_3, 4: GAUSS_LM_4}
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


def rms_norm_f16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (unweighted_rms_norm(x) * w.float()).to(torch.float16)


def attn_res(block_states: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    # block_states: list of [H] f32 tensors; partial: [H] f32; query: [Q, H] f32 -> [Q, H] f32
    stacked = torch.stack([*block_states, partial], dim=0).float()  # [S, H]
    normed = unweighted_rms_norm(stacked)
    sc = torch.matmul(query.float(), normed.transpose(0, 1)) * (H ** -0.5)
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


def sconv_decode(
    x: torch.Tensor,
    state: torch.Tensor,
    weight: torch.Tensor,
    dyn_w: torch.Tensor | None,
    is_dyn: bool,
    seq_pos: int,
    num_heads: int = 1,
) -> torch.Tensor:
    C = x.shape[0]
    x0 = x.float()
    t1 = state[0] if seq_pos >= 1 else torch.zeros(C)
    t2 = state[1] if seq_pos >= 2 else torch.zeros(C)
    t3 = state[2] if seq_pos >= 3 else torch.zeros(C)
    if not is_dyn:
        y = (x0 * weight[:, 3] + t1 * weight[:, 2] + t2 * weight[:, 1] + t3 * weight[:, 0] + x0) / math.sqrt(5.0)
    else:
        hd = C // num_heads
        dw = dyn_w.repeat_interleave(hd, dim=0)
        y = (x0 * (weight[0] + dw[:, 0]) + t1 * (weight[1] + dw[:, 1]) +
             t2 * (weight[2] + dw[:, 2]) + t3 * (weight[3] + dw[:, 3]) + x0) / 3.0
    state[2].copy_(t2)
    state[1].copy_(t1)
    state[0].copy_(x0)
    return y


def l2_clip(x: torch.Tensor, thr: float) -> torch.Tensor:
    xf = x.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (thr / (n + 1e-6)).clamp(max=1.0)).to(torch.float16)


def log_scale(x: torch.Tensor, pos: int) -> torch.Tensor:
    tau = 1.0 + LOG_ALPHA * math.log(max((pos + 1) / LOG_N_FLOOR, 1.0))
    return (x.float() * tau).to(torch.float16)


def f32_to_bf16_u16(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.bfloat16).view(torch.uint16).cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print("[gen_phase2_ref] synthesizing deterministic 24-layer / 16-expert Inkling-2-Mini weights...")
    embed_table = det_f16(SEED_BASE + 1, VOCAB_SIZE * H, 1.0 / 128.0, (VOCAB_SIZE, H))
    embed_norm_w = 1.0 + det_f32(SEED_BASE + 2, H, 1.0 / 512.0, (H,))
    final_ar_q = det_f32(SEED_BASE + 3, H, 1.0 / 256.0, (1, H))
    final_norm_w = 1.0 + det_f32(SEED_BASE + 4, H, 1.0 / 512.0, (H,))
    lm_head_w = det_f16(SEED_BASE + 5, VOCAB_SIZE * H, 1.0 / 256.0, (VOCAB_SIZE, H))

    experts = [
        (
            dequant_hi2_expert(2 * INTER, H, SEED_BASE + 0x10_0000 + e * 101),
            dequant_hi2_expert(H, INTER, SEED_BASE + 0x20_0000 + e * 107),
        )
        for e in range(EXPERT_MOD)
    ]

    msg_queries = [
        det_f32(SEED_BASE + 0x200_0000 + j * 17, 4 * H, 1.0 / 256.0, (4, H))
        for j in range(LOOP_END - LOOP_START)
    ]

    layers = []
    for l in range(NUM_LAYERS):
        lseed = SEED_BASE + 0x100_0000 + l * 0x1000
        is_sliding = ((l + 1) % N_PER_BLOCK) != 0
        is_boundary = (l % N_PER_BLOCK) == 0
        is_loop = LOOP_START <= l < LOOP_END
        g_ar = 1 if is_sliding else 3
        rb = det_f32(lseed + 36, N_EXPERTS, 1.0 / 256.0, (N_EXPERTS,))
        for e in range(N_EXPERTS):
            if ((e - l * 5) & 127) < 8:
                rb[e] += 2.0

        lay = {
            "is_sliding": is_sliding,
            "is_boundary": is_boundary,
            "is_loop": is_loop,
            "attn_ar_q": det_f32(lseed + 9, g_ar * H, 1.0 / 256.0, (g_ar, H)),
            "mlp_ar_q": det_f32(lseed + 10, H, 1.0 / 256.0, (1, H)),
            "attn_norm_w": 1.0 + det_f32(lseed + 17, g_ar * H, 1.0 / 512.0, (g_ar, H)),
            "post_attn_norm_w": 1.0 + det_f32(lseed + 18, H, 1.0 / 512.0, (H,)),
            "w_q": det_f16(lseed + 19, Q_CH * H, 1.0 / 4096.0, (Q_CH, H)),
            "w_k": det_f16(lseed + 20, KV_CH * H, 1.0 / 4096.0, (KV_CH, H)),
            "w_v": det_f16(lseed + 21, KV_CH * H, 1.0 / 4096.0, (KV_CH, H)),
            "w_gate": det_f16(lseed + 22, Q_CH * H, 1.0 / 4096.0, (Q_CH, H)),
            "w_rel": det_f16(lseed + 23, NH * D_REL * H, 1.0 / 4096.0, (NH * D_REL, H)),
            "w_sink": det_f16(lseed + 24, NH * H, 1.0 / 4096.0, (NH, H)),
            "w_o": det_f16(lseed + 25, H * Q_CH, 1.0 / 4096.0, (H, Q_CH)),
            "q_scale": 1.0 + det_f32(lseed + 28, Q_CH, 1.0 / 512.0, (NH, D)),
            "rel_scale": 1.0 + det_f32(lseed + 29, NH * D_REL, 1.0 / 512.0, (NH, D_REL)),
            "rel_proj_t": det_f16(lseed + 30, REL_EXTENT * D_REL, 1.0 / 512.0, (REL_EXTENT, D_REL)),
            "k_conv_w": det_f32(lseed + 31, 4 * KV_CH, 1.0 / 256.0, (KV_CH, 4) if is_sliding else (4, KV_CH)),
            "v_conv_w": det_f32(lseed + 32, 4 * KV_CH, 1.0 / 256.0, (KV_CH, 4) if is_sliding else (4, KV_CH)),
            "post_attn_conv_w": det_f32(lseed + 33, 4 * H, 1.0 / 256.0, (H, 4)),
            "post_mlp_conv_w": det_f32(lseed + 34, 4 * H, 1.0 / 256.0, (H, 4)),
            "w_router": det_f32(lseed + 35, N_EXPERTS * H, 1.0 / 2048.0, (N_EXPERTS, H)),
            "router_bias": rb,
        }
        if not is_sliding:
            lay["w_dyn_k"] = det_f16(lseed + 26, NKV * 4 * H, 1.0 / 4096.0, (NKV * 4, H))
            lay["w_dyn_v"] = det_f16(lseed + 27, NKV * 4 * H, 1.0 / 4096.0, (NKV * 4, H))
        if is_loop:
            lay["qkv_msg_wd"] = det_f16(lseed + 11, 3 * GATE_RANK * 2 * H, 1.0 / 4096.0, (3, GATE_RANK, 2 * H))
            lay["qkv_msg_wf"] = det_f32(lseed + 12, 3 * H * GATE_RANK, 1.0 / 512.0, (3, H, GATE_RANK))
            lay["qkv_msg_wg"] = det_f32(lseed + 13, 3 * H * GATE_RANK, 1.0 / 512.0, (3, H, GATE_RANK))
            lay["mlp_msg_wd"] = det_f16(lseed + 14, GATE_RANK * 2 * H, 1.0 / 4096.0, (GATE_RANK, 2 * H))
            lay["mlp_msg_wf"] = det_f32(lseed + 15, H * GATE_RANK, 1.0 / 512.0, (H, GATE_RANK))
            lay["mlp_msg_wg"] = det_f32(lseed + 16, H * GATE_RANK, 1.0 / 512.0, (H, GATE_RANK))
        layers.append(lay)

    # Build the 48-visit schedule
    schedule: list[tuple[int, int, bool]] = []
    for l in range(LOOP_START):
        schedule.append((l, 0, False))
    for p in range(LOOP_PASSES):
        for l in range(LOOP_START, LOOP_END):
            schedule.append((l, p, p > 0))
    for l in range(LOOP_END, NUM_LAYERS):
        schedule.append((l, 0, False))
    assert len(schedule) == 48

    # Per-visit KV caches and conv states
    kv_caches = [torch.zeros((NUM_STEPS, NKV, 2, D), dtype=torch.float16) for _ in range(48)]
    k_states = [torch.zeros((3, KV_CH), dtype=torch.float32) for _ in range(48)]
    v_states = [torch.zeros((3, KV_CH), dtype=torch.float32) for _ in range(48)]
    attn_states = [torch.zeros((3, H), dtype=torch.float32) for _ in range(48)]
    mlp_states = [torch.zeros((3, H), dtype=torch.float32) for _ in range(48)]

    groups = NH // NKV
    cur_token = INIT_TOKEN_ID
    step_records = []

    with torch.no_grad():
        for seq_pos in range(NUM_STEPS):
            hidden = unweighted_rms_norm(embed_table[cur_token].float()) * embed_norm_w.float()
            block_states: list[torch.Tensor] = []
            pre_hidden: torch.Tensor | None = None
            n_pre = 0
            prev_blocks: list[torch.Tensor] = []
            prev_hidden: torch.Tensor | None = None
            taps = [np.zeros(H, dtype=np.uint16) for _ in range(4)]

            for v, (l_idx, _p_idx, has_msgs) in enumerate(schedule):
                lay = layers[l_idx]
                if v == LOOP_START:
                    n_pre = len(block_states)
                    pre_hidden = hidden.clone()
                if has_msgs and l_idx == LOOP_START:
                    prev_blocks = [b.clone() for b in block_states[n_pre + 1 :]]
                    prev_hidden = hidden.clone()
                    block_states = block_states[:n_pre]
                    hidden = pre_hidden.clone()

                if v in AUX_TAP_VISITS:
                    taps[AUX_TAP_VISITS[v]] = f32_to_bf16_u16(hidden)

                msgs = None
                if has_msgs:
                    msgs = attn_res(prev_blocks, prev_hidden, msg_queries[l_idx - LOOP_START])  # [4, H]

                # Stage A: attention input
                if l_idx == 0:
                    hq = hk = hv = rms_norm_f16(hidden, lay["attn_norm_w"][0])
                elif not lay["is_sliding"]:
                    ar = attn_res(block_states, hidden, lay["attn_ar_q"])  # [3, H]
                    if has_msgs:
                        qh = msg_gate(ar[0], msgs[0], lay["qkv_msg_wd"][0], lay["qkv_msg_wf"][0], lay["qkv_msg_wg"][0])
                        kh = msg_gate(ar[1], msgs[1], lay["qkv_msg_wd"][1], lay["qkv_msg_wf"][1], lay["qkv_msg_wg"][1])
                        vh = msg_gate(ar[2], msgs[2], lay["qkv_msg_wd"][2], lay["qkv_msg_wf"][2], lay["qkv_msg_wg"][2])
                    else:
                        qh, kh, vh = ar[0], ar[1], ar[2]
                    hq = rms_norm_f16(qh, lay["attn_norm_w"][0])
                    hk = rms_norm_f16(kh, lay["attn_norm_w"][1])
                    hv = rms_norm_f16(vh, lay["attn_norm_w"][2])
                else:
                    h_in = attn_res(block_states, hidden, lay["attn_ar_q"])[0]
                    if has_msgs:
                        hq = rms_norm_f16(msg_gate(h_in, msgs[0], lay["qkv_msg_wd"][0], lay["qkv_msg_wf"][0], lay["qkv_msg_wg"][0]), lay["attn_norm_w"][0])
                        hk = rms_norm_f16(msg_gate(h_in, msgs[1], lay["qkv_msg_wd"][1], lay["qkv_msg_wf"][1], lay["qkv_msg_wg"][1]), lay["attn_norm_w"][0])
                        hv = rms_norm_f16(msg_gate(h_in, msgs[2], lay["qkv_msg_wd"][2], lay["qkv_msg_wf"][2], lay["qkv_msg_wg"][2]), lay["attn_norm_w"][0])
                    else:
                        hq = hk = hv = rms_norm_f16(h_in, lay["attn_norm_w"][0])

                # Stage B: QKV projections
                q_raw = F.linear(hq.float(), lay["w_q"].float()).to(torch.float16).view(NH, D)
                k_raw = F.linear(hk.float(), lay["w_k"].float()).to(torch.float16)
                v_raw = F.linear(hv.float(), lay["w_v"].float()).to(torch.float16)
                gate_raw = F.linear(hq.float(), lay["w_gate"].float()).to(torch.float16).view(NH, D)
                rel_raw = F.linear(hq.float(), lay["w_rel"].float()).to(torch.float16).view(NH, D_REL)
                sinks = F.linear(hq.float(), lay["w_sink"].float())  # [NH] f32

                dyn_k = F.linear(hk.float(), lay["w_dyn_k"].float()).view(NKV, 4) if not lay["is_sliding"] else None
                dyn_v = F.linear(hv.float(), lay["w_dyn_v"].float()).view(NKV, 4) if not lay["is_sliding"] else None

                # Stage C1: KV sconv + clip/norm -> paged cache
                k_c = sconv_decode(k_raw, k_states[v], lay["k_conv_w"], dyn_k, not lay["is_sliding"], seq_pos, NKV).view(NKV, D)
                v_c = sconv_decode(v_raw, v_states[v], lay["v_conv_w"], dyn_v, not lay["is_sliding"], seq_pos, NKV).view(NKV, D)
                kv_caches[v][seq_pos, :, 0, :] = l2_clip(k_c, QK_CLIP)
                kv_caches[v][seq_pos, :, 1, :] = unweighted_rms_norm(v_c).to(torch.float16)

                # Stage C2+C3: Rel attention + sink + gate
                qt = l2_clip(q_raw.float() * lay["q_scale"], QK_CLIP)
                rt = l2_clip(rel_raw.float() * lay["rel_scale"], REL_CLIP)
                if not lay["is_sliding"]:
                    qt = log_scale(qt, seq_pos)
                    rt = log_scale(rt, seq_pos)
                lo = max(0, seq_pos - WINDOW + 1) if lay["is_sliding"] else 0
                kk = kv_caches[v][lo : seq_pos + 1, :, 0, :].repeat_interleave(groups, dim=1).float()
                vv = kv_caches[v][lo : seq_pos + 1, :, 1, :].repeat_interleave(groups, dim=1).float()
                sc = torch.einsum("hd,lhd->hl", qt.float(), kk) * (D ** -0.5)
                dist = torch.arange(seq_pos - lo, -1, -1)
                rb_all = torch.einsum("hd,rd->hr", rt.float(), lay["rel_proj_t"].float())
                mask_r = dist < REL_EXTENT
                if mask_r.any():
                    sc[:, mask_r] += rb_all[:, dist[mask_r]]
                logits_a = torch.cat([sc, sinks[:, None]], dim=-1)
                probs = torch.softmax(logits_a, dim=-1)[..., :-1]
                attn_v = torch.einsum("hl,lhd->hd", probs, vv)
                attn_out = (attn_v * torch.sigmoid(gate_raw.float())).to(torch.float16).reshape(Q_CH)

                # Stage D1+D2: O_proj + post_attn_sconv + block boundary
                o_out = F.linear(attn_out.float(), lay["w_o"].float()).to(torch.float16)
                post_attn = sconv_decode(o_out, attn_states[v], lay["post_attn_conv_w"], None, False, seq_pos)
                if lay["is_boundary"]:
                    block_states.append(hidden.clone())
                    residual = post_attn
                else:
                    residual = hidden + post_attn

                # Stage D3: MLP AttnRes + optional MsgGate + post_attn_norm
                mlp_ar = attn_res(block_states, residual, lay["mlp_ar_q"])[0]
                if has_msgs:
                    mlp_ar = msg_gate(mlp_ar, msgs[3], lay["mlp_msg_wd"], lay["mlp_msg_wf"], lay["mlp_msg_wg"])
                ln2 = rms_norm_f16(mlp_ar, lay["post_attn_norm_w"])

                # Stage D4: Router
                r_scores = torch.sigmoid(F.linear(ln2.float(), lay["w_router"]))
                ids = torch.topk(r_scores + lay["router_bias"], TOP_K, dim=-1, sorted=True).indices
                wts = r_scores[ids]
                wts = (wts / (wts.sum() + 1e-20)) * ROUTE_SCALE

                # Stage E: 8 Routed Experts
                moe_acc = torch.zeros(H, dtype=torch.float32)
                ln2_2d = ln2.unsqueeze(0)
                for k_idx in range(TOP_K):
                    eid = int(ids[k_idx].item()) % EXPERT_MOD
                    (w13, rs13, cs13), (w2, rs2, cs2) = experts[eid]
                    x_r = fwht128_col(ln2_2d, cs13)
                    gu = (F.linear(x_r.float(), w13.float()) * rs13).to(torch.float16)
                    g, u = gu[:, :INTER].float(), gu[:, INTER:].float()
                    swi = ((torch.tanh(g / GATE_CAP) * GATE_CAP) * torch.sigmoid(g) * (torch.tanh(u / UP_CAP) * UP_CAP)).to(torch.float16)
                    s_r = fwht128_col(swi, cs2)
                    e_out = (F.linear(s_r.float(), w2.float()) * rs2).to(torch.float16)[0]
                    moe_acc += float(wts[k_idx].item()) * e_out.float()

                # Stage E5: post_mlp_sconv + residual update
                post_mlp = sconv_decode(moe_acc, mlp_states[v], lay["post_mlp_conv_w"], None, False, seq_pos)
                hidden = residual + post_mlp

            # Final AttnRes + RMSNorm -> tap3 + LM Head + Softcap + Argmax
            final_ar = attn_res(block_states, hidden, final_ar_q)[0]
            final_f32 = unweighted_rms_norm(final_ar) * final_norm_w.float()
            taps[3] = f32_to_bf16_u16(final_f32)
            hq_final = final_f32.to(torch.float16)

            raw_logits = F.linear(hq_final.float(), lm_head_w.float())
            logits = (torch.tanh(raw_logits / SOFTCAP) * SOFTCAP).numpy().astype(np.float32)
            out_token = int(np.argmax(logits))
            taps_arr = np.concatenate(taps).astype(np.uint16)
            step_records.append((cur_token, out_token, logits, taps_arr))
            print(f"[gen_phase2_ref] step={seq_pos} in_tok={cur_token} out_tok={out_token} max_logit={logits.max():.4f}")
            cur_token = out_token

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"HIX2P2R1")
        f.write(struct.pack("<IIII", NUM_STEPS, VOCAB_SIZE, H, 4))
        for in_tok, out_tok, logits, taps_arr in step_records:
            f.write(struct.pack("<II", in_tok, out_tok))
            f.write(logits.tobytes())
            f.write(taps_arr.tobytes())
    print(f"[gen_phase2_ref] wrote {out_path} ({NUM_STEPS} steps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
