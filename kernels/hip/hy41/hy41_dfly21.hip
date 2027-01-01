// HIX2-KIR: Hy4.1-Flash DFly2.1 kernels (fuse012 MTP fusion, INT4 g128 logit_correction
// with split hidden/embed + slot_scale[7], confidence head [3200]->1).
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"

namespace {

__device__ __forceinline__ float hy41_dfly_i4_dot8(
    uint32_t word,
    G_CPTR(uint16_t) x_f16,
    uint32_t x_off) {
    const float w0 = static_cast<float>(static_cast<int32_t>((word >> 0) & 0xFu) - 8);
    const float w1 = static_cast<float>(static_cast<int32_t>((word >> 4) & 0xFu) - 8);
    const float w2 = static_cast<float>(static_cast<int32_t>((word >> 8) & 0xFu) - 8);
    const float w3 = static_cast<float>(static_cast<int32_t>((word >> 12) & 0xFu) - 8);
    const float w4 = static_cast<float>(static_cast<int32_t>((word >> 16) & 0xFu) - 8);
    const float w5 = static_cast<float>(static_cast<int32_t>((word >> 20) & 0xFu) - 8);
    const float w6 = static_cast<float>(static_cast<int32_t>((word >> 24) & 0xFu) - 8);
    const float w7 = static_cast<float>(static_cast<int32_t>((word >> 28) & 0xFu) - 8);
    const uint32_t x01 = static_cast<uint32_t>(x_f16[x_off + 0u]) | (static_cast<uint32_t>(x_f16[x_off + 1u]) << 16);
    const uint32_t x23 = static_cast<uint32_t>(x_f16[x_off + 2u]) | (static_cast<uint32_t>(x_f16[x_off + 3u]) << 16);
    const uint32_t x45 = static_cast<uint32_t>(x_f16[x_off + 4u]) | (static_cast<uint32_t>(x_f16[x_off + 5u]) << 16);
    const uint32_t x67 = static_cast<uint32_t>(x_f16[x_off + 6u]) | (static_cast<uint32_t>(x_f16[x_off + 7u]) << 16);
    float acc = 0.0f;
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w0, w1), x01, acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w2, w3), x23, acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w4, w5), x45, acc);
    acc = hix2_kir::kir_dot2_f16(hix2_kir::pack_h2_bits_rn(w6, w7), x67, acc);
    return acc;
}

__device__ __forceinline__ float hy41_dfly_i4_split_dot_wave(
    G_CPTR(uint32_t) w_packed_row,
    G_CPTR(uint16_t) w_scale_row,
    G_CPTR(uint16_t) h_row,
    G_CPTR(uint16_t) e_row,
    uint32_t half_dim,
    uint32_t lane) {
    const uint32_t total_k = 2u * half_dim;
    const uint32_t n_groups = (total_k + 127u) >> 7;
    const uint32_t n_words = (total_k + 7u) >> 3;
    float total = 0.0f;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = hix2_bf16_bits2f(w_scale_row[g]);
        const uint32_t w_base = g << 4;
        float ga = 0.0f;
        if (lane < 16u && (w_base + lane) < n_words) {
            const uint32_t word = hix2_kir::kir_load_u32_slc(w_packed_row + w_base + lane);
            const uint32_t k0 = (w_base + lane) << 3;
            if (k0 < half_dim) {
                ga = hy41_dfly_i4_dot8(word, h_row, k0);
            } else {
                ga = hy41_dfly_i4_dot8(word, e_row, k0 - half_dim);
            }
        }
        total = fmaf(ga, sc, total);
    }
    return hix2_kir::wave_sum_f32(total);
}

}  // namespace

// DFly2.1 `fuse012`: adds gate[s] * fused to block slots 0, 1, 2 (slots 3..block_size-1 untouched).
// Grid: ((hidden + 255) / 256, batch_size, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_dfly_fuse012(Hix2Hy41DflyFuseArgs a) {
    const uint32_t d = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    if (d >= a.hidden || b >= a.batch_size) return;

    const float f = hix2_kir::f16_bits_to_f32(
        reinterpret_cast<G_CPTR(uint16_t)>(a.fused_va)[static_cast<uint64_t>(b) * a.hidden + d]);
    G_PTR(uint16_t) blk = reinterpret_cast<G_PTR(uint16_t)>(a.blocks_va) +
        static_cast<uint64_t>(b) * a.block_size * a.hidden;

    if (a.block_size > 0u) {
        const float g0 = hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate0_va)[d]);
        blk[d] = hix2_kir::f32_to_f16_bits_rn(fmaf(g0, f, hix2_kir::f16_bits_to_f32(blk[d])));
    }
    if (a.block_size > 1u) {
        const float g1 = hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate1_va)[d]);
        const uint64_t o1 = static_cast<uint64_t>(a.hidden) + d;
        blk[o1] = hix2_kir::f32_to_f16_bits_rn(fmaf(g1, f, hix2_kir::f16_bits_to_f32(blk[o1])));
    }
    if (a.block_size > 2u) {
        const float g2 = hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate2_va)[d]);
        const uint64_t o2 = static_cast<uint64_t>(2u) * a.hidden + d;
        blk[o2] = hix2_kir::f32_to_f16_bits_rn(fmaf(g2, f, hix2_kir::f16_bits_to_f32(blk[o2])));
    }
}

// DFly2.1 logit_correction stage 1: computes unscaled silu(gate_proj(h::e)) * up_proj(h::e)
// into `low_va` (slot_scale[slot_id] is applied exactly once in stage 2 so `confidence` reads unscaled `low`).
// Caller invokes for gate/up packed INT4 [in_dim = 2*half_dim -> out_dim = 3072], splitting h_va / e_va cleanly.
// Grid: ((out_dim + 3) / 4, batch_size, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_dfly_lc_swiglu_i4(Hix2Hy41DflyLcArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.out_dim || b >= a.batch_size) return;

    const uint32_t half_dim = a.in_dim >> 1;
    const uint32_t n_words = (a.in_dim + 7u) >> 3;
    const uint32_t n_groups = (a.in_dim + 127u) >> 7;
    G_CPTR(uint16_t) h_row = reinterpret_cast<G_CPTR(uint16_t)>(a.h_va) + static_cast<uint64_t>(b) * half_dim;
    G_CPTR(uint16_t) e_row = reinterpret_cast<G_CPTR(uint16_t)>(a.e_va) + static_cast<uint64_t>(b) * half_dim;
    G_CPTR(uint32_t) wg = reinterpret_cast<G_CPTR(uint32_t)>(a.w_packed_va);
    G_CPTR(uint16_t) sg = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va);
    const uint64_t up_off_w = static_cast<uint64_t>(a.out_dim) * n_words;
    const uint64_t up_off_s = static_cast<uint64_t>(a.out_dim) * n_groups;

    const float g = hy41_dfly_i4_split_dot_wave(
        wg + static_cast<uint64_t>(n) * n_words,
        sg + static_cast<uint64_t>(n) * n_groups,
        h_row, e_row, half_dim, lane);
    const float u = hy41_dfly_i4_split_dot_wave(
        wg + up_off_w + static_cast<uint64_t>(n) * n_words,
        sg + up_off_s + static_cast<uint64_t>(n) * n_groups,
        h_row, e_row, half_dim, lane);
    if (lane == 0u) {
        const float y = hix2_kir::silu_f32(g) * u;
        reinterpret_cast<G_PTR(uint16_t)>(a.low_va)[static_cast<uint64_t>(b) * a.out_dim + n] =
            hix2_kir::f32_to_f16_bits_rn(y);
    }
}

// DFly2.1 logit_correction stage 2: logits[b, vocab] += (out_proj_i4 @ (low[b] * slot_scale[slot]))
// Supports TP vocab slice via out_row_offset.
// Grid: ((out_dim + 7) / 8, batch_size, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_dfly_lc_add_logits_i4(Hix2Hy41DflyLcArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.out_dim || b >= a.batch_size) return;

    const uint32_t n_words = (a.rank + 7u) >> 3;
    const uint32_t n_groups = (a.rank + 127u) >> 7;
    G_CPTR(uint32_t) w_row = reinterpret_cast<G_CPTR(uint32_t)>(a.w_packed_va) + static_cast<uint64_t>(n) * n_words;
    G_CPTR(uint16_t) s_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_scale_bf16_va) + static_cast<uint64_t>(n) * n_groups;
    G_CPTR(uint16_t) low_row = reinterpret_cast<G_CPTR(uint16_t)>(a.low_va) + static_cast<uint64_t>(b) * a.rank;

    float total = 0.0f;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = hix2_bf16_bits2f(s_row[g]);
        const uint32_t wb = g << 4;
        float ga = 0.0f;
        if (lane < 16u && (wb + lane) < n_words) {
            const uint32_t word = hix2_kir::kir_load_u32_slc(w_row + wb + lane);
            ga = hy41_dfly_i4_dot8(word, low_row, (wb + lane) << 3);
        }
        total = fmaf(ga, sc, total);
    }
    const float delta = hix2_kir::wave_sum_f32(total);
    if (lane == 0u) {
        const float s_mult = (a.slot_scale_va != 0ull)
            ? hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.slot_scale_va)[a.slot_id])
            : 1.0f;
        G_PTR(float) logits = reinterpret_cast<G_PTR(float)>(a.logits_va);
        const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.out_dim;
        const uint64_t idx = static_cast<uint64_t>(b) * out_stride + (a.out_row_offset + n);
        logits[idx] = fmaf(delta, s_mult, logits[idx]);
    }
}

// DFly2.1 logit_correction stage 2 (BF16): logits[b, vocab] += (out_proj_bf16 @ (low[b] * slot_scale[slot]))
// Reuses Hix2Hy41DflyLcArgs: w_packed_va holds BF16 [out_dim, rank]. Supports TP vocab slice via out_row_offset.
// Grid: ((out_dim + 7) / 8, batch_size, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_dfly_lc_add_logits_bf16(Hix2Hy41DflyLcArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    if (b >= a.batch_size) return;
    G_CPTR(uint16_t) low_row = reinterpret_cast<G_CPTR(uint16_t)>(a.low_va) + static_cast<uint64_t>(b) * a.rank;
    float total = 0.0f;
    if (a.rank <= 256u && ((a.rank & 3u) == 0u) && ((a.w_packed_va & 7ull) == 0ull)) {
        __shared__ float s_low[256];
        for (uint32_t k = tid; k < a.rank; k += 256u) {
            s_low[k] = hix2_kir::f16_bits_to_f32(low_row[k]);
        }
        __syncthreads();
        if (n >= a.out_dim) return;
        G_CPTR(uint2) w_v = reinterpret_cast<G_CPTR(uint2)>(
            reinterpret_cast<G_CPTR(uint16_t)>(a.w_packed_va) + static_cast<uint64_t>(n) * a.rank);
        if (a.rank == 128u) {
            const uint2 wq = w_v[lane];
            const uint32_t k0 = lane << 2;
            total = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(wq.x & 0xFFFFu)), s_low[k0 + 0u], total);
            total = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(wq.x >> 16)), s_low[k0 + 1u], total);
            total = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(wq.y & 0xFFFFu)), s_low[k0 + 2u], total);
            total = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(wq.y >> 16)), s_low[k0 + 3u], total);
        } else {
            const uint32_t r_v4 = a.rank >> 2;
            for (uint32_t kv = lane; kv < r_v4; kv += 32u) {
                const uint2 wq = w_v[kv];
                const uint32_t k0 = kv << 2;
                total = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(wq.x & 0xFFFFu)), s_low[k0 + 0u], total);
                total = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(wq.x >> 16)), s_low[k0 + 1u], total);
                total = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(wq.y & 0xFFFFu)), s_low[k0 + 2u], total);
                total = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(wq.y >> 16)), s_low[k0 + 3u], total);
            }
        }
    } else {
        if (n >= a.out_dim) return;
        G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_packed_va) + static_cast<uint64_t>(n) * a.rank;
        for (uint32_t k = lane; k < a.rank; k += 32u) {
            total = fmaf(hix2_bf16_bits2f(w_row[k]), hix2_kir::f16_bits_to_f32(low_row[k]), total);
        }
    }
    const float delta = hix2_kir::wave_sum_f32(total);
    if (lane == 0u) {
        const float s_mult = (a.slot_scale_va != 0ull)
            ? hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.slot_scale_va)[a.slot_id])
            : 1.0f;
        G_PTR(float) logits = reinterpret_cast<G_PTR(float)>(a.logits_va);
        const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.out_dim;
        const uint64_t idx = static_cast<uint64_t>(b) * out_stride + (a.out_row_offset + n);
        logits[idx] = fmaf(delta, s_mult, logits[idx]);
    }
}

// DFly2.1 confidence head: out[b] = dot([h_draft[b, 3072], low[b, 128]], w[3200]) + bias
// Grid: (batch_size, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_dfly_confidence(Hix2Hy41DflyFuseArgs a) {
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    if (b >= a.batch_size) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h_dim = a.hidden;
    const uint32_t lc_dim = a.block_size;  // reuses block_size for logit_correction_rank (128)
    const uint32_t tot = h_dim + lc_dim;

    __shared__ float s_red[8];

    G_CPTR(uint16_t) h_row = reinterpret_cast<G_CPTR(uint16_t)>(a.blocks_va) + static_cast<uint64_t>(b) * h_dim;
    G_CPTR(uint16_t) lc_row = reinterpret_cast<G_CPTR(uint16_t)>(a.fused_va) + static_cast<uint64_t>(b) * lc_dim;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.gate0_va);

    float dot = 0.0f;
    for (uint32_t d = tid; d < tot; d += 256u) {
        const float xv = (d < h_dim)
            ? hix2_kir::f16_bits_to_f32(h_row[d])
            : hix2_kir::f16_bits_to_f32(lc_row[d - h_dim]);
        dot = fmaf(xv, hix2_bf16_bits2f(w[d]), dot);
    }
    const float ws = hix2_kir::wave_sum_f32(dot);
    if (lane == 0u) s_red[wave] = ws;
    __syncthreads();
    if (tid == 0u) {
        float acc = a.bias_f32;
        #pragma unroll
        for (uint32_t ww = 0u; ww < 8u; ++ww) acc += s_red[ww];
        reinterpret_cast<G_PTR(float)>(a.out_va)[b] = acc;
    }
}

// DFly2.1 GPU index builder: writes [target_topk[0..n_ctx], anchor_pos..anchor_pos+s, -1..]
// for every draft slot s in 0..n_spec-1, eliminating per-layer host D2H/H2D sync.
// Reuses Hix2Hy41DflyFuseArgs:
//   blocks_va  = target_topk_row_va (const int32_t*, pre-offset by target_row * stride_i32)
//   out_va     = dfly_indices_i32[dl].va (int32_t*)
//   batch_size = n_ctx
//   block_size = k_len_dfly
//   hidden     = anchor_pos
// Grid: ((k_len_dfly + 255) / 256, n_spec, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_dfly_build_indices(Hix2Hy41DflyFuseArgs a) {
    const uint32_t i = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    const uint32_t k_len = a.block_size;
    if (i >= k_len) return;
    const uint32_t n_ctx = a.batch_size;
    G_PTR(int32_t) dst = reinterpret_cast<G_PTR(int32_t)>(a.out_va) + static_cast<uint64_t>(s) * k_len;
    if (i < n_ctx) {
        G_CPTR(int32_t) src = reinterpret_cast<G_CPTR(int32_t)>(a.blocks_va);
        dst[i] = src[i];
    } else {
        const uint32_t b = i - n_ctx;
        dst[i] = (b <= s) ? static_cast<int32_t>(a.hidden + b) : -1;
    }
}

// DFly2.1 GPU global top-1 reduction across TP-gathered (val: f32, idx: u32, pad: u64) records.
// Reuses Hix2Hy41DflyFuseArgs:
//   blocks_va  = gathered records buffer (world * 16 bytes)
//   fused_va   = draft_tokens_out_va (uint32_t*, optional, writes [slot_id])
//   gate0_va   = draft_vals_out_va (float*, optional, writes [slot_id])
//   out_va     = prev_tok_va (uint32_t*, optional, writes [0])
//   batch_size = world
//   block_size = slot_id
// Grid: (1, 1, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32)
void hix2_hy41_dfly_pick_top1(Hix2Hy41DflyFuseArgs a) {
    if (threadIdx.x != 0u) return;
    float best_v = -__builtin_inff();
    uint32_t best_i = 0xffffffffu;
    const uint32_t world = a.batch_size;
    for (uint32_t r = 0u; r < world; ++r) {
        const uint64_t base = a.blocks_va + static_cast<uint64_t>(r) * 16ull;
        const float rv = *reinterpret_cast<G_CPTR(float)>(base);
        const uint32_t ri = *reinterpret_cast<G_CPTR(uint32_t)>(base + 4ull);
        if (!__builtin_isnan(rv) && ri != 0xffffffffu &&
            (best_i == 0xffffffffu || rv > best_v || (rv == best_v && ri < best_i))) {
            best_v = rv;
            best_i = ri;
        }
    }
    if (a.out_va != 0ull) {
        *reinterpret_cast<G_PTR(uint32_t)>(a.out_va) = best_i;
    }
    if (a.fused_va != 0ull) {
        reinterpret_cast<G_PTR(uint32_t)>(a.fused_va)[a.block_size] = best_i;
    }
    if (a.gate0_va != 0ull) {
        reinterpret_cast<G_PTR(float)>(a.gate0_va)[a.block_size] = best_v;
    }
}

// GPU causal index table fill for sparse/SWA layers (eliminates host buildAndUploadIndicesTo copyH2D).
// Reuses Hix2Hy41DflyFuseArgs:
//   out_va     = int32_t* indices buffer [m, cap]
//   batch_size = pos_base
//   block_size = k_len
//   hidden     = cap (= min(k_len, candidate_topk))
// Grid: ((max_cap + 255) / 256, m, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_fill_causal_indices(Hix2Hy41DflyFuseArgs a) {
    const uint32_t k = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t mi = static_cast<uint32_t>(blockIdx.y);
    const uint32_t cap = a.hidden;
    if (k >= cap) return;
    const uint32_t cur_pos = a.batch_size + mi;
    const uint32_t cp1 = cur_pos + 1u;
    const uint32_t avail = (cp1 < a.block_size) ? cp1 : a.block_size;
    const uint32_t start = cp1 - avail;
    reinterpret_cast<G_PTR(int32_t)>(a.out_va)[static_cast<uint64_t>(mi) * cap + k] =
        (k < avail) ? static_cast<int32_t>(start + k) : -1;
}

// GPU 3D MRoPE group position fill for poolCompletedIndexerGroups (eliminates copyH2D).
// Reuses Hix2Hy41DflyFuseArgs:
//   out_va     = int32_t* idx_grp_pos3d [3, ng]
//   batch_size = first_grp
//   block_size = ng (n_new_grps)
//   hidden     = R (compress_ratio)
// Grid: ((ng + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_fill_grp_pos3d(Hix2Hy41DflyFuseArgs a) {
    const uint32_t g = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t ng = a.block_size;
    if (g >= ng) return;
    const int32_t gp = static_cast<int32_t>((a.batch_size + g) * a.hidden);
    G_PTR(int32_t) out = reinterpret_cast<G_PTR(int32_t)>(a.out_va);
    out[g] = gp;
    out[ng + g] = gp;
    out[2u * ng + g] = gp;
}

// Exact GPU softmax statistics per row for TP-sharded logits_f32 (zero D2H of 1.5 MiB logits).
// Reuses Hix2Hy41DflyFuseArgs:
//   blocks_va  = const float* logits_f32 [n_rows, lv_count]
//   fused_va   = const uint32_t* draft_toks (0 if none; 0xffffffffu for bonus row)
//   out_va     = float* stats_out [n_rows, 4] = { local_max, local_sum_exp, local_draft_logit, 0.0f }
//   batch_size = lv_count
//   block_size = lv_start
//   hidden     = n_rows (1..8)
//   bias_f32   = inv_temp (1.0f / temperature)
// Grid: (n_rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_softmax_stats_f32(Hix2Hy41DflyFuseArgs a) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    if (row >= a.hidden) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t lv_count = a.batch_size;
    const float inv_temp = a.bias_f32;
    G_CPTR(float) row_ptr = reinterpret_cast<G_CPTR(float)>(a.blocks_va) + static_cast<uint64_t>(row) * lv_count;

    __shared__ float s_buf[8];

    // Pass 1: local row max.
    float lmax = -__builtin_inff();
    for (uint32_t i = tid; i < lv_count; i += 256u) {
        const float v = row_ptr[i];
        if (!__builtin_isnan(v) && v > lmax) lmax = v;
    }
    lmax = hix2_wave_max_f32(lmax);
    if (lane == 0u) s_buf[wave] = lmax;
    __syncthreads();
    if (tid == 0u) {
        float m = s_buf[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_buf[w] > m) m = s_buf[w];
        }
        s_buf[0] = m;
    }
    __syncthreads();
    const float row_max = s_buf[0];

    // Pass 2: local sum(exp((v - row_max) * inv_temp)).
    float lsum = 0.0f;
    if (row_max > -__builtin_inff()) {
        for (uint32_t i = tid; i < lv_count; i += 256u) {
            const float v = row_ptr[i];
            if (!__builtin_isnan(v) && v > -__builtin_inff()) {
                lsum += expf((v - row_max) * inv_temp);
            }
        }
    }
    lsum = hix2_kir::wave_sum_f32(lsum);
    if (lane == 0u) s_buf[wave] = lsum;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            s += s_buf[w];
        }
        float draft_logit = -__builtin_inff();
        if (a.fused_va != 0ull) {
            const uint32_t dt = reinterpret_cast<G_CPTR(uint32_t)>(a.fused_va)[row];
            if (dt >= a.block_size && dt < a.block_size + lv_count) {
                draft_logit = row_ptr[dt - a.block_size];
            }
        }
        G_PTR(float) out = reinterpret_cast<G_PTR(float)>(a.out_va) + static_cast<uint64_t>(row) * 4ull;
        out[0] = row_max;
        out[1] = s;
        out[2] = draft_logit;
        out[3] = 0.0f;
    }
}

// Exact ascending CDF sampler on a single TP-rank logit row (supports excluding draft token).
// Reuses Hix2Hy41DflyFuseArgs:
//   blocks_va  = const float* row_logits_f32 [lv_count]
//   out_va     = uint32_t* out_tok (single global token ID)
//   batch_size = lv_count
//   block_size = lv_start
//   hidden     = exclude_global_tok (0xffffffffu for none)
//   bias_f32   = inv_temp (1.0f / temperature)
//   gate0_va   = packed (uint64_t(bits(local_max)) | (uint64_t(bits(target_sum)) << 32))
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_sample_cdf_f32(Hix2Hy41DflyFuseArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t lv_count = a.batch_size;
    const uint32_t lv_start = a.block_size;
    const uint32_t exclude_tok = a.hidden;
    const float inv_temp = a.bias_f32;
    const float local_max = __uint_as_float(static_cast<uint32_t>(a.gate0_va & 0xFFFFFFFFull));
    const float target_sum = __uint_as_float(static_cast<uint32_t>(a.gate0_va >> 32));
    G_CPTR(float) row_ptr = reinterpret_cast<G_CPTR(float)>(a.blocks_va);

    __shared__ float s_scan[256];
    __shared__ float s_wave[10];
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_winner;

    if (tid == 0u) {
        s_done = 0u;
        s_winner = lv_start;
    }
    __syncthreads();

    float running = 0.0f;
    for (uint32_t base = 0u; base < lv_count; base += 256u) {
        if (s_done != 0u) break;
        const uint32_t idx = base + tid;
        const uint32_t gid = lv_start + idx;
        float val = 0.0f;
        const bool valid = (idx < lv_count) && (gid != exclude_tok);
        if (valid && local_max > -__builtin_inff()) {
            const float v = row_ptr[idx];
            if (!__builtin_isnan(v) && v > -__builtin_inff()) {
                val = expf((v - local_max) * inv_temp);
            }
        }
        // Intra-wave inclusive prefix scan (Wave32).
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const float n = __shfl_up(val, d, 32);
            if (lane >= d) val += n;
        }
        if (lane == 31u) s_wave[wave] = val;
        __syncthreads();
        if (tid == 0u) {
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float wtot = s_wave[w];
                s_wave[w] = acc;
                acc += wtot;
            }
            s_wave[8] = acc;
        }
        __syncthreads();
        const float pref = running + s_wave[wave] + val;
        s_scan[tid] = pref;
        __syncthreads();
        if (tid == 0u && running + s_wave[8] >= target_sum) {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t t_idx = base + t;
                if (t_idx >= lv_count) break;
                const uint32_t t_gid = lv_start + t_idx;
                if (t_gid == exclude_tok) continue;
                if (s_scan[t] >= target_sum) {
                    s_winner = t_gid;
                    s_done = 1u;
                    break;
                }
            }
        }
        running += s_wave[8];
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_done == 0u) {
            uint32_t fb = (lv_count > 0u) ? (lv_start + lv_count - 1u) : lv_start;
            if (fb == exclude_tok && lv_count > 1u) fb -= 1u;
            s_winner = fb;
        }
        *reinterpret_cast<G_PTR(uint32_t)>(a.out_va) = s_winner;
        if (a.fused_va != 0ull && lv_count > 0u) {
            *reinterpret_cast<G_PTR(float)>(a.fused_va) = row_ptr[s_winner - lv_start];
        }
    }
}

// Exact local residual mass sum_v max(0, p_target[v] - q_draft[v]) for lossless coupled drafting.
// Reuses Hix2Hy41DflyFuseArgs:
//   blocks_va  = const float* target_row [lv_count]
//   fused_va   = const float* draft_row  [lv_count]
//   gate0_va   = packed (uint64_t(bits(max_t)) | (uint64_t(bits(inv_sum_t)) << 32))
//   gate1_va   = packed (uint64_t(bits(max_q)) | (uint64_t(bits(inv_sum_q)) << 32))
//   batch_size = lv_count
//   bias_f32   = inv_temp
//   out_va     = float* out_sum_res (single f32)
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_residual_stats_f32(Hix2Hy41DflyFuseArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t lv_count = a.batch_size;
    const float inv_temp = a.bias_f32;
    const float max_t = __uint_as_float(static_cast<uint32_t>(a.gate0_va & 0xFFFFFFFFull));
    const float inv_sum_t = __uint_as_float(static_cast<uint32_t>(a.gate0_va >> 32));
    const float max_q = __uint_as_float(static_cast<uint32_t>(a.gate1_va & 0xFFFFFFFFull));
    const float inv_sum_q = __uint_as_float(static_cast<uint32_t>(a.gate1_va >> 32));
    G_CPTR(float) t_ptr = reinterpret_cast<G_CPTR(float)>(a.blocks_va);
    G_CPTR(float) q_ptr = reinterpret_cast<G_CPTR(float)>(a.fused_va);

    __shared__ float s_buf[8];
    float lsum = 0.0f;
    for (uint32_t i = tid; i < lv_count; i += 256u) {
        const float tv = t_ptr[i];
        const float qv = q_ptr[i];
        float pt = 0.0f;
        float qd = 0.0f;
        if (!__builtin_isnan(tv) && tv > -__builtin_inff() && max_t > -__builtin_inff()) {
            pt = expf((tv - max_t) * inv_temp) * inv_sum_t;
        }
        if (!__builtin_isnan(qv) && qv > -__builtin_inff() && max_q > -__builtin_inff()) {
            qd = expf((qv - max_q) * inv_temp) * inv_sum_q;
        }
        const float d = pt - qd;
        if (d > 0.0f) lsum += d;
    }
    lsum = hix2_kir::wave_sum_f32(lsum);
    if (lane == 0u) s_buf[wave] = lsum;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) s += s_buf[w];
        *reinterpret_cast<G_PTR(float)>(a.out_va) = s;
    }
}

// Exact ascending CDF sampler over residual distribution max(0, p_target[v] - q_draft[v]).
// Same args as residual_stats_f32 plus:
//   block_size = lv_start
//   gate2_va   = uint64_t(bits(target_mass))
//   out_va     = uint32_t* out_tok (single global token ID)
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_sample_residual_cdf_f32(Hix2Hy41DflyFuseArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t lv_count = a.batch_size;
    const uint32_t lv_start = a.block_size;
    const float inv_temp = a.bias_f32;
    const float max_t = __uint_as_float(static_cast<uint32_t>(a.gate0_va & 0xFFFFFFFFull));
    const float inv_sum_t = __uint_as_float(static_cast<uint32_t>(a.gate0_va >> 32));
    const float max_q = __uint_as_float(static_cast<uint32_t>(a.gate1_va & 0xFFFFFFFFull));
    const float inv_sum_q = __uint_as_float(static_cast<uint32_t>(a.gate1_va >> 32));
    const float target_mass = __uint_as_float(static_cast<uint32_t>(a.gate2_va & 0xFFFFFFFFull));
    G_CPTR(float) t_ptr = reinterpret_cast<G_CPTR(float)>(a.blocks_va);
    G_CPTR(float) q_ptr = reinterpret_cast<G_CPTR(float)>(a.fused_va);

    __shared__ float s_scan[256];
    __shared__ float s_wave[10];
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_winner;

    if (tid == 0u) {
        s_done = 0u;
        s_winner = lv_start;
    }
    __syncthreads();

    float running = 0.0f;
    for (uint32_t base = 0u; base < lv_count; base += 256u) {
        if (s_done != 0u) break;
        const uint32_t idx = base + tid;
        float val = 0.0f;
        if (idx < lv_count) {
            const float tv = t_ptr[idx];
            const float qv = q_ptr[idx];
            float pt = 0.0f;
            float qd = 0.0f;
            if (!__builtin_isnan(tv) && tv > -__builtin_inff() && max_t > -__builtin_inff()) {
                pt = expf((tv - max_t) * inv_temp) * inv_sum_t;
            }
            if (!__builtin_isnan(qv) && qv > -__builtin_inff() && max_q > -__builtin_inff()) {
                qd = expf((qv - max_q) * inv_temp) * inv_sum_q;
            }
            const float d = pt - qd;
            if (d > 0.0f) val = d;
        }
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const float n = __shfl_up(val, d, 32);
            if (lane >= d) val += n;
        }
        if (lane == 31u) s_wave[wave] = val;
        __syncthreads();
        if (tid == 0u) {
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float wtot = s_wave[w];
                s_wave[w] = acc;
                acc += wtot;
            }
            s_wave[8] = acc;
        }
        __syncthreads();
        const float pref = running + s_wave[wave] + val;
        s_scan[tid] = pref;
        __syncthreads();
        if (tid == 0u && running + s_wave[8] >= target_mass) {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t t_idx = base + t;
                if (t_idx >= lv_count) break;
                if (s_scan[t] >= target_mass) {
                    s_winner = lv_start + t_idx;
                    s_done = 1u;
                    break;
                }
            }
        }
        running += s_wave[8];
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_done == 0u) {
            s_winner = (lv_count > 0u) ? (lv_start + lv_count - 1u) : lv_start;
        }
        *reinterpret_cast<G_PTR(uint32_t)>(a.out_va) = s_winner;
    }
}
