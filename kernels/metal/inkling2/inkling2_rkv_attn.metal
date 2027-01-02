// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Inkling-2 HI2-KV standalone attention & KV prep module (Metal 4 / SIMD32).
// Reuses hix2_metal_rkv_gqa.h (shared HI2-KV / HI4-KV codec & mode helpers) and
// hix2_inkling2_metal.h (sconv4 + sigmoid), zero copy-paste of codec math.
// Mirrors kernels/hip/inkling2/inkling2_rkv_attn.hip (all 22 kernel symbols, exact ABI sizes).
// Geometry: head_dim == 128, d_rel == 16, num_heads == num_kv_heads * 3 (GQA=3).

#include "hix2_inkling2_metal.h"
#include "hix2_metal_rkv_gqa.h"

constant constexpr uint32_t kInkRkvHeadDim = 128u;
constant constexpr uint32_t kInkRkvDRel = 16u;
constant constexpr uint32_t kInkRkvGqa = 3u;
constant constexpr float kInkRkvAttnScale = 0.08838834764831845f;
constant constexpr float kInkRkvLog2e = 1.4426950408889634f;
constant constexpr float kInkRkvLn2 = 0.6931471805599453f;
constant constexpr float kInkRkvNegInf = -1.0e30f;

struct Hix2PrefillKvPrepBase {
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint64_t k_w_va;
    uint64_t v_w_va;
    uint64_t dyn_k_va;
    uint64_t dyn_v_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint32_t m_tokens;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t is_dynamic;
    uint32_t seq_pos_start;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    float qk_clip;
    float rms_eps;
};

struct Hix2BatchedKvPrepBase {
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint64_t k_w_va;
    uint64_t v_w_va;
    uint64_t dyn_k_va;
    uint64_t dyn_v_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint32_t m_batch;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t is_dynamic;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    uint32_t max_l_blocks;
    float qk_clip;
    float rms_eps;
};

struct Hix2PrefillAttnSplitBase {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t out_va;
    uint64_t split_o_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint32_t m_tokens;
    uint32_t seq_pos_start;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
    uint32_t out_stride;
    uint32_t num_splits;
    uint32_t tiles_per_split;
    uint32_t pad;
};

struct Hix2BatchedAttnSplitBase {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t split_o_va;
    uint32_t m_batch;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    uint32_t max_l_blocks;
    uint32_t max_splits;
    uint32_t pad;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
};

struct Hix2Inkling2BatchedKvPrepRkvArgs {
    Hix2BatchedKvPrepBase base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};
struct Hix2Inkling2BatchedAttnSplitRkvArgs {
    Hix2BatchedAttnSplitBase base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};
struct Hix2Inkling2PrefillKvPrepRkvArgs {
    Hix2PrefillKvPrepBase base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};
struct Hix2Inkling2PrefillAttnSplitRkvArgs {
    Hix2PrefillAttnSplitBase base;
    uint64_t side_slot_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
};

static_assert(sizeof(Hix2Inkling2BatchedKvPrepRkvArgs) == 152, "BatchedKvPrepRkvArgs size");
static_assert(sizeof(Hix2Inkling2BatchedAttnSplitRkvArgs) == 176, "BatchedAttnSplitRkvArgs size");
static_assert(sizeof(Hix2Inkling2PrefillKvPrepRkvArgs) == 136, "PrefillKvPrepRkvArgs size");
static_assert(sizeof(Hix2Inkling2PrefillAttnSplitRkvArgs) == 192, "PrefillAttnSplitRkvArgs size");

static inline uint32_t ink_rkv_compute_split(
    uint32_t pos, uint32_t window, thread uint32_t& out_base_lo, thread uint32_t& out_num_splits) {
    const uint32_t lo = (window > 0u && pos >= window) ? (pos - window + 1u) : 0u;
    const uint32_t span = (pos >= lo) ? (pos - lo + 1u) : 1u;
    uint32_t sh = 4u;
    while (sh < 14u && span > (64u << sh)) ++sh;
    const uint32_t split_kv = 1u << sh;
    const uint32_t base_lo = (lo / split_kv) * split_kv;
    out_base_lo = base_lo;
    out_num_splits = (pos >= base_lo) ? ((pos - base_lo) / split_kv + 1u) : 1u;
    return split_kv;
}

static inline uint64_t ink_rkv_side_kh_stride(uint32_t sink_rows, uint32_t win_cap) {
    const uint64_t n_slots = uint64_t(sink_rows + win_cap);
    const uint64_t raw = n_slots * (2u * kInkRkvHeadDim * 2u + 4u);
    return (raw + 255ull) & ~255ull;
}

static inline void ink_rkv_store_side_fp16(
    float norm_val,
    uint32_t pos,
    uint32_t d,
    uint32_t side,
    uint64_t side_kh_va,
    uint32_t sink_rows,
    uint32_t win_cap) {
    if (side_kh_va == 0ull || (sink_rows == 0u && win_cap == 0u)) return;
    uint32_t slot = 0u;
    bool write_it = false;
    if (pos < sink_rows) {
        slot = pos;
        write_it = true;
    } else if (win_cap > 0u) {
        slot = sink_rows + (pos % win_cap);
        write_it = true;
    }
    if (!write_it) return;
    const uint64_t n_slots = uint64_t(sink_rows + win_cap);
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(
        side_kh_va + (side * n_slots + slot) * kInkRkvHeadDim * 2u);
    dst[d] = hix2_f2h_bits(norm_val);
    if (side == 1u) {
        threadgroup_barrier(mem_flags::mem_device);
        if (d == 0u) {
            reinterpret_cast<device uint32_t*>(side_kh_va + n_slots * 2u * kInkRkvHeadDim * 2u)[slot] = pos + 1u;
        }
    }
}

static inline void ink_rkv_kv_prep_step(
    float x0, float h1, float h2, float h3,
    uint32_t pos,
    device const float* w_ptr,
    device const float* dyn_ptr,
    uint64_t d_off,
    device const uint32_t* blk_tbl,
    uint32_t block_size,
    uint32_t window,
    uint32_t num_kv_heads,
    uint32_t kv_h,
    uint32_t channels,
    uint32_t ch,
    uint32_t d,
    uint32_t wave,
    uint32_t lane,
    uint32_t side,
    uint32_t is_dynamic,
    uint32_t kv_mode,
    float qk_clip,
    float rms_eps,
    device uint8_t* kv_pool,
    uint64_t side_kh_va,
    uint32_t side_sink_rows,
    uint32_t side_win_cap,
    threadgroup float* lds_sq,
    uint32_t m_idx = 0u,
    uint32_t end_pos = 0u) {
    const float val = ink2_sconv4_eval(x0, h1, h2, h3, pos, w_ptr, dyn_ptr, d_off, channels, ch, is_dynamic);
    float sq = simd_sum(val * val);
    if (lane == 0u) lds_sq[wave] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_sq = lds_sq[0] + lds_sq[1] + lds_sq[2] + lds_sq[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mul = (side == 0u)
        ? fmin(1.0f, qk_clip / (sqrt(tot_sq) + 1.0e-6f))
        : rsqrt(tot_sq / float(kInkRkvHeadDim) + rms_eps);
    const float norm_val = val * mul;

    ink_rkv_store_side_fp16(norm_val, pos, d, side, side_kh_va, side_sink_rows, side_win_cap);

    const uint32_t k_mode = hix2_metal::rkv_gqa_k_mode(kv_mode);
    const uint32_t v_mode = hix2_metal::rkv_gqa_v_mode(kv_mode);
    const uint32_t rec_k = hix2_metal::rkv_record_bytes(k_mode, kInkRkvHeadDim);
    const uint32_t rec_v = hix2_metal::rkv_record_bytes(v_mode, kInkRkvHeadDim);
    const uint32_t pair_bytes = rec_k + rec_v;

    device uint8_t* rec = nullptr;
    if (blk_tbl == nullptr) {
        // Linear non-wrapping chunk staging so sliding-window history stays intact during attention.
        rec = kv_pool + (uint64_t(m_idx) * num_kv_heads + kv_h) * pair_bytes + ((side == 0u) ? 0u : rec_k);
    } else if (window == 0u || end_pos == 0u || (uint64_t(pos) + uint64_t(window)) >= uint64_t(end_pos)) {
        const uint32_t eff_pos = (window > 0u) ? (pos & (window - 1u)) : pos;
        const uint32_t phys_blk = blk_tbl[eff_pos / block_size];
        const uint32_t slot = eff_pos % block_size;
        const uint64_t pair_slot = (uint64_t(phys_blk) * block_size + slot) * num_kv_heads + kv_h;
        rec = kv_pool + pair_slot * pair_bytes + ((side == 0u) ? 0u : rec_k);
    }
    if (rec != nullptr) {
        const uint32_t side_mode = (side == 0u) ? k_mode : v_mode;
        const float y = hix2_metal::rkv_fwht32_fwd(norm_val, lane, wave);
        hix2_metal::rkv_encode_group32(y, lane, wave, kInkRkvHeadDim, side_mode, rec);
    }
}

// 1. Batched Paged KV Prep (HI2-KV): grid=(nkv, m_batch), block=(128)
kernel void hix2_inkling2_batched_kv_prep_rkv(
    constant Hix2Inkling2BatchedKvPrepRkvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_sq[4];
    const uint32_t kv_h = tg_id.x;
    const uint32_t b = tg_id.y;
    const uint32_t d = tid;
    if (kv_h >= args.base.num_kv_heads || b >= args.base.m_batch || d >= kInkRkvHeadDim) return;
    if (args.base.head_dim != kInkRkvHeadDim || !hix2_metal::rkv_gqa_valid_mode(args.base.kv_mode)) return;

    const uint32_t pos = reinterpret_cast<device const uint32_t*>(args.base.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<device const uint32_t*>(args.base.seq_ids_va)[b];
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t channels = args.base.num_kv_heads * kInkRkvHeadDim;
    const uint32_t ch = kv_h * kInkRkvHeadDim + d;
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(args.base.block_table_va) +
                                     uint64_t(sid) * args.base.max_l_blocks;
    device uint8_t* kv_pool = reinterpret_cast<device uint8_t*>(args.base.kv_pool_va);
    const uint64_t d_off = (uint64_t(b) * args.base.num_kv_heads + kv_h) * 4u;
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + (uint64_t(sid) * args.base.num_kv_heads + kv_h) * kh_stride)
        : 0ull;

    for (uint32_t side = 0u; side < 2u; ++side) {
        device const uint16_t* raw_ptr = reinterpret_cast<device const uint16_t*>((side == 0u) ? args.base.k_raw_va : args.base.v_raw_va);
        device float* st_ptr = reinterpret_cast<device float*>((side == 0u) ? args.base.k_state_va : args.base.v_state_va) +
                               uint64_t(sid) * 3u * channels;
        device const float* w_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.base.k_w_va : args.base.v_w_va);
        device const float* dyn_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.base.dyn_k_va : args.base.dyn_v_va);

        const float h1 = (pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
        const float h2 = (pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
        const float h3 = (pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;
        const float x0 = hix2_h_bits2f(raw_ptr[uint64_t(b) * channels + ch]);

        ink_rkv_kv_prep_step(
            x0, h1, h2, h3, pos, w_ptr, dyn_ptr, d_off, blk_tbl,
            args.base.block_size, args.base.window, args.base.num_kv_heads, kv_h, channels, ch, d,
            wave, lane, side, args.base.is_dynamic, args.base.kv_mode, args.base.qk_clip, args.base.rms_eps,
            kv_pool, side_kh_va, args.side_sink_rows, args.side_win_cap, lds_sq);

        st_ptr[0u * channels + ch] = x0;
        st_ptr[1u * channels + ch] = h1;
        st_ptr[2u * channels + ch] = h2;
    }
}

// 2. Prefill Paged KV Prep (HI2-KV, read-only state): grid=(nkv, m_tokens), block=(128)
kernel void hix2_inkling2_prefill_kv_prep_rkv(
    constant Hix2Inkling2PrefillKvPrepRkvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float lds_sq[4];
    const uint32_t kvh = tg_id.x;
    const uint32_t m = tg_id.y;
    const uint32_t d = tid;
    if (kvh >= args.base.num_kv_heads || m >= args.base.m_tokens || d >= kInkRkvHeadDim) return;
    if (args.base.head_dim != kInkRkvHeadDim || !hix2_metal::rkv_gqa_valid_mode(args.base.kv_mode)) return;

    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t nkv = args.base.num_kv_heads;
    const uint32_t channels = nkv * kInkRkvHeadDim;
    const uint32_t ch = kvh * kInkRkvHeadDim + d;
    const uint32_t seq_pos = args.base.seq_pos_start + m;
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(args.base.block_table_va);
    device uint8_t* kv_pool = reinterpret_cast<device uint8_t*>(args.base.kv_pool_va);
    const uint64_t d_off = uint64_t(m) * (nkv * 4u) + kvh * 4u;
    const uint32_t end_pos = args.base.seq_pos_start + args.base.m_tokens;
    const uint32_t win_keep_lo = (args.side_win_cap > 0u && end_pos > args.side_win_cap) ? (end_pos - args.side_win_cap) : 0u;
    const bool keep_side = (seq_pos < args.side_sink_rows) || (args.side_win_cap > 0u && seq_pos >= win_keep_lo);
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull && keep_side)
        ? (args.side_slot_va + uint64_t(kvh) * kh_stride)
        : 0ull;

    for (uint32_t side = 0u; side < 2u; ++side) {
        device const uint16_t* raw_ptr = reinterpret_cast<device const uint16_t*>((side == 0u) ? args.base.k_raw_va : args.base.v_raw_va);
        device const float* st_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.base.k_state_va : args.base.v_state_va);
        device const float* w_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.base.k_w_va : args.base.v_w_va);
        device const float* dyn_ptr = reinterpret_cast<device const float*>((side == 0u) ? args.base.dyn_k_va : args.base.dyn_v_va);

        const float x0 = hix2_h_bits2f(raw_ptr[uint64_t(m) * channels + ch]);
        const float h1 = (seq_pos >= 1u)
            ? ((m >= 1u) ? hix2_h_bits2f(raw_ptr[uint64_t(m - 1u) * channels + ch]) : st_ptr[0u * channels + ch])
            : 0.0f;
        const float h2 = (seq_pos >= 2u)
            ? ((m >= 2u) ? hix2_h_bits2f(raw_ptr[uint64_t(m - 2u) * channels + ch]) : st_ptr[uint64_t(1u - m) * channels + ch])
            : 0.0f;
        const float h3 = (seq_pos >= 3u)
            ? ((m >= 3u) ? hix2_h_bits2f(raw_ptr[uint64_t(m - 3u) * channels + ch]) : st_ptr[uint64_t(2u - m) * channels + ch])
            : 0.0f;

        ink_rkv_kv_prep_step(
            x0, h1, h2, h3, seq_pos, w_ptr, dyn_ptr, d_off, blk_tbl,
            args.base.block_size, args.base.window, nkv, kvh, channels, ch, d,
            wave, lane, side, args.base.is_dynamic, args.base.kv_mode, args.base.qk_clip, args.base.rms_eps,
            kv_pool, side_kh_va, args.side_sink_rows, args.side_win_cap, lds_sq, m, end_pos);
    }
}

// 3. Shared 3-head/CTA (1 wave32 per Q head) HI2-KV relative attention split core.
//    Decodes exact FP16 S4+W32 protected slots when tagged, else decodes rotated HI2-KV
//    via hix2_metal::rkv_decode_group32 + rkv_fwht32_inv.
template <uint32_t KMode, uint32_t VMode, bool IsPrefill>
static inline void ink_rkv_rel_attn_core(
    uint64_t q_raw_va, uint64_t q_scale_va,
    uint64_t rel_raw_va, uint64_t rel_scale_va, uint64_t rel_proj_t_va,
    uint64_t kv_pool_va, uint64_t block_table_va,
    uint64_t split_m_va, uint64_t split_l_va, uint64_t split_o_va,
    uint64_t sinks_va, uint64_t gate_raw_va, uint64_t out_va, uint32_t out_stride,
    uint64_t side_kh_va, uint32_t side_sink_rows, uint32_t side_win_cap,
    uint32_t tok_idx, uint32_t pos, uint32_t kv_h,
    uint32_t p_lo, uint32_t p_hi,
    uint32_t num_heads, uint32_t num_kv_heads, uint32_t block_size,
    uint32_t window, uint32_t rel_extent,
    uint32_t split_idx, uint32_t max_splits, uint32_t num_splits_tot,
    float qk_clip, float rel_clip, float log_alpha, float log_n_floor,
    uint32_t tid,
    threadgroup float* rel_lds,
    uint64_t stage_va = 0ull,
    uint32_t stage_pos_start = 0u) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (wave >= kInkRkvGqa) return;
    const uint32_t q_h = kv_h * kInkRkvGqa + wave;
    if (q_h >= num_heads) return;

    const uint32_t k_bytes = (KMode == hix2_metal::kRkvModeHi2_8b) ? 136u :
                             (KMode == hix2_metal::kRkvModeHi2_6b) ? 104u : 72u;
    const uint32_t v_bytes = (VMode == hix2_metal::kRkvModeHi2_8b) ? 136u :
                             (VMode == hix2_metal::kRkvModeHi2_6b) ? 104u : 72u;
    const uint32_t pair_bytes = k_bytes + v_bytes;

    const float tau = (window == 0u)
        ? (1.0f + log_alpha * log(fmax(float(pos + 1u) / log_n_floor, 1.0f)))
        : 1.0f;

    device const uint16_t* q_raw = reinterpret_cast<device const uint16_t*>(q_raw_va);
    device const float* q_scale = reinterpret_cast<device const float*>(q_scale_va);
    const uint64_t q_off = (uint64_t(tok_idx) * num_heads + q_h) * kInkRkvHeadDim + lane * 4u;
    const uint64_t qs_off = uint64_t(q_h) * kInkRkvHeadDim + lane * 4u;
    float qf[4];
    float q_sq = 0.0f;
    for (uint32_t i = 0u; i < 4u; ++i) {
        qf[i] = hix2_h_bits2f(q_raw[q_off + i]) * q_scale[qs_off + i];
        q_sq += qf[i] * qf[i];
    }
    const float q_clip_mul = fmin(1.0f, qk_clip / (sqrt(simd_sum(q_sq)) + 1.0e-6f));
    for (uint32_t i = 0u; i < 4u; ++i) {
        float y = hix2_round_f16_f(qf[i] * q_clip_mul);
        if (window == 0u) y = hix2_round_f16_f(y * tau);
        qf[i] = y;
    }

    device const uint16_t* rel_raw = reinterpret_cast<device const uint16_t*>(rel_raw_va);
    device const float* rel_scale = reinterpret_cast<device const float*>(rel_scale_va);
    const uint64_t r_off = (uint64_t(tok_idx) * num_heads + q_h) * kInkRkvDRel;
    const uint64_t rs_off = uint64_t(q_h) * kInkRkvDRel;
    const float rv = (lane < kInkRkvDRel) ? (hix2_h_bits2f(rel_raw[r_off + lane]) * rel_scale[rs_off + lane]) : 0.0f;
    const float r_clip_mul = fmin(1.0f, rel_clip / (sqrt(simd_sum(rv * rv)) + 1.0e-6f));
    if (lane < kInkRkvDRel) {
        float rn = hix2_round_f16_f(rv * r_clip_mul);
        if (window == 0u) rn = hix2_round_f16_f(rn * tau);
        rel_lds[wave * kInkRkvDRel + lane] = rn;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Pre-rotate Q into all 4 32-ch groups so K-dot executes in rotated domain (1x FWHT per Q, 0 per K!).
    float q_rot[4];
    {
        // Scatter lane*4+j across 4 groups cleanly via threadgroup? Simpler & zero-TG:
        // lane holds 4 contiguous dims (lane*4..+3); instead, store 128-dim Q once in rel_lds tail?
        // Actually per-lane 32-ch group decode uses grp=0..3 with lane index 0..31 directly,
        // so we can load q_r[grp] for lane `lane` once from device or keep q_rot via shfl!
        // Compute q_grp[g] directly: q_raw[q_off_head + g*32 + lane] * q_scale[...].
        const uint64_t qh_off = (uint64_t(tok_idx) * num_heads + q_h) * kInkRkvHeadDim;
        const uint64_t qsh_off = uint64_t(q_h) * kInkRkvHeadDim;
        for (uint32_t g = 0u; g < 4u; ++g) {
            float qg = hix2_h_bits2f(q_raw[qh_off + g * 32u + lane]) * q_scale[qsh_off + g * 32u + lane];
            qg = hix2_round_f16_f(qg * q_clip_mul);
            if (window == 0u) qg = hix2_round_f16_f(qg * tau);
            q_rot[g] = hix2_metal::rkv_fwht32_fwd(qg, lane, g);
        }
    }

    device const uint16_t* rel_proj = reinterpret_cast<device const uint16_t*>(rel_proj_t_va);
    device const uint8_t* kv_pool = reinterpret_cast<device const uint8_t*>(kv_pool_va);
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(block_table_va);
    const bool has_side = (side_kh_va != 0ull) && (side_sink_rows > 0u || side_win_cap > 0u);
    const uint64_t n_slots = uint64_t(side_sink_rows + side_win_cap);
    device const uint16_t* side_k = has_side ? reinterpret_cast<device const uint16_t*>(side_kh_va) : nullptr;
    device const uint16_t* side_v = has_side ? reinterpret_cast<device const uint16_t*>(side_kh_va + n_slots * kInkRkvHeadDim * 2u) : nullptr;
    device const uint32_t* side_tags = has_side ? reinterpret_cast<device const uint32_t*>(side_kh_va + n_slots * 2u * kInkRkvHeadDim * 2u) : nullptr;
    const uint32_t win_mask = (window > 0u) ? (window - 1u) : 0xFFFFFFFFu;
    const uint32_t bs_mask = block_size - 1u;

    float m_max = kInkRkvNegInf;
    float l_sum = 0.0f;
    float o_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // accumulate V in rotated domain for non-side, unrot once per group!
    float o_raw[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // exact FP16 S4+W32 accumulation in unrotated domain

    for (uint32_t p = p_lo; p < p_hi; ++p) {
        bool use_side = false;
        uint32_t s_slot = 0u;
        if (has_side) {
            if (p < side_sink_rows) {
                s_slot = p;
                use_side = (side_tags[s_slot] == p + 1u);
            } else if (side_win_cap > 0u && (pos + 1u) <= p + side_win_cap) {
                s_slot = side_sink_rows + (p % side_win_cap);
                use_side = (side_tags[s_slot] == p + 1u);
            }
        }
        float dot_qk = 0.0f;
        if (use_side) {
            const uint64_t s_off = uint64_t(s_slot) * kInkRkvHeadDim;
            const uint64_t qh_off = (uint64_t(tok_idx) * num_heads + q_h) * kInkRkvHeadDim;
            const uint64_t qsh_off = uint64_t(q_h) * kInkRkvHeadDim;
            for (uint32_t g = 0u; g < 4u; ++g) {
                float qg = hix2_h_bits2f(q_raw[qh_off + g * 32u + lane]) * q_scale[qsh_off + g * 32u + lane];
                qg = hix2_round_f16_f(qg * q_clip_mul);
                if (window == 0u) qg = hix2_round_f16_f(qg * tau);
                dot_qk = fma(qg, hix2_h_bits2f(side_k[s_off + g * 32u + lane]), dot_qk);
            }
        } else if (stage_va != 0ull && p >= stage_pos_start) {
            device const uint8_t* k_rec = reinterpret_cast<device const uint8_t*>(stage_va) +
                (uint64_t(p - stage_pos_start) * num_kv_heads + kv_h) * pair_bytes;
            for (uint32_t g = 0u; g < 4u; ++g) {
                dot_qk = fma(q_rot[g], hix2_metal::rkv_decode_group32(lane, g, kInkRkvHeadDim, KMode, k_rec), dot_qk);
            }
        } else {
            const uint32_t eff = (window > 0u) ? (p & win_mask) : p;
            const uint32_t blk = blk_tbl[eff / block_size];
            const uint32_t sl = eff & bs_mask;
            const uint64_t pair_slot = (uint64_t(blk) * block_size + sl) * num_kv_heads + kv_h;
            device const uint8_t* k_rec = kv_pool + pair_slot * pair_bytes;
            for (uint32_t g = 0u; g < 4u; ++g) {
                dot_qk = fma(q_rot[g], hix2_metal::rkv_decode_group32(lane, g, kInkRkvHeadDim, KMode, k_rec), dot_qk);
            }
        }
        float score = simd_sum(dot_qk) * kInkRkvAttnScale;
        const uint32_t dist = pos - p;
        if (dist < rel_extent) {
            const float rb = (lane < kInkRkvDRel)
                ? (rel_lds[wave * kInkRkvDRel + lane] * hix2_h_bits2f(rel_proj[uint64_t(dist) * kInkRkvDRel + lane]))
                : 0.0f;
            score += simd_sum(rb);
        }
        const float sl_l2 = score * kInkRkvLog2e;
        const float m_new = fmax(m_max, sl_l2);
        const float alpha = (l_sum > 0.0f) ? exp2(m_max - m_new) : 0.0f;
        const float pw = exp2(sl_l2 - m_new);
        l_sum = fma(l_sum, alpha, pw);
        m_max = m_new;
        if (use_side) {
            const uint64_t s_off = uint64_t(s_slot) * kInkRkvHeadDim;
            for (uint32_t g = 0u; g < 4u; ++g) {
                o_rot[g] *= alpha;
                o_raw[g] = fma(o_raw[g], alpha, pw * hix2_h_bits2f(side_v[s_off + g * 32u + lane]));
            }
        } else if (stage_va != 0ull && p >= stage_pos_start) {
            device const uint8_t* v_rec = reinterpret_cast<device const uint8_t*>(stage_va) +
                (uint64_t(p - stage_pos_start) * num_kv_heads + kv_h) * pair_bytes + k_bytes;
            for (uint32_t g = 0u; g < 4u; ++g) {
                o_raw[g] *= alpha;
                o_rot[g] = fma(o_rot[g], alpha, pw * hix2_metal::rkv_decode_group32(lane, g, kInkRkvHeadDim, VMode, v_rec));
            }
        } else {
            const uint32_t eff = (window > 0u) ? (p & win_mask) : p;
            const uint32_t blk = blk_tbl[eff / block_size];
            const uint32_t sl = eff & bs_mask;
            const uint64_t pair_slot = (uint64_t(blk) * block_size + sl) * num_kv_heads + kv_h;
            device const uint8_t* v_rec = kv_pool + pair_slot * pair_bytes + k_bytes;
            for (uint32_t g = 0u; g < 4u; ++g) {
                o_raw[g] *= alpha;
                o_rot[g] = fma(o_rot[g], alpha, pw * hix2_metal::rkv_decode_group32(lane, g, kInkRkvHeadDim, VMode, v_rec));
            }
        }
    }

    float o_fin[4];
    for (uint32_t g = 0u; g < 4u; ++g) {
        o_fin[g] = o_raw[g] + hix2_metal::rkv_fwht32_inv(o_rot[g], lane, g);
    }

    if (IsPrefill && num_splits_tot <= 1u) {
        const uint64_t q_slot = uint64_t(tok_idx) * num_heads + q_h;
        const float sink = reinterpret_cast<device const float*>(sinks_va)[q_slot];
        const float m_nat = (l_sum > 0.0f) ? (m_max * kInkRkvLn2) : kInkRkvNegInf;
        const float mg = fmax(m_nat, sink);
        const float w = (l_sum > 0.0f) ? exp(m_nat - mg) : 0.0f;
        const float inv = w / (l_sum * w + exp(sink - mg));
        device const uint16_t* gate_base = reinterpret_cast<device const uint16_t*>(gate_raw_va);
        device uint16_t* out_base = reinterpret_cast<device uint16_t*>(out_va);
        const uint64_t g_base = q_slot * kInkRkvHeadDim;
        const uint64_t o_base = uint64_t(tok_idx) * out_stride + uint64_t(q_h) * kInkRkvHeadDim;
        for (uint32_t g = 0u; g < 4u; ++g) {
            const float gv = hix2_h_bits2f(gate_base[g_base + g * 32u + lane]);
            out_base[o_base + g * 32u + lane] = hix2_f2h_bits((o_fin[g] * inv) * ink2_sigmoid_f32(gv));
        }
    } else if (IsPrefill) {
        const uint64_t tok_stride = uint64_t(max_splits); // holds m_tokens when IsPrefill
        const uint64_t ml_idx = uint64_t(split_idx) * (tok_stride * num_heads) + uint64_t(tok_idx) * num_heads + q_h;
        if (lane == 0u) {
            reinterpret_cast<device float*>(split_m_va)[ml_idx] = (l_sum > 0.0f) ? (m_max * kInkRkvLn2) : kInkRkvNegInf;
            reinterpret_cast<device float*>(split_l_va)[ml_idx] = l_sum;
        }
        device float* o_dst = reinterpret_cast<device float*>(split_o_va) + ml_idx * kInkRkvHeadDim;
        for (uint32_t g = 0u; g < 4u; ++g) o_dst[g * 32u + lane] = o_fin[g];
    } else {
        const uint64_t split_slot = (uint64_t(tok_idx) * num_heads + q_h) * max_splits + split_idx;
        if (lane == 0u) {
            reinterpret_cast<device float*>(split_m_va)[split_slot] = (l_sum > 0.0f) ? (m_max * kInkRkvLn2) : kInkRkvNegInf;
            reinterpret_cast<device float*>(split_l_va)[split_slot] = l_sum;
        }
        device float* o_dst = reinterpret_cast<device float*>(split_o_va) + split_slot * kInkRkvHeadDim;
        for (uint32_t g = 0u; g < 4u; ++g) o_dst[g * 32u + lane] = o_fin[g];
    }
}

template <uint32_t KMode, uint32_t VMode>
static inline void ink_rkv_batched_split_entry(
    constant Hix2Inkling2BatchedAttnSplitRkvArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* rel_lds) {
    const uint32_t kv_h = tg_id.x;
    const uint32_t s_idx = tg_id.y;
    const uint32_t b = tg_id.z;
    if (kv_h >= args.base.num_kv_heads || b >= args.base.m_batch) return;
    if (args.base.head_dim != kInkRkvHeadDim || args.base.d_rel != kInkRkvDRel) return;
    if (args.base.num_heads != args.base.num_kv_heads * kInkRkvGqa) return;

    const uint32_t pos = reinterpret_cast<device const uint32_t*>(args.base.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<device const uint32_t*>(args.base.seq_ids_va)[b];
    uint32_t base_lo = 0u, num_splits = 1u;
    const uint32_t split_kv = ink_rkv_compute_split(pos, args.base.window, base_lo, num_splits);
    if (s_idx >= num_splits || s_idx >= args.base.max_splits) return;
    const uint32_t lo = (args.base.window > 0u && pos >= args.base.window) ? (pos - args.base.window + 1u) : 0u;
    const uint32_t p_lo = max(lo, base_lo + s_idx * split_kv);
    const uint32_t p_hi = min(pos + 1u, base_lo + (s_idx + 1u) * split_kv);
    if (p_lo >= p_hi) {
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        if (wave < kInkRkvGqa && lane == 0u) {
            const uint32_t q_h = kv_h * kInkRkvGqa + wave;
            const uint64_t split_slot = (uint64_t(b) * args.base.num_heads + q_h) * args.base.max_splits + s_idx;
            reinterpret_cast<device float*>(args.base.split_m_va)[split_slot] = kInkRkvNegInf;
            reinterpret_cast<device float*>(args.base.split_l_va)[split_slot] = 0.0f;
        }
        return;
    }
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + (uint64_t(sid) * args.base.num_kv_heads + kv_h) * kh_stride)
        : 0ull;
    const uint64_t bt_va = args.base.block_table_va + uint64_t(sid) * args.base.max_l_blocks * sizeof(uint32_t);
    ink_rkv_rel_attn_core<KMode, VMode, false>(
        args.base.q_raw_va, args.base.q_scale_va,
        args.base.rel_raw_va, args.base.rel_scale_va, args.base.rel_proj_t_va,
        args.base.kv_pool_va, bt_va,
        args.base.split_m_va, args.base.split_l_va, args.base.split_o_va,
        0ull, 0ull, 0ull, 0u,
        side_kh_va, args.side_sink_rows, args.side_win_cap,
        b, pos, kv_h, p_lo, p_hi,
        args.base.num_heads, args.base.num_kv_heads, args.base.block_size,
        args.base.window, args.base.rel_extent,
        s_idx, args.base.max_splits, num_splits,
        args.base.qk_clip, args.base.rel_clip, args.base.log_alpha, args.base.log_n_floor,
        tid, rel_lds);
}

template <uint32_t KMode, uint32_t VMode, bool ForceSplit>
static inline void ink_rkv_prefill_entry_rc(
    constant Hix2Inkling2PrefillAttnSplitRkvArgs& args,
    uint32_t t0,
    uint32_t kv_h,
    uint32_t s_idx,
    uint32_t ns_in,
    uint tid,
    threadgroup float* rel_lds) {
    const uint32_t ns = ForceSplit ? ((ns_in > 0u) ? ns_in : 1u) : 1u;
    const uint32_t sp = ForceSplit ? s_idx : 0u;
    if (t0 >= args.base.m_tokens || kv_h >= args.base.num_kv_heads || sp >= ns) return;
    if (args.base.head_dim != kInkRkvHeadDim || args.base.d_rel != kInkRkvDRel) return;
    if (args.base.num_heads != args.base.num_kv_heads * kInkRkvGqa) return;

    const uint32_t pos = args.base.seq_pos_start + t0;
    const uint32_t lo = (args.base.window > 0u && pos >= args.base.window) ? (pos - args.base.window + 1u) : 0u;
    const uint32_t span = (pos >= lo) ? (pos - lo + 1u) : 1u;
    const uint32_t per_sp = (span + ns - 1u) / ns;
    const uint32_t p_lo = lo + sp * per_sp;
    const uint32_t p_hi = min(pos + 1u, p_lo + per_sp);
    if (p_lo >= p_hi) {
        if (ForceSplit) {
            const uint32_t wave = tid >> 5;
            const uint32_t lane = tid & 31u;
            if (wave < kInkRkvGqa && lane == 0u) {
                const uint32_t q_h = kv_h * kInkRkvGqa + wave;
                const uint64_t ml_idx = uint64_t(sp) * (uint64_t(args.base.m_tokens) * args.base.num_heads) +
                                        uint64_t(t0) * args.base.num_heads + q_h;
                reinterpret_cast<device float*>(args.base.split_m_va)[ml_idx] = kInkRkvNegInf;
                reinterpret_cast<device float*>(args.base.split_l_va)[ml_idx] = 0.0f;
            }
        }
        return;
    }
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + uint64_t(kv_h) * kh_stride)
        : 0ull;
    const bool has_stage = (!ForceSplit) && (args.base.window > 0u) && (args.base.split_o_va != 0ull);
    const uint64_t stage_va = has_stage ? args.base.split_o_va : 0ull;
    const uint32_t stage_pos_start = has_stage ? args.base.seq_pos_start : 0u;
    ink_rkv_rel_attn_core<KMode, VMode, true>(
        args.base.q_raw_va, args.base.q_scale_va,
        args.base.rel_raw_va, args.base.rel_scale_va, args.base.rel_proj_t_va,
        args.base.kv_pool_va, args.base.block_table_va,
        args.base.split_m_va, args.base.split_l_va, args.base.split_o_va,
        args.base.sinks_va, args.base.gate_raw_va, args.base.out_va, args.base.out_stride,
        side_kh_va, args.side_sink_rows, args.side_win_cap,
        t0, pos, kv_h, p_lo, p_hi,
        args.base.num_heads, args.base.num_kv_heads, args.base.block_size,
        args.base.window, args.base.rel_extent,
        sp, args.base.m_tokens, ns,
        args.base.qk_clip, args.base.rel_clip, args.base.log_alpha, args.base.log_n_floor,
        tid, rel_lds, stage_va, stage_pos_start);
}

// Untiled prefill matches HIP grid=(nkv, m_tokens, ns) and honors runtime args.base.num_splits.
template <uint32_t KMode, uint32_t VMode>
static inline void ink_rkv_prefill_entry(
    constant Hix2Inkling2PrefillAttnSplitRkvArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* rel_lds) {
    const uint32_t kv_h = tg_id.x;
    const uint32_t t0 = tg_id.y;
    const uint32_t s_idx = tg_id.z;
    const uint32_t ns = (args.base.num_splits > 0u) ? args.base.num_splits : 1u;
    if (ns > 1u) {
        ink_rkv_prefill_entry_rc<KMode, VMode, true>(args, t0, kv_h, s_idx, ns, tid, rel_lds);
    } else {
        ink_rkv_prefill_entry_rc<KMode, VMode, false>(args, t0, kv_h, 0u, 1u, tid, rel_lds);
    }
}

template <uint32_t Bits, bool IsV>
static inline void ink2_rkv_decode_key_group32(
    uint32_t kp,
    uint32_t grp_ld,
    uint32_t kvh,
    uint32_t nkv,
    uint32_t block_size,
    uint32_t bs_mask,
    uint32_t win,
    uint32_t win_mask,
    uint32_t k_bytes,
    uint32_t pair_bytes,
    device const uint8_t* kv_pool,
    device const uint32_t* blk_tbl,
    uint64_t stage_va,
    uint32_t stage_pos_start,
    device const uint16_t* side_ptr,
    device const uint32_t* side_tags,
    uint32_t side_sink_rows,
    uint32_t side_win_cap,
    thread half (&out_h)[32]) {
    uint32_t s_slot = 0u;
    if (side_ptr != nullptr && hix2_metal::rkv_prot_slot(kp, side_tags, side_sink_rows, side_win_cap, s_slot)) {
        // Orthogonal FWHT-32 into the rotated domain so exact FP16 side slots share one NAX/tiled loop.
        float vf[32];
        device const uint16_t* sp = side_ptr + uint64_t(s_slot) * kInkRkvHeadDim + grp_ld * 32u;
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) vf[i] = hix2_h_bits2f(sp[i]);
        hix2_metal::rkv_flip_signs_reg32(vf, grp_ld);
        hix2_metal::rkv_fwht32_reg32_butterfly(vf);
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) out_h[i] = half(vf[i]);
        return;
    }
    device const uint8_t* rec = nullptr;
    if (stage_va != 0ull && kp >= stage_pos_start) {
        rec = reinterpret_cast<device const uint8_t*>(stage_va) +
              (uint64_t(kp - stage_pos_start) * nkv + kvh) * pair_bytes + (IsV ? k_bytes : 0u);
    } else {
        const uint32_t eff = (win > 0u) ? (kp & win_mask) : kp;
        const uint32_t blk = blk_tbl[eff / block_size];
        const uint32_t sl = eff & bs_mask;
        const uint64_t pair_slot = (uint64_t(blk) * block_size + sl) * nkv + kvh;
        rec = kv_pool + pair_slot * pair_bytes + (IsV ? k_bytes : 0u);
    }
    #pragma unroll
    for (uint32_t o = 0u; o < 8u; ++o) {
        uint32_t kw = 0u;
        float sc = 0.0f;
        hix2_metal::rkv_decode_x4_i8_dev<Bits, kInkRkvHeadDim>(rec, grp_ld, o, kw, sc);
        const float4 f = hix2_metal::rkv_i8x4_to_f4<Bits>(kw, sc);
        out_h[o * 4u + 0u] = half(f.x);
        out_h[o * 4u + 1u] = half(f.y);
        out_h[o * 4u + 2u] = half(f.z);
        out_h[o * 4u + 3u] = half(f.w);
    }
}

static inline void ink2_rkv_load_q_rel_rot(
    constant Hix2Inkling2PrefillAttnSplitRkvArgs& args,
    uint32_t t0,
    uint32_t kv_h,
    uint32_t active_rows,
    uint32_t q_rows_cap,
    uint32_t wave,
    uint32_t lane,
    threadgroup half* tg_q,
    threadgroup half* tg_rel) {
    const uint32_t nh = args.base.num_heads;
    const uint32_t win = args.base.window;
    device const uint16_t* q_raw = reinterpret_cast<device const uint16_t*>(args.base.q_raw_va);
    device const float* q_scale = reinterpret_cast<device const float*>(args.base.q_scale_va);
    device const uint16_t* rel_raw = reinterpret_cast<device const uint16_t*>(args.base.rel_raw_va);
    device const float* rel_scale = reinterpret_cast<device const float*>(args.base.rel_scale_va);

    for (uint32_t row = wave; row < q_rows_cap; row += 4u) {
        if (row < active_rows) {
            const uint32_t tq = row / kInkRkvGqa;
            const uint32_t g_h = row - tq * kInkRkvGqa;
            const uint32_t tg = t0 + tq;
            const uint32_t pos = args.base.seq_pos_start + tg;
            const uint32_t hq = kv_h * kInkRkvGqa + g_h;
            const uint64_t qh_off = (uint64_t(tg) * nh + hq) * kInkRkvHeadDim;
            const uint64_t qsh_off = uint64_t(hq) * kInkRkvHeadDim;
            float qg[4];
            float q_sq = 0.0f;
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                qg[g] = hix2_h_bits2f(q_raw[qh_off + g * 32u + lane]) * q_scale[qsh_off + g * 32u + lane];
                q_sq += qg[g] * qg[g];
            }
            const float q_clip_mul = fmin(1.0f, args.base.qk_clip / (sqrt(simd_sum(q_sq)) + 1.0e-6f));
            const float tau = (win == 0u)
                ? (1.0f + args.base.log_alpha * log(fmax(float(pos + 1u) / args.base.log_n_floor, 1.0f)))
                : 1.0f;
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                float y = hix2_round_f16_f(qg[g] * q_clip_mul);
                if (win == 0u) y = hix2_round_f16_f(y * tau);
                tg_q[row * kInkRkvHeadDim + g * 32u + lane] = half(hix2_metal::rkv_fwht32_fwd(y, lane, g));
            }
            const uint64_t r_off = (uint64_t(tg) * nh + hq) * kInkRkvDRel;
            const uint64_t rs_off = uint64_t(hq) * kInkRkvDRel;
            const float rv = (lane < kInkRkvDRel) ? (hix2_h_bits2f(rel_raw[r_off + lane]) * rel_scale[rs_off + lane]) : 0.0f;
            const float r_clip_mul = fmin(1.0f, args.base.rel_clip / (sqrt(simd_sum(rv * rv)) + 1.0e-6f));
            if (lane < kInkRkvDRel) {
                float rn = hix2_round_f16_f(rv * r_clip_mul);
                if (win == 0u) rn = hix2_round_f16_f(rn * tau);
                tg_rel[row * kInkRkvDRel + lane] = half(rn);
            }
        } else {
            #pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                tg_q[row * kInkRkvHeadDim + g * 32u + lane] = half(0.0f);
            }
        }
    }
}

#if HIX2_METAL_HAS_NAX
// Metal 4 NAX 32x32x128 cooperative tiled prefill for Inkling-2 HI2-KV / HI4-KV.
// Matches HIP grid=(ceil(m_tokens / 10), nkv, ns), block=(128), reusing Ink2NaxFaSmem + nax_fa_32x32_d128_loop.
template <uint32_t KMode, uint32_t VMode, bool ForceSplit>
static inline void ink_rkv_prefill_tiled_entry(
    constant Hix2Inkling2PrefillAttnSplitRkvArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup Ink2NaxFaSmem& smem) {
    constexpr uint32_t kBr = 10u;
    constexpr uint32_t kKBits = (KMode == hix2_metal::kRkvModeHi2_8b) ? 8u :
                                (KMode == hix2_metal::kRkvModeHi2_6b) ? 6u : 4u;
    constexpr uint32_t kVBits = (VMode == hix2_metal::kRkvModeHi2_8b) ? 8u :
                                (VMode == hix2_metal::kRkvModeHi2_6b) ? 6u : 4u;
    constexpr uint32_t kKBytes = hix2_metal::rkv_gqa_rec_bytes<kKBits, kInkRkvHeadDim>();
    constexpr uint32_t kVBytes = hix2_metal::rkv_gqa_rec_bytes<kVBits, kInkRkvHeadDim>();
    constexpr uint32_t kPairBytes = kKBytes + kVBytes;

    const uint32_t t0 = tg_id.x * kBr;
    const uint32_t kv_h = tg_id.y;
    const uint32_t sp = ForceSplit ? tg_id.z : 0u;
    const uint32_t ns = ForceSplit ? ((args.base.num_splits > 0u) ? args.base.num_splits : 1u) : 1u;
    if (t0 >= args.base.m_tokens || kv_h >= args.base.num_kv_heads || (ForceSplit && sp >= ns)) return;
    if (args.base.head_dim != kInkRkvHeadDim || args.base.d_rel != kInkRkvDRel) return;
    if (args.base.num_heads != args.base.num_kv_heads * kInkRkvGqa) return;

    const uint32_t ntok = min(kBr, args.base.m_tokens - t0);
    const uint32_t active_rows = ntok * kInkRkvGqa;
    const uint32_t nh = args.base.num_heads;
    const uint32_t nkv = args.base.num_kv_heads;
    const uint32_t win = args.base.window;
    const uint32_t p_first = args.base.seq_pos_start + t0;
    const uint32_t lo_all = (win > 0u && p_first >= win) ? (p_first - win + 1u) : 0u;
    const uint32_t hi_all = p_first + ntok;
    const uint32_t n_tiles = (hi_all > lo_all) ? ((hi_all - lo_all + 31u) / 32u) : 0u;
    const uint32_t tile_lo = ForceSplit ? uint32_t((uint64_t(sp) * n_tiles) / ns) : 0u;
    const uint32_t tile_hi = ForceSplit ? uint32_t((uint64_t(sp + 1u) * n_tiles) / ns) : n_tiles;
    const uint32_t c0 = lo_all + tile_lo * 32u;
    const uint32_t c1 = min(hi_all, lo_all + tile_hi * 32u);

    if (ForceSplit && c0 >= c1) {
        if (tid < active_rows) {
            const uint32_t tq = tid / kInkRkvGqa;
            const uint32_t hq = kv_h * kInkRkvGqa + (tid - tq * kInkRkvGqa);
            const uint64_t ml_idx = uint64_t(sp) * (uint64_t(args.base.m_tokens) * nh) + uint64_t(t0 + tq) * nh + hq;
            reinterpret_cast<device float*>(args.base.split_m_va)[ml_idx] = kInkRkvNegInf;
            reinterpret_cast<device float*>(args.base.split_l_va)[ml_idx] = 0.0f;
        }
        return;
    }

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    ink2_rkv_load_q_rel_rot(args, t0, kv_h, active_rows, 32u, wave, lane, smem.fa.tg_q, smem.tg_rel);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + uint64_t(kv_h) * kh_stride)
        : 0ull;
    const bool has_side = (side_kh_va != 0ull) && (args.side_sink_rows > 0u || args.side_win_cap > 0u);
    const uint64_t n_slots = uint64_t(args.side_sink_rows + args.side_win_cap);
    device const uint16_t* side_k = has_side ? reinterpret_cast<device const uint16_t*>(side_kh_va) : nullptr;
    device const uint16_t* side_v = has_side ? reinterpret_cast<device const uint16_t*>(side_kh_va + n_slots * kInkRkvHeadDim * 2u) : nullptr;
    device const uint32_t* side_tags = has_side ? reinterpret_cast<device const uint32_t*>(side_kh_va + n_slots * 2u * kInkRkvHeadDim * 2u) : nullptr;
    const bool has_stage = (!ForceSplit) && (win > 0u) && (args.base.split_o_va != 0ull);
    const uint64_t stage_va = has_stage ? args.base.split_o_va : 0ull;
    const uint32_t stage_pos_start = has_stage ? args.base.seq_pos_start : 0u;
    const uint32_t win_mask = (win > 0u) ? (win - 1u) : 0xFFFFFFFFu;
    const uint32_t bs_mask = args.base.block_size - 1u;

    struct Ink2RkvKvLoader {
        device const uint8_t* kv_pool;
        device const uint32_t* blk_tbl;
        device const uint16_t* side_k;
        device const uint16_t* side_v;
        device const uint32_t* side_tags;
        uint64_t stage_va;
        uint32_t stage_pos_start, side_sink_rows, side_win_cap;
        uint32_t kvh, nkv, block_size, bs_mask, win, win_mask, c1_lim;
        uint32_t kp_ld;
        bool ok_ld;
        half vreg[32];

        inline void resolve_meta(uint32_t, uint32_t, uint32_t) {}

        inline void load_k(uint32_t k0, uint32_t tile_len, uint32_t t, threadgroup half* dst) {
            const uint32_t key_ld = t >> 2;
            const uint32_t grp_ld = t & 3u;
            kp_ld = k0 + key_ld;
            ok_ld = (key_ld < tile_len) && (kp_ld < c1_lim);
            threadgroup half* kd = dst + key_ld * kInkRkvHeadDim + grp_ld * 32u;
            if (ok_ld) {
                half tmp[32];
                ink2_rkv_decode_key_group32<kKBits, false>(
                    kp_ld, grp_ld, kvh, nkv, block_size, bs_mask, win, win_mask, kKBytes, kPairBytes,
                    kv_pool, blk_tbl, stage_va, stage_pos_start, side_k, side_tags, side_sink_rows, side_win_cap, tmp);
                #pragma unroll
                for (uint32_t i = 0u; i < 32u; ++i) kd[i] = tmp[i];
            } else {
                threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(kd);
                #pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) d4[u] = uint4(0u);
            }
        }

        inline void prefetch_v(uint32_t t) {
            const uint32_t grp_ld = t & 3u;
            if (ok_ld) {
                ink2_rkv_decode_key_group32<kVBits, true>(
                    kp_ld, grp_ld, kvh, nkv, block_size, bs_mask, win, win_mask, kKBytes, kPairBytes,
                    kv_pool, blk_tbl, stage_va, stage_pos_start, side_v, side_tags, side_sink_rows, side_win_cap, vreg);
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < 32u; ++i) vreg[i] = half(0.0f);
            }
        }

        inline void store_v(uint32_t t, threadgroup half* dst) {
            const uint32_t key_ld = t >> 2;
            const uint32_t grp_ld = t & 3u;
            threadgroup half* vd = dst + key_ld * kInkRkvHeadDim + grp_ld * 32u;
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) vd[i] = vreg[i];
        }
    };

    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroups<4>> pv_op;
    using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    auto pv_cT = pv_op.template get_destination_cooperative_tensor<TgMat, TgMat, float>();
    constexpr uint16_t PV_CAP = 32u;
    uint8_t pv_lm[PV_CAP];
    #pragma unroll
    for (uint16_t i = 0u; i < PV_CAP; ++i) {
        if (pv_cT.is_valid_element(i)) {
            pv_cT[i] = 0.0f;
            pv_lm[i] = uint8_t(pv_cT.get_multidimensional_index(i)[1]);
        } else {
            pv_lm[i] = 0u;
        }
    }

    Ink2RkvKvLoader loader{
        reinterpret_cast<device const uint8_t*>(args.base.kv_pool_va),
        reinterpret_cast<device const uint32_t*>(args.base.block_table_va),
        side_k, side_v, side_tags,
        stage_va, stage_pos_start, args.side_sink_rows, args.side_win_cap,
        kv_h, nkv, args.base.block_size, bs_mask, win, win_mask, c1,
        0u, false, {}};
    Ink2RelBiasFn bias_fn{
        smem.tg_rel, reinterpret_cast<device const uint16_t*>(args.base.rel_proj_t_va),
        t0, args.base.seq_pos_start, args.base.rel_extent, kInkRkvLog2e};
    float m_cur[8], l_cur[8];
    hix2_metal::nax_fa_32x32_d128_loop<4u>(
        c0, c1, t0, args.base.m_tokens, args.base.seq_pos_start, win, kInkRkvGqa, active_rows,
        kInkRkvAttnScale * kInkRkvLog2e, tid,
        smem.fa.tg_q, smem.fa.tg_kv, smem.fa.tg_s, smem.fa.tg_p, smem.fa.tg_alpha,
        loader, m_cur, l_cur, pv_cT, pv_lm, bias_fn);

    // Stage rotated-domain FP32 O into contiguous tg_q+tg_kv (16,384 B exact), invert FWHT-32 per row.
    threadgroup float* ofp = reinterpret_cast<threadgroup float*>(smem.fa.tg_q);
    #pragma unroll
    for (uint16_t i = 0u; i < PV_CAP; ++i) {
        if (pv_cT.is_valid_element(i)) {
            auto cd = pv_cT.get_multidimensional_index(i);
            ofp[uint32_t(cd[1]) * kInkRkvHeadDim + uint32_t(cd[0])] = pv_cT[i];
        }
    }
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        if (lane == 0u) {
            const uint32_t r = wave * 8u + g;
            smem.fa.tg_m[r] = m_cur[g];
            smem.fa.tg_l[r] = l_cur[g];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t row = wave; row < active_rows; row += 4u) {
        threadgroup float* rp = ofp + row * kInkRkvHeadDim;
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            rp[g * 32u + lane] = hix2_metal::rkv_fwht32_inv(rp[g * 32u + lane], lane, g);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float o4[4] = {
            rp[lane * 4u + 0u], rp[lane * 4u + 1u], rp[lane * 4u + 2u], rp[lane * 4u + 3u]
        };
        const uint32_t tq = row / kInkRkvGqa;
        const uint32_t hq = kv_h * kInkRkvGqa + (row - tq * kInkRkvGqa);
        ink2_prefill_store_row_out(
            ForceSplit, sp, args.base.m_tokens, t0 + tq, nh, hq, lane,
            smem.fa.tg_m[row], smem.fa.tg_l[row], o4,
            args.base.split_m_va, args.base.split_l_va, args.base.split_o_va,
            args.base.sinks_va, args.base.gate_raw_va, args.base.out_va, args.base.out_stride);
    }
}
#else
// Metal 3.2 fallback: cooperative tiled KV sharing tg_kv[32*128] across <= 30 rows.
template <uint32_t KMode, uint32_t VMode, bool ForceSplit>
static inline void ink_rkv_prefill_tiled_entry(
    constant Hix2Inkling2PrefillAttnSplitRkvArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup half* tg_q,
    threadgroup half* tg_kv,
    threadgroup half* tg_rel) {
    constexpr uint32_t kBr = 10u;
    constexpr uint32_t kRows = kBr * kInkRkvGqa; // 30
    constexpr uint32_t kRowsPerWave = 8u;        // ceil(30 / 4)
    constexpr uint32_t kKBits = (KMode == hix2_metal::kRkvModeHi2_8b) ? 8u :
                                (KMode == hix2_metal::kRkvModeHi2_6b) ? 6u : 4u;
    constexpr uint32_t kVBits = (VMode == hix2_metal::kRkvModeHi2_8b) ? 8u :
                                (VMode == hix2_metal::kRkvModeHi2_6b) ? 6u : 4u;
    constexpr uint32_t kKBytes = hix2_metal::rkv_gqa_rec_bytes<kKBits, kInkRkvHeadDim>();
    constexpr uint32_t kVBytes = hix2_metal::rkv_gqa_rec_bytes<kVBits, kInkRkvHeadDim>();
    constexpr uint32_t kPairBytes = kKBytes + kVBytes;
    constexpr float kLiveThresh = -1.0e29f;

    const uint32_t t0 = tg_id.x * kBr;
    const uint32_t kv_h = tg_id.y;
    const uint32_t sp = ForceSplit ? tg_id.z : 0u;
    const uint32_t ns = ForceSplit ? ((args.base.num_splits > 0u) ? args.base.num_splits : 1u) : 1u;
    if (t0 >= args.base.m_tokens || kv_h >= args.base.num_kv_heads || (ForceSplit && sp >= ns)) return;
    if (args.base.head_dim != kInkRkvHeadDim || args.base.d_rel != kInkRkvDRel) return;
    if (args.base.num_heads != args.base.num_kv_heads * kInkRkvGqa) return;

    const uint32_t ntok = min(kBr, args.base.m_tokens - t0);
    const uint32_t active_rows = ntok * kInkRkvGqa;
    const uint32_t nh = args.base.num_heads;
    const uint32_t nkv = args.base.num_kv_heads;
    const uint32_t win = args.base.window;
    const uint32_t p_first = args.base.seq_pos_start + t0;
    const uint32_t lo_all = (win > 0u && p_first >= win) ? (p_first - win + 1u) : 0u;
    const uint32_t hi_all = p_first + ntok;
    const uint32_t n_tiles = (hi_all > lo_all) ? ((hi_all - lo_all + 31u) / 32u) : 0u;
    const uint32_t tile_lo = ForceSplit ? uint32_t((uint64_t(sp) * n_tiles) / ns) : 0u;
    const uint32_t tile_hi = ForceSplit ? uint32_t((uint64_t(sp + 1u) * n_tiles) / ns) : n_tiles;
    const uint32_t c0 = lo_all + tile_lo * 32u;
    const uint32_t c1 = min(hi_all, lo_all + tile_hi * 32u);

    if (ForceSplit && c0 >= c1) {
        if (tid < active_rows) {
            const uint32_t tq = tid / kInkRkvGqa;
            const uint32_t hq = kv_h * kInkRkvGqa + (tid - tq * kInkRkvGqa);
            const uint64_t ml_idx = uint64_t(sp) * (uint64_t(args.base.m_tokens) * nh) + uint64_t(t0 + tq) * nh + hq;
            reinterpret_cast<device float*>(args.base.split_m_va)[ml_idx] = kInkRkvNegInf;
            reinterpret_cast<device float*>(args.base.split_l_va)[ml_idx] = 0.0f;
        }
        return;
    }

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    ink2_rkv_load_q_rel_rot(args, t0, kv_h, active_rows, kRows, wave, lane, tg_q, tg_rel);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint8_t* kv_pool = reinterpret_cast<device const uint8_t*>(args.base.kv_pool_va);
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(args.base.block_table_va);
    device const uint16_t* rel_proj = reinterpret_cast<device const uint16_t*>(args.base.rel_proj_t_va);
    const uint64_t kh_stride = ink_rkv_side_kh_stride(args.side_sink_rows, args.side_win_cap);
    const uint64_t side_kh_va = (args.side_slot_va != 0ull)
        ? (args.side_slot_va + uint64_t(kv_h) * kh_stride)
        : 0ull;
    const bool has_side = (side_kh_va != 0ull) && (args.side_sink_rows > 0u || args.side_win_cap > 0u);
    const uint64_t n_slots = uint64_t(args.side_sink_rows + args.side_win_cap);
    device const uint16_t* side_k = has_side ? reinterpret_cast<device const uint16_t*>(side_kh_va) : nullptr;
    device const uint16_t* side_v = has_side ? reinterpret_cast<device const uint16_t*>(side_kh_va + n_slots * kInkRkvHeadDim * 2u) : nullptr;
    device const uint32_t* side_tags = has_side ? reinterpret_cast<device const uint32_t*>(side_kh_va + n_slots * 2u * kInkRkvHeadDim * 2u) : nullptr;
    const bool has_stage = (!ForceSplit) && (win > 0u) && (args.base.split_o_va != 0ull);
    const uint64_t stage_va = has_stage ? args.base.split_o_va : 0ull;
    const uint32_t stage_pos_start = has_stage ? args.base.seq_pos_start : 0u;
    const uint32_t win_mask = (win > 0u) ? (win - 1u) : 0xFFFFFFFFu;
    const uint32_t bs_mask = args.base.block_size - 1u;

    float m_run[kRowsPerWave], l_run[kRowsPerWave], o_acc[kRowsPerWave][4];
    for (uint32_t ri = 0u; ri < kRowsPerWave; ++ri) {
        m_run[ri] = kInkRkvNegInf;
        l_run[ri] = 0.0f;
        o_acc[ri][0] = o_acc[ri][1] = o_acc[ri][2] = o_acc[ri][3] = 0.0f;
    }

    const uint32_t key_ld = tid >> 2;
    const uint32_t grp_ld = tid & 3u;
    for (uint32_t k0 = c0; k0 < c1; k0 += 32u) {
        const uint32_t tile_len = min(32u, c1 - k0);
        const uint32_t kp_ld = k0 + key_ld;
        if (key_ld < tile_len) {
            half tmp[32];
            ink2_rkv_decode_key_group32<kKBits, false>(
                kp_ld, grp_ld, kv_h, nkv, args.base.block_size, bs_mask, win, win_mask, kKBytes, kPairBytes,
                kv_pool, blk_tbl, stage_va, stage_pos_start, side_k, side_tags, args.side_sink_rows, args.side_win_cap, tmp);
            threadgroup half* kd = tg_kv + key_ld * kInkRkvHeadDim + grp_ld * 32u;
            for (uint32_t i = 0u; i < 32u; ++i) kd[i] = tmp[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t kp_lane = k0 + lane;
        half p_row[kRowsPerWave];
        float alpha_row[kRowsPerWave];
        for (uint32_t ri = 0u; ri < kRowsPerWave; ++ri) {
            const uint32_t row = wave + ri * 4u;
            if (row >= active_rows) { p_row[ri] = half(0.0f); alpha_row[ri] = 1.0f; continue; }
            const uint32_t pos = args.base.seq_pos_start + t0 + (row / kInkRkvGqa);
            const uint32_t row_lo = (win > 0u && pos + 1u > win) ? (pos + 1u - win) : 0u;
            const bool vis = (lane < tile_len) && (kp_lane <= pos) && (kp_lane >= row_lo);
            float sl = kInkRkvNegInf;
            if (vis) {
                float dot_qk = 0.0f;
                threadgroup const half4* q4 = reinterpret_cast<threadgroup const half4*>(tg_q + row * kInkRkvHeadDim);
                threadgroup const half4* k4 = reinterpret_cast<threadgroup const half4*>(tg_kv + lane * kInkRkvHeadDim);
                for (uint32_t c = 0u; c < 32u; ++c) dot_qk += dot(float4(q4[c]), float4(k4[c]));
                const float rb = ink2_rel_bias_l2(tg_rel, rel_proj, row, t0, args.base.seq_pos_start, kp_lane, args.base.rel_extent, kInkRkvLog2e);
                sl = fma(dot_qk, kInkRkvAttnScale * kInkRkvLog2e, rb);
            }
            const float m_new = fmax(m_run[ri], simd_max(sl));
            const bool live = (m_new > kLiveThresh);
            const float alpha = live ? exp2(m_run[ri] - m_new) : 1.0f;
            const float pw = live ? exp2(sl - m_new) : 0.0f;
            l_run[ri] = fma(l_run[ri], alpha, simd_sum(pw));
            m_run[ri] = m_new;
            alpha_row[ri] = alpha;
            p_row[ri] = half(pw);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (key_ld < tile_len) {
            half tmp[32];
            ink2_rkv_decode_key_group32<kVBits, true>(
                kp_ld, grp_ld, kv_h, nkv, args.base.block_size, bs_mask, win, win_mask, kKBytes, kPairBytes,
                kv_pool, blk_tbl, stage_va, stage_pos_start, side_v, side_tags, args.side_sink_rows, args.side_win_cap, tmp);
            threadgroup half* vd = tg_kv + key_ld * kInkRkvHeadDim + grp_ld * 32u;
            for (uint32_t i = 0u; i < 32u; ++i) vd[i] = tmp[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t ri = 0u; ri < kRowsPerWave; ++ri) {
            const uint32_t row = wave + ri * 4u;
            if (row >= active_rows) continue;
            const float al = alpha_row[ri];
            o_acc[ri][0] *= al; o_acc[ri][1] *= al; o_acc[ri][2] *= al; o_acc[ri][3] *= al;
            const float pw = float(p_row[ri]);
            for (uint32_t k = 0u; k < tile_len; ++k) {
                const float pk = simd_shuffle(pw, ushort(k));
                const float4 vf = float4(*reinterpret_cast<threadgroup const half4*>(tg_kv + k * kInkRkvHeadDim + lane * 4u));
                o_acc[ri][0] = fma(pk, vf.x, o_acc[ri][0]);
                o_acc[ri][1] = fma(pk, vf.y, o_acc[ri][1]);
                o_acc[ri][2] = fma(pk, vf.z, o_acc[ri][2]);
                o_acc[ri][3] = fma(pk, vf.w, o_acc[ri][3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse tg_kv (8 KiB) as per-wave 128-float scratch (2 KiB) to run rkv_fwht32_inv in-place.
    threadgroup float* wbuf = reinterpret_cast<threadgroup float*>(tg_kv) + wave * kInkRkvHeadDim;
    for (uint32_t ri = 0u; ri < kRowsPerWave; ++ri) {
        const uint32_t row = wave + ri * 4u;
        if (row >= active_rows) continue;
        for (uint32_t c = 0u; c < 4u; ++c) wbuf[lane * 4u + c] = o_acc[ri][c];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t g = 0u; g < 4u; ++g) {
            wbuf[g * 32u + lane] = hix2_metal::rkv_fwht32_inv(wbuf[g * 32u + lane], lane, g);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float o4[4] = {
            wbuf[lane * 4u + 0u], wbuf[lane * 4u + 1u], wbuf[lane * 4u + 2u], wbuf[lane * 4u + 3u]
        };
        const uint32_t tq = row / kInkRkvGqa;
        const uint32_t hq = kv_h * kInkRkvGqa + (row - tq * kInkRkvGqa);
        ink2_prefill_store_row_out(
            ForceSplit, sp, args.base.m_tokens, t0 + tq, nh, hq, lane,
            m_run[ri], l_run[ri], o4,
            args.base.split_m_va, args.base.split_l_va, args.base.split_o_va,
            args.base.sinks_va, args.base.gate_raw_va, args.base.out_va, args.base.out_stride);
    }
}
#endif

#if HIX2_METAL_HAS_NAX
#define DEFINE_INK_RKV_TILED_KERNELS(SUFFIX, KMODE, VMODE)                                          \
    kernel void hix2_inkling2_prefill_rel_attn_tiled_rkv_##SUFFIX(                                  \
        constant Hix2Inkling2PrefillAttnSplitRkvArgs& a [[buffer(0)]],                              \
        uint3 tg_id [[threadgroup_position_in_grid]],                                               \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        threadgroup Ink2NaxFaSmem smem;                                                             \
        ink_rkv_prefill_tiled_entry<KMODE, VMODE, false>(a, tg_id, tid, smem);                      \
    }                                                                                               \
    kernel void hix2_inkling2_prefill_rel_attn_tiled_split_rkv_##SUFFIX(                            \
        constant Hix2Inkling2PrefillAttnSplitRkvArgs& a [[buffer(0)]],                              \
        uint3 tg_id [[threadgroup_position_in_grid]],                                               \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        threadgroup Ink2NaxFaSmem smem;                                                             \
        ink_rkv_prefill_tiled_entry<KMODE, VMODE, true>(a, tg_id, tid, smem);                       \
    }
#else
#define DEFINE_INK_RKV_TILED_KERNELS(SUFFIX, KMODE, VMODE)                                          \
    kernel void hix2_inkling2_prefill_rel_attn_tiled_rkv_##SUFFIX(                                  \
        constant Hix2Inkling2PrefillAttnSplitRkvArgs& a [[buffer(0)]],                              \
        uint3 tg_id [[threadgroup_position_in_grid]],                                               \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        threadgroup half tg_q[30u * kInkRkvHeadDim];                                                \
        alignas(16) threadgroup half tg_kv[32u * kInkRkvHeadDim];                                   \
        threadgroup half tg_rel[30u * kInkRkvDRel];                                                 \
        ink_rkv_prefill_tiled_entry<KMODE, VMODE, false>(a, tg_id, tid, tg_q, tg_kv, tg_rel);       \
    }                                                                                               \
    kernel void hix2_inkling2_prefill_rel_attn_tiled_split_rkv_##SUFFIX(                            \
        constant Hix2Inkling2PrefillAttnSplitRkvArgs& a [[buffer(0)]],                              \
        uint3 tg_id [[threadgroup_position_in_grid]],                                               \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        threadgroup half tg_q[30u * kInkRkvHeadDim];                                                \
        alignas(16) threadgroup half tg_kv[32u * kInkRkvHeadDim];                                   \
        threadgroup half tg_rel[30u * kInkRkvDRel];                                                 \
        ink_rkv_prefill_tiled_entry<KMODE, VMODE, true>(a, tg_id, tid, tg_q, tg_kv, tg_rel);        \
    }
#endif

#define DEFINE_INK_RKV_KERNELS(SUFFIX, KMODE, VMODE)                                                \
    kernel void hix2_inkling2_batched_rel_attn_split_rkv_##SUFFIX(                                  \
        constant Hix2Inkling2BatchedAttnSplitRkvArgs& a [[buffer(0)]],                              \
        uint3 tg_id [[threadgroup_position_in_grid]],                                               \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        threadgroup float rel_lds[kInkRkvGqa * kInkRkvDRel];                                        \
        ink_rkv_batched_split_entry<KMODE, VMODE>(a, tg_id, tid, rel_lds);                          \
    }                                                                                               \
    kernel void hix2_inkling2_prefill_rel_attn_rkv_##SUFFIX(                                        \
        constant Hix2Inkling2PrefillAttnSplitRkvArgs& a [[buffer(0)]],                              \
        uint3 tg_id [[threadgroup_position_in_grid]],                                               \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        threadgroup float rel_lds[kInkRkvGqa * kInkRkvDRel];                                        \
        ink_rkv_prefill_entry<KMODE, VMODE>(a, tg_id, tid, rel_lds);                                \
    }                                                                                               \
    DEFINE_INK_RKV_TILED_KERNELS(SUFFIX, KMODE, VMODE)

DEFINE_INK_RKV_KERNELS(8b, hix2_metal::kRkvModeHi2_8b, hix2_metal::kRkvModeHi2_8b)
DEFINE_INK_RKV_KERNELS(6b, hix2_metal::kRkvModeHi2_6b, hix2_metal::kRkvModeHi2_6b)
DEFINE_INK_RKV_KERNELS(5b, hix2_metal::kRkvModeHi2_6b, hix2_metal::kRkvModeHi2_4b)
DEFINE_INK_RKV_KERNELS(4b, hix2_metal::kRkvModeHi2_4b, hix2_metal::kRkvModeHi2_4b)
DEFINE_INK_RKV_KERNELS(hi4, hix2_metal::kRkvModeHi4Kv, hix2_metal::kRkvModeHi4Kv)
#undef DEFINE_INK_RKV_KERNELS
#undef DEFINE_INK_RKV_TILED_KERNELS
