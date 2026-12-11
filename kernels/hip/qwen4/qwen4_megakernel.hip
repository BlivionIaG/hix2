#include "hix2_abi.h"
#include "hix2_hi2_v5.h"
#include "hix2_mega_sync.h"
#include "hix2_mega_sample.h"
#include "hix2_qwen4.h"

static constexpr int kMegaThreads = 256;
static constexpr int kMegaWaves = 8;

#define L_PTR(T) T*
#define L_CPTR(T) const T*

#define uniform_u32 hix2_uniform_u32<false>
#define uniform_u64 hix2_uniform_u64<false>
#define phase_u32 hix2_phase_u32
#define block_sum_256 hix2_block_sum_256_f32
#define v5_scale_to_f16 hix2_v5_scale_to_f16
#define apply_partial_neox_rope_128 hix2_apply_partial_neox_rope_128
#define nonneg_f32_to_u32 hix2_nonneg_f32_to_u32

namespace {

template <bool C, typename T, typename F>
struct Hix2SelectType {
    using type = T;
};

template <typename T, typename F>
struct Hix2SelectType<false, T, F> {
    using type = F;
};

__device__ __forceinline__ G_CPTR(Hix2Qwen4MegaState) uniform_st(uint64_t state_va) {
    return reinterpret_cast<G_CPTR(Hix2Qwen4MegaState)>(hix2_uniform_u64<false>(state_va));
}

__device__ __forceinline__ float block_sum_128_half(
    float v,
    uint32_t half,
    uint32_t wave_in_half,
    uint32_t lane,
    L_PTR(float) lds_red_4) {
    (void)half;
    return hix2_block_sum_128_f32(v, static_cast<int>(wave_in_half), static_cast<int>(lane), lds_red_4);
}

__device__ __forceinline__ void dense_gemv_f16_lds(
    L_CPTR(uint4) xs4,
    uint64_t w_va,
    uint64_t out_f16_va,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_f16_va);
    if ((k_cols & 7u) == 0u && (w_va & 15ull) == 0ull) {
        const uint32_t n_v4 = uniform_u32(k_cols >> 3);
        #pragma nounroll
        for (uint32_t r = global_wave; r < n_rows; r = uniform_u32(r + total_waves)) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
            float s0 = 0.0f;
            float s1 = 0.0f;
            uint32_t p = 0u;
            for (; p + 64u <= n_v4; p += 64u) {
                const uint4 xv0 = xs4[p + lane];
                const uint4 xv1 = xs4[p + lane + 32u];
                const uint4 wv0 = hix2_load_u4_slc(&w4[p + lane]);
                const uint4 wv1 = hix2_load_u4_slc(&w4[p + lane + 32u]);
                s0 = hix2_dot2_u32(xv0.x, wv0.x, s0);
                s0 = hix2_dot2_u32(xv0.y, wv0.y, s0);
                s0 = hix2_dot2_u32(xv0.z, wv0.z, s0);
                s0 = hix2_dot2_u32(xv0.w, wv0.w, s0);
                s1 = hix2_dot2_u32(xv1.x, wv1.x, s1);
                s1 = hix2_dot2_u32(xv1.y, wv1.y, s1);
                s1 = hix2_dot2_u32(xv1.z, wv1.z, s1);
                s1 = hix2_dot2_u32(xv1.w, wv1.w, s1);
            }
            for (; p + lane < n_v4; p += 32u) {
                const uint4 xv = xs4[p + lane];
                const uint4 wv = hix2_load_u4_slc(&w4[p + lane]);
                s0 = hix2_dot2_u32(xv.x, wv.x, s0);
                s0 = hix2_dot2_u32(xv.y, wv.y, s0);
                s0 = hix2_dot2_u32(xv.z, wv.z, s0);
                s0 = hix2_dot2_u32(xv.w, wv.w, s0);
            }
            const float acc = hix2_wave_sum_f32(s0 + s1);
            if (lane == 0u) out_p[r] = hix2_f2h_bits(acc);
        }
        return;
    }
    L_CPTR(uint32_t) x32 = reinterpret_cast<L_CPTR(uint32_t)>(xs4);
    const uint32_t n_pairs = uniform_u32(k_cols >> 1);
    #pragma nounroll
    for (uint32_t r = global_wave; r < n_rows; r = uniform_u32(r + total_waves)) {
        G_CPTR(uint32_t) w32 = reinterpret_cast<G_CPTR(uint32_t)>(w_va) + static_cast<uint64_t>(r) * n_pairs;
        float acc = 0.0f;
        for (uint32_t p = lane; p < n_pairs; p += 32u) {
            acc = hix2_dot2_u32(x32[p], w32[p], acc);
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) out_p[r] = hix2_f2h_bits(acc);
    }
}

template <bool InvVec = true, bool InvSmem = true, bool IsIdleSync = false>
__device__ __forceinline__ void mega_grid_sync(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen) {
    hix2_mega_grid_sync_striped<Hix2Qwen4MegaState, InvVec, InvSmem, 0u, false, IsIdleSync>(state_va, lds_step_gen);
}

template <bool EnableProfile>
__device__ __forceinline__ void mega_prof_mark(
    uint64_t state_va,
    uint32_t bucket,
    uint32_t cta,
    uint32_t tid) {
    if constexpr (EnableProfile) {
        if (hix2_uniform_u32<true>(hix2_phase_u32(cta)) == 0u && hix2_phase_u32(tid) == 0u) {
            const uint64_t prof_va = reinterpret_cast<G_CPTR(Hix2Qwen4MegaState)>(hix2_uniform_u64<true>(state_va))->profile_va;
            if (__builtin_expect(prof_va != 0ull, 0)) {
                const uint64_t now = gpu_wall_clock64();
                G_PTR(uint64_t) p = reinterpret_cast<G_PTR(uint64_t)>(prof_va);
                if (bucket < 31u) {
                    p[bucket] += now - p[31];
                }
                p[31] = now;
            }
        }
    }
}

template <bool V>
struct Hix2BoolTag {
    static constexpr bool value = V;
};

__device__ __forceinline__ void qwen4_v5_fwht_quant_row(
    uint64_t x_va,
    uint64_t inv_col_scale_va,
    uint64_t experts_desc_va,
    uint64_t router_ids_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t pid,
    uint32_t x_src_div,
    uint32_t expert_mod,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    L_PTR(float) lds_fwht_flat,
    L_PTR(float) s_am,
    L_PTR(float) lds_tiles = nullptr) {
    hix2_v5_fwht_quant_row<false>(
        x_va, inv_col_scale_va, experts_desc_va, router_ids_va, out_i8_va, out_sc_va,
        pid, x_src_div, expert_mod, k_cols, rot_in, sw_mode, col_off, HIX2_SEED_COL,
        0.0f, 0.0f, lds_fwht_flat, s_am, lds_tiles);
}

__device__ __forceinline__ void qwen4_v5_fwht_quant_desc(
    uint64_t x_va,
    uint64_t desc_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    L_PTR(float) lds_fwht_flat,
    L_PTR(float) s_am,
    L_PTR(float) lds_tiles = nullptr) {
    G_CPTR(Hix2Hi2V5Desc) d = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    qwen4_v5_fwht_quant_row(
        x_va, d->inv_col_scale_va, 0ull, 0ull, out_i8_va, out_sc_va,
        0u, 1u, 1u, d->k_cols, static_cast<uint32_t>(d->rot_in),
        HIX2_ACT_SWIGLU_NONE, d->col_off, lds_fwht_flat, s_am, lds_tiles);
}

__device__ __forceinline__ void qwen4_v5_fwht_quant_from_lds_tiles(
    L_PTR(float) lds_tiles,
    uint64_t inv_col_scale_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t k_cols,
    uint32_t col_off,
    L_PTR(float) s_am) {
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tiles = k_cols >> 7;
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(inv_col_scale_va);

    float am = 0.0f;
    for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
        const uint32_t t = t_base + wave;
        if (t < tiles) {
            const uint32_t base_c = t * 128u + lane * 4u;
            const float4 lv = *reinterpret_cast<const float4*>(lds_tiles + base_c);
            float tmp[4] = { lv.x, lv.y, lv.z, lv.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t c = base_c + static_cast<uint32_t>(i);
                float v = tmp[i];
                if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
                tmp[i] = v * hix2_rademacher_sign(HIX2_SEED_COL, col_off + c);
            }
            hix2_fwht128_wave32_regs(tmp, lane);
            *reinterpret_cast<float4*>(lds_tiles + base_c) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
        }
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(out_i8_va);
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(out_sc_va);
    for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
        const uint32_t t = t_base + wave;
        if (t < tiles) {
            const uint32_t base_c = t * 128u + lane * 4u;
            const float4 v = *reinterpret_cast<const float4*>(lds_tiles + base_c);
            *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) = hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv);
        }
    }
    if (tid == 0u) sc_out[0] = tok_am * (1.0f / 127.0f);
}

__device__ __forceinline__ float qwen4_v5_fwht_quant_to_lds(
    uint64_t x_va,
    uint64_t desc_va,
    L_PTR(float) lds_tiles,
    L_PTR(float) s_am,
    L_PTR(int32_t) s_xi8) {
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    const uint32_t k_cols = desc->k_cols;
    const uint32_t tiles = k_cols >> 7;
    const uint32_t col_off = desc->col_off;
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
    G_CPTR(uint16_t) x_p = reinterpret_cast<G_CPTR(uint16_t)>(x_va);

    float am = 0.0f;
    for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
        const uint32_t t = t_base + wave;
        if (t < tiles) {
            const uint32_t base_c = t * 128u + lane * 4u;
            const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_p + base_c);
            const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv);
            float tmp[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t c = base_c + static_cast<uint32_t>(i);
                float v = hix2_h_bits2f(xh[i]);
                if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
                tmp[i] = v * hix2_rademacher_sign(HIX2_SEED_COL, col_off + c);
            }
            hix2_fwht128_wave32_regs(tmp, lane);
            *reinterpret_cast<float4*>(lds_tiles + base_c) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
        }
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
        const uint32_t t = t_base + wave;
        if (t < tiles) {
            const uint32_t base_c = t * 128u + lane * 4u;
            const float4 v = *reinterpret_cast<const float4*>(lds_tiles + base_c);
            s_xi8[t * 32u + lane] = static_cast<int32_t>(hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv));
        }
    }
    __syncthreads();
    return tok_am * (1.0f / 127.0f);
}

__device__ __forceinline__ float qwen4_v5_swiglu_fwht_quant_to_lds(
    uint64_t x_va,
    uint32_t x_row,
    uint64_t desc_va,
    L_PTR(float) lds_tiles,
    L_PTR(float) s_am,
    L_PTR(int32_t) s_xi8) {
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    const uint32_t k_cols = desc->k_cols;
    const uint32_t tiles = k_cols >> 7;
    const uint32_t col_off = desc->col_off;
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);

    float am = 0.0f;
    if (wave < tiles) {
        const uint32_t base_c = wave * 128u + lane * 4u;
        G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(x_row) * (2u * k_cols);
        G_CPTR(uint16_t) up = gp + k_cols;
        const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gp + base_c);
        const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(up + base_c);
        const uint16_t* gh = reinterpret_cast<const uint16_t*>(&gv);
        const uint16_t* uh = reinterpret_cast<const uint16_t*>(&uv);
        float tmp[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t c = base_c + static_cast<uint32_t>(i);
            const float g = hix2_h_bits2f(gh[i]);
            const float u = hix2_h_bits2f(uh[i]);
            const float sig = 1.0f / (1.0f + expf(-g));
            float sw = (g * sig) * u;
            asm volatile("" : "+v"(sw));
            float v = hix2_round_f16_f(sw);
            if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
            tmp[i] = v * hix2_rademacher_sign(HIX2_SEED_COL, col_off + c);
        }
        hix2_fwht128_wave32_regs(tmp, lane);
        *reinterpret_cast<float4*>(lds_tiles + base_c) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    if (wave < tiles) {
        const uint32_t base_c = wave * 128u + lane * 4u;
        const float4 v = *reinterpret_cast<const float4*>(lds_tiles + base_c);
        s_xi8[wave * 32u + lane] = static_cast<int32_t>(hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv));
    }
    __syncthreads();
    return tok_am * (1.0f / 127.0f);
}

template <bool XInLds = false>
__device__ __forceinline__ int32_t qwen4_v5_dot_block64_range(
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t g,
    typename Hix2SelectType<XInLds, L_CPTR(int32_t), G_CPTR(int32_t)>::type x_i8,
    uint32_t sub_tid,
    uint32_t split_idx,
    uint32_t n_splits) {
    using XPtr4 = typename Hix2SelectType<XInLds, L_CPTR(uint4), G_CPTR(uint4)>::type;
    using XPtr2 = typename Hix2SelectType<XInLds, L_CPTR(uint2), G_CPTR(uint2)>::type;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
#if defined(HIX2_RDNA2)
    G_CPTR(uint32_t) w_blk = reinterpret_cast<G_CPTR(uint32_t)>(
        uniform_u64(reinterpret_cast<uint64_t>(reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off)));
#else
    G_CPTR(uint32_t) w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
#endif

    int32_t acc0 = 0;
    if (nb == 8u) {
        const uint32_t n_it = k_cols >> 4;
        if constexpr (!XInLds) {
            using CPtr4 = const __attribute__((address_space(4))) uint4*;
            const uint32_t lo_u = uniform_u32((n_splits <= 1u) ? 0u : (n_it * split_idx) / n_splits);
            const uint32_t hi_u = uniform_u32((n_splits <= 1u) ? n_it : (n_it * (split_idx + 1u)) / n_splits);
            const uint32_t cnt = uniform_u32(hi_u - lo_u);
            uint32_t pairs = uniform_u32(cnt >> 1);
            CPtr4 x_cur = reinterpret_cast<CPtr4>(uniform_u64(reinterpret_cast<uint64_t>(x_i8))) + lo_u;
            G_CPTR(uint32_t) w_cur = w_blk + static_cast<uint64_t>(lo_u) * 256u + sub_tid;
            for (; pairs > 0u; --pairs) {
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 0u));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 64u));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 128u));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 192u));
                const uint4 x0 = x_cur[0];
                const uint4 x1 = x_cur[1];
                const int32_t w4 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 256u));
                const int32_t w5 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 320u));
                const int32_t w6 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 384u));
                const int32_t w7 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 448u));
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
                acc0 = sdot4_i8(w4, static_cast<int32_t>(x1.x), acc0);
                acc0 = sdot4_i8(w5, static_cast<int32_t>(x1.y), acc0);
                acc0 = sdot4_i8(w6, static_cast<int32_t>(x1.z), acc0);
                acc0 = sdot4_i8(w7, static_cast<int32_t>(x1.w), acc0);

                w_cur += 512u;
                x_cur += 2u;
            }
            if ((cnt & 1u) != 0u) {
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 0u));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 64u));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 128u));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_cur + 192u));
                const uint4 x0 = x_cur[0];
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
            }
        } else {
            const uint32_t lo = (n_splits <= 1u) ? 0u : (n_it * split_idx) / n_splits;
            const uint32_t hi = (n_splits <= 1u) ? n_it : (n_it * (split_idx + 1u)) / n_splits;
            XPtr4 x_v4 = reinterpret_cast<XPtr4>(x_i8);
            uint32_t wi = lo;
            for (; wi + 2u <= hi; wi += 2u) {
                const uint32_t bw0 = wi * 4u;
                const uint32_t bw1 = bw0 + 4u;
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw0 + 0u) * 64u + sub_tid));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw0 + 1u) * 64u + sub_tid));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw0 + 2u) * 64u + sub_tid));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw0 + 3u) * 64u + sub_tid));
                const int32_t w4 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw1 + 0u) * 64u + sub_tid));
                const int32_t w5 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw1 + 1u) * 64u + sub_tid));
                const int32_t w6 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw1 + 2u) * 64u + sub_tid));
                const int32_t w7 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw1 + 3u) * 64u + sub_tid));
                const uint4 x0 = x_v4[wi];
                const uint4 x1 = x_v4[wi + 1u];
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
                acc0 = sdot4_i8(w4, static_cast<int32_t>(x1.x), acc0);
                acc0 = sdot4_i8(w5, static_cast<int32_t>(x1.y), acc0);
                acc0 = sdot4_i8(w6, static_cast<int32_t>(x1.z), acc0);
                acc0 = sdot4_i8(w7, static_cast<int32_t>(x1.w), acc0);
            }
            if (wi < hi) {
                const uint32_t base_w = wi * 4u;
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(base_w + 0u) * 64u + sub_tid));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(base_w + 1u) * 64u + sub_tid));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(base_w + 2u) * 64u + sub_tid));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(base_w + 3u) * 64u + sub_tid));
                const uint4 x0 = x_v4[wi];
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
            }
        }
    } else if (nb == 4u) {
        const uint32_t nw = k_cols >> 3;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (nw * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? nw : (nw * (split_idx + 1u)) / n_splits;
        const uint32_t cb0 = hix2_readfirst_u32(desc->cb4_i8[0]);
        const uint32_t cb1 = hix2_readfirst_u32(desc->cb4_i8[1]);
        const uint32_t cb2 = hix2_readfirst_u32(desc->cb4_i8[2]);
        const uint32_t cb3 = hix2_readfirst_u32(desc->cb4_i8[3]);
        XPtr2 x_v2 = reinterpret_cast<XPtr2>(x_i8);
        uint32_t wi = lo;
        for (; wi + 4u <= hi; wi += 4u) {
            const uint32_t w0 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid);
            const uint32_t w3 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid);
            const uint2 x0 = x_v2[wi + 0u];
            const uint2 x1 = x_v2[wi + 1u];
            const uint2 x2 = x_v2[wi + 2u];
            const uint2 x3 = x_v2[wi + 3u];
            const uint32_t ws[4] = { w0, w1, w2, w3 };
            const uint2 xs[4] = { x0, x1, x2, x3 };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t q0, q1;
                hix2_v5_unpack_i4_2(ws[j], cb0, cb1, cb2, cb3, q0, q1);
                acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xs[j].x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xs[j].y), acc0);
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q0, q1;
            hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
            const uint2 x0 = x_v2[wi];
            acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x0.y), acc0);
        }
    } else if (nb == 3u) {
        const uint32_t ng = k_cols >> 5;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (ng * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? ng : (ng * (split_idx + 1u)) / n_splits;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        XPtr4 x_v4 = reinterpret_cast<XPtr4>(x_i8);
        for (uint32_t gi = lo; gi < hi; ++gi) {
            const uint32_t w0 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + sub_tid);
            uint32_t q[8];
            hix2_v5_unpack_i3_8(w0, w1, w2, cb3_pos, cb3_neg, q);
            const uint4 xa0 = x_v4[gi * 2u + 0u];
            const uint4 xb0 = x_v4[gi * 2u + 1u];
            acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa0.w), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb0.w), acc0);
        }
    } else {
        const uint32_t nw = k_cols >> 4;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (nw * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? nw : (nw * (split_idx + 1u)) / n_splits;
        const uint32_t cb2_i8 = desc->cb2_i8;
        XPtr4 x_v4 = reinterpret_cast<XPtr4>(x_i8);
        uint32_t wi = lo;
        for (; wi + 4u <= hi; wi += 4u) {
            const uint32_t w0 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid);
            const uint32_t w3 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid);
            const uint32_t ws[4] = { w0, w1, w2, w3 };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t q[4];
                hix2_v5_unpack_i2_4(ws[j], cb2_i8, q);
                const uint4 x0 = x_v4[wi + j];
                acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), acc0);
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q[4];
            hix2_v5_unpack_i2_4(w, cb2_i8, q);
            const uint4 x0 = x_v4[wi];
            acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), acc0);
        }
    }
    return acc0;
}

__device__ __forceinline__ float qwen4_v5_gemv_block64(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t desc_va,
    uint32_t g,
    uint32_t sub_tid,
    uint32_t m_base,
    uint32_t& out_row,
    bool& out_valid) {
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t row = g * 64u + sub_tid;
    out_row = row;
    out_valid = (row < r_total);
    if (!out_valid) return 0.0f;

    const uint32_t k_cols = desc->k_cols;
    G_CPTR(int32_t) x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(m_base) * k_cols);
    const int32_t acc0 = qwen4_v5_dot_block64_range(desc, g, x_i8, sub_tid, 0u, 1u);
    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
    const float xs = reinterpret_cast<G_CPTR(float)>(x_sc_va)[m_base];
    float prod = static_cast<float>(acc0) * (rs * xs);
    asm volatile("" : "+v"(prod));
    return prod;
}

__device__ __forceinline__ void qwen4_v5_gemv_f16_store(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t desc_va,
    uint64_t out_f16_va,
    uint32_t g,
    uint32_t sub_tid,
    uint32_t m_base,
    uint64_t out_row_off_elems) {
    uint32_t row = 0u;
    bool valid = false;
    const float prod = qwen4_v5_gemv_block64(x_i8_va, x_sc_va, desc_va, g, sub_tid, m_base, row, valid);
    if (valid) {
        reinterpret_cast<G_PTR(uint16_t)>(out_f16_va)[out_row_off_elems + row] = hix2_f2h_bits(prod);
    }
}

template <uint32_t Splits, typename BodyFn>
__device__ __forceinline__ void qwen4_v5_gemv_sk_dispatch(
    uint32_t tot,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    L_PTR(int32_t) s_red,
    BodyFn&& resolve_work) {
    if constexpr (Splits <= 1u) {
        const uint32_t sub_id = tid >> 6;
        const uint32_t sub_tid = tid & 63u;
        for (uint32_t gi = sub_id * mega_ctas + cta; gi < tot; gi += mega_ctas * 4u) {
            uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull, out_off = 0ull;
            uint32_t g = 0u, m_base = 0u;
            resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, g, m_base, out_off);
            qwen4_v5_gemv_f16_store(x_i8_va, x_sc_va, desc_va, out_va, g, sub_tid, m_base, out_off);
        }
    } else if constexpr (Splits == 2u) {
        const uint32_t sub_id = tid >> 7;
        const uint32_t sk = (tid >> 6) & 1u;
        const uint32_t sub_tid = tid & 63u;
        const uint32_t sub_off = sub_id * mega_ctas;
        for (uint32_t gi0 = cta; gi0 < tot; gi0 += mega_ctas * 2u) {
            const uint32_t gi = gi0 + sub_off;
            uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull, out_off = 0ull;
            uint32_t g = 0u, m_base = 0u, row = 0u;
            bool valid = false;
            G_CPTR(Hix2Hi2V5Desc) desc = nullptr;
            int32_t part = 0;
            if (gi < tot) {
                resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, g, m_base, out_off);
                desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
                row = g * 64u + sub_tid;
                valid = (row < desc->r_total);
                if (valid) {
                    G_CPTR(int32_t) x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
                        reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(m_base) * desc->k_cols);
                    part = qwen4_v5_dot_block64_range(desc, g, x_i8, sub_tid, sk, 2u);
                }
            }
            s_red[tid] = part;
            __syncthreads();
            if (sk == 0u && valid) {
                const int32_t acc = s_red[tid] + s_red[tid + 64u];
                const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
                const float xs = reinterpret_cast<G_CPTR(float)>(x_sc_va)[m_base];
                reinterpret_cast<G_PTR(uint16_t)>(out_va)[out_off + row] = hix2_v5_scale_to_f16(acc, rs, xs);
            }
            if (gi0 + mega_ctas * 2u < tot) __syncthreads();
        }
    } else {
        const uint32_t sk = tid >> 6;
        const uint32_t sub_tid = tid & 63u;
        for (uint32_t gi = cta; gi < tot; gi += mega_ctas) {
            uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull, out_off = 0ull;
            uint32_t g = 0u, m_base = 0u, row = 0u;
            bool valid = false;
            G_CPTR(Hix2Hi2V5Desc) desc = nullptr;
            int32_t part = 0;
            resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, g, m_base, out_off);
            desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
            row = g * 64u + sub_tid;
            valid = (row < desc->r_total);
            if (valid) {
                G_CPTR(int32_t) x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
                    reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(m_base) * desc->k_cols);
                part = qwen4_v5_dot_block64_range(desc, g, x_i8, sub_tid, sk, 4u);
            }
            s_red[tid] = part;
            __syncthreads();
            if (sk == 0u && valid) {
                const int32_t acc = s_red[sub_tid] + s_red[64u + sub_tid] + s_red[128u + sub_tid] + s_red[192u + sub_tid];
                const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
                const float xs = reinterpret_cast<G_CPTR(float)>(x_sc_va)[m_base];
                reinterpret_cast<G_PTR(uint16_t)>(out_va)[out_off + row] = hix2_v5_scale_to_f16(acc, rs, xs);
            }
            if (gi + mega_ctas < tot) __syncthreads();
        }
    }
}

__device__ __forceinline__ void qwen4_v5_unrot128(
    uint64_t va,
    uint32_t n_cols,
    uint32_t row_off,
    bool is_f32,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    const uint32_t tiles = n_cols >> 7;
    for (uint32_t t = global_wave; t < tiles; t += total_waves) {
        const uint32_t tile_col = t * 128u + lane * 4u;
        float a[4];
        if (is_f32) {
            const float4 iv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(va) + tile_col);
            a[0] = iv.x; a[1] = iv.y; a[2] = iv.z; a[3] = iv.w;
        } else {
            const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(va) + tile_col);
            const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
        }
        hix2_fwht128_wave32_regs(a, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] *= hix2_rademacher_sign(HIX2_SEED_ROW, row_off + tile_col + static_cast<uint32_t>(i));
        }
        if (is_f32) {
            *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(va) + tile_col) = make_float4(a[0], a[1], a[2], a[3]);
        } else {
            *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(va) + tile_col) =
                make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
        }
    }
}

__device__ __forceinline__ bool v5_quant_matches(uint64_t a_va, uint64_t b_va) {
    G_CPTR(Hix2Hi2V5Desc) a = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(a_va);
    G_CPTR(Hix2Hi2V5Desc) b = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(b_va);
    return a->k_cols == b->k_cols &&
           a->rot_in == b->rot_in &&
           a->col_off == b->col_off &&
           a->inv_col_scale_va == b->inv_col_scale_va;
}

__device__ __forceinline__ void qwen4_hc_sublayer_in(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    uint64_t hc_norm_va,
    uint64_t hc_down_va,
    uint64_t hc_up_va,
    uint64_t hc_inj_va,
    uint64_t out_va,
    L_PTR(float) lds_red,
    L_PTR(uint4) s_x4,
    L_PTR(uint16_t) s_u16,
    bool skip_norm = false) {
    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
    const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave);
    const uint32_t total_waves = uniform_u32(mega_ctas * kMegaWaves);

    const uint32_t H = uniform_u32(st->hidden_size);
    const uint32_t HC = uniform_u32(st->hc_count);
    const uint32_t HCH = uniform_u32(HC * H);
    const uint32_t R_hc = uniform_u32(st->hc_lowrank);
    const float eps = st->rms_eps;
    const float inv_hc = st->inv_hc;

    // 1. hc_norm: s -> s_hat (skipped when fused into previous hc_combine)
    if (!skip_norm) {
        const bool can_norm_v4 = (H <= 2048u) && ((H & 7u) == 0u) &&
                                 (((st->s_va | hc_norm_va | st->s_hat_va) & 15ull) == 0ull);
        const uint32_t nv4 = H >> 3;
        for (uint32_t c = cta; c < HC; c += mega_ctas) {
            const uint64_t off = static_cast<uint64_t>(c) * H;
            G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + off;
            G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(hc_norm_va) + off;
            G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + off;
            if (can_norm_v4) {
                const bool active = tid < nv4;
                uint32_t xw[4] = {0u, 0u, 0u, 0u};
                float sq = 0.0f;
                if (active) {
                    const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[tid];
                    xw[0] = x4.x; xw[1] = x4.y; xw[2] = x4.z; xw[3] = x4.w;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float x0, x1;
                        hix2_unpack_h2_word(xw[k], x0, x1);
                        sq += x0 * x0 + x1 * x1;
                    }
                }
                const float inv_rms = rsqrtf(block_sum_256(sq, lds_red) / static_cast<float>(H) + eps);
                if (active) {
                    const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[tid];
                    const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
                    uint32_t ow[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float x0, x1, w0, w1;
                        hix2_unpack_h2_word(xw[k], x0, x1);
                        hix2_unpack_h2_word(ww[k], w0, w1);
                        ow[k] = hix2_pack_h2_bits(
                            (x0 * inv_rms) * (1.0f + w0),
                            (x1 * inv_rms) * (1.0f + w1));
                    }
                    reinterpret_cast<G_PTR(uint4)>(out)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            } else {
                float sq = 0.0f;
                for (uint32_t i = tid; i < H; i += 256u) {
                    const float v = hix2_h_bits2f(x[i]);
                    sq += v * v;
                }
                const float inv_rms = rsqrtf(block_sum_256(sq, lds_red) / static_cast<float>(H) + eps);
                for (uint32_t i = tid; i < H; i += 256u) {
                    out[i] = hix2_f2h_bits((hix2_h_bits2f(x[i]) * inv_rms) * (1.0f + hix2_h_bits2f(w[i])));
                }
            }
        }
        mega_grid_sync<true, false>(state_va, lds_step_gen);
    }

    // 2. hc_down_silu_inj: s_hat -> hc_u (+ optional hc_inj)
    const uint32_t total_rows = uniform_u32(R_hc + ((hc_inj_va != 0ull) ? HC : 0u));
    const uint32_t n_pairs = HCH >> 1;
    const bool can_hc_v4 = ((HCH & 7u) == 0u) &&
                           (((st->s_hat_va | hc_down_va) & 15ull) == 0ull) &&
                           (hc_inj_va == 0ull || (hc_inj_va & 15ull) == 0ull);
    const uint32_t n_v4 = HCH >> 3;
    const bool s_hat_in_lds = can_hc_v4 && (n_v4 <= 1024u);
    {
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st->s_hat_va);
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(st->s_hat_va);
        if (s_hat_in_lds) {
            for (uint32_t p = tid; p < n_v4; p += 256u) {
                s_x4[p] = x_u4[p];
            }
            __syncthreads();
            const uint32_t half = tid >> 7;
            const uint32_t htid = tid & 127u;
            const uint32_t hwave = htid >> 5;
            const uint32_t hlane = htid & 31u;
            for (uint32_t pair_base = cta * 2u; pair_base < total_rows; pair_base += mega_ctas * 2u) {
                const uint32_t row = pair_base + half;
                const bool active = (row < total_rows);
                float acc = 0.0f;
                if (active) {
                    const bool is_inj = (row >= R_hc);
                    const uint32_t w_row = is_inj ? (row - R_hc) : row;
                    const uint64_t w_va = is_inj ? hc_inj_va : hc_down_va;
                    G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(w_row) * n_v4;
                    uint32_t p = htid;
                    for (; p + 384u < n_v4; p += 512u) {
                        const uint4 wv0 = hix2_load_u4_slc(&w_u4[p + 0u]);
                        const uint4 wv1 = hix2_load_u4_slc(&w_u4[p + 128u]);
                        const uint4 wv2 = hix2_load_u4_slc(&w_u4[p + 256u]);
                        const uint4 wv3 = hix2_load_u4_slc(&w_u4[p + 384u]);
                        {
                            const uint4 xv = s_x4[p + 0u];
                            acc = hix2_dot2_u32(xv.x, wv0.x, acc);
                            acc = hix2_dot2_u32(xv.y, wv0.y, acc);
                            acc = hix2_dot2_u32(xv.z, wv0.z, acc);
                            acc = hix2_dot2_u32(xv.w, wv0.w, acc);
                        }
                        {
                            const uint4 xv = s_x4[p + 128u];
                            acc = hix2_dot2_u32(xv.x, wv1.x, acc);
                            acc = hix2_dot2_u32(xv.y, wv1.y, acc);
                            acc = hix2_dot2_u32(xv.z, wv1.z, acc);
                            acc = hix2_dot2_u32(xv.w, wv1.w, acc);
                        }
                        {
                            const uint4 xv = s_x4[p + 256u];
                            acc = hix2_dot2_u32(xv.x, wv2.x, acc);
                            acc = hix2_dot2_u32(xv.y, wv2.y, acc);
                            acc = hix2_dot2_u32(xv.z, wv2.z, acc);
                            acc = hix2_dot2_u32(xv.w, wv2.w, acc);
                        }
                        {
                            const uint4 xv = s_x4[p + 384u];
                            acc = hix2_dot2_u32(xv.x, wv3.x, acc);
                            acc = hix2_dot2_u32(xv.y, wv3.y, acc);
                            acc = hix2_dot2_u32(xv.z, wv3.z, acc);
                            acc = hix2_dot2_u32(xv.w, wv3.w, acc);
                        }
                    }
                    for (; p + 128u < n_v4; p += 256u) {
                        const uint4 wv0 = hix2_load_u4_slc(&w_u4[p]);
                        const uint4 wv1 = hix2_load_u4_slc(&w_u4[p + 128u]);
                        {
                            const uint4 xv = s_x4[p];
                            acc = hix2_dot2_u32(xv.x, wv0.x, acc);
                            acc = hix2_dot2_u32(xv.y, wv0.y, acc);
                            acc = hix2_dot2_u32(xv.z, wv0.z, acc);
                            acc = hix2_dot2_u32(xv.w, wv0.w, acc);
                        }
                        {
                            const uint4 xv = s_x4[p + 128u];
                            acc = hix2_dot2_u32(xv.x, wv1.x, acc);
                            acc = hix2_dot2_u32(xv.y, wv1.y, acc);
                            acc = hix2_dot2_u32(xv.z, wv1.z, acc);
                            acc = hix2_dot2_u32(xv.w, wv1.w, acc);
                        }
                    }
                    if (p < n_v4) {
                        const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
                        const uint4 xv = s_x4[p];
                        acc = hix2_dot2_u32(xv.x, wv.x, acc);
                        acc = hix2_dot2_u32(xv.y, wv.y, acc);
                        acc = hix2_dot2_u32(xv.z, wv.z, acc);
                        acc = hix2_dot2_u32(xv.w, wv.w, acc);
                    }
                }
                acc = block_sum_128_half(acc, half, hwave, hlane, &lds_red[half * 4u]);
                if (active && htid == 0u) {
                    const float gemv_f16 = hix2_round_f16_f(acc);
                    if (row >= R_hc) {
                        reinterpret_cast<G_PTR(uint16_t)>(st->hc_inj_va)[row - R_hc] = hix2_f2h_bits(gemv_f16);
                    } else {
                        const float v = gemv_f16 * inv_hc;
                        reinterpret_cast<G_PTR(uint16_t)>(st->hc_u_va)[row] =
                            hix2_f2h_bits(v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E)));
                    }
                }
            }
        } else {
            for (uint32_t row = global_wave; row < total_rows; row += total_waves) {
                const bool is_inj = (row >= R_hc);
                const uint32_t w_row = is_inj ? (row - R_hc) : row;
                const uint64_t w_va = is_inj ? hc_inj_va : hc_down_va;
                float acc = 0.0f;
                if (can_hc_v4) {
                    G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(w_row) * n_v4;
                    for (uint32_t p = lane; p < n_v4; p += 32u) {
                        const uint4 xv = x_u4[p];
                        const uint4 wv = w_u4[p];
                        acc = hix2_dot2_u32(xv.x, wv.x, acc);
                        acc = hix2_dot2_u32(xv.y, wv.y, acc);
                        acc = hix2_dot2_u32(xv.z, wv.z, acc);
                        acc = hix2_dot2_u32(xv.w, wv.w, acc);
                    }
                } else {
                    G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(w_va) + static_cast<uint64_t>(w_row) * n_pairs;
                    for (uint32_t p = lane; p < n_pairs; p += 32u) {
                        acc = hix2_dot2_u32(x_u32[p], w_u32[p], acc);
                    }
                }
                acc = hix2_wave_sum_f32(acc);
                if (lane == 0u) {
                    const float gemv_f16 = hix2_round_f16_f(acc);
                    if (is_inj) {
                        reinterpret_cast<G_PTR(uint16_t)>(st->hc_inj_va)[w_row] = hix2_f2h_bits(gemv_f16);
                    } else {
                        const float v = gemv_f16 * inv_hc;
                        reinterpret_cast<G_PTR(uint16_t)>(st->hc_u_va)[w_row] =
                            hix2_f2h_bits(v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E)));
                    }
                }
            }
        }
    }
    mega_grid_sync<true, false>(state_va, lds_step_gen);

    // 3. hc_up_gate_mix: (s_hat, hc_u) -> out_va
    {
        G_CPTR(uint16_t) u_row = reinterpret_cast<G_CPTR(uint16_t)>(st->hc_u_va);
        const bool use_lds = (R_hc <= 256u);
        if (use_lds) {
            for (uint32_t p = tid; p < R_hc; p += 256u) {
                s_u16[p] = u_row[p];
            }
            __syncthreads();
        }
        G_CPTR(uint16_t) up_base = reinterpret_cast<G_CPTR(uint16_t)>(hc_up_va);
        G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(st->s_hat_va);
        L_CPTR(uint16_t) s_hat_lds = reinterpret_cast<L_CPTR(uint16_t)>(s_x4);
        G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va);
        L_CPTR(uint4) su_u4 = reinterpret_cast<L_CPTR(uint4)>(s_u16);
        L_CPTR(uint32_t) su_u32 = reinterpret_cast<L_CPTR(uint32_t)>(s_u16);
        const uint32_t r_v4 = R_hc >> 3;
        const uint32_t r_pairs = R_hc >> 1;
        const bool can_v4 = use_lds && ((R_hc & 7u) == 0u) && ((hc_up_va & 15ull) == 0ull);
        const bool can_u32 = use_lds && ((R_hc & 1u) == 0u) && ((hc_up_va & 3ull) == 0ull);
        const uint4 xv_reg = (can_v4 && r_v4 <= 32u && lane < r_v4) ? su_u4[lane] : make_uint4(0u, 0u, 0u, 0u);
        if (HC == 4u && can_v4 && r_v4 <= 32u) {
            auto run_hc_up_v4 = [&](auto s_hat_lds_tag) {
                constexpr bool kUseLdsSHat = decltype(s_hat_lds_tag)::value;
                const bool lane_act = (lane < r_v4);
                uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wv2 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wv3 = make_uint4(0u, 0u, 0u, 0u);
                if (global_wave < H && lane_act) {
                    wv0 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * H + global_wave) * R_hc) + lane);
                    wv1 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * H + global_wave) * R_hc) + lane);
                    wv2 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * H + global_wave) * R_hc) + lane);
                    wv3 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * H + global_wave) * R_hc) + lane);
                }
                for (uint32_t i = global_wave; i < H; i += total_waves) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    if (lane_act) {
                        d0 = hix2_dot2_u32(xv_reg.x, wv0.x, d0); d0 = hix2_dot2_u32(xv_reg.y, wv0.y, d0);
                        d0 = hix2_dot2_u32(xv_reg.z, wv0.z, d0); d0 = hix2_dot2_u32(xv_reg.w, wv0.w, d0);
                        d1 = hix2_dot2_u32(xv_reg.x, wv1.x, d1); d1 = hix2_dot2_u32(xv_reg.y, wv1.y, d1);
                        d1 = hix2_dot2_u32(xv_reg.z, wv1.z, d1); d1 = hix2_dot2_u32(xv_reg.w, wv1.w, d1);
                        d2 = hix2_dot2_u32(xv_reg.x, wv2.x, d2); d2 = hix2_dot2_u32(xv_reg.y, wv2.y, d2);
                        d2 = hix2_dot2_u32(xv_reg.z, wv2.z, d2); d2 = hix2_dot2_u32(xv_reg.w, wv2.w, d2);
                        d3 = hix2_dot2_u32(xv_reg.x, wv3.x, d3); d3 = hix2_dot2_u32(xv_reg.y, wv3.y, d3);
                        d3 = hix2_dot2_u32(xv_reg.z, wv3.z, d3); d3 = hix2_dot2_u32(xv_reg.w, wv3.w, d3);
                    }
                    const uint32_t next_i = i + total_waves;
                    if (next_i < H && lane_act) {
                        wv0 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (0ull * H + next_i) * R_hc) + lane);
                        wv1 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (1ull * H + next_i) * R_hc) + lane);
                        wv2 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (2ull * H + next_i) * R_hc) + lane);
                        wv3 = hix2_load_u4_slc(reinterpret_cast<G_CPTR(uint4)>(up_base + (3ull * H + next_i) * R_hc) + lane);
                    }
                    hix2_wave_sum4_f32(d0, d1, d2, d3);
                    if (lane == 0u) {
                        const float ds[4] = { d0, d1, d2, d3 };
                        uint16_t sh[4];
                        if constexpr (kUseLdsSHat) {
                            #pragma unroll
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                sh[c] = s_hat_lds[c * H + i];
                            }
                        } else {
                            #pragma unroll
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                sh[c] = s_hat_base[static_cast<uint64_t>(c) * H + i];
                            }
                        }
                        float mix_acc = 0.0f;
                        #pragma unroll
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            const float gl = hix2_round_f16_f(ds[c]);
                            const float sig = 1.0f / (1.0f + expf(-gl));
                            mix_acc = fmaf(sig, hix2_h_bits2f(sh[c]), mix_acc);
                        }
                        out_p[i] = hix2_f2h_bits(mix_acc * inv_hc);
                    }
                }
            };
            if (s_hat_in_lds) {
                run_hc_up_v4(Hix2BoolTag<true>{});
            } else {
                run_hc_up_v4(Hix2BoolTag<false>{});
            }
        } else {
            for (uint32_t i = global_wave; i < H; i += total_waves) {
                float mix_acc = 0.0f;
                for (uint32_t c = 0u; c < HC; ++c) {
                    const uint64_t row_idx = static_cast<uint64_t>(c) * H + i;
                    G_CPTR(uint16_t) up_row = up_base + row_idx * R_hc;
                    float dot_g = 0.0f;
                    if (can_v4 && ((reinterpret_cast<uint64_t>(up_row) & 15ull) == 0ull)) {
                        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(up_row);
                        for (uint32_t p = lane; p < r_v4; p += 32u) {
                            const uint4 xv = su_u4[p];
                            const uint4 wv = w_u4[p];
                            dot_g = hix2_dot2_u32(xv.x, wv.x, dot_g);
                            dot_g = hix2_dot2_u32(xv.y, wv.y, dot_g);
                            dot_g = hix2_dot2_u32(xv.z, wv.z, dot_g);
                            dot_g = hix2_dot2_u32(xv.w, wv.w, dot_g);
                        }
                    } else if (can_u32) {
                        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(up_row);
                        for (uint32_t p = lane; p < r_pairs; p += 32u) {
                            dot_g = hix2_dot2_u32(su_u32[p], w_u32[p], dot_g);
                        }
                    } else if (use_lds) {
                        for (uint32_t p = lane; p < R_hc; p += 32u) {
                            dot_g += hix2_h_bits2f(s_u16[p]) * hix2_h_bits2f(up_row[p]);
                        }
                    } else {
                        for (uint32_t p = lane; p < R_hc; p += 32u) {
                            dot_g += hix2_h_bits2f(u_row[p]) * hix2_h_bits2f(up_row[p]);
                        }
                    }
                    dot_g = hix2_wave_sum_f32(dot_g);
                    if (lane == 0u) {
                        const float gl = hix2_round_f16_f(dot_g);
                        const float sig = 1.0f / (1.0f + expf(-gl));
                        const uint16_t sh_bits = s_hat_in_lds
                            ? s_hat_lds[static_cast<uint32_t>(row_idx)]
                            : s_hat_base[row_idx];
                        mix_acc += sig * hix2_h_bits2f(sh_bits);
                    }
                }
                if (lane == 0u) out_p[i] = hix2_f2h_bits(mix_acc * inv_hc);
            }
        }
    }
    mega_grid_sync<true, false>(state_va, lds_step_gen);
}

__device__ __forceinline__ uint32_t qwen4_dense1_grid_splits(
    uint32_t mega_ctas,
    uint32_t out_cols,
    uint64_t desc_va,
    uint32_t vocab_size,
    uint64_t logits_va) {
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    const uint32_t gr = (out_cols + 63u) >> 6;
    if (static_cast<uint32_t>(desc->rot_out) > 1u ||
        out_cols > 2048u || (out_cols & 7u) != 0u || (logits_va & 15ull) != 0ull || gr == 0u) {
        return 1u;
    }
    uint32_t s_grid = (mega_ctas * 4u) / gr;
    if (s_grid > 24u) s_grid = 24u;
    if (s_grid <= 1u || desc->k_cols < s_grid * 32u || vocab_size < s_grid * out_cols) {
        return 1u;
    }
    return s_grid;
}

__device__ __forceinline__ uint32_t qwen4_v5_dense_1_or_grid_sk(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    uint64_t x_va,
    uint64_t desc_va,
    uint64_t out_va,
    uint32_t out_cols,
    L_PTR(float) lds_fwht_flat,
    L_PTR(float) s_am,
    L_PTR(float) lds_tiles,
    bool skip_fwht = false) {
    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
    const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub_id = tid >> 6;
    const uint32_t sub_tid = tid & 63u;
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave);
    const uint32_t total_waves = uniform_u32(mega_ctas * kMegaWaves);

    if (!skip_fwht && cta == 0u) {
        qwen4_v5_fwht_quant_desc(x_va, desc_va, st->x_i8_va, st->x_sc_va, lds_fwht_flat, s_am, lds_tiles);
    }
    mega_grid_sync(state_va, lds_step_gen);

    const uint32_t gr = (out_cols + 63u) >> 6;
    const uint32_t s_grid = uniform_u32(
        qwen4_dense1_grid_splits(mega_ctas, out_cols, desc_va, st->vocab_size, st->logits_va));
    if (s_grid > 1u) {
        G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
        G_CPTR(int32_t) x_i8 = reinterpret_cast<G_CPTR(int32_t)>(st->x_i8_va);
        G_PTR(int32_t) part_p = reinterpret_cast<G_PTR(int32_t)>(st->logits_va);
        const uint32_t tot_sk = uniform_u32(gr * s_grid);
        for (uint32_t gi = cta * 4u + sub_id; gi < tot_sk; gi += mega_ctas * 4u) {
            const uint32_t sk = gi / gr;
            const uint32_t g = gi - sk * gr;
            const uint32_t row = g * 64u + sub_tid;
            if (row < desc->r_total && row < out_cols) {
                part_p[static_cast<uint64_t>(sk) * out_cols + row] =
                    qwen4_v5_dot_block64_range(desc, g, x_i8, sub_tid, sk, s_grid);
            }
        }
        mega_grid_sync<true, false>(state_va, lds_step_gen);
        return s_grid;
    }

    for (uint32_t g = cta * 4u + sub_id; g < gr; g += mega_ctas * 4u) {
        qwen4_v5_gemv_f16_store(st->x_i8_va, st->x_sc_va, desc_va, out_va, g, sub_tid, 0u, 0ull);
    }
    mega_grid_sync<true, false>(state_va, lds_step_gen);

    const uint32_t rot_out = static_cast<uint32_t>(reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->rot_out);
    if (rot_out > 1u) {
        const uint32_t row_off = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->row_off;
        qwen4_v5_unrot128(out_va, out_cols, row_off, false, global_wave, total_waves, lane);
        mega_grid_sync<true, false>(state_va, lds_step_gen);
    }
    return 1u;
}

__device__ __forceinline__ uint32_t qwen4_v5_dense_1_or_grid_sk_lds(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    L_CPTR(int32_t) s_xi8,
    float local_x_sc,
    uint64_t desc_va,
    uint64_t out_va,
    uint32_t out_cols) {
    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
    const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub_id = tid >> 6;
    const uint32_t sub_tid = tid & 63u;
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave);
    const uint32_t total_waves = uniform_u32(mega_ctas * kMegaWaves);

    const uint32_t gr = (out_cols + 63u) >> 6;
    const uint32_t s_grid = uniform_u32(
        qwen4_dense1_grid_splits(mega_ctas, out_cols, desc_va, st->vocab_size, st->logits_va));
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    if (s_grid > 1u) {
        G_PTR(int32_t) part_p = reinterpret_cast<G_PTR(int32_t)>(st->logits_va);
        const uint32_t tot_sk = uniform_u32(gr * s_grid);
        for (uint32_t gi = cta * 4u + sub_id; gi < tot_sk; gi += mega_ctas * 4u) {
            const uint32_t sk = gi / gr;
            const uint32_t g = gi - sk * gr;
            const uint32_t row = g * 64u + sub_tid;
            if (row < desc->r_total && row < out_cols) {
                part_p[static_cast<uint64_t>(sk) * out_cols + row] =
                    qwen4_v5_dot_block64_range<true>(desc, g, s_xi8, sub_tid, sk, s_grid);
            }
        }
        mega_grid_sync<true, false>(state_va, lds_step_gen);
        return s_grid;
    }

    const uint32_t r_total = desc->r_total;
    G_CPTR(float) row_scale_p = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    for (uint32_t g = cta * 4u + sub_id; g < gr; g += mega_ctas * 4u) {
        const uint32_t row = g * 64u + sub_tid;
        if (row < r_total) {
            const int32_t acc0 = qwen4_v5_dot_block64_range<true>(desc, g, s_xi8, sub_tid, 0u, 1u);
            float prod = static_cast<float>(acc0) * (row_scale_p[row] * local_x_sc);
            asm volatile("" : "+v"(prod));
            out_f16[row] = hix2_f2h_bits(prod);
        }
    }
    mega_grid_sync<true, false>(state_va, lds_step_gen);

    const uint32_t rot_out = static_cast<uint32_t>(desc->rot_out);
    if (rot_out > 1u) {
        qwen4_v5_unrot128(out_va, out_cols, desc->row_off, false, global_wave, total_waves, lane);
        mega_grid_sync<true, false>(state_va, lds_step_gen);
    }
    return 1u;
}

__device__ __forceinline__ void qwen4_router_select_wave0(
    uint64_t out_ids_va,
    uint64_t out_wts_va,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane,
    L_PTR(float) s_logits) {
#if defined(HIX2_RDNA2)
    hix2_qwen4_router_select_wave0<false>(out_ids_va, out_wts_va, ne, top_k, norm_topk_prob, lane, s_logits);
#else
    hix2_qwen4_router_select_wave0<true>(out_ids_va, out_wts_va, ne, top_k, norm_topk_prob, lane, s_logits);
#endif
}

__device__ __forceinline__ void qwen4_router_select_wave0_lds(
    L_PTR(uint32_t) out_ids,
    L_PTR(float) out_wts,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane,
    L_PTR(float) s_logits) {
#if defined(HIX2_RDNA2)
    hix2_qwen4_router_select_wave0_ptrs<false>(out_ids, out_wts, ne, top_k, norm_topk_prob, lane, s_logits);
#else
    hix2_qwen4_router_select_wave0_ptrs<true>(out_ids, out_wts, ne, top_k, norm_topk_prob, lane, s_logits);
#endif
}

__device__ __forceinline__ void qwen4_router_topk8_cta0(
    uint64_t x_va,
    uint64_t gate_w_va,
    uint64_t out_ids_va,
    uint64_t out_wts_va,
    uint32_t H,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    L_PTR(uint32_t) sx_u32,
    L_PTR(float) s_logits) {
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h_words = H >> 1;

    G_CPTR(uint32_t) x_row = reinterpret_cast<G_CPTR(uint32_t)>(x_va);
    for (uint32_t w = tid; w < h_words; w += 256u) {
        sx_u32[w] = x_row[w];
    }
    __syncthreads();

    G_CPTR(uint32_t) gw_base = reinterpret_cast<G_CPTR(uint32_t)>(gate_w_va);
    const bool can_v4 = ((H & 7u) == 0u) && ((gate_w_va & 15ull) == 0ull);
    const uint32_t h_v4 = h_words >> 2;
    for (uint32_t e = wave; e < ne; e += 8u) {
        G_CPTR(uint32_t) gw = gw_base + static_cast<uint64_t>(e) * h_words;
        float acc = 0.0f;
        if (can_v4) {
            G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(gw);
            L_CPTR(uint4) sx4 = reinterpret_cast<L_CPTR(uint4)>(sx_u32);
            for (uint32_t v = lane; v < h_v4; v += 32u) {
                const uint4 xq = sx4[v];
                const uint4 gq = gw4[v];
                acc = hix2_dot2_u32(xq.x, gq.x, acc);
                acc = hix2_dot2_u32(xq.y, gq.y, acc);
                acc = hix2_dot2_u32(xq.z, gq.z, acc);
                acc = hix2_dot2_u32(xq.w, gq.w, acc);
            }
        } else {
            for (uint32_t w = lane; w < h_words; w += 32u) {
                acc = hix2_dot2_u32(sx_u32[w], gw[w], acc);
            }
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) s_logits[e] = acc;
    }
    __syncthreads();

    if (wave == 0u) {
        qwen4_router_select_wave0(out_ids_va, out_wts_va, ne, top_k, norm_topk_prob, lane, s_logits);
    }
}

__device__ __forceinline__ void qwen4_qsa_idx_topk_select_cta0(
    uint64_t scores_scratch_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint32_t n_vis,
    uint32_t max_sel,
    L_PTR(uint32_t) s_hist,
    L_PTR(uint32_t) s_prefix_ok,
    L_PTR(uint32_t) s_thresh,
    L_PTR(uint32_t) s_gt_count) {
    hix2_radix_topk_compact_u32_256(
        reinterpret_cast<G_CPTR(uint32_t)>(scores_scratch_va), n_vis, max_sel,
        phase_u32(static_cast<uint32_t>(threadIdx.x)),
        reinterpret_cast<G_PTR(uint32_t)>(sel_blocks_va),
        reinterpret_cast<G_PTR(uint32_t)>(sel_counts_va),
        s_hist, s_prefix_ok, s_thresh, s_gt_count);
}

__device__ __forceinline__ void qwen4_qsa_idx_topk_cta0(
    uint64_t q_idx_va,
    uint64_t k_comp_va,
    uint64_t scores_scratch_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint32_t pos,
    uint32_t idx_n_heads,
    uint32_t compress_ratio,
    uint32_t max_sel,
    float idx_scale,
    L_PTR(uint4) s_q,
    L_PTR(uint32_t) s_hist,
    L_PTR(uint32_t) s_prefix_ok,
    L_PTR(uint32_t) s_thresh,
    L_PTR(uint32_t) s_gt_count) {
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t seq_len_total = pos + 1u;
    const uint32_t n_vis = seq_len_total / compress_ratio;
    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(sel_blocks_va);
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(sel_counts_va);

    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[0] = n_vis;
        return;
    }

    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(q_idx_va);
    G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(k_comp_va);
    G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(scores_scratch_va);

    hix2_qwen4_idx_score_blocks_256(q_idx, k_comp, scores_u32, n_vis, idx_n_heads, idx_scale, tid, s_q);
    qwen4_qsa_idx_topk_select_cta0(scores_scratch_va, sel_blocks_va, sel_counts_va, n_vis, max_sel, s_hist, s_prefix_ok, s_thresh, s_gt_count);
}

template <bool EnableProfile>
__device__ __forceinline__ void qwen4_decode_megakernel_impl(Hix2Qwen4MegaLaunchArgs launch_args) {
    uint64_t state_va = launch_args.state_va;

    __shared__ union {
        float red[8];
        struct {
            union {
                float lds_fwht[8 * 128];
                alignas(16) float lds_tiles[4096];
            };
            float s_am[8];
            float gdn_s_red[2][4];
            alignas(16) int32_t s_xi8[1024];
        } fwht;
        struct {
            alignas(16) uint4 s_x4[1024];
            alignas(16) uint16_t s_u16[256];
            float lds_red[32];
        } hc;
        struct {
            int32_t s_red[256];
        } sk;
        struct {
            alignas(16) float lds_tiles[1024];
            float s_am[8];
            alignas(16) int32_t s_xi8[256];
            int32_t s_red[256];
        } m5_lds;
        struct {
            uint4 xs4[1024];
        } gemv;
        struct {
            float red[8];
            alignas(16) uint16_t gated[2048];
            alignas(16) uint16_t conv_in[2048];
        } ple;
        struct {
            float s_q[128];
            float s_k[128];
            float s_v[64];
            float s_red[2][4];
            float s_decay;
            float s_beta;
        } gdn_rec;
        struct {
            float s_red[2][4];
        } qsa_prep;
        struct {
            alignas(16) uint4 s_q[64];
            uint32_t s_hist[256];
            uint32_t s_prefix_ok;
            uint32_t s_thresh;
            uint32_t s_gt_count;
        } topk;
        struct {
            float s_red[2][4];
        } qsa_attn;
        struct {
            uint32_t sx_u32[2048];
            float s_logits[512];
        } router;
        struct {
            float lds_red[8];
            float s_alpha[16];
        } moe_comb;
        struct {
            alignas(16) float unrot[2][128];
            float val[kMegaWaves];
            uint32_t idx[kMegaWaves];
        } lm;
        Hix2SampleSmem sample;
    } smem;

    __shared__ struct {
        uint64_t seen_seq;
        uint64_t t0_clk;
        uint32_t step_gen;
        uint32_t cmd;
        uint32_t token_id;
        uint32_t pos;
        uint32_t ple_buf_idx;
        uint32_t slot_idx;
        uint32_t use_sparse;
        uint32_t cta;
        float softcap;
        int32_t rope_delta;
        uint32_t kv_mode;
        float temperature;
        float top_p;
        float rand_u01;
        uint32_t top_k;
        uint32_t router_ids[16];
        float router_wts[16];
    } s_loop;

#define Q4_PHASE_CTA_TID \
    const uint32_t cta = uniform_u32(s_loop.cta); \
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x))

#define Q4_PHASE_WAVES \
    Q4_PHASE_CTA_TID; \
    const uint32_t wave = uniform_u32(tid >> 5); \
    const uint32_t lane = tid & 31u; \
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave); \
    const uint32_t total_waves = uniform_u32(uniform_st(state_va)->mega_ctas * kMegaWaves)

    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        s_loop.seen_seq = 0ull;
        s_loop.t0_clk = 0ull;
        s_loop.step_gen = 0u;
        s_loop.cmd = 0u;
        s_loop.token_id = 0u;
        s_loop.pos = 0u;
        s_loop.ple_buf_idx = 0u;
        s_loop.slot_idx = 0u;
        s_loop.use_sparse = 0u;
        s_loop.cta = static_cast<uint32_t>(blockIdx.x);
        s_loop.softcap = 0.0f;
        s_loop.rope_delta = 0;
        s_loop.kv_mode = 0u;
        s_loop.temperature = 0.0f;
        s_loop.top_p = 1.0f;
        s_loop.rand_u01 = 0.0f;
        s_loop.top_k = 0u;
    }
    __syncthreads();

    #pragma nounroll
    while (true) {
        if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
            G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
            G_PTR(Hix2Qwen4StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4StepPacket)>(st->step_pkt_va);
            const uint64_t cur_seen = s_loop.seen_seq;
            do {
                const uint64_t next_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (next_seq > cur_seen) break;
                __builtin_amdgcn_s_sleep(1);
            } while (true);
            s_loop.t0_clk = gpu_wall_clock64();
        }
        mega_grid_sync<true, true, true>(state_va, &s_loop.step_gen);
        if (__builtin_expect(hix2_mega_sync_aborted(s_loop.step_gen), 0)) {
            if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
                G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                G_PTR(Hix2Qwen4StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4StepPacket)>(st->step_pkt_va);
                const uint64_t abort_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                pkt->status = HIX2_QWEN4_STEP_STATUS_ABORT;
                pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                __hip_atomic_store(&pkt->complete_seq, abort_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            break;
        }

        uint32_t u_num_layers = 0u;
        {
            state_va = hix2_uniform_u64<true>(launch_args.state_va);
            Q4_PHASE_CTA_TID;
            G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
            G_PTR(Hix2Qwen4StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4StepPacket)>(st->step_pkt_va);
            if (tid == 0u) {
                const uint32_t cmd = __hip_atomic_load(&pkt->cmd, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                s_loop.cmd = cmd;
                if (cmd != HIX2_QWEN4_STEP_CMD_SHUTDOWN) {
                    s_loop.seen_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.token_id = __hip_atomic_load(&pkt->token_id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.pos = __hip_atomic_load(&pkt->pos, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.ple_buf_idx = __hip_atomic_load(&pkt->ple_buf_idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.slot_idx = __hip_atomic_load(&pkt->slot_idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.use_sparse = __hip_atomic_load(&pkt->use_sparse, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.softcap = pkt->softcap;
                    s_loop.rope_delta = __hip_atomic_load(&pkt->rope_delta, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.kv_mode = __hip_atomic_load(&pkt->kv_mode, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.temperature = pkt->temperature;
                    s_loop.top_p = pkt->top_p;
                    s_loop.rand_u01 = pkt->rand_u01;
                    s_loop.top_k = __hip_atomic_load(&pkt->top_k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            __syncthreads();
            if (uniform_u32(s_loop.cmd) == HIX2_QWEN4_STEP_CMD_SHUTDOWN) {
                break;
            }
            mega_prof_mark<EnableProfile>(state_va, 31u, cta, tid);
            u_num_layers = uniform_u32(st->num_layers);

            // 1. Embed INT8 lookup + HC expand -> s_va
            const uint32_t H = uniform_u32(st->hidden_size);
            const uint32_t HC = uniform_u32(st->hc_count);
            const uint32_t tok = uniform_u32(s_loop.token_id);
            const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
            const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
            if (tok < st->vocab_size) {
                const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(st->embed_row_scale_va)[tok]);
                G_CPTR(int8_t) emb_row = reinterpret_cast<G_CPTR(int8_t)>(st->embed_row_i8_va) + static_cast<uint64_t>(tok) * H;
                G_PTR(uint16_t) s_dst = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                for (uint32_t i = cta * kMegaThreads + tid; i < H; i += g_stride) {
                    const uint16_t hb = hix2_f2h_bits(static_cast<float>(emb_row[i]) * sc);
                    for (uint32_t c = 0u; c < HC; ++c) {
                        s_dst[static_cast<uint64_t>(c) * H + i] = hb;
                    }
                }
            }
            mega_grid_sync(state_va, &s_loop.step_gen);
            mega_prof_mark<EnableProfile>(state_va, 0u, cta, tid);
        }

        // 2. Transformer Layer Loop
        bool s_hat_ready = false;
        #pragma nounroll
        for (uint32_t l = 0u; l < u_num_layers; l = uniform_u32(l + 1u)) {
            state_va = hix2_uniform_u64<true>(launch_args.state_va);
            G_CPTR(Hix2Qwen4MegaState) st_l = uniform_st(state_va);
            G_CPTR(Hix2Qwen4MegaLayerDesc) lay = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(
                uniform_u64(reinterpret_cast<uint64_t>(
                    &reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(st_l->layers_va)[l])));
            const uint32_t sl_idx = uniform_u32(s_loop.slot_idx);
            G_CPTR(Hix2Qwen4MegaSlotLayerState) sls = reinterpret_cast<G_CPTR(Hix2Qwen4MegaSlotLayerState)>(
                uniform_u64(reinterpret_cast<uint64_t>(
                    &reinterpret_cast<G_CPTR(Hix2Qwen4MegaSlotLayerState)>(st_l->slot_layer_states_va)[
                        static_cast<uint64_t>(sl_idx) * u_num_layers + l])));

            // 2a. Optional PLE
            if (uniform_u32(lay->has_ple) != 0u) {
                s_hat_ready = false;
                Q4_PHASE_WAVES;
                G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                const uint32_t H = uniform_u32(st->hidden_size);
                const uint32_t HC = uniform_u32(st->hc_count);
                const uint32_t HCH = uniform_u32(HC * H);
                const uint32_t ple_dim = uniform_u32(st->ple_embed_dim);
                const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                const uint32_t ple_idx = uniform_u32(lay->ple_idx);

                if (uniform_u32(st->use_async_ple) != 0u) {
                    if (cta == 0u && tid == 0u) {
                        const uint64_t sig_va = reinterpret_cast<G_CPTR(uint64_t)>(st->ple_ready_sigs_va)[ple_idx];
                        G_PTR(int64_t) sig_p = reinterpret_cast<G_PTR(int64_t)>(sig_va);
                        while (__hip_atomic_load(sig_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                    mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                }

                const uint64_t ple_base_va = (uniform_u32(st->use_async_ple) != 0u)
                    ? st->ple_stage_buf_vas[uniform_u32(s_loop.ple_buf_idx) & 1u]
                    : st->ple_e_va;
                const uint64_t ple_e_va = uniform_u64(ple_base_va + static_cast<uint64_t>(ple_idx) * st->ple_e_stride_bytes);

                // Stage ple_e into LDS once per CTA and compute key_proj + value_proj
                const uint32_t n_v4 = uniform_u32(ple_dim >> 3);
                G_CPTR(uint4) pe4 = reinterpret_cast<G_CPTR(uint4)>(ple_e_va);
                for (uint32_t p = tid; p < n_v4; p += kMegaThreads) {
                    const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(pe4 + p));
                    smem.gemv.xs4[p] = make_uint4(v[0], v[1], v[2], v[3]);
                }
                __syncthreads();

                dense_gemv_f16_lds(smem.gemv.xs4, lay->ple_key_proj_va, st->ple_key_va, HCH, ple_dim, global_wave, total_waves, lane);
                dense_gemv_f16_lds(smem.gemv.xs4, lay->ple_value_proj_va, st->ple_val_va, H, ple_dim, global_wave, total_waves, lane);
                mega_grid_sync<true, false>(state_va, &s_loop.step_gen);

                const uint32_t K = uniform_u32(st->ple_conv_kernel_size);
                const uint32_t dil = uniform_u32(st->ple_dilation);
                const uint32_t state_len = (K - 1u) * dil;
                const bool can_fuse_ple =
                    (H <= 2048u) && ((H & 7u) == 0u) && (K == 4u) && (dil == 1u) &&
                    (((st->s_va | st->ple_key_va | st->ple_val_va |
                       lay->ple_norm_key_va | lay->ple_norm_query_va | lay->ple_norm_conv_va) & 15ull) == 0ull);
                if (can_fuse_ple) {
                    for (uint32_t s = cta; s < HC; s += mega_ctas) {
                        const uint64_t stream_off = static_cast<uint64_t>(s) * H;
                        hix2_qwen4_ple_gate_conv_add_stream(
                            reinterpret_cast<G_PTR(uint16_t)>(st->s_va) + stream_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(st->ple_key_va) + stream_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(st->ple_val_va),
                            reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_key_va) + stream_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_query_va) + stream_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_conv_va) + stream_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_conv1d_va) + stream_off * K,
                            reinterpret_cast<G_PTR(uint16_t)>(sls->ple_conv_state_va) + stream_off * state_len,
                            smem.ple.gated, smem.ple.conv_in,
                            H, K, dil, st->rms_eps, tid, smem.ple.red);
                        __syncthreads();
                    }
                } else {
                    // ple_gate: HC streams
                    for (uint32_t s = cta; s < HC; s += mega_ctas) {
                        const uint64_t stream_off = static_cast<uint64_t>(s) * H;
                        hix2_qwen4_ple_gate_stream(
                            reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + stream_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(st->ple_key_va) + stream_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(st->ple_val_va),
                            reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_key_va) + stream_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_query_va) + stream_off,
                            reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_conv_va) + stream_off,
                            reinterpret_cast<G_PTR(uint16_t)>(st->ple_gated_va) + stream_off,
                            reinterpret_cast<G_PTR(uint16_t)>(st->ple_conv_in_va) + stream_off,
                            H, st->rms_eps, tid, smem.red);
                    }
                    mega_grid_sync<true, false>(state_va, &s_loop.step_gen);

                    // ple_conv_add: m=1 across all CTAs
                    const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                    G_PTR(uint16_t) h_io = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                    G_CPTR(uint16_t) gated = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_gated_va);
                    G_CPTR(uint16_t) conv_in = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_conv_in_va);
                    G_CPTR(uint16_t) conv_w_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_conv1d_va);
                    G_PTR(uint16_t) conv_st_base = reinterpret_cast<G_PTR(uint16_t)>(sls->ple_conv_state_va);

                    for (uint32_t c = cta * kMegaThreads + tid; c < HCH; c += g_stride) {
                        G_CPTR(uint16_t) conv_w = conv_w_base + static_cast<uint64_t>(c) * K;
                        G_PTR(uint16_t) conv_st = conv_st_base + static_cast<uint64_t>(c) * state_len;
                        float y = 0.0f;
                        for (uint32_t k = 0u; k < K; ++k) {
                            const int32_t src_t = -static_cast<int32_t>((K - 1u - k) * dil);
                            const float xv = (src_t < 0)
                                ? ((static_cast<int32_t>(state_len) + src_t >= 0) ? hix2_h_bits2f(conv_st[static_cast<int32_t>(state_len) + src_t]) : 0.0f)
                                : hix2_h_bits2f(conv_in[c]);
                            y += hix2_h_bits2f(conv_w[k]) * xv;
                        }
                        const float yr = hix2_round_f16_f(y);
                        const float act = yr / (1.0f + expf(-yr));
                        h_io[c] = hix2_f2h_bits(hix2_h_bits2f(h_io[c]) + hix2_h_bits2f(gated[c]) + act);
                        if (state_len > 0u) {
                            for (uint32_t j = 0u; j < state_len; ++j) {
                                const int32_t src_t = 1 - static_cast<int32_t>(state_len) + static_cast<int32_t>(j);
                                conv_st[j] = (src_t < 0) ? conv_st[static_cast<int32_t>(state_len) + src_t] : conv_in[c];
                            }
                        }
                    }
                    mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                }
                mega_prof_mark<EnableProfile>(state_va, 1u, cta, tid);
            }

            // 2b. Attention mHC input -> blk_in_va & hc_inj_va
            qwen4_hc_sublayer_in(
                state_va, &s_loop.step_gen,
                lay->attn_hc_norm_va, lay->attn_hc_down_va, lay->attn_hc_up_va, lay->attn_hc_inj_va,
                st_l->blk_in_va, smem.hc.lds_red, smem.hc.s_x4, smem.hc.s_u16, s_hat_ready);
            mega_prof_mark<EnableProfile>(state_va, 2u, s_loop.cta, static_cast<uint32_t>(threadIdx.x));

            // 2c. Attention: GDN OR QSA
            uint64_t attn_out_desc_va = 0ull;
            uint32_t attn_grid_sk = 1u;
            float attn_x_sc = 0.0f;
            bool run_lds_attn_proj = false;
            const bool is_gdn = (uniform_u32(lay->attn_type) == HIX2_QWEN4_ATTN_GDN);
            if (is_gdn) {
                // Wave G1: FWHT quant(s) + in_proj_a + in_proj_b
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const bool z_matched = v5_quant_matches(lay->gdn_qkv_descs_va, lay->gdn_z_descs_va);
                    const uint32_t n_fwht = z_matched ? 1u : 2u;
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t H = uniform_u32(st->hidden_size);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);

                    if (cta == 0u) {
                        qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->gdn_qkv_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                    }
                    if (!z_matched) {
                        if (mega_ctas > 1u) {
                            if (cta == 1u) {
                                qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->gdn_z_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                            }
                        } else {
                            __syncthreads();
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->gdn_z_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        }
                    }

                    // Run in_proj_a & in_proj_b on CTAs >= n_fwht (or all CTAs after sync if mega_ctas <= n_fwht)
                    if (mega_ctas > n_fwht) {
                        const uint32_t rem_ctas = uniform_u32(mega_ctas - n_fwht);
                        const uint32_t ab_rows = uniform_u32(2u * h_v);
                        if ((H & 7u) == 0u &&
                            ((st->blk_in_va | lay->gdn_in_proj_a_va | lay->gdn_in_proj_b_va) & 15ull) == 0ull &&
                            rem_ctas >= ab_rows) {
                            if (cta >= n_fwht && cta < n_fwht + ab_rows && wave == 0u) {
                                const uint32_t r_ab = uniform_u32(cta - n_fwht);
                                const bool is_b = (r_ab >= h_v);
                                const uint32_t r_idx = is_b ? (r_ab - h_v) : r_ab;
                                const uint64_t w_va = is_b ? lay->gdn_in_proj_b_va : lay->gdn_in_proj_a_va;
                                const uint64_t out_va = is_b ? st->gdn_b_va : st->gdn_a_va;
                                const uint32_t n_v4 = uniform_u32(H >> 3);
                                G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r_idx) * n_v4;
                                float s0 = 0.0f;
                                float s1 = 0.0f;
                                uint32_t p = 0u;
                                for (; p + 64u <= n_v4; p += 64u) {
                                    const uint4 xv0 = x4[p + lane];
                                    const uint4 xv1 = x4[p + lane + 32u];
                                    const uint4 wv0 = hix2_load_u4_slc(&w4[p + lane]);
                                    const uint4 wv1 = hix2_load_u4_slc(&w4[p + lane + 32u]);
                                    s0 = hix2_dot2_u32(xv0.x, wv0.x, s0);
                                    s0 = hix2_dot2_u32(xv0.y, wv0.y, s0);
                                    s0 = hix2_dot2_u32(xv0.z, wv0.z, s0);
                                    s0 = hix2_dot2_u32(xv0.w, wv0.w, s0);
                                    s1 = hix2_dot2_u32(xv1.x, wv1.x, s1);
                                    s1 = hix2_dot2_u32(xv1.y, wv1.y, s1);
                                    s1 = hix2_dot2_u32(xv1.z, wv1.z, s1);
                                    s1 = hix2_dot2_u32(xv1.w, wv1.w, s1);
                                }
                                for (; p + lane < n_v4; p += 32u) {
                                    const uint4 xv = x4[p + lane];
                                    const uint4 wv = hix2_load_u4_slc(&w4[p + lane]);
                                    s0 = hix2_dot2_u32(xv.x, wv.x, s0);
                                    s0 = hix2_dot2_u32(xv.y, wv.y, s0);
                                    s0 = hix2_dot2_u32(xv.z, wv.z, s0);
                                    s0 = hix2_dot2_u32(xv.w, wv.w, s0);
                                }
                                const float acc = hix2_wave_sum_f32(s0 + s1);
                                if (lane == 0u) reinterpret_cast<G_PTR(uint16_t)>(out_va)[r_idx] = hix2_f2h_bits(acc);
                            }
                        } else if (cta >= n_fwht) {
                            const uint32_t n_v4 = uniform_u32(H >> 3);
                            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                            for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                            __syncthreads();
                            const uint32_t g_w = uniform_u32((cta - n_fwht) * kMegaWaves + wave);
                            const uint32_t g_tw = uniform_u32(rem_ctas * kMegaWaves);
                            dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_a_va, st->gdn_a_va, h_v, H, g_w, g_tw, lane);
                            dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_b_va, st->gdn_b_va, h_v, H, g_w, g_tw, lane);
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    } else {
                        mega_grid_sync(state_va, &s_loop.step_gen);
                        const uint32_t n_v4 = uniform_u32(H >> 3);
                        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                        for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                        __syncthreads();
                        dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_a_va, st->gdn_a_va, h_v, H, global_wave, total_waves, lane);
                        dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_b_va, st->gdn_b_va, h_v, H, global_wave, total_waves, lane);
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    }
                }

                // Wave G2: V5 GEMVs for qkv and z
                {
                    Q4_PHASE_CTA_TID;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t h_k = uniform_u32(st->linear_num_key_heads);
                    const uint32_t d_k = uniform_u32(st->linear_key_head_dim);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);
                    const uint32_t d_v = uniform_u32(st->linear_value_head_dim);
                    const uint32_t vdim = uniform_u32(h_v * d_v);
                    const uint32_t c_gdn = uniform_u32(2u * h_k * d_k + vdim);
                    const uint32_t gr_qkv = uniform_u32((c_gdn + 63u) >> 6);
                    const uint32_t gr_z = uniform_u32((vdim + 63u) >> 6);
                    const uint32_t gr_tot = uniform_u32(gr_qkv + gr_z);
                    const bool z_matched = v5_quant_matches(lay->gdn_qkv_descs_va, lay->gdn_z_descs_va);
                    const uint64_t z_i8_va = z_matched ? st->x_i8_va : st->aux_x_i8_0_va;
                    const uint64_t z_sc_va = z_matched ? st->x_sc_va : st->aux_x_sc_0_va;
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);

                    auto resolve_g2 = [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                          uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                        if (gi < gr_qkv) {
                            x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                            desc_va = lay->gdn_qkv_descs_va; out_va = st->gdn_qkv_va;
                            g = gi;
                        } else {
                            x_i8_va = z_i8_va; x_sc_va = z_sc_va;
                            desc_va = lay->gdn_z_descs_va; out_va = st->gdn_z_va;
                            g = gi - gr_qkv;
                        }
                        m_base = 0u; out_off = 0ull;
                    };
#if defined(HIX2_RDNA2)
                    qwen4_v5_gemv_sk_dispatch<1u>(gr_tot, cta, mega_ctas, tid, smem.sk.s_red, resolve_g2);
#else
                    qwen4_v5_gemv_sk_dispatch<2u>(gr_tot, cta, mega_ctas, tid, smem.sk.s_red, resolve_g2);
#endif
                    mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    mega_prof_mark<EnableProfile>(state_va, 3u, cta, tid);
                }

                // Wave G3: optional unrots + gdn_conv_silu
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t h_k = uniform_u32(st->linear_num_key_heads);
                    const uint32_t d_k = uniform_u32(st->linear_key_head_dim);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);
                    const uint32_t d_v = uniform_u32(st->linear_value_head_dim);
                    const uint32_t vdim = uniform_u32(h_v * d_v);
                    const uint32_t c_gdn = uniform_u32(2u * h_k * d_k + vdim);
                    G_CPTR(Hix2Hi2V5Desc) dqkv = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->gdn_qkv_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dz = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->gdn_z_descs_va);
                    const bool rot_qkv = (dqkv->rot_out > 1u);
                    const bool rot_z = (dz->rot_out > 1u);
                    if (rot_qkv || rot_z) {
                        if (rot_qkv) qwen4_v5_unrot128(st->gdn_qkv_va, c_gdn, dqkv->row_off, false, global_wave, total_waves, lane);
                        if (rot_z) qwen4_v5_unrot128(st->gdn_z_va, vdim, dz->row_off, false, global_wave, total_waves, lane);
                        mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    }

                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(st->gdn_qkv_va);
                    G_CPTR(uint16_t) cw_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_conv1d_va);
                    G_PTR(uint16_t) st_base = reinterpret_cast<G_PTR(uint16_t)>(sls->gdn_conv_state_va);
                    const bool cw_aligned = ((lay->gdn_conv1d_va & 7ull) == 0ull);
                    for (uint32_t c = cta * kMegaThreads + tid; c < c_gdn; c += g_stride) {
                        G_CPTR(uint16_t) cw = cw_base + static_cast<uint64_t>(c) * 4u;
                        G_PTR(uint16_t) cst = st_base + static_cast<uint64_t>(c) * 3u;
                        const uint16_t h0 = cst[0];
                        const uint16_t h1 = cst[1];
                        const uint16_t h2 = cst[2];
                        const uint16_t xb = qkv[c];
                        uint16_t w0, w1, w2, w3;
                        if (cw_aligned) {
                            const uint2 cw2 = *reinterpret_cast<G_CPTR(uint2)>(cw);
                            w0 = static_cast<uint16_t>(cw2.x & 0xFFFFu);
                            w1 = static_cast<uint16_t>(cw2.x >> 16);
                            w2 = static_cast<uint16_t>(cw2.y & 0xFFFFu);
                            w3 = static_cast<uint16_t>(cw2.y >> 16);
                        } else {
                            w0 = cw[0];
                            w1 = cw[1];
                            w2 = cw[2];
                            w3 = cw[3];
                        }
                        const float y = hix2_h_bits2f(w0) * hix2_h_bits2f(h0) +
                                        hix2_h_bits2f(w1) * hix2_h_bits2f(h1) +
                                        hix2_h_bits2f(w2) * hix2_h_bits2f(h2) +
                                        hix2_h_bits2f(w3) * hix2_h_bits2f(xb);
                        cst[0] = h1;
                        cst[1] = h2;
                        cst[2] = xb;
                        qkv[c] = hix2_f2h_bits(y / (1.0f + expf(-y)));
                    }
                    mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                }

                // Wave G4a: 1-pass VGPR-resident gdn_recurrence (2 CTAs per head hv, 64 rows/CTA = 8 rows/wave)
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t h_k = uniform_u32(st->linear_num_key_heads);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);
                    const uint32_t total_halves = uniform_u32(h_v * 2u);
                    const uint32_t half = tid >> 7;
                    const uint32_t htid = tid & 127u;
                    const uint32_t hwave = htid >> 5;
                    const uint32_t hlane = htid & 31u;
                    const uint32_t k_off = uniform_u32(h_k * 128u);
                    const uint32_t v_off = uniform_u32(2u * k_off);
                    const uint32_t hv_per_hk = uniform_u32(h_v / h_k);
                    const float rms_eps = st->rms_eps;
                    const float q_scale = st->gdn_q_scale;

                    G_CPTR(uint16_t) __restrict__ qkv_row = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_qkv_va);
                    G_CPTR(uint16_t) __restrict__ a_base = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_a_va);
                    G_CPTR(uint16_t) __restrict__ b_base = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_b_va);
                    G_CPTR(float) __restrict__ a_log_p = reinterpret_cast<G_CPTR(float)>(lay->gdn_a_log_va);
                    G_CPTR(uint16_t) __restrict__ dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_dt_bias_va);
                    G_PTR(float) __restrict__ rec_base = reinterpret_cast<G_PTR(float)>(sls->gdn_rec_state_va);
                    G_PTR(float) __restrict__ y_raw_base = reinterpret_cast<G_PTR(float)>(st->gdn_y_raw_va);

                    for (uint32_t half_idx = cta; half_idx < total_halves; half_idx = uniform_u32(half_idx + mega_ctas)) {
                        const uint32_t hv = uniform_u32(half_idx >> 1);
                        const uint32_t half_hv = uniform_u32(half_idx & 1u);
                        const uint32_t hk = uniform_u32(hv / hv_per_hk);
                        const uint32_t half_off = uniform_u32(half_hv * 64u);

                        if (tid < 64u) {
                            smem.gdn_rec.s_v[tid] = hix2_h_bits2f(qkv_row[v_off + hv * 128u + half_off + tid]);
                        }
                        const uint32_t qk_off = (half == 0u) ? (hk * 128u + htid) : (k_off + hk * 128u + htid);
                        const float qk_val = hix2_h_bits2f(qkv_row[qk_off]);
                        const float sq_sum = hix2_wave_sum_f32(qk_val * qk_val);
                        if (hlane == 0u) {
                            smem.gdn_rec.s_red[half][hwave] = sq_sum;
                        }
                        if (htid == 0u) {
                            if (half == 0u) {
                                const float neg_exp_a_log = -expf(a_log_p[hv]);
                                const float x_dt = hix2_h_bits2f(a_base[hv]) + hix2_h_bits2f(dt_bias_p[hv]);
                                const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
                                smem.gdn_rec.s_decay = expf(neg_exp_a_log * sp);
                            } else {
                                smem.gdn_rec.s_beta = 1.0f / (1.0f + expf(-hix2_h_bits2f(b_base[hv])));
                            }
                        }
                        __syncthreads();

                        const float red_sum = smem.gdn_rec.s_red[half][0] + smem.gdn_rec.s_red[half][1] +
                                              smem.gdn_rec.s_red[half][2] + smem.gdn_rec.s_red[half][3];
                        if (half == 0u) {
                            const float inv_q = rsqrtf(red_sum + rms_eps) * q_scale;
                            smem.gdn_rec.s_q[htid] = qk_val * inv_q;
                        } else {
                            const float inv_k = rsqrtf(red_sum + rms_eps);
                            smem.gdn_rec.s_k[htid] = qk_val * inv_k;
                        }
                        __syncthreads();

                        const float decay = __builtin_bit_cast(float, uniform_u32(__builtin_bit_cast(uint32_t, smem.gdn_rec.s_decay)));
                        const float beta = __builtin_bit_cast(float, uniform_u32(__builtin_bit_cast(uint32_t, smem.gdn_rec.s_beta)));
                        const f32x4 k4 = *reinterpret_cast<const f32x4*>(&smem.gdn_rec.s_k[lane * 4u]);
                        const f32x4 q4 = *reinterpret_cast<const f32x4*>(&smem.gdn_rec.s_q[lane * 4u]);
                        G_PTR(float) __restrict__ y_row = y_raw_base + static_cast<uint64_t>(hv) * 128u + half_off + wave;
                        G_PTR(f32x4) __restrict__ state_w = reinterpret_cast<G_PTR(f32x4)>(
                            rec_base + (static_cast<uint64_t>(hv) * 128u + half_off + wave) * 128u) + lane;

                        auto finish_g4a_row = [&](G_PTR(f32x4) __restrict__ sp_j, f32x4 sr, float v_val, uint32_t j_off) {
                            const float v_pred = hix2_wave_sum_f32(sr[0] * k4[0] + sr[1] * k4[1] + sr[2] * k4[2] + sr[3] * k4[3]);
                            const float delta = beta * (v_val - v_pred);
                            sr += delta * k4;
                            *sp_j = sr;
                            const float yj = hix2_wave_sum_f32(sr[0] * q4[0] + sr[1] * q4[1] + sr[2] * q4[2] + sr[3] * q4[3]);
                            if (lane == 0u) y_row[j_off] = yj;
                        };
                        f32x4 cur0 = state_w[0];
                        f32x4 cur1 = state_w[8u * 32u];
                        #pragma nounroll
                        for (uint32_t r = 0u; r < 8u; r += 2u) {
                            f32x4 nxt0, nxt1;
                            if (r + 2u < 8u) {
                                nxt0 = state_w[(r + 2u) * 8u * 32u];
                                nxt1 = state_w[(r + 3u) * 8u * 32u];
                            }
                            const float va = smem.gdn_rec.s_v[r * 8u + wave];
                            const float vb = smem.gdn_rec.s_v[(r + 1u) * 8u + wave];
                            finish_g4a_row(state_w + r * 8u * 32u, cur0 * decay, va, r * 8u);
                            finish_g4a_row(state_w + (r + 1u) * 8u * 32u, cur1 * decay, vb, (r + 1u) * 8u);
                            if (r + 2u < 8u) {
                                cur0 = nxt0;
                                cur1 = nxt1;
                            }
                        }
                        if (half_idx + mega_ctas < total_halves) {
                            __syncthreads();
                        }
                    }
                    mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    mega_prof_mark<EnableProfile>(state_va, 4u, cta, tid);

                    // Wave G4b: gdn_norm_gate (+ 8-wave register-fused G5 FWHT on CTA 0 when h_v <= 32 && rot_in == 128)
                    G_CPTR(float) y_raw_c = reinterpret_cast<G_CPTR(float)>(st->gdn_y_raw_va);
                    G_CPTR(uint16_t) z_p = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_z_va);
                    G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_norm_va);
                    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(st->gdn_out_va);
                    const uint32_t gate_type = uniform_u32(st->output_gate_type);
                    G_CPTR(Hix2Hi2V5Desc) dgdn_out = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->gdn_out_descs_va);
                    const bool fuse_g4b_g5 = (h_v * 128u <= 4096u) &&
                                             (static_cast<uint32_t>(dgdn_out->rot_in) == 128u) &&
                                             (dgdn_out->k_cols == h_v * 128u) &&
                                             ((st->gdn_y_raw_va & 15ull) == 0ull) &&
                                             (((st->gdn_z_va | lay->gdn_norm_va) & 7ull) == 0ull);

                    if (fuse_g4b_g5) {
                        const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
                        const uint32_t wave = tid >> 5;
                        const uint32_t lane = tid & 31u;
                        const uint2 nw_u2 = *reinterpret_cast<G_CPTR(uint2)>(nw_p + lane * 4u);
                        const uint16_t* nw_h = reinterpret_cast<const uint16_t*>(&nw_u2);
                        float nw4[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) nw4[i] = hix2_h_bits2f(nw_h[i]);

                        G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(dgdn_out->inv_col_scale_va);
                        const uint32_t col_off = dgdn_out->col_off;
                        float am = 0.0f;
                        for (uint32_t hv = wave; hv < h_v; hv += 8u) {
                            const uint32_t hv_base = hv * 128u;
                            const uint32_t base_c = hv_base + lane * 4u;
                            const float4 y4 = *reinterpret_cast<G_CPTR(float4)>(y_raw_c + base_c);
                            smem.fwht.lds_tiles[hv_base + lane * 4u + 0u] = y4.x;
                            smem.fwht.lds_tiles[hv_base + lane * 4u + 1u] = y4.y;
                            smem.fwht.lds_tiles[hv_base + lane * 4u + 2u] = y4.z;
                            smem.fwht.lds_tiles[hv_base + lane * 4u + 3u] = y4.w;
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            const float q0 = smem.fwht.lds_tiles[hv_base + lane];
                            const float q1 = smem.fwht.lds_tiles[hv_base + 32u + lane];
                            const float q2 = smem.fwht.lds_tiles[hv_base + 64u + lane];
                            const float q3 = smem.fwht.lds_tiles[hv_base + 96u + lane];
                            const float s0 = hix2_wave_sum_f32(q0 * q0);
                            const float s1 = hix2_wave_sum_f32(q1 * q1);
                            const float s2 = hix2_wave_sum_f32(q2 * q2);
                            const float s3 = hix2_wave_sum_f32(q3 * q3);
                            const float sq = s0 + s1 + s2 + s3;
                            const float inv_rms_y = rsqrtf(sq / 128.0f + st->rms_eps);
                            const uint2 z_u2 = *reinterpret_cast<G_CPTR(uint2)>(z_p + base_c);
                            const uint16_t* z_h = reinterpret_cast<const uint16_t*>(&z_u2);
                            const float y_arr[4] = { y4.x, y4.y, y4.z, y4.w };
                            float tmp[4];
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint16_t out_h = hix2_qwen4_gdn_norm_gate_elem(
                                    y_arr[i], inv_rms_y, nw4[i], hix2_h_bits2f(z_h[i]), gate_type);
                                float v = hix2_h_bits2f(out_h);
                                const uint32_t c = base_c + static_cast<uint32_t>(i);
                                if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
                                tmp[i] = v * hix2_rademacher_sign(HIX2_SEED_COL, col_off + c);
                            }
                            hix2_fwht128_wave32_regs(tmp, lane);
                            *reinterpret_cast<float4*>(smem.fwht.lds_tiles + base_c) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
                        }
                        am = hix2_wave_max_f32(am);
                        if (lane == 0u) smem.fwht.s_am[wave] = am;
                        __syncthreads();

                        float tok_am = smem.fwht.s_am[0];
                        #pragma unroll
                        for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, smem.fwht.s_am[i]);
                        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

                        for (uint32_t hv = wave; hv < h_v; hv += 8u) {
                            const uint32_t base_c = hv * 128u + lane * 4u;
                            const float4 v = *reinterpret_cast<const float4*>(smem.fwht.lds_tiles + base_c);
                            smem.fwht.s_xi8[hv * 32u + lane] = static_cast<int32_t>(hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv));
                        }
                        __syncthreads();
                        attn_x_sc = tok_am * (1.0f / 127.0f);

                        // Wave G5: local LDS quantized activation -> gdn_out (zero G4b->G5 barrier)
                        attn_out_desc_va = lay->gdn_out_descs_va;
                        run_lds_attn_proj = true;
                    } else {
                        const float nw = hix2_h_bits2f(nw_p[htid]);
                        for (uint32_t base = cta * 2u; base < h_v; base += mega_ctas * 2u) {
                            const uint32_t hv = base + half;
                            const bool active = (hv < h_v);
                            const uint64_t elem_off = static_cast<uint64_t>(hv) * 128u + htid;
                            const float yv = active ? y_raw_c[elem_off] : 0.0f;
                            const float inv_rms_y = rsqrtf(block_sum_128_half(yv * yv, half, hwave, hlane, smem.gdn_rec.s_red[half]) / 128.0f + st->rms_eps);
                            if (active) {
                                const float zv = hix2_h_bits2f(z_p[elem_off]);
                                out_p[elem_off] = hix2_qwen4_gdn_norm_gate_elem(yv, inv_rms_y, nw, zv, gate_type);
                            }
                        }
                        mega_grid_sync<true, false>(state_va, &s_loop.step_gen);

                        // Wave G5: gdn_out -> sub_out (or int32 Split-K in logits_va)
                        attn_out_desc_va = lay->gdn_out_descs_va;
                        attn_grid_sk = qwen4_v5_dense_1_or_grid_sk(
                            state_va, &s_loop.step_gen,
                            st_l->gdn_out_va, lay->gdn_out_descs_va, st_l->sub_out_va, st_l->hidden_size,
                            smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles, false);
                        attn_x_sc = (attn_grid_sk > 1u) ? hix2_load_f32_glc(reinterpret_cast<G_CPTR(float)>(st_l->x_sc_va)) : 0.0f;
                        mega_prof_mark<EnableProfile>(state_va, 5u, cta, tid);
                    }
                }
            } else {
                // QSA Attention
                // Wave Q1: deduped FWHT quant(s) + idx_qk dense GEMV
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const bool k_match_q = v5_quant_matches(lay->qsa_q_descs_va, lay->qsa_k_descs_va);
                    const bool v_match_q = v5_quant_matches(lay->qsa_q_descs_va, lay->qsa_v_descs_va);
                    const bool v_match_k = (!k_match_q) && v5_quant_matches(lay->qsa_k_descs_va, lay->qsa_v_descs_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t H = uniform_u32(st->hidden_size);
                    const uint32_t idx_rows = uniform_u32((st->indexer_n_heads + 1u) * st->indexer_head_dim);
                    const uint32_t n_fwht = 1u + (k_match_q ? 0u : 1u) + ((!v_match_q && !v_match_k) ? 1u : 0u);

                    uint32_t task = 0u;
                    if (cta == 0u) {
                        qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->qsa_q_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                    }
                    ++task;
                    if (!k_match_q) {
                        if (mega_ctas > task) {
                            if (cta == task) qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->qsa_k_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else if (cta == 0u) {
                            __syncthreads();
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->qsa_k_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        }
                        ++task;
                    }
                    if (!v_match_q && !v_match_k) {
                        if (mega_ctas > task) {
                            if (cta == task) qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->qsa_v_descs_va, st->aux_x_i8_1_va, st->aux_x_sc_1_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else if (cta == 0u) {
                            __syncthreads();
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->qsa_v_descs_va, st->aux_x_i8_1_va, st->aux_x_sc_1_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        }
                    }

                    if (mega_ctas > n_fwht) {
                        if (cta >= n_fwht) {
                            const uint32_t n_v4 = uniform_u32(H >> 3);
                            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                            for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                            __syncthreads();
                            const uint32_t g_w = uniform_u32((cta - n_fwht) * kMegaWaves + wave);
                            const uint32_t g_tw = uniform_u32((mega_ctas - n_fwht) * kMegaWaves);
                            dense_gemv_f16_lds(smem.gemv.xs4, lay->qsa_idx_qk_va, st->qsa_idx_qk_va, idx_rows, H, g_w, g_tw, lane);
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    } else {
                        mega_grid_sync(state_va, &s_loop.step_gen);
                        const uint32_t n_v4 = uniform_u32(H >> 3);
                        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                        for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                        __syncthreads();
                        dense_gemv_f16_lds(smem.gemv.xs4, lay->qsa_idx_qk_va, st->qsa_idx_qk_va, idx_rows, H, global_wave, total_waves, lane);
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    }
                }

                // Wave Q2: Q, K, V V5 GEMVs
                {
                    Q4_PHASE_CTA_TID;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t D = uniform_u32(st->head_dim);
                    const uint32_t q_rows = uniform_u32(h_q * 2u * D);
                    const uint32_t kv_rows = uniform_u32(h_kv * D);
                    const uint32_t gr_q = uniform_u32((q_rows + 63u) >> 6);
                    const uint32_t gr_k = uniform_u32((kv_rows + 63u) >> 6);
                    const uint32_t gr_tot = uniform_u32(gr_q + gr_k + gr_k);
                    const bool k_match_q = v5_quant_matches(lay->qsa_q_descs_va, lay->qsa_k_descs_va);
                    const bool v_match_q = v5_quant_matches(lay->qsa_q_descs_va, lay->qsa_v_descs_va);
                    const bool v_match_k = (!k_match_q) && v5_quant_matches(lay->qsa_k_descs_va, lay->qsa_v_descs_va);
                    const uint64_t k_i8_va = k_match_q ? st->x_i8_va : st->aux_x_i8_0_va;
                    const uint64_t k_sc_va = k_match_q ? st->x_sc_va : st->aux_x_sc_0_va;
                    const uint64_t v_i8_va = v_match_q ? st->x_i8_va : (v_match_k ? st->aux_x_i8_0_va : st->aux_x_i8_1_va);
                    const uint64_t v_sc_va = v_match_q ? st->x_sc_va : (v_match_k ? st->aux_x_sc_0_va : st->aux_x_sc_1_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);

#if defined(HIX2_RDNA2)
                    qwen4_v5_gemv_sk_dispatch<1u>(gr_tot, cta, mega_ctas, tid, smem.sk.s_red,
#else
                    qwen4_v5_gemv_sk_dispatch<2u>(gr_tot, cta, mega_ctas, tid, smem.sk.s_red,
#endif
                        [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                            uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                            if (gi < gr_q) {
                                x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                                desc_va = lay->qsa_q_descs_va; out_va = st->qsa_q_gate_va;
                                g = gi;
                            } else if (gi < gr_q + gr_k) {
                                x_i8_va = k_i8_va; x_sc_va = k_sc_va;
                                desc_va = lay->qsa_k_descs_va; out_va = st->qsa_k_va;
                                g = gi - gr_q;
                            } else {
                                x_i8_va = v_i8_va; x_sc_va = v_sc_va;
                                desc_va = lay->qsa_v_descs_va; out_va = st->qsa_v_va;
                                g = gi - gr_q - gr_k;
                            }
                            m_base = 0u; out_off = 0ull;
                        });
                    mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    mega_prof_mark<EnableProfile>(state_va, 6u, cta, tid);
                }

                // Wave Q3a: optional Q/K/V unrot + qsa_idx_prep
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t D = uniform_u32(st->head_dim);
                    G_CPTR(Hix2Hi2V5Desc) dq = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_q_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dk = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_k_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dv = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_v_descs_va);
                    if (dq->rot_out > 1u) qwen4_v5_unrot128(st->qsa_q_gate_va, h_q * 2u * D, dq->row_off, false, global_wave, total_waves, lane);
                    if (dk->rot_out > 1u) qwen4_v5_unrot128(st->qsa_k_va, h_kv * D, dk->row_off, false, global_wave, total_waves, lane);
                    if (dv->rot_out > 1u) qwen4_v5_unrot128(st->qsa_v_va, h_kv * D, dv->row_off, false, global_wave, total_waves, lane);

                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t i_h = uniform_u32(st->indexer_n_heads);
                    const uint32_t R = uniform_u32(st->indexer_compress_ratio);
                    const uint32_t pos = uniform_u32(s_loop.pos);
                    const uint32_t rot_dim = uniform_u32(st->rotary_dim);
                    const float rope_theta = st->rope_theta;
                    const float eps = st->rms_eps;
                    const uint32_t half = tid >> 7;
                    const uint32_t htid = tid & 127u;
                    const uint32_t hwave = htid >> 5;
                    const uint32_t hlane = htid & 31u;
                    const bool do_k = ((pos % R) == (R - 1u));
                    const uint32_t n_idx = uniform_u32(i_h + 1u);

                    const uint32_t half_r = rot_dim >> 1;
                    const bool a0 = (htid < half_r) || (htid >= rot_dim);
                    const bool a1 = (htid < half_r);
                    const uint32_t idx0 = htid;
                    const uint32_t idx1 = htid + half_r;

                    for (uint32_t base = cta * 2u; base < n_idx; base += mega_ctas * 2u) {
                        const uint32_t by = base + half;
                        const bool active = (by < n_idx);
                        const bool is_k = (by == i_h);
                        const bool work_on = active && (!is_k || do_k);
                        float x0 = 0.0f, x1 = 0.0f;
                        uint16_t nw0 = 0u, nw1 = 0u;
                        if (work_on) {
                            if (!is_k) {
                                G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(by) * 128u;
                                G_CPTR(uint16_t) q_ln = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_idx_q_ln_va);
                                if (a0) { x0 = hix2_h_bits2f(q_ptr[idx0]); nw0 = q_ln[idx0]; }
                                if (a1) { x1 = hix2_h_bits2f(q_ptr[idx1]); nw1 = q_ln[idx1]; }
                            } else {
                                const uint32_t blk_start_pos = (pos / R) * R;
                                G_CPTR(uint16_t) qk_k = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(i_h) * 128u;
                                G_CPTR(uint16_t) ring_base = reinterpret_cast<G_CPTR(uint16_t)>(sls->qsa_idx_k_ring_va);
                                float mean0 = 0.0f, mean1 = 0.0f;
                                for (uint32_t u = 0u; u < R; ++u) {
                                    const uint32_t pu = blk_start_pos + u;
                                    G_CPTR(uint16_t) src = (pu >= pos) ? qk_k : (ring_base + static_cast<uint64_t>(u) * 128u);
                                    if (a0) mean0 += hix2_h_bits2f(src[idx0]);
                                    if (a1) mean1 += hix2_h_bits2f(src[idx1]);
                                }
                                if (a0) x0 = hix2_round_f16_f(mean0 / static_cast<float>(R));
                                if (a1) x1 = hix2_round_f16_f(mean1 / static_cast<float>(R));
                                G_CPTR(uint16_t) k_ln = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_idx_k_ln_va);
                                if (a0) nw0 = k_ln[idx0];
                                if (a1) nw1 = k_ln[idx1];
                            }
                        }
                        const float inv_rms = rsqrtf(block_sum_128_half(x0 * x0 + x1 * x1, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 128.0f + eps);
                        if (work_on) {
                            float r0 = a0 ? hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw0))) : 0.0f;
                            float r1 = a1 ? hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw1))) : 0.0f;
                            const uint32_t base_pos = is_k ? ((pos / R) * R) : pos;
                            const uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(base_pos) + s_loop.rope_delta);
                            apply_partial_neox_rope_128(htid, rope_pos, rot_dim, rope_theta, r0, r1);
                            if (!is_k) {
                                G_PTR(uint16_t) out_q = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_idx_q_va) + static_cast<uint64_t>(by) * 128u;
                                if (a0) out_q[idx0] = hix2_f2h_bits(r0);
                                if (a1) out_q[idx1] = hix2_f2h_bits(r1);
                            } else {
                                const uint32_t blk = pos / R;
                                G_PTR(uint16_t) out_k = reinterpret_cast<G_PTR(uint16_t)>(sls->qsa_idx_k_comp_va) + static_cast<uint64_t>(blk) * 128u;
                                if (a0) out_k[idx0] = hix2_f2h_bits(r0);
                                if (a1) out_k[idx1] = hix2_f2h_bits(r1);
                            }
                        }
                    }
                    mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                }

                // Wave Q3b: qsa_idx_ring_commit + qsa_prep + optional qsa_idx_topk
                {
                    Q4_PHASE_CTA_TID;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t pos = uniform_u32(s_loop.pos);
                    const uint32_t R = uniform_u32(st->indexer_compress_ratio);
                    const uint32_t i_h = uniform_u32(st->indexer_n_heads);
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t rot_dim = uniform_u32(st->rotary_dim);
                    const uint32_t blk_sz = uniform_u32(st->block_size);
                    const float rope_theta = st->rope_theta;
                    const float eps = st->rms_eps;
                    const bool do_sparse = (uniform_u32(s_loop.use_sparse) != 0u);

                    auto run_ring_commit = [&]() {
                        if (tid < 128u) {
                            const uint32_t pos_end = pos + 1u;
                            const uint32_t tail_start = (pos_end / R) * R;
                            if (pos >= tail_start && pos < pos_end) {
                                G_CPTR(uint16_t) qk_k = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(i_h) * 128u;
                                G_PTR(uint16_t) ring_base = reinterpret_cast<G_PTR(uint16_t)>(sls->qsa_idx_k_ring_va);
                                ring_base[static_cast<uint64_t>(pos % R) * 128u + tid] = qk_k[tid];
                            }
                        }
                    };

                    auto run_qsa_prep = [&](uint32_t c_off, uint32_t c_stride) {
                        const uint32_t half = tid >> 7;
                        const uint32_t htid = tid & 127u;
                        const uint32_t hwave = htid >> 5;
                        const uint32_t hlane = htid & 31u;
                        const uint32_t half_r = rot_dim >> 1;
                        const uint32_t idx0 = (htid < half_r) ? htid : (half_r + htid);
                        const uint32_t idx1 = (htid < half_r) ? (htid + half_r) : (128u + htid);
                        const uint32_t n_heads_tot = uniform_u32(h_q + h_kv);
                        const uint64_t pool_stride = static_cast<uint64_t>(h_kv) * blk_sz * 256u;

                        for (uint32_t base = c_off * 2u; base < n_heads_tot; base += c_stride * 2u) {
                            const uint32_t by = base + half;
                            const bool active = (by < n_heads_tot);
                            const bool is_q = (by < h_q);
                            float x0 = 0.0f, x1 = 0.0f;
                            uint16_t nw0 = 0u, nw1 = 0u;
                            if (active) {
                                if (is_q) {
                                    const uint32_t h = by;
                                    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_q_gate_va) + static_cast<uint64_t>(h) * 512u;
                                    G_CPTR(uint16_t) g_ptr = q_ptr + 256u;
                                    G_PTR(uint16_t) g_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_gate_va) + static_cast<uint64_t>(h) * 256u;
                                    g_out[htid] = g_ptr[htid];
                                    g_out[htid + 128u] = g_ptr[htid + 128u];
                                    x0 = hix2_h_bits2f(q_ptr[idx0]);
                                    x1 = hix2_h_bits2f(q_ptr[idx1]);
                                    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_q_norm_va);
                                    nw0 = nw[idx0];
                                    nw1 = nw[idx1];
                                } else {
                                    const uint32_t kh = by - h_q;
                                    G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_k_va) + static_cast<uint64_t>(kh) * 256u;
                                    x0 = hix2_h_bits2f(k_ptr[idx0]);
                                    x1 = hix2_h_bits2f(k_ptr[idx1]);
                                    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_k_norm_va);
                                    nw0 = nw[idx0];
                                    nw1 = nw[idx1];
                                }
                            }
                            const float inv_rms = rsqrtf(block_sum_128_half(x0 * x0 + x1 * x1, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 256.0f + eps);
                            if (active) {
                                float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw0)));
                                float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw1)));
                                const uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(pos) + s_loop.rope_delta);
                                apply_partial_neox_rope_128(htid, rope_pos, rot_dim, rope_theta, r0, r1);
                                if (is_q) {
                                    const uint32_t h = by;
                                    G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_q_va) + static_cast<uint64_t>(h) * 256u;
                                    q_out[idx0] = hix2_f2h_bits(r0);
                                    q_out[idx1] = hix2_f2h_bits(r1);
                                } else {
                                    const uint32_t kh = by - h_q;
                                    G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_v_va) + static_cast<uint64_t>(kh) * 256u;
                                    const uint32_t blk = reinterpret_cast<G_CPTR(uint32_t)>(sls->qsa_block_table_va)[pos / blk_sz];
                                    const uint32_t slot = pos % blk_sz;
                                    const uint64_t pool_recs = static_cast<uint64_t>(h_kv) * blk_sz;
                                    if (uniform_u32(s_loop.kv_mode) == HIX2_KV_MODE_FP16) {
                                        const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                                                 (static_cast<uint64_t>(kh) * blk_sz + slot) * 256u;
                                        G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(lay->qsa_kv_pool_va) + dst_off;
                                        G_PTR(uint16_t) v_dst = k_dst + pool_stride;
                                        k_dst[idx0] = hix2_f2h_bits(r0);
                                        k_dst[idx1] = hix2_f2h_bits(r1);
                                        v_dst[htid] = v_ptr[htid];
                                        v_dst[htid + 128u] = v_ptr[htid + 128u];
                                    } else {
                                        constexpr uint64_t rec_bytes = 288ull;
                                        const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs +
                                                                   static_cast<uint64_t>(kh) * blk_sz + slot;
                                        G_PTR(uint8_t) k_rec = reinterpret_cast<G_PTR(uint8_t)>(lay->qsa_kv_pool_va) + k_rec_idx * rec_bytes;
                                        G_PTR(uint8_t) v_rec = k_rec + pool_recs * rec_bytes;
                                        hix2_kv_quant_group32_write(r0, idx0 >> 5, idx0 & 31u, 256u, k_rec);
                                        hix2_kv_quant_group32_write(r1, idx1 >> 5, idx1 & 31u, 256u, k_rec);
                                        const float v0 = hix2_h_bits2f(v_ptr[htid]);
                                        const float v1 = hix2_h_bits2f(v_ptr[htid + 128u]);
                                        hix2_kv_quant_group32_write(v0, hwave, hlane, 256u, v_rec);
                                        hix2_kv_quant_group32_write(v1, hwave + 4u, hlane, 256u, v_rec);
                                    }
                                }
                            }
                        }
                    };

                    const uint32_t n_vis = (pos + 1u) / R;
                    if (do_sparse && n_vis > st->max_sel_blocks && i_h <= 4u && mega_ctas > 1u) {
                        const uint32_t total_q4 = i_h * 16u;
                        G_CPTR(uint4) q4_src = reinterpret_cast<G_CPTR(uint4)>(st->qsa_idx_q_va);
                        for (uint32_t idx = tid; idx < total_q4; idx += kMegaThreads) {
                            smem.topk.s_q[idx] = q4_src[idx];
                        }
                        __syncthreads();

                        const uint32_t sub = tid >> 4;
                        const uint32_t slane = tid & 15u;
                        G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(sls->qsa_idx_k_comp_va);
                        G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(st->qsa_scores_va);
                        for (uint32_t b = cta * 16u + sub; b < n_vis; b += mega_ctas * 16u) {
                            const uint4 kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u)[slane];
                            float sum_relu = 0.0f;
                            for (uint32_t h = 0u; h < i_h; ++h) {
                                const uint4 qv = smem.topk.s_q[h * 16u + slane];
                                float dot = hix2_dot2_u32(qv.x, kv.x, 0.0f);
                                dot = hix2_dot2_u32(qv.y, kv.y, dot);
                                dot = hix2_dot2_u32(qv.z, kv.z, dot);
                                dot = hix2_dot2_u32(qv.w, kv.w, dot);
                                dot += hix2_shfl_xor_f32<8>(dot);
                                dot += hix2_shfl_xor_f32<4>(dot);
                                dot += hix2_shfl_xor_f32<2>(dot);
                                dot += hix2_shfl_xor_f32<1>(dot);
                                if (dot > 0.0f) sum_relu += dot;
                            }
                            if (slane == 0u) {
                                scores_u32[b] = nonneg_f32_to_u32(sum_relu * st->qsa_idx_scale);
                            }
                        }
                        mega_grid_sync<true, false>(state_va, &s_loop.step_gen);

                        if (cta == 0u) {
                            qwen4_qsa_idx_topk_select_cta0(
                                st->qsa_scores_va, st->qsa_sel_blocks_va, st->qsa_sel_counts_va,
                                n_vis, st->max_sel_blocks,
                                smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                        } else {
                            if (cta == 1u) run_ring_commit();
                            run_qsa_prep(cta - 1u, mega_ctas - 1u);
                        }
                    } else if (do_sparse && mega_ctas > 1u) {
                        if (cta == 0u) {
                            qwen4_qsa_idx_topk_cta0(
                                st->qsa_idx_q_va, sls->qsa_idx_k_comp_va, st->qsa_scores_va,
                                st->qsa_sel_blocks_va, st->qsa_sel_counts_va,
                                pos, i_h, R, st->max_sel_blocks, st->qsa_idx_scale,
                                smem.topk.s_q, smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                        } else {
                            if (cta == 1u) run_ring_commit();
                            run_qsa_prep(cta - 1u, mega_ctas - 1u);
                        }
                    } else {
                        if (cta == 0u) run_ring_commit();
                        run_qsa_prep(cta, mega_ctas);
                        if (do_sparse && cta == 0u) {
                            __syncthreads();
                            qwen4_qsa_idx_topk_cta0(
                                st->qsa_idx_q_va, sls->qsa_idx_k_comp_va, st->qsa_scores_va,
                                st->qsa_sel_blocks_va, st->qsa_sel_counts_va,
                                pos, i_h, R, st->max_sel_blocks, st->qsa_idx_scale,
                                smem.topk.s_q, smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Wave Q4: QSA Attention (Wave32 barrier-free per Q head, split-KV when span >= 128)
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t pos = uniform_u32(s_loop.pos);
                    const uint32_t seq_len_total = pos + 1u;
                    const uint32_t use_sparse = uniform_u32(s_loop.use_sparse);
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t blk_sz = uniform_u32(st->block_size);
                    const uint32_t R = uniform_u32(st->indexer_compress_ratio);
                    const float attn_scale = st->qsa_attn_scale;
                    const uint32_t gqa_ratio = h_q / h_kv;
                    const uint64_t pool_recs = static_cast<uint64_t>(h_kv) * blk_sz;
                    const bool blk16 = (blk_sz == 16u);
                    constexpr float kLog2E = 1.4426950408889634f;
                    constexpr float kLn2 = 0.6931471805599453f;

                    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(sls->qsa_block_table_va);
                    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(lay->qsa_kv_pool_va);
                    G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_blocks_va);

                    const uint32_t span = (use_sparse != 0u) ? ((seq_len_total < st->indexer_budget) ? seq_len_total : st->indexer_budget) : seq_len_total;
                    const uint32_t n_sel = (use_sparse != 0u) ? uniform_u32(reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_counts_va)[0]) : 0u;
                    const uint32_t sel_items = n_sel * R;
                    const uint32_t tail_start = ((pos + 1u) / R) * R;
                    const uint32_t tail_len = (seq_len_total > tail_start) ? (seq_len_total - tail_start) : 0u;
                    const uint32_t total_items = (use_sparse != 0u) ? (sel_items + tail_len) : seq_len_total;
                    const bool is_sp = (use_sparse != 0u);

                    auto run_qsa_wave = [&](auto fp16_tag) {
                        constexpr bool IsFp16 = decltype(fp16_tag)::value;
                        if (span >= 128u) {
                            const uint32_t n_splits = (span / 64u < 2u) ? 2u : ((span / 64u > 32u) ? 32u : (span / 64u));
                            const uint32_t total_work = uniform_u32(h_q * n_splits);
                            const uint32_t chunk = (total_items + n_splits - 1u) / n_splits;

                            for (uint32_t wid = global_wave; wid < total_work; wid += total_waves) {
                                // Group GQA heads of the same KV head on adjacent waves within a CTA.
                                const uint32_t sp = wid / h_q;
                                const uint32_t h = wid - sp * h_q;
                                const uint32_t kh = h / gqa_ratio;
                                const uint32_t start = sp * chunk;
                                const uint32_t end = (start + chunk < total_items) ? (start + chunk) : total_items;

                                const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_q_va + static_cast<uint64_t>(h) * 512u)[lane];
                                float m_i_log2 = -1.0e30f;
                                float l_i = 0.0f;
                                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                                uint32_t si = (is_sp && start < sel_items) ? (start / R) : 0u;
                                uint32_t u = (is_sp && start < sel_items) ? (start - si * R) : 0u;
                                uint32_t cur_sb_base = (is_sp && start < sel_items) ? (sb[si] * R) : 0u;
                                for (uint32_t idx = start; idx < end; ++idx) {
                                    uint32_t kp;
                                    if (!is_sp) {
                                        kp = idx;
                                    } else if (idx < sel_items) {
                                        kp = cur_sb_base + u;
                                        if (++u == R) {
                                            u = 0u;
                                            ++si;
                                            if (idx + 1u < end && idx + 1u < sel_items) cur_sb_base = sb[si] * R;
                                        }
                                        if (kp > pos || kp >= seq_len_total) continue;
                                    } else {
                                        kp = tail_start + (idx - sel_items);
                                    }
                                    hix2_qwen4_qsa_attend_pos_w32<!IsFp16>(
                                        kp, kh, static_cast<int>(lane), blk_sz, blk16, IsFp16, attn_scale, q4,
                                        pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc);
                                }

                                const uint64_t hs_idx = static_cast<uint64_t>(h) * n_splits + sp;
                                if (lane == 0u) {
                                    G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(st->qsa_split_ml_va) + hs_idx * 2u;
                                    ml[0] = (l_i > 0.0f) ? (m_i_log2 * kLn2) : -1.0e30f;
                                    ml[1] = l_i;
                                }
                                G_PTR(f32x4) pacc4 = reinterpret_cast<G_PTR(f32x4)>(st->qsa_split_acc_va + (hs_idx * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
                                pacc4[0] = f32x4{acc[0], acc[1], acc[2], acc[3]};
                                pacc4[1] = f32x4{acc[4], acc[5], acc[6], acc[7]};
                            }
                            mega_grid_sync<true, false>(state_va, &s_loop.step_gen);

                            // Reduce splits across h_q (1 Wave32 per head)
                            for (uint32_t h = global_wave; h < h_q; h += total_waves) {
                                const uint64_t base_hs = static_cast<uint64_t>(h) * n_splits;
                                G_CPTR(float) ml_base = reinterpret_cast<G_CPTR(float)>(st->qsa_split_ml_va) + base_hs * 2u;

                                float g_m = -1.0e30f;
                                for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                                    const float m_s = ml_base[sp * 2u];
                                    const float l_s = ml_base[sp * 2u + 1u];
                                    if (l_s > 0.0f && m_s > g_m) g_m = m_s;
                                }
                                float tot_l = 0.0f;
                                float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                                for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                                    const float m_s = ml_base[sp * 2u];
                                    const float l_s = ml_base[sp * 2u + 1u];
                                    if (l_s > 0.0f) {
                                        const float w = hw_exp2_f32((m_s - g_m) * kLog2E);
                                        tot_l += w * l_s;
                                        G_CPTR(f32x4) pa4 = reinterpret_cast<G_CPTR(f32x4)>(
                                            st->qsa_split_acc_va + ((base_hs + sp) * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
                                        const f32x4 v0 = pa4[0];
                                        const f32x4 v1 = pa4[1];
                                        a[0] += w * v0[0]; a[1] += w * v0[1]; a[2] += w * v0[2]; a[3] += w * v0[3];
                                        a[4] += w * v1[0]; a[5] += w * v1[1]; a[6] += w * v1[2]; a[7] += w * v1[3];
                                    }
                                }
                                const float inv_l = (tot_l > 0.0f) ? __builtin_amdgcn_rcpf(tot_l) : 0.0f;
                                hix2_qwen4_qsa_gate_store_w32(
                                    st->qsa_gate_va, st->qsa_attn_out_va, static_cast<uint64_t>(h) * 256ull,
                                    static_cast<int>(lane), inv_l, a);
                            }
                        } else {
                            const uint32_t init_sb_base = (is_sp && sel_items > 0u) ? (sb[0] * R) : 0u;
                            for (uint32_t h = global_wave; h < h_q; h += total_waves) {
                                const uint32_t kh = h / gqa_ratio;
                                const uint64_t q_off = static_cast<uint64_t>(h) * 512ull;
                                const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_q_va + q_off)[lane];
                                float m_i_log2 = -1.0e30f;
                                float l_i = 0.0f;
                                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                                uint32_t si = 0u;
                                uint32_t u = 0u;
                                uint32_t cur_sb_base = init_sb_base;
                                for (uint32_t idx = 0u; idx < total_items; ++idx) {
                                    uint32_t kp;
                                    if (!is_sp) {
                                        kp = idx;
                                    } else if (idx < sel_items) {
                                        kp = cur_sb_base + u;
                                        if (++u == R) {
                                            u = 0u;
                                            ++si;
                                            if (idx + 1u < sel_items) cur_sb_base = sb[si] * R;
                                        }
                                        if (kp > pos || kp >= seq_len_total) continue;
                                    } else {
                                        kp = tail_start + (idx - sel_items);
                                    }
                                    hix2_qwen4_qsa_attend_pos_w32<!IsFp16>(
                                        kp, kh, static_cast<int>(lane), blk_sz, blk16, IsFp16, attn_scale, q4,
                                        pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc);
                                }

                                const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
                                hix2_qwen4_qsa_gate_store_w32(
                                    st->qsa_gate_va, st->qsa_attn_out_va, static_cast<uint64_t>(h) * 256ull,
                                    static_cast<int>(lane), inv_l, acc);
                            }
                        }
                    };
                    if (uniform_u32(s_loop.kv_mode) == HIX2_KV_MODE_FP16) {
                        run_qsa_wave(Hix2BoolTag<true>{});
                    } else {
                        run_qsa_wave(Hix2BoolTag<false>{});
                    }
                    mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    mega_prof_mark<EnableProfile>(state_va, 7u, cta, tid);
                }

                // Wave Q5: qsa_attn_out -> sub_out (or int32 Split-K in logits_va)
                attn_out_desc_va = lay->qsa_o_descs_va;
                {
                    G_CPTR(Hix2Hi2V5Desc) dqo = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_o_descs_va);
                    const bool fuse_q5_lds = (static_cast<uint32_t>(dqo->rot_in) == 128u) &&
                                             (dqo->k_cols <= 4096u) &&
                                             ((st_l->qsa_attn_out_va & 7ull) == 0ull);
                    if (fuse_q5_lds) {
                        attn_x_sc = qwen4_v5_fwht_quant_to_lds(
                            st_l->qsa_attn_out_va, lay->qsa_o_descs_va,
                            smem.fwht.lds_tiles, smem.fwht.s_am, smem.fwht.s_xi8);
                        run_lds_attn_proj = true;
                    } else {
                        attn_grid_sk = qwen4_v5_dense_1_or_grid_sk(
                            state_va, &s_loop.step_gen,
                            st_l->qsa_attn_out_va, lay->qsa_o_descs_va, st_l->sub_out_va, st_l->hidden_size,
                            smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles, false);
                        attn_x_sc = (attn_grid_sk > 1u) ? hix2_load_f32_glc(reinterpret_cast<G_CPTR(float)>(st_l->x_sc_va)) : 0.0f;
                        mega_prof_mark<EnableProfile>(state_va, 8u, s_loop.cta, static_cast<uint32_t>(threadIdx.x));
                    }
                }
            }
            if (run_lds_attn_proj) {
                attn_grid_sk = qwen4_v5_dense_1_or_grid_sk_lds(
                    state_va, &s_loop.step_gen,
                    smem.fwht.s_xi8, attn_x_sc, attn_out_desc_va, st_l->sub_out_va, st_l->hidden_size);
                mega_prof_mark<EnableProfile>(state_va, is_gdn ? 5u : 8u, s_loop.cta, static_cast<uint32_t>(threadIdx.x));
            }

            // 2d. Attention HC combine fused with mlp_hc_norm: s_io += alpha * sub_out, s_hat = rms_norm(s_io) * (1 + mlp_hc_norm)
            {
                Q4_PHASE_CTA_TID;
                G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                const uint32_t H = uniform_u32(st->hidden_size);
                const uint32_t HC = uniform_u32(st->hc_count);
                const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                const uint64_t attn_desc_va = uniform_u64(attn_out_desc_va);
                const uint32_t attn_s_grid = uniform_u32(attn_grid_sk);
                const float inv_hc = st->inv_hc;
                const float eps = st->rms_eps;
                G_CPTR(uint16_t) inj = reinterpret_cast<G_CPTR(uint16_t)>(st->hc_inj_va);
                G_CPTR(uint16_t) sub = reinterpret_cast<G_CPTR(uint16_t)>(st->sub_out_va);
                G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                G_CPTR(uint16_t) nw_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->mlp_hc_norm_va);
                G_PTR(uint16_t) s_hat_base = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va);
                G_CPTR(float) attn_rs = (attn_s_grid > 1u)
                    ? reinterpret_cast<G_CPTR(float)>(reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(attn_desc_va)->row_scale_va)
                    : nullptr;
                const float attn_xs = attn_x_sc;
                const bool can_v4 = (H <= 2048u) && ((H & 7u) == 0u) &&
                                    (((st->s_va | st->sub_out_va | lay->mlp_hc_norm_va | st->s_hat_va) & 15ull) == 0ull) &&
                                    (attn_s_grid <= 1u || (reinterpret_cast<uint64_t>(attn_rs) & 15ull) == 0ull);
                const uint32_t nv4 = H >> 3;
                const uint32_t hv4 = H >> 2;
                constexpr float kLog2E = 1.4426950408889634f;
                for (uint32_t c = cta; c < HC; c += mega_ctas) {
                    const float alpha = 2.0f / (1.0f + hw_exp2_f32(-(hix2_h_bits2f(inj[c]) * inv_hc) * kLog2E));
                    const uint64_t off = static_cast<uint64_t>(c) * H;
                    G_PTR(uint16_t) sc = s_io + off;
                    G_CPTR(uint16_t) nw = nw_base + off;
                    G_PTR(uint16_t) s_hat = s_hat_base + off;
                    if (can_v4) {
                        const bool active = tid < nv4;
                        uint32_t vw[4] = {0u, 0u, 0u, 0u};
                        uint4 w4 = make_uint4(0u, 0u, 0u, 0u);
                        float sq = 0.0f;
                        if (active) {
                            w4 = reinterpret_cast<G_CPTR(uint4)>(nw)[tid];
                            const uint4 s4 = reinterpret_cast<G_CPTR(uint4)>(sc)[tid];
                            const uint32_t sw[4] = { s4.x, s4.y, s4.z, s4.w };
                            uint32_t aw[4];
                            if (attn_s_grid > 1u) {
                                int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                                G_CPTR(uint4) p_base = reinterpret_cast<G_CPTR(uint4)>(st->logits_va);
                                for (uint32_t sp = 0u; sp < attn_s_grid; ++sp) {
                                    const uint4 p0 = p_base[static_cast<uint64_t>(sp) * hv4 + tid * 2u + 0u];
                                    const uint4 p1 = p_base[static_cast<uint64_t>(sp) * hv4 + tid * 2u + 1u];
                                    acc[0] += static_cast<int32_t>(p0.x); acc[1] += static_cast<int32_t>(p0.y);
                                    acc[2] += static_cast<int32_t>(p0.z); acc[3] += static_cast<int32_t>(p0.w);
                                    acc[4] += static_cast<int32_t>(p1.x); acc[5] += static_cast<int32_t>(p1.y);
                                    acc[6] += static_cast<int32_t>(p1.z); acc[7] += static_cast<int32_t>(p1.w);
                                }
                                const float4 rs0 = reinterpret_cast<G_CPTR(float4)>(attn_rs)[tid * 2u + 0u];
                                const float4 rs1 = reinterpret_cast<G_CPTR(float4)>(attn_rs)[tid * 2u + 1u];
                                const float rsv[8] = { rs0.x, rs0.y, rs0.z, rs0.w, rs1.x, rs1.y, rs1.z, rs1.w };
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) {
                                    const uint16_t h0 = hix2_v5_scale_to_f16(acc[2 * k + 0], rsv[2 * k + 0], attn_xs);
                                    const uint16_t h1 = hix2_v5_scale_to_f16(acc[2 * k + 1], rsv[2 * k + 1], attn_xs);
                                    aw[k] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                                }
                            } else {
                                const uint4 a4 = reinterpret_cast<G_CPTR(uint4)>(sub)[tid];
                                aw[0] = a4.x; aw[1] = a4.y; aw[2] = a4.z; aw[3] = a4.w;
                            }
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                float c0, c1, u0, u1;
                                hix2_unpack_h2_word(sw[k], c0, c1);
                                hix2_unpack_h2_word(aw[k], u0, u1);
                                vw[k] = hix2_pack_h2_bits(c0 + alpha * u0, c1 + alpha * u1);
                                float f0, f1;
                                hix2_unpack_h2_word(vw[k], f0, f1);
                                sq += f0 * f0 + f1 * f1;
                            }
                            reinterpret_cast<G_PTR(uint4)>(sc)[tid] = make_uint4(vw[0], vw[1], vw[2], vw[3]);
                        }
                        const float inv_rms = rsqrtf(block_sum_256(sq, smem.red) / static_cast<float>(H) + eps);
                        if (active) {
                            const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
                            uint32_t ow[4];
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                float f0, f1, w0, w1;
                                hix2_unpack_h2_word(vw[k], f0, f1);
                                hix2_unpack_h2_word(ww[k], w0, w1);
                                ow[k] = hix2_pack_h2_bits(
                                    (f0 * inv_rms) * (1.0f + w0),
                                    (f1 * inv_rms) * (1.0f + w1));
                            }
                            reinterpret_cast<G_PTR(uint4)>(s_hat)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                        }
                    } else {
                        float sq = 0.0f;
                        for (uint32_t i = tid; i < H; i += 256u) {
                            uint16_t sub_b = 0u;
                            if (attn_s_grid > 1u) {
                                int32_t acc = 0;
                                G_CPTR(int32_t) p_base = reinterpret_cast<G_CPTR(int32_t)>(st->logits_va);
                                for (uint32_t sp = 0u; sp < attn_s_grid; ++sp) {
                                    acc += p_base[static_cast<uint64_t>(sp) * H + i];
                                }
                                sub_b = hix2_v5_scale_to_f16(acc, attn_rs[i], attn_xs);
                            } else {
                                sub_b = sub[i];
                            }
                            const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(sc[i]) + alpha * hix2_h_bits2f(sub_b));
                            sc[i] = vb;
                            const float v = hix2_h_bits2f(vb);
                            sq += v * v;
                        }
                        const float inv_rms = rsqrtf(block_sum_256(sq, smem.red) / static_cast<float>(H) + eps);
                        for (uint32_t i = tid; i < H; i += 256u) {
                            const float v = hix2_h_bits2f(sc[i]);
                            s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
                        }
                    }
                }
                mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                mega_prof_mark<EnableProfile>(state_va, 9u, cta, tid);
            }

            // 2e. MoE mHC input (norm skipped: already fused into 2d) -> blk_in_va & hc_inj_va
            qwen4_hc_sublayer_in(
                state_va, &s_loop.step_gen,
                lay->mlp_hc_norm_va, lay->mlp_hc_down_va, lay->mlp_hc_up_va, lay->mlp_hc_inj_va,
                st_l->blk_in_va, smem.hc.lds_red, smem.hc.s_x4, smem.hc.s_u16, true);
            mega_prof_mark<EnableProfile>(state_va, 10u, s_loop.cta, static_cast<uint32_t>(threadIdx.x));

            // 2f. MoE: router_topk8 + overlapped shared + routed V5 + moe_hc_combine
            {
                Q4_PHASE_WAVES;
                G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                const uint32_t H = uniform_u32(st->hidden_size);
                const uint32_t top_k = uniform_u32(st->top_k);
                const uint32_t n_exp = uniform_u32(st->n_routed_experts);
                const uint32_t inter = uniform_u32(st->intermediate_size);
                const uint32_t sh_inter = uniform_u32(st->shared_expert_intermediate_size);
                const uint32_t HC = uniform_u32(st->hc_count);
                const bool pair_q = (uniform_u32(lay->w13_needs_pair_quant) != 0u);
                const bool sh_up_matched = v5_quant_matches(lay->moe_sh_gate_descs_va, lay->moe_sh_up_descs_va);

                // Phase M1: distributed router_topk8 + sh_gate FWHT + optional sh_up FWHT + optional non-pair w13 FWHT
                {
                    const uint32_t n_fwht = 1u + (sh_up_matched ? 0u : 1u) + (pair_q ? 0u : 1u);
                    if (mega_ctas > n_fwht && (n_exp * 4u) <= (top_k * H * 2u) && top_k <= 16u) {
                        if (cta == 0u) {
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_sh_gate_descs_va, st->sh_x_i8_va, st->sh_x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else if (cta == 1u && !sh_up_matched) {
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_sh_up_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else if (cta == (sh_up_matched ? 1u : 2u) && !pair_q) {
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_w13_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else {
                            const uint32_t h_words = H >> 1;
                            const bool can_v4 = ((H & 7u) == 0u) && (((st->blk_in_va | lay->moe_gate_va) & 15ull) == 0ull);
                            const uint32_t h_v4 = H >> 3;
                            G_PTR(float) log_p = reinterpret_cast<G_PTR(float)>(st->r_out_va);
                            if (can_v4 && h_v4 <= 512u) {
                                G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                                L_PTR(uint4) sx4 = reinterpret_cast<L_PTR(uint4)>(smem.router.sx_u32);
                                for (uint32_t p = tid; p < h_v4; p += kMegaThreads) sx4[p] = x4[p];
                                __syncthreads();
#if !defined(HIX2_RDNA3)
                                const uint32_t rw = uniform_u32(wave * (mega_ctas - n_fwht) + (cta - n_fwht));
#else
                                const uint32_t rw = uniform_u32((cta - n_fwht) * kMegaWaves + wave);
#endif
                                const uint32_t rtw = uniform_u32((mega_ctas - n_fwht) * kMegaWaves);
                                for (uint32_t e = rw; e < n_exp; e += rtw) {
                                    G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * h_v4;
                                    float acc = 0.0f;
                                    uint32_t p = lane;
                                    for (; p + 96u < h_v4; p += 128u) {
                                        const uint4 wv0 = hix2_load_u4_slc(&gw4[p + 0u]);
                                        const uint4 wv1 = hix2_load_u4_slc(&gw4[p + 32u]);
                                        const uint4 wv2 = hix2_load_u4_slc(&gw4[p + 64u]);
                                        const uint4 wv3 = hix2_load_u4_slc(&gw4[p + 96u]);
                                        {
                                            const uint4 xv = sx4[p + 0u];
                                            acc = hix2_dot2_u32(xv.x, wv0.x, acc);
                                            acc = hix2_dot2_u32(xv.y, wv0.y, acc);
                                            acc = hix2_dot2_u32(xv.z, wv0.z, acc);
                                            acc = hix2_dot2_u32(xv.w, wv0.w, acc);
                                        }
                                        {
                                            const uint4 xv = sx4[p + 32u];
                                            acc = hix2_dot2_u32(xv.x, wv1.x, acc);
                                            acc = hix2_dot2_u32(xv.y, wv1.y, acc);
                                            acc = hix2_dot2_u32(xv.z, wv1.z, acc);
                                            acc = hix2_dot2_u32(xv.w, wv1.w, acc);
                                        }
                                        {
                                            const uint4 xv = sx4[p + 64u];
                                            acc = hix2_dot2_u32(xv.x, wv2.x, acc);
                                            acc = hix2_dot2_u32(xv.y, wv2.y, acc);
                                            acc = hix2_dot2_u32(xv.z, wv2.z, acc);
                                            acc = hix2_dot2_u32(xv.w, wv2.w, acc);
                                        }
                                        {
                                            const uint4 xv = sx4[p + 96u];
                                            acc = hix2_dot2_u32(xv.x, wv3.x, acc);
                                            acc = hix2_dot2_u32(xv.y, wv3.y, acc);
                                            acc = hix2_dot2_u32(xv.z, wv3.z, acc);
                                            acc = hix2_dot2_u32(xv.w, wv3.w, acc);
                                        }
                                    }
                                    for (; p < h_v4; p += 32u) {
                                        const uint4 wv = hix2_load_u4_slc(&gw4[p]);
                                        const uint4 xv = sx4[p];
                                        acc = hix2_dot2_u32(xv.x, wv.x, acc);
                                        acc = hix2_dot2_u32(xv.y, wv.y, acc);
                                        acc = hix2_dot2_u32(xv.z, wv.z, acc);
                                        acc = hix2_dot2_u32(xv.w, wv.w, acc);
                                    }
                                    acc = hix2_wave_sum_f32(acc);
                                    if (lane == 0u) log_p[e] = acc;
                                }
                            } else {
#if !defined(HIX2_RDNA3)
                                const uint32_t rw = uniform_u32(wave * (mega_ctas - n_fwht) + (cta - n_fwht));
#else
                                const uint32_t rw = uniform_u32((cta - n_fwht) * kMegaWaves + wave);
#endif
                                const uint32_t rtw = uniform_u32((mega_ctas - n_fwht) * kMegaWaves);
                                G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                                G_CPTR(uint32_t) x32 = reinterpret_cast<G_CPTR(uint32_t)>(st->blk_in_va);
                                for (uint32_t e = rw; e < n_exp; e += rtw) {
                                    float acc = 0.0f;
                                    if (can_v4) {
                                        G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * h_v4;
                                        for (uint32_t v = lane; v < h_v4; v += 32u) {
                                            const uint4 xq = x4[v];
                                            const uint4 gq = gw4[v];
                                            acc = hix2_dot2_u32(xq.x, gq.x, acc);
                                            acc = hix2_dot2_u32(xq.y, gq.y, acc);
                                            acc = hix2_dot2_u32(xq.z, gq.z, acc);
                                            acc = hix2_dot2_u32(xq.w, gq.w, acc);
                                        }
                                    } else {
                                        G_CPTR(uint32_t) gw32 = reinterpret_cast<G_CPTR(uint32_t)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * h_words;
                                        for (uint32_t w_i = lane; w_i < h_words; w_i += 32u) {
                                            acc = hix2_dot2_u32(x32[w_i], gw32[w_i], acc);
                                        }
                                    }
                                    acc = hix2_wave_sum_f32(acc);
                                    if (lane == 0u) log_p[e] = acc;
                                }
                            }
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);

                        if (wave == 0u) {
                            G_CPTR(float) log_p = reinterpret_cast<G_CPTR(float)>(st->r_out_va);
                            const uint32_t n_chunks = (n_exp + 31u) >> 5;
                            for (uint32_t j = 0u; j < n_chunks; ++j) {
                                const uint32_t e = j * 32u + lane;
                                if (e < n_exp) smem.router.s_logits[e] = log_p[e];
                            }
                            qwen4_router_select_wave0_lds(
                                s_loop.router_ids, s_loop.router_wts, n_exp, top_k, st->norm_topk_prob, lane, smem.router.s_logits);
                        }
                        __syncthreads();
                        if (cta == 0u && tid < top_k) {
                            reinterpret_cast<G_PTR(uint32_t)>(st->router_ids_va)[tid] = s_loop.router_ids[tid];
                            reinterpret_cast<G_PTR(float)>(st->router_wts_va)[tid] = s_loop.router_wts[tid];
                        }
                    } else {
                        const uint32_t n_m1_tasks = n_fwht + 1u;
                        for (uint32_t tk = cta; tk < n_m1_tasks; tk += mega_ctas) {
                            if (tk == 0u) {
                                qwen4_router_topk8_cta0(
                                    st->blk_in_va, lay->moe_gate_va, st->router_ids_va, st->router_wts_va,
                                    H, n_exp, top_k, st->norm_topk_prob, smem.router.sx_u32, smem.router.s_logits);
                            } else if (tk == 1u) {
                                qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_sh_gate_descs_va, st->sh_x_i8_va, st->sh_x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                            } else if (tk == 2u && !sh_up_matched) {
                                qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_sh_up_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                            } else {
                                qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_w13_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                            }
                            if (tk + mega_ctas < n_m1_tasks) __syncthreads();
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);
                        if (top_k <= 16u && tid < top_k) {
                            s_loop.router_ids[tid] = reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va)[tid];
                            s_loop.router_wts[tid] = reinterpret_cast<G_CPTR(float)>(st->router_wts_va)[tid];
                        }
                        __syncthreads();
                    }
                }

                // Phase M1b: pair-quant w13
                const uint32_t gr_sh = uniform_u32((sh_inter + 63u) >> 6);
                const uint64_t sh_up_i8_va = sh_up_matched ? st->sh_x_i8_va : st->aux_x_i8_0_va;
                const uint64_t sh_up_sc_va = sh_up_matched ? st->sh_x_sc_va : st->aux_x_sc_0_va;
                const uint64_t sh_up_out_va = st->sh_gu_va + static_cast<uint64_t>(sh_inter) * 2ull;
                if (pair_q) {
                    G_CPTR(Hix2Hi2V5Desc) w13_descs = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w13_descs_va);
                    for (uint32_t pid = cta; pid < top_k; pid += mega_ctas) {
                        if (pid > cta) __syncthreads();
                        const uint32_t eid = ((top_k <= 16u) ? s_loop.router_ids[pid] : reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va)[pid]) % n_exp;
                        G_CPTR(Hix2Hi2V5Desc) de = &w13_descs[eid];
                        qwen4_v5_fwht_quant_row(
                            st->blk_in_va, de->inv_col_scale_va, 0ull, 0ull,
                            st->x_i8_va, st->x_sc_va, pid, top_k, n_exp, H,
                            static_cast<uint32_t>(de->rot_in), HIX2_ACT_SWIGLU_NONE, de->col_off,
                            smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }
                mega_prof_mark<EnableProfile>(state_va, 11u, cta, tid);

                // Phase M2: w13 + sh_gate + sh_up GEMV (unified balanced intra-CTA Split-K, zero logits_va traffic)
                {
                    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
                    const uint32_t gr13 = uniform_u32((2u * inter + 63u) >> 6);
                    const uint32_t tot_r13 = uniform_u32(top_k * gr13);
                    const uint32_t w13_x_src_div = pair_q ? 1u : top_k;
                    const uint32_t sh_blocks = uniform_u32(2u * gr_sh);
                    G_CPTR(Hix2Hi2V5Desc) w13_descs = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w13_descs_va);
                    auto resolve_w13 = [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                           uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                        const uint32_t pid = gi / gr13;
                        g = gi - pid * gr13;
                        const uint32_t eid = ((top_k <= 16u) ? s_loop.router_ids[pid] : reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va)[pid]) % n_exp;
                        m_base = (w13_x_src_div > 1u) ? (pid / w13_x_src_div) : pid;
                        x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                        desc_va = reinterpret_cast<uint64_t>(&w13_descs[eid]);
                        out_va = st->gu_va;
                        out_off = static_cast<uint64_t>(pid) * (2u * inter);
                    };
                    auto resolve_sh = [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                          uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                        if (gi < gr_sh) {
                            x_i8_va = st->sh_x_i8_va; x_sc_va = st->sh_x_sc_va;
                            desc_va = lay->moe_sh_gate_descs_va; out_va = st->sh_gu_va;
                            g = gi;
                        } else {
                            x_i8_va = sh_up_i8_va; x_sc_va = sh_up_sc_va;
                            desc_va = lay->moe_sh_up_descs_va; out_va = sh_up_out_va;
                            g = gi - gr_sh;
                        }
                        m_base = 0u; out_off = 0ull;
                    };
                    const uint32_t tot_m2 = uniform_u32(tot_r13 + sh_blocks);
                    auto resolve_m2 = [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                          uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                        if (gi < tot_r13) {
                            resolve_w13(gi, x_i8_va, x_sc_va, desc_va, out_va, g, m_base, out_off);
                        } else {
                            resolve_sh(gi - tot_r13, x_i8_va, x_sc_va, desc_va, out_va, g, m_base, out_off);
                        }
                    };
                    if (tot_m2 <= mega_ctas) {
                        qwen4_v5_gemv_sk_dispatch<4u>(tot_m2, cta, mega_ctas, tid, smem.sk.s_red, resolve_m2);
                    } else {
                        qwen4_v5_gemv_sk_dispatch<2u>(tot_m2, cta, mega_ctas, tid, smem.sk.s_red, resolve_m2);
                    }
                    mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    mega_prof_mark<EnableProfile>(state_va, 12u, cta, tid);
                }

                // Phase M3: optional unrot for w13 / sh_gate / sh_up
                bool m3_ran = false;
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Hi2V5Desc) dw13 = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w13_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshg = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_gate_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshu = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_up_descs_va);
                    if (dw13->rot_out > 1u || dshg->rot_out > 1u || dshu->rot_out > 1u) {
                        m3_ran = true;
                        if (dw13->rot_out > 1u) {
                            const uint32_t tiles_p = (2u * inter) >> 7;
                            const uint32_t tot_t = top_k * tiles_p;
                            for (uint32_t wt = global_wave; wt < tot_t; wt += total_waves) {
                                const uint32_t p = wt / tiles_p;
                                const uint32_t t = wt - p * tiles_p;
                                const uint32_t tile_col = t * 128u + lane * 4u;
                                const uint64_t off = static_cast<uint64_t>(p) * (2u * inter) + tile_col;
                                const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(st->gu_va) + off);
                                const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
                                float a[4];
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
                                hix2_fwht128_wave32_regs(a, lane);
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) a[i] *= hix2_rademacher_sign(HIX2_SEED_ROW, dw13->row_off + tile_col + static_cast<uint32_t>(i));
                                *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(st->gu_va) + off) =
                                    make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
                            }
                        }
                        if (dshg->rot_out > 1u) qwen4_v5_unrot128(st->sh_gu_va, sh_inter, dshg->row_off, false, global_wave, total_waves, lane);
                        if (dshu->rot_out > 1u) qwen4_v5_unrot128(st->sh_gu_va + static_cast<uint64_t>(sh_inter) * 2ull, sh_inter, dshu->row_off, false, global_wave, total_waves, lane);
                        mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    }
                }

                // Phase M4+M5: fused SwiGLU + FWHT-128 + INT8 quant in local LDS -> w2 + sh_down GEMV
                {
                    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
                    const uint32_t lane = tid & 31u;
                    const uint32_t gr2 = uniform_u32((H + 63u) >> 6);
                    const uint32_t tot_r2 = uniform_u32(top_k * gr2);
                    const uint32_t w2_ctas = uniform_u32(tot_r2 >> 2);
                    const uint32_t sh_ctas_sk2 = uniform_u32(gr2 >> 1);
                    const uint32_t sh_ctas_sk1 = uniform_u32(gr2 >> 2);
                    const bool has_sh_sk2 = (mega_ctas >= w2_ctas + sh_ctas_sk2);
                    const uint32_t sh_ctas = has_sh_sk2 ? sh_ctas_sk2 : sh_ctas_sk1;
                    const uint32_t sh_sk = has_sh_sk2 ? 2u : 1u;
                    G_CPTR(Hix2Hi2V5Desc) w2_descs = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w2_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshd = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_down_descs_va);
                    bool fuse_ok = (top_k <= 16u) &&
                                   (inter >= 128u) && (inter <= 1024u) && ((inter & 127u) == 0u) &&
                                   (sh_inter >= 128u) && (sh_inter <= 1024u) && ((sh_inter & 127u) == 0u) &&
                                   ((gr2 & 3u) == 0u) && ((tot_r2 & 3u) == 0u) &&
                                   (mega_ctas >= w2_ctas + sh_ctas_sk1) &&
                                   ((st->gu_va & 7ull) == 0ull) && ((st->sh_gu_va & 7ull) == 0ull) &&
                                   (dshd->rot_in == 128u) && (dshd->k_cols == sh_inter);
                    uint32_t bad_w2 = 0u;
                    if (fuse_ok && lane < top_k) {
                        const uint32_t eid = s_loop.router_ids[lane] % n_exp;
                        if (w2_descs[eid].rot_in != 128u || w2_descs[eid].k_cols != inter) {
                            bad_w2 = 1u;
                        }
                    }
                    const bool all_w2_ok = (static_cast<uint32_t>(__ballot(bad_w2 != 0u)) == 0u);
                    const bool can_fuse_m4_m5 = (uniform_u32((fuse_ok && all_w2_ok) ? 1u : 0u) != 0u);

                    if (can_fuse_m4_m5) {
                        if constexpr (EnableProfile) {
                            if (m3_ran) mega_prof_mark<EnableProfile>(state_va, 13u, cta, tid);
                        }
                        if (cta < w2_ctas + sh_ctas) {
                            const bool is_w2 = (cta < w2_ctas);
                            uint64_t x_va = st->sh_gu_va;
                            uint32_t x_row = 0u;
                            uint64_t desc_va = lay->moe_sh_down_descs_va;
                            uint64_t out_va = st->sh_out_va;
                            uint64_t out_off = 0ull;
                            uint32_t g = 0u;
                            uint32_t sk = 0u;
                            uint32_t n_splits = 1u;
                            const uint32_t sub_tid = tid & 63u;
                            if (is_w2) {
                                const uint32_t gi = cta * 4u + (tid >> 6);
                                const uint32_t pid = (cta * 4u) / gr2;
                                const uint32_t eid = s_loop.router_ids[pid] % n_exp;
                                x_va = st->gu_va;
                                x_row = pid;
                                desc_va = reinterpret_cast<uint64_t>(&w2_descs[eid]);
                                out_va = st->r_out_va;
                                out_off = static_cast<uint64_t>(pid) * H;
                                g = gi - pid * gr2;
                            } else if (sh_sk == 2u) {
                                const uint32_t sh_cta = cta - w2_ctas;
                                g = sh_cta * 2u + (tid >> 7);
                                sk = (tid >> 6) & 1u;
                                n_splits = 2u;
                            } else {
                                const uint32_t sh_cta = cta - w2_ctas;
                                g = sh_cta * 4u + (tid >> 6);
                            }
                            const float local_x_sc = qwen4_v5_swiglu_fwht_quant_to_lds(
                                x_va, x_row, desc_va, smem.m5_lds.lds_tiles, smem.m5_lds.s_am, smem.m5_lds.s_xi8);
                            G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
                            const uint32_t row = g * 64u + sub_tid;
                            const bool valid = (g < gr2) && (row < desc->r_total);
                            int32_t acc = 0;
                            if (valid) {
                                acc = qwen4_v5_dot_block64_range<true>(desc, g, smem.m5_lds.s_xi8, sub_tid, sk, n_splits);
                            }
                            if (n_splits == 2u) {
                                smem.m5_lds.s_red[tid] = acc;
                                __syncthreads();
                                if (sk == 0u && valid) {
                                    acc = smem.m5_lds.s_red[tid] + smem.m5_lds.s_red[tid + 64u];
                                    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
                                    reinterpret_cast<G_PTR(uint16_t)>(out_va)[out_off + row] =
                                        hix2_v5_scale_to_f16(acc, rs, local_x_sc);
                                }
                            } else if (valid) {
                                const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
                                reinterpret_cast<G_PTR(uint16_t)>(out_va)[out_off + row] =
                                    hix2_v5_scale_to_f16(acc, rs, local_x_sc);
                            }
                        }
                        mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                        mega_prof_mark<EnableProfile>(state_va, 14u, cta, tid);
                    } else {
                        // Unfused Phase M4: w2 FWHT (top_k rows, PLAIN SwiGLU) + sh_down FWHT
                        const uint32_t tot_m4 = top_k + 1u;
                        for (uint32_t tk = cta; tk < tot_m4; tk += mega_ctas) {
                            if (tk < top_k) {
                                const uint32_t eid = ((top_k <= 16u) ? s_loop.router_ids[tk] : reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va)[tk]) % n_exp;
                                G_CPTR(Hix2Hi2V5Desc) de = &w2_descs[eid];
                                qwen4_v5_fwht_quant_row(
                                    st->gu_va, de->inv_col_scale_va, 0ull, 0ull,
                                    st->x_i8_va, st->x_sc_va, tk, 1u, n_exp, inter,
                                    static_cast<uint32_t>(de->rot_in), HIX2_ACT_SWIGLU_PLAIN, de->col_off,
                                    smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                            } else {
                                qwen4_v5_fwht_quant_row(
                                    st->sh_gu_va, dshd->inv_col_scale_va, 0ull, 0ull,
                                    st->sh_x_i8_va, st->sh_x_sc_va, 0u, 1u, 1u, sh_inter,
                                    static_cast<uint32_t>(dshd->rot_in), HIX2_ACT_SWIGLU_PLAIN, dshd->col_off,
                                    smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                            }
                            if (tk + mega_ctas < tot_m4) __syncthreads();
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);
                        mega_prof_mark<EnableProfile>(state_va, 13u, cta, tid);

                        // Unfused Phase M5: w2 + sh_down GEMV
                        auto resolve_w2 = [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                              uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                            const uint32_t pid = gi / gr2;
                            g = gi - pid * gr2;
                            const uint32_t eid = ((top_k <= 16u) ? s_loop.router_ids[pid] : reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va)[pid]) % n_exp;
                            x_i8_va = st->x_i8_va; x_sc_va = st->x_sc_va;
                            desc_va = reinterpret_cast<uint64_t>(&w2_descs[eid]);
                            out_va = st->r_out_va; m_base = pid;
                            out_off = static_cast<uint64_t>(pid) * H;
                        };
                        auto resolve_sh_down = [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                                   uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                            x_i8_va = st->sh_x_i8_va; x_sc_va = st->sh_x_sc_va;
                            desc_va = lay->moe_sh_down_descs_va; out_va = st->sh_out_va;
                            g = gi; m_base = 0u; out_off = 0ull;
                        };
                        const uint32_t tot_m5 = uniform_u32(tot_r2 + gr2);
                        auto resolve_m5 = [&](uint32_t gi, uint64_t& x_i8_va, uint64_t& x_sc_va, uint64_t& desc_va,
                                              uint64_t& out_va, uint32_t& g, uint32_t& m_base, uint64_t& out_off) {
                            if (gi < tot_r2) {
                                resolve_w2(gi, x_i8_va, x_sc_va, desc_va, out_va, g, m_base, out_off);
                            } else {
                                resolve_sh_down(gi - tot_r2, x_i8_va, x_sc_va, desc_va, out_va, g, m_base, out_off);
                            }
                        };
#if defined(HIX2_RDNA3)
                        const uint32_t w2_ctas_u = uniform_u32((tot_r2 + 3u) >> 2);
                        const uint32_t sh_ctas_u = uniform_u32((gr2 + 1u) >> 1);
                        const bool m5_bal = (mega_ctas >= w2_ctas_u + sh_ctas_u) && ((tot_r2 & 3u) == 0u) && ((gr2 & 1u) == 0u);
                        if (m5_bal) {
                            if (cta < w2_ctas_u) {
                                const uint32_t sub_id = tid >> 6;
                                const uint32_t sub_tid = tid & 63u;
                                const uint32_t gi = cta * 4u + sub_id;
                                if (gi < tot_r2) {
                                    const uint32_t pid = gi / gr2;
                                    const uint32_t g = gi - pid * gr2;
                                    const uint32_t eid = ((top_k <= 16u) ? s_loop.router_ids[pid] : reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va)[pid]) % n_exp;
                                    qwen4_v5_gemv_f16_store(
                                        st->x_i8_va, st->x_sc_va, reinterpret_cast<uint64_t>(&w2_descs[eid]),
                                        st->r_out_va, g, sub_tid, pid, static_cast<uint64_t>(pid) * H);
                                }
                            } else if (cta < w2_ctas_u + sh_ctas_u) {
                                const uint32_t sh_cta = cta - w2_ctas_u;
                                const uint32_t sub_id = tid >> 7;
                                const uint32_t sk = (tid >> 6) & 1u;
                                const uint32_t sub_tid = tid & 63u;
                                const uint32_t g = sh_cta * 2u + sub_id;
                                G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_down_descs_va);
                                const uint32_t row = g * 64u + sub_tid;
                                const bool valid = (g < gr2) && (row < desc->r_total);
                                int32_t part = 0;
                                if (valid) {
                                    G_CPTR(int32_t) x_i8 = reinterpret_cast<G_CPTR(int32_t)>(st->sh_x_i8_va);
                                    part = qwen4_v5_dot_block64_range(desc, g, x_i8, sub_tid, sk, 2u);
                                }
                                smem.sk.s_red[tid] = part;
                                __syncthreads();
                                if (sk == 0u && valid) {
                                    const int32_t acc = smem.sk.s_red[tid] + smem.sk.s_red[tid + 64u];
                                    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
                                    const float xs = reinterpret_cast<G_CPTR(float)>(st->sh_x_sc_va)[0];
                                    reinterpret_cast<G_PTR(uint16_t)>(st->sh_out_va)[row] = hix2_v5_scale_to_f16(acc, rs, xs);
                                }
                            }
                        } else
#endif
                        if (mega_ctas > 72u) {
                            qwen4_v5_gemv_sk_dispatch<4u>(tot_m5, cta, mega_ctas, tid, smem.sk.s_red, resolve_m5);
                        } else {
                            qwen4_v5_gemv_sk_dispatch<1u>(tot_m5, cta, mega_ctas, tid, smem.sk.s_red, resolve_m5);
                        }
                        mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                        mega_prof_mark<EnableProfile>(state_va, 14u, cta, tid);
                    }
                }

                // Phase M6: optional unrot for w2 / sh_down
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Hi2V5Desc) dw2 = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w2_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshd = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_down_descs_va);
                    if (dw2->rot_out > 1u || dshd->rot_out > 1u) {
                        if (dw2->rot_out > 1u) {
                            const uint32_t tiles_p = H >> 7;
                            const uint32_t tot_t = top_k * tiles_p;
                            for (uint32_t wt = global_wave; wt < tot_t; wt += total_waves) {
                                const uint32_t p = wt / tiles_p;
                                const uint32_t t = wt - p * tiles_p;
                                const uint32_t tile_col = t * 128u + lane * 4u;
                                const uint64_t off = static_cast<uint64_t>(p) * H + tile_col;
                                const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(st->r_out_va) + off);
                                const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
                                float a[4];
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
                                hix2_fwht128_wave32_regs(a, lane);
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) a[i] *= hix2_rademacher_sign(HIX2_SEED_ROW, dw2->row_off + tile_col + static_cast<uint32_t>(i));
                                *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(st->r_out_va) + off) =
                                    make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
                            }
                        }
                        if (dshd->rot_out > 1u) qwen4_v5_unrot128(st->sh_out_va, H, dshd->row_off, false, global_wave, total_waves, lane);
                        mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    }
                }

                // Resolve next_norm_va so M7 can fuse the next non-PLE hc_norm / final_hc_norm
                uint64_t next_norm_va = 0ull;
                if (uniform_u32(l + 1u) < u_num_layers) {
                    G_CPTR(Hix2Qwen4MegaLayerDesc) next_lay = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(
                        uniform_u64(reinterpret_cast<uint64_t>(
                            &reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(st_l->layers_va)[l + 1u])));
                    if (uniform_u32(next_lay->has_ple) == 0u) {
                        next_norm_va = uniform_u64(next_lay->attn_hc_norm_va);
                    }
                } else {
                    next_norm_va = uniform_u64(st_l->final_hc_norm_va);
                }
                const bool can_m7_v4 = (H <= 2048u) && (top_k <= 16u) && ((H & 7u) == 0u) &&
                                       (((st->s_va | st->sh_out_va | st->r_out_va | st->s_hat_va) & 15ull) == 0ull) &&
                                       (next_norm_va == 0ull || (next_norm_va & 15ull) == 0ull);

                // Phase M7: distributed moe_hc_combine fused with next non-PLE hc_norm / final_hc_norm
                if (cta < HC) {
                    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x));
                    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(st->blk_in_va);
                    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(lay->moe_sh_gate_w_va);
                    float sg_dot = 0.0f;
                    if ((H & 7u) == 0u && ((st->blk_in_va | lay->moe_sh_gate_w_va) & 15ull) == 0ull) {
                        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
                        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
                        const uint32_t n_v4 = H >> 3;
                        for (uint32_t p = tid; p < n_v4; p += 256u) {
                            const uint4 xv = x_u4[p];
                            const uint4 wv = w_u4[p];
                            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
                            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
                            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
                            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
                        }
                    } else if ((H & 1u) == 0u && ((st->blk_in_va | lay->moe_sh_gate_w_va) & 3ull) == 0ull) {
                        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
                        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
                        const uint32_t n_pairs = H >> 1;
                        for (uint32_t p = tid; p < n_pairs; p += 256u) {
                            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
                        }
                    } else {
                        for (uint32_t i = tid; i < H; i += 256u) {
                            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
                        }
                    }
                    sg_dot = hix2_wave_sum_f32(sg_dot);
                    if (lane == 0u) smem.moe_comb.lds_red[wave] = sg_dot;
                    __syncthreads();
                    float sg_tot = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) sg_tot += smem.moe_comb.lds_red[w];
                    constexpr float kLog2E = 1.4426950408889634f;
                    const float sg = 1.0f / (1.0f + hw_exp2_f32(-sg_tot * kLog2E));
                    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(st->r_out_va);
                    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(st->sh_out_va);
                    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(st->router_wts_va);
                    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                    G_PTR(uint16_t) s_hat_base = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va);
                    G_CPTR(uint16_t) nw_base = reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va);
                    const float eps = st->rms_eps;
                    const uint32_t nv4 = H >> 3;

                    for (uint32_t c = cta; c < HC; c += mega_ctas) {
                        const float inj_v = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(st->hc_inj_va)[c]) * st->inv_hc;
                        const float alpha = 2.0f / (1.0f + hw_exp2_f32(-inj_v * kLog2E));
                        const uint64_t off = static_cast<uint64_t>(c) * H;
                        G_PTR(uint16_t) sc = s_io + off;
                        if (can_m7_v4) {
                            const bool active = tid < nv4;
                            uint32_t vbw[4] = {0u, 0u, 0u, 0u};
                            float sq = 0.0f;
                            if (active) {
                                float acc[8];
                                G_CPTR(uint4) sh4 = reinterpret_cast<G_CPTR(uint4)>(shared);
                                G_CPTR(uint4) rt4 = reinterpret_cast<G_CPTR(uint4)>(routed);
                                const uint4 sv = sh4[tid];
                                const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    float a, b;
                                    hix2_unpack_h2_word(sw[j], a, b);
                                    acc[2 * j] = sg * a;
                                    acc[2 * j + 1] = sg * b;
                                }
                                auto accum_k = [&](uint32_t k, const uint4 rv) {
                                    const float w = (top_k <= 16u) ? s_loop.router_wts[k] : rw[k];
                                    const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                                    #pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        float a, b;
                                        hix2_unpack_h2_word(rwords[j], a, b);
                                        acc[2 * j] += w * a;
                                        acc[2 * j + 1] += w * b;
                                    }
                                };
                                if (top_k == 8u) {
                                    #pragma unroll 2
                                    for (uint32_t k = 0u; k < 8u; ++k) {
                                        accum_k(k, rt4[static_cast<uint64_t>(k) * nv4 + tid]);
                                    }
                                } else {
                                    for (uint32_t k = 0u; k < top_k; ++k) {
                                        accum_k(k, rt4[static_cast<uint64_t>(k) * nv4 + tid]);
                                    }
                                }
                                const uint4 sc4 = reinterpret_cast<G_CPTR(uint4)>(sc)[tid];
                                const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    float c0, c1;
                                    hix2_unpack_h2_word(scw[j], c0, c1);
                                    const float sub0 = hix2_round_f16_f(acc[2 * j]);
                                    const float sub1 = hix2_round_f16_f(acc[2 * j + 1]);
                                    vbw[j] = hix2_pack_h2_bits(c0 + alpha * sub0, c1 + alpha * sub1);
                                    if (next_norm_va != 0ull) {
                                        float f0, f1;
                                        hix2_unpack_h2_word(vbw[j], f0, f1);
                                        sq += f0 * f0 + f1 * f1;
                                    }
                                }
                                reinterpret_cast<G_PTR(uint4)>(sc)[tid] = make_uint4(vbw[0], vbw[1], vbw[2], vbw[3]);
                            }
                            if (next_norm_va != 0ull) {
                                const float sq_w = hix2_wave_sum_f32(sq);
                                if (lane == 0u) smem.moe_comb.s_alpha[wave] = sq_w;
                                __syncthreads();
                                float sq_tot = 0.0f;
                                #pragma unroll
                                for (int w = 0; w < 8; ++w) sq_tot += smem.moe_comb.s_alpha[w];
                                const float inv_rms = rsqrtf(sq_tot / static_cast<float>(H) + eps);
                                if (active) {
                                    const uint4 nw4 = reinterpret_cast<G_CPTR(uint4)>(nw_base + off)[tid];
                                    const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                                    uint32_t ow[4];
                                    #pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        float f0, f1, w0, w1;
                                        hix2_unpack_h2_word(vbw[j], f0, f1);
                                        hix2_unpack_h2_word(nww[j], w0, w1);
                                        ow[j] = hix2_pack_h2_bits(
                                            (f0 * inv_rms) * (1.0f + w0),
                                            (f1 * inv_rms) * (1.0f + w1));
                                    }
                                    reinterpret_cast<G_PTR(uint4)>(s_hat_base + off)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                                }
                                if (c + mega_ctas < HC) __syncthreads();
                            }
                        } else {
                            float sq = 0.0f;
                            for (uint32_t i = tid; i < H; i += 256u) {
                                float acc = sg * hix2_h_bits2f(shared[i]);
                                for (uint32_t k = 0u; k < top_k; ++k) {
                                    const float wk = (top_k <= 16u) ? s_loop.router_wts[k] : rw[k];
                                    acc += wk * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
                                }
                                const float sub_f16 = hix2_round_f16_f(acc);
                                const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(sc[i]) + alpha * sub_f16);
                                sc[i] = vb;
                                if (next_norm_va != 0ull) {
                                    const float v = hix2_h_bits2f(vb);
                                    sq += v * v;
                                }
                            }
                            if (next_norm_va != 0ull) {
                                const float inv_rms = rsqrtf(block_sum_256(sq, smem.moe_comb.lds_red) / static_cast<float>(H) + eps);
                                G_CPTR(uint16_t) nw = nw_base + off;
                                G_PTR(uint16_t) s_hat = s_hat_base + off;
                                for (uint32_t i = tid; i < H; i += 256u) {
                                    const float v = hix2_h_bits2f(sc[i]);
                                    s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
                                }
                            }
                        }
                    }
                }
                mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                mega_prof_mark<EnableProfile>(state_va, 15u, cta, tid);
                s_hat_ready = (next_norm_va != 0ull);
            }
        } // end layer loop

        // 3. Final HC norm (if not already fused into last layer M7) + down_silu + up_gate_mix -> final_h_va
        {
            state_va = hix2_uniform_u64<true>(launch_args.state_va);
            G_CPTR(Hix2Qwen4MegaState) st_f = uniform_st(state_va);
            qwen4_hc_sublayer_in(
                state_va, &s_loop.step_gen,
                st_f->final_hc_norm_va, st_f->final_hc_down_va, st_f->final_hc_up_va, 0ull,
                st_f->final_h_va, smem.hc.lds_red, smem.hc.s_x4, smem.hc.s_u16, s_hat_ready);
            mega_prof_mark<EnableProfile>(state_va, 16u, s_loop.cta, static_cast<uint32_t>(threadIdx.x));
        }

        // 4. LM Head V5 GEMV + Softcap + Deterministic Argmax
        {
            Q4_PHASE_WAVES;
            G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
            const uint32_t vocab_size = uniform_u32(st->vocab_size);
            const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
            const float softcap = s_loop.softcap;

            if (cta == 0u) {
                qwen4_v5_fwht_quant_desc(st->final_h_va, st->lm_head_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
            }
            mega_grid_sync(state_va, &s_loop.step_gen);

            G_CPTR(Hix2Hi2V5Desc) dlm = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(st->lm_head_descs_va);
            const uint32_t rot_out = static_cast<uint32_t>(dlm->rot_out);
            const uint32_t sub_id = tid >> 6;
            const uint32_t sub_tid = tid & 63u;
            const uint32_t gr_lm = uniform_u32((vocab_size + 63u) >> 6);
            const bool do_sample = (s_loop.temperature > 0.0f && s_loop.top_k != 1u);

            float best_val = -1.0e30f;
            uint32_t best_idx = 0xFFFFFFFFu;

            if (rot_out <= 1u) {
                const uint32_t stride_g = uniform_u32(mega_ctas * 4u);
                const uint32_t g_full = uniform_u32((gr_lm / stride_g) * stride_g);
                const uint32_t rem = uniform_u32(gr_lm - g_full);
                auto emit_logit = [&](uint32_t row, float lg) {
                    if (isnan(lg)) lg = -1.0e30f;
                    if (do_sample) {
                        if (softcap > 0.0f) lg = tanhf(lg / softcap) * softcap;
                        reinterpret_cast<G_PTR(float)>(st->logits_va)[row] = lg;
                    } else if (lg > best_val || (lg == best_val && row < best_idx)) {
                        best_val = lg;
                        best_idx = row;
                    }
                };
                for (uint32_t g = sub_id * mega_ctas + cta; g < g_full; g += stride_g) {
                    uint32_t row = 0u;
                    bool valid = false;
                    const float lg = qwen4_v5_gemv_block64(st->x_i8_va, st->x_sc_va, st->lm_head_descs_va, g, sub_tid, 0u, row, valid);
                    if (valid) emit_logit(row, lg);
                }
                if (rem > 0u) {
                    if (rem <= mega_ctas) {
                        const uint32_t g = g_full + cta;
                        const uint32_t row = g * 64u + sub_tid;
                        const bool valid = (cta < rem) && (row < dlm->r_total);
                        int32_t part = 0;
                        if (valid) {
                            part = qwen4_v5_dot_block64_range(dlm, g, reinterpret_cast<G_CPTR(int32_t)>(st->x_i8_va), sub_tid, sub_id, 4u);
                        }
                        smem.sk.s_red[tid] = part;
                        __syncthreads();
                        if (sub_id == 0u && valid) {
                            const int32_t acc = smem.sk.s_red[sub_tid] + smem.sk.s_red[64u + sub_tid] +
                                                smem.sk.s_red[128u + sub_tid] + smem.sk.s_red[192u + sub_tid];
                            const float rs = reinterpret_cast<G_CPTR(float)>(dlm->row_scale_va)[row];
                            const float xs = reinterpret_cast<G_CPTR(float)>(st->x_sc_va)[0];
                            float lg = static_cast<float>(acc) * (rs * xs);
                            asm volatile("" : "+v"(lg));
                            emit_logit(row, lg);
                        }
                    } else if (rem <= mega_ctas * 2u) {
                        const uint32_t pair_idx = cta * 2u + (sub_id >> 1);
                        const uint32_t sk = sub_id & 1u;
                        const uint32_t g = g_full + pair_idx;
                        const uint32_t row = g * 64u + sub_tid;
                        const bool valid = (pair_idx < rem) && (row < dlm->r_total);
                        int32_t part = 0;
                        if (valid) {
                            part = qwen4_v5_dot_block64_range(dlm, g, reinterpret_cast<G_CPTR(int32_t)>(st->x_i8_va), sub_tid, sk, 2u);
                        }
                        smem.sk.s_red[tid] = part;
                        __syncthreads();
                        if (sk == 0u && valid) {
                            const int32_t acc = smem.sk.s_red[tid] + smem.sk.s_red[tid + 64u];
                            const float rs = reinterpret_cast<G_CPTR(float)>(dlm->row_scale_va)[row];
                            const float xs = reinterpret_cast<G_CPTR(float)>(st->x_sc_va)[0];
                            float lg = static_cast<float>(acc) * (rs * xs);
                            asm volatile("" : "+v"(lg));
                            emit_logit(row, lg);
                        }
                    } else {
                        const uint32_t g = g_full + sub_id * mega_ctas + cta;
                        if (g < gr_lm) {
                            uint32_t row = 0u;
                            bool valid = false;
                            const float lg = qwen4_v5_gemv_block64(st->x_i8_va, st->x_sc_va, st->lm_head_descs_va, g, sub_tid, 0u, row, valid);
                            if (valid) emit_logit(row, lg);
                        }
                    }
                }
            } else if (rot_out == 128u && (vocab_size & 127u) == 0u) {
                const uint32_t pair_id = sub_id >> 1;
                const uint32_t pair_half = sub_id & 1u;
                const uint32_t row_off = dlm->row_off;
                for (uint32_t g_base = cta * 4u; g_base < gr_lm; g_base += mega_ctas * 4u) {
                    const uint32_t g = g_base + sub_id;
                    uint32_t row = 0u;
                    bool valid = false;
                    const float lg = (g < gr_lm)
                        ? qwen4_v5_gemv_block64(st->x_i8_va, st->x_sc_va, st->lm_head_descs_va, g, sub_tid, 0u, row, valid)
                        : 0.0f;
                    if (g < gr_lm) {
                        smem.lm.unrot[pair_id][pair_half * 64u + sub_tid] = lg;
                    }
                    __syncthreads();
                    if ((g_base + pair_id * 2u) < gr_lm && pair_half == 0u && sub_tid < 32u) {
                        float a[4];
                        const float4 lv = *reinterpret_cast<const float4*>(&smem.lm.unrot[pair_id][lane * 4u]);
                        a[0] = lv.x; a[1] = lv.y; a[2] = lv.z; a[3] = lv.w;
                        hix2_fwht128_wave32_regs(a, lane);
                        const uint32_t base_r = (g_base + pair_id * 2u) * 64u + lane * 4u;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float u = a[i] * hix2_rademacher_sign(HIX2_SEED_ROW, row_off + base_r + static_cast<uint32_t>(i));
                            if (isnan(u)) u = -1.0e30f;
                            const uint32_t r = base_r + static_cast<uint32_t>(i);
                            if (do_sample) {
                                if (softcap > 0.0f) u = tanhf(u / softcap) * softcap;
                                a[i] = u;
                            } else if (u > best_val || (u == best_val && r < best_idx)) {
                                best_val = u;
                                best_idx = r;
                            }
                        }
                        if (do_sample) {
                            *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(st->logits_va) + base_r) = make_float4(a[0], a[1], a[2], a[3]);
                        }
                    }
                    if (g_base + mega_ctas * 4u < gr_lm) __syncthreads();
                }
            } else {
                G_PTR(float) logits_p = reinterpret_cast<G_PTR(float)>(st->logits_va);
                for (uint32_t g = cta * 4u + sub_id; g < gr_lm; g += mega_ctas * 4u) {
                    uint32_t row = 0u;
                    bool valid = false;
                    const float lg = qwen4_v5_gemv_block64(st->x_i8_va, st->x_sc_va, st->lm_head_descs_va, g, sub_tid, 0u, row, valid);
                    if (valid) logits_p[row] = lg;
                }
                mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
                qwen4_v5_unrot128(st->logits_va, vocab_size, dlm->row_off, true, global_wave, total_waves, lane);
                mega_grid_sync<true, false>(state_va, &s_loop.step_gen);

                const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                for (uint32_t row = cta * kMegaThreads + tid; row < vocab_size; row += g_stride) {
                    float lg = logits_p[row];
                    if (isnan(lg)) lg = -1.0e30f;
                    if (do_sample) {
                        if (softcap > 0.0f) lg = tanhf(lg / softcap) * softcap;
                        logits_p[row] = lg;
                    } else if (lg > best_val || (lg == best_val && row < best_idx)) {
                        best_val = lg;
                        best_idx = row;
                    }
                }
            }

            if (!do_sample) {
                // Reduce per-thread -> per-wave -> per-CTA
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor(best_val, off, 32);
                    const uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(best_idx), off, 32));
                    if (ov > best_val || (ov == best_val && oi < best_idx)) {
                        best_val = ov;
                        best_idx = oi;
                    }
                }
                if (lane == 0u) {
                    smem.lm.val[wave] = best_val;
                    smem.lm.idx[wave] = best_idx;
                }
                __syncthreads();
                if (tid == 0u) {
                    float c_val = smem.lm.val[0];
                    uint32_t c_idx = smem.lm.idx[0];
                    for (uint32_t w = 1u; w < kMegaWaves; ++w) {
                        if (smem.lm.val[w] > c_val || (smem.lm.val[w] == c_val && smem.lm.idx[w] < c_idx)) {
                            c_val = smem.lm.val[w];
                            c_idx = smem.lm.idx[w];
                        }
                    }
                    reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[cta] = c_val;
                    reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[cta] = c_idx;
                }
            }
            mega_grid_sync<true, false>(state_va, &s_loop.step_gen);
            mega_prof_mark<EnableProfile>(state_va, 17u, cta, tid);
        }

        if (__builtin_expect(hix2_mega_sync_aborted(s_loop.step_gen), 0)) {
            if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
                G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                G_PTR(Hix2Qwen4StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4StepPacket)>(st->step_pkt_va);
                pkt->status = HIX2_QWEN4_STEP_STATUS_ABORT;
                pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                __hip_atomic_store(&pkt->complete_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            break;
        }

        if (uniform_u32(s_loop.cta) == 0u) {
            G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
            const bool do_sample = (s_loop.temperature > 0.0f && s_loop.top_k != 1u);
            if (do_sample) {
                const uint32_t sampled = hix2_mega_sample_logits_ni(
                    reinterpret_cast<G_PTR(float)>(st->logits_va),
                    uniform_u32(st->vocab_size),
                    s_loop.temperature, s_loop.top_p, s_loop.top_k, s_loop.rand_u01,
                    &smem.sample);
                if (static_cast<uint32_t>(threadIdx.x) == 0u) {
                    mega_prof_mark<EnableProfile>(state_va, 18u, 0u, 0u);
                    G_PTR(Hix2Qwen4StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4StepPacket)>(st->step_pkt_va);
                    pkt->out_token_id = sampled;
                    pkt->status = HIX2_QWEN4_STEP_STATUS_OK;
                    pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                    __hip_atomic_store(&pkt->complete_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            } else if (static_cast<uint32_t>(threadIdx.x) == 0u) {
                mega_prof_mark<EnableProfile>(state_va, 18u, 0u, 0u);
                G_PTR(Hix2Qwen4StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4StepPacket)>(st->step_pkt_va);
                G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va);
                G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va);
                float g_val = hix2_load_f32_glc(&av[0]);
                uint32_t g_idx = hix2_load_u32_glc(&ai[0]);
                const uint32_t mc = uniform_u32(st->mega_ctas);
                for (uint32_t c = 1u; c < mc; ++c) {
                    const float cv = hix2_load_f32_glc(&av[c]);
                    const uint32_t ci = hix2_load_u32_glc(&ai[c]);
                    if (cv > g_val || (cv == g_val && ci < g_idx)) {
                        g_val = cv;
                        g_idx = ci;
                    }
                }
                pkt->out_token_id = g_idx;
                pkt->status = HIX2_QWEN4_STEP_STATUS_OK;
                pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                __hip_atomic_store(&pkt->complete_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        __syncthreads();
    }

#undef Q4_PHASE_WAVES
#undef Q4_PHASE_CTA_TID
}

} // namespace

extern "C" __global__ __launch_bounds__(kMegaThreads)
__attribute__((amdgpu_waves_per_eu(8, 16)))
void hix2_qwen4_decode_megakernel(Hix2Qwen4MegaLaunchArgs launch_args) {
    qwen4_decode_megakernel_impl<false>(launch_args);
}

extern "C" __global__ __launch_bounds__(kMegaThreads)
__attribute__((amdgpu_waves_per_eu(8, 16)))
void hix2_qwen4_decode_megakernel_prof(Hix2Qwen4MegaLaunchArgs launch_args) {
    qwen4_decode_megakernel_impl<true>(launch_args);
}
