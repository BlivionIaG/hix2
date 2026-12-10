#include "hix2_abi.h"
#include "hix2_hi2_v5.h"
#include "hix2_mega_sync.h"
#include "hix2_qwen4.h"

static constexpr int kVerifyThreads = 256;
static constexpr int kVerifyWaves = 8;

#define L_PTR(T) T*
#define L_CPTR(T) const T*

#define v_uniform_u32 hix2_uniform_u32<false>
#define v_uniform_u64 hix2_uniform_u64<false>
#define v_phase_u32 hix2_phase_u32
#define v_block_sum_256 hix2_block_sum_256_f32
#define v_scale_to_f16 hix2_v5_scale_to_f16
#define v_apply_rope_128 hix2_apply_partial_neox_rope_128
#define v_nonneg_f32_to_u32 hix2_nonneg_f32_to_u32

namespace {

__shared__ union {
    float red[8];
    struct {
        union {
            float lds_fwht[8 * 128];
            alignas(16) float lds_tiles[4096];
        };
        float s_am[8];
    } fwht;
    struct {
        alignas(16) uint4 s_x4[1024];
        alignas(16) uint16_t s_u16[1024];
        float lds_red[8];
    } hc;
    union {
        struct {
            alignas(16) uint4 x_i8[960];
            int32_t s_red[4][192];
        };
        alignas(16) uint4 x_i8_full[1024];
    } sk;
    struct {
        uint4 xs4[1024];
        float pair_red[4][8];
    } gemv;
    struct {
        float s_q[4][128];
        float s_k[4][128];
        float s_v[4][64];
        float s_red[2][4];
        float s_decay[4];
        float s_beta[4];
    } gdn_rec;
    struct {
        float s_red[2][4];
        alignas(16) uint16_t idx_ring[8][128];
    } qsa_prep;
    struct {
        alignas(16) uint4 s_q[64];
        uint32_t s_hist[256];
        uint32_t s_prefix_ok;
        uint32_t s_thresh;
        uint32_t s_gt_count;
    } topk;
    struct {
        uint32_t sx_u32[2048];
        float s_logits[4][256];
        uint32_t rids[32];
        float rwts[32];
        uint32_t uniq_eids[32];
        uint32_t uniq_masks[32];
        uint16_t uniq_pairs[32 * 4];
        uint8_t uniq_map[256];
    } router;
    struct {
        float lds_red[8];
        float s_alpha[16];
    } moe_comb;
    struct {
        alignas(16) uint4 x_i8[512];
        union {
            float unrot[4][2][128];
            int32_t s_red[4][192];
        };
        float val[4][kVerifyWaves];
        uint32_t idx[4][kVerifyWaves];
    } lm;
} smem;

template <bool C, typename T, typename F>
struct VSelectType {
    using type = T;
};

template <typename T, typename F>
struct VSelectType<false, T, F> {
    using type = F;
};

__device__ __forceinline__ G_CPTR(Hix2Qwen4VerifyState) uniform_vst(uint64_t state_va) {
    return reinterpret_cast<G_CPTR(Hix2Qwen4VerifyState)>(hix2_uniform_u64<false>(state_va));
}

__device__ __forceinline__ float v_exp_f32(float x) {
    return hw_exp2_f32(x * HIX2_LOG2E);
}

__device__ __forceinline__ float v_sigmoid_f32(float x) {
    return 1.0f / (1.0f + hw_exp2_f32(-x * HIX2_LOG2E));
}

__device__ __forceinline__ float v_tanh_f32(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return 1.0f - 2.0f / (hw_exp2_f32((2.0f * HIX2_LOG2E) * x) + 1.0f);
}

__device__ __forceinline__ float v_softplus_f32(float x) {
    if (x > 20.0f) return x;
    return __builtin_amdgcn_logf(1.0f + hw_exp2_f32(x * HIX2_LOG2E)) / HIX2_LOG2E;
}

__device__ __forceinline__ uint32_t verify_in_bank(uint32_t base_bank, uint32_t t) {
    // 4-bank invariant: t=0->b, t=1->(b+1)&3, t=2->(b+2)&3, t=3->(b+3)&3; step reads b_in0 for t=0 and chains forward.
    (void)t;
    return base_bank & 3u;
}

__device__ __forceinline__ uint32_t verify_out_bank(uint32_t base_bank, uint32_t t) {
    return (base_bank + t) & 3u;
}

__device__ __forceinline__ void verify_prof_mark(
    uint64_t state_va,
    uint32_t bucket,
    uint32_t cta,
    uint32_t tid,
    L_PTR(uint64_t) prof_clk) {
    if (hix2_uniform_u32<true>(cta) == 0u && tid == 0u) {
        const uint64_t now = gpu_wall_clock64();
        const uint64_t dt = now - *prof_clk;
        *prof_clk = now;
        G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
        G_PTR(uint64_t) prof = reinterpret_cast<G_PTR(uint64_t)>(st->step_pkt_va + 256ull);
        prof[bucket] += dt;
    }
}

template <bool InvVec = true, bool InvSmem = true, bool IsIdleSync = false>
__device__ __forceinline__ void verify_grid_sync(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen) {
    hix2_mega_grid_sync_striped<Hix2Qwen4VerifyState, InvVec, InvSmem, 0u, false, IsIdleSync>(state_va, lds_step_gen);
}

__device__ __forceinline__ float v_block_sum_128_half(
    float v,
    uint32_t half,
    uint32_t wave_in_half,
    uint32_t lane,
    L_PTR(float) lds_red_4) {
    (void)half;
    return hix2_block_sum_128_f32(v, static_cast<int>(wave_in_half), static_cast<int>(lane), lds_red_4);
}

__device__ __forceinline__ bool v5_quant_matches_v(uint64_t desc_a_va, uint64_t desc_b_va) {
    G_CPTR(Hix2Hi2V5Desc) a = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_a_va);
    G_CPTR(Hix2Hi2V5Desc) b = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_b_va);
    return (a->rot_in == b->rot_in) &&
           (a->col_off == b->col_off) &&
           (a->inv_col_scale_va == b->inv_col_scale_va);
}

// Multi-token (M=1..4) weight-reused FP16 GEMM using LDS staging of x[0..m-1].
// When m * (k_cols/8) <= 1024 and aligned, stages all m tokens into smem_xs4 once per CTA
// and streams each weight row ONCE across all active tokens.
__device__ __forceinline__ void dense_gemm_f16_lds_m(
    uint64_t x_va,
    uint64_t w_va,
    uint64_t out_f16_va,
    uint32_t m_tokens,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t out_stride_elems,
    uint32_t out_tok_off,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane,
    L_PTR(uint4) smem_xs4) {
    (void)cta;
    (void)mega_ctas;
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_f16_va);
    const uint32_t n_v4 = v_uniform_u32(k_cols >> 3);
    const bool can_v4 = ((k_cols & 7u) == 0u) && (((x_va | w_va) & 15ull) == 0ull);

    if (can_v4 && (m_tokens * n_v4 <= 1024u)) {
        const uint32_t tot_x4 = v_uniform_u32(m_tokens * n_v4);
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_va);
        for (uint32_t p = tid; p < tot_x4; p += kVerifyThreads) {
            smem_xs4[p] = x4[p];
        }
        __syncthreads();

        #pragma nounroll
        for (uint32_t r = global_wave; r < n_rows; r = v_uniform_u32(r + total_waves)) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t p = lane; p < n_v4; p += 32u) {
                const uint4 wv = hix2_load_u4_slc(&w4[p]);
                {
                    const uint4 xv = smem_xs4[p];
                    s0 = hix2_dot2_u32(xv.x, wv.x, s0);
                    s0 = hix2_dot2_u32(xv.y, wv.y, s0);
                    s0 = hix2_dot2_u32(xv.z, wv.z, s0);
                    s0 = hix2_dot2_u32(xv.w, wv.w, s0);
                }
                if (m_tokens > 1u) {
                    const uint4 xv = smem_xs4[n_v4 + p];
                    s1 = hix2_dot2_u32(xv.x, wv.x, s1);
                    s1 = hix2_dot2_u32(xv.y, wv.y, s1);
                    s1 = hix2_dot2_u32(xv.z, wv.z, s1);
                    s1 = hix2_dot2_u32(xv.w, wv.w, s1);
                }
                if (m_tokens > 2u) {
                    const uint4 xv = smem_xs4[2u * n_v4 + p];
                    s2 = hix2_dot2_u32(xv.x, wv.x, s2);
                    s2 = hix2_dot2_u32(xv.y, wv.y, s2);
                    s2 = hix2_dot2_u32(xv.z, wv.z, s2);
                    s2 = hix2_dot2_u32(xv.w, wv.w, s2);
                }
                if (m_tokens > 3u) {
                    const uint4 xv = smem_xs4[3u * n_v4 + p];
                    s3 = hix2_dot2_u32(xv.x, wv.x, s3);
                    s3 = hix2_dot2_u32(xv.y, wv.y, s3);
                    s3 = hix2_dot2_u32(xv.z, wv.z, s3);
                    s3 = hix2_dot2_u32(xv.w, wv.w, s3);
                }
            }
            s0 = hix2_wave_sum_f32(s0);
            if (m_tokens > 1u) s1 = hix2_wave_sum_f32(s1);
            if (m_tokens > 2u) s2 = hix2_wave_sum_f32(s2);
            if (m_tokens > 3u) s3 = hix2_wave_sum_f32(s3);
            if (lane == 0u) {
                out_p[static_cast<uint64_t>(0u) * out_stride_elems + out_tok_off + r] = hix2_f2h_bits(s0);
                if (m_tokens > 1u) out_p[static_cast<uint64_t>(1u) * out_stride_elems + out_tok_off + r] = hix2_f2h_bits(s1);
                if (m_tokens > 2u) out_p[static_cast<uint64_t>(2u) * out_stride_elems + out_tok_off + r] = hix2_f2h_bits(s2);
                if (m_tokens > 3u) out_p[static_cast<uint64_t>(3u) * out_stride_elems + out_tok_off + r] = hix2_f2h_bits(s3);
            }
        }
        return;
    }

    // Large K fallback (e.g., if HCH > 8192): stream per token using LDS slice.
    for (uint32_t t = 0u; t < m_tokens; ++t) {
        if (can_v4 && n_v4 <= 1024u) {
            if (t > 0u) __syncthreads();
            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_va) + static_cast<uint64_t>(t) * n_v4;
            for (uint32_t p = tid; p < n_v4; p += kVerifyThreads) smem_xs4[p] = x4[p];
            __syncthreads();
            for (uint32_t r = global_wave; r < n_rows; r = v_uniform_u32(r + total_waves)) {
                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r) * n_v4;
                float s0 = 0.0f;
                for (uint32_t p = lane; p < n_v4; p += 32u) {
                    const uint4 xv = smem_xs4[p];
                    const uint4 wv = hix2_load_u4_slc(&w4[p]);
                    s0 = hix2_dot2_u32(xv.x, wv.x, s0);
                    s0 = hix2_dot2_u32(xv.y, wv.y, s0);
                    s0 = hix2_dot2_u32(xv.z, wv.z, s0);
                    s0 = hix2_dot2_u32(xv.w, wv.w, s0);
                }
                s0 = hix2_wave_sum_f32(s0);
                if (lane == 0u) out_p[static_cast<uint64_t>(t) * out_stride_elems + out_tok_off + r] = hix2_f2h_bits(s0);
            }
        } else {
            const uint32_t n_pairs = v_uniform_u32(k_cols >> 1);
            G_CPTR(uint32_t) x32 = reinterpret_cast<G_CPTR(uint32_t)>(x_va) + static_cast<uint64_t>(t) * n_pairs;
            for (uint32_t r = global_wave; r < n_rows; r = v_uniform_u32(r + total_waves)) {
                G_CPTR(uint32_t) w32 = reinterpret_cast<G_CPTR(uint32_t)>(w_va) + static_cast<uint64_t>(r) * n_pairs;
                float acc = 0.0f;
                for (uint32_t p = lane; p < n_pairs; p += 32u) {
                    acc = hix2_dot2_u32(x32[p], w32[p], acc);
                }
                acc = hix2_wave_sum_f32(acc);
                if (lane == 0u) out_p[static_cast<uint64_t>(t) * out_stride_elems + out_tok_off + r] = hix2_f2h_bits(acc);
            }
        }
    }
}

__device__ __forceinline__ void verify_v5_fwht_quant_row(
    uint64_t x_va,
    uint64_t inv_col_scale_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t pid_in,
    uint32_t pid_out,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    L_PTR(float) lds_fwht_flat,
    L_PTR(float) s_am,
    L_PTR(float) lds_tiles) {
    // Offset input (pid_in) and output (pid_out) independently, passing pid=0 to hix2_v5_fwht_quant_row.
    const uint64_t in_row_elems = (sw_mode != HIX2_ACT_SWIGLU_NONE) ? (2ull * k_cols) : static_cast<uint64_t>(k_cols);
    const uint64_t x_row_va = x_va + static_cast<uint64_t>(pid_in) * in_row_elems * 2ull;
    const uint64_t out_i8_row_va = out_i8_va + static_cast<uint64_t>(pid_out) * k_cols;
    const uint64_t out_sc_row_va = out_sc_va + static_cast<uint64_t>(pid_out) * 4ull;
    hix2_v5_fwht_quant_row<false>(
        x_row_va, inv_col_scale_va, 0ull, 0ull, out_i8_row_va, out_sc_row_va,
        0u, 1u, 1u, k_cols, rot_in, sw_mode, col_off, HIX2_SEED_COL,
        0.0f, 0.0f, lds_fwht_flat, s_am, lds_tiles);
}

// Weight-reused HI2 v5 dot product across M_act <= 4 rows (`x_i8_base + x_row_idx[k] * k_cols`).
// Unpacks weight codes (8b/4b/3b/2b) ONCE and accumulates sdot4 across all active rows.
struct V5DotAcc4 {
    int32_t a0;
    int32_t a1;
    int32_t a2;
    int32_t a3;
};

template <uint32_t MFixed, bool XInLds = false>
__device__ __forceinline__ V5DotAcc4 verify_v5_dot_block64_range_m(
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t g,
    uint64_t x_src,
    uint32_t xr0,
    uint32_t xr1,
    uint32_t xr2,
    uint32_t xr3,
    uint32_t sub_tid,
    uint32_t split_idx,
    uint32_t n_splits) {
    using XPtr4 = typename VSelectType<XInLds, L_CPTR(uint4), const __attribute__((address_space(4))) uint4*>::type;
    using XPtr2 = typename VSelectType<XInLds, L_CPTR(uint2), const __attribute__((address_space(4))) uint2*>::type;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
#if defined(HIX2_RDNA2)
    G_CPTR(uint32_t) w_blk = reinterpret_cast<G_CPTR(uint32_t)>(
        v_uniform_u64(reinterpret_cast<uint64_t>(reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off)));
#else
    G_CPTR(uint32_t) w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
#endif

    XPtr4 x_base = [&]() __attribute__((always_inline)) {
        if constexpr (XInLds) {
            return &smem.sk.x_i8_full[static_cast<uint32_t>(x_src)];
        } else {
            return reinterpret_cast<XPtr4>(v_uniform_u64(x_src));
        }
    }();
    const uint32_t k_v4 = v_uniform_u32(k_cols >> 4);
    const uint32_t xo0 = v_uniform_u32(xr0 * k_v4);
    const uint32_t xo1 = (MFixed > 1u) ? v_uniform_u32(xr1 * k_v4) : 0u;
    const uint32_t xo2 = (MFixed > 2u) ? v_uniform_u32(xr2 * k_v4) : 0u;
    const uint32_t xo3 = (MFixed > 3u) ? v_uniform_u32(xr3 * k_v4) : 0u;

    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    if (nb == 8u) {
        const uint32_t n_it = k_cols >> 4;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (n_it * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? n_it : (n_it * (split_idx + 1u)) / n_splits;
        uint32_t wi = lo;
        if constexpr (MFixed <= 2u) {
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
                auto dot2 = [&](int32_t& a, uint32_t xo) __attribute__((always_inline)) {
                    const uint4 xa = x_base[xo + wi];
                    const uint4 xb = x_base[xo + wi + 1u];
                    a = sdot4_i8(w0, static_cast<int32_t>(xa.x), a);
                    a = sdot4_i8(w1, static_cast<int32_t>(xa.y), a);
                    a = sdot4_i8(w2, static_cast<int32_t>(xa.z), a);
                    a = sdot4_i8(w3, static_cast<int32_t>(xa.w), a);
                    a = sdot4_i8(w4, static_cast<int32_t>(xb.x), a);
                    a = sdot4_i8(w5, static_cast<int32_t>(xb.y), a);
                    a = sdot4_i8(w6, static_cast<int32_t>(xb.z), a);
                    a = sdot4_i8(w7, static_cast<int32_t>(xb.w), a);
                };
                dot2(acc0, xo0);
                if constexpr (MFixed > 1u) dot2(acc1, xo1);
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t bw = wi * 4u;
            const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw + 0u) * 64u + sub_tid));
            const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw + 1u) * 64u + sub_tid));
            const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw + 2u) * 64u + sub_tid));
            const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(bw + 3u) * 64u + sub_tid));
            auto dot1 = [&](int32_t& a, uint32_t xo) __attribute__((always_inline)) {
                const uint4 xv = x_base[xo + wi];
                a = sdot4_i8(w0, static_cast<int32_t>(xv.x), a);
                a = sdot4_i8(w1, static_cast<int32_t>(xv.y), a);
                a = sdot4_i8(w2, static_cast<int32_t>(xv.z), a);
                a = sdot4_i8(w3, static_cast<int32_t>(xv.w), a);
            };
            dot1(acc0, xo0);
            if constexpr (MFixed > 1u) dot1(acc1, xo1);
            if constexpr (MFixed > 2u) dot1(acc2, xo2);
            if constexpr (MFixed > 3u) dot1(acc3, xo3);
        }
    } else if (nb == 4u) {
        const uint32_t nw = k_cols >> 3;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (nw * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? nw : (nw * (split_idx + 1u)) / n_splits;
        const uint32_t cb0 = hix2_readfirst_u32(desc->cb4_i8[0]);
        const uint32_t cb1 = hix2_readfirst_u32(desc->cb4_i8[1]);
        const uint32_t cb2 = hix2_readfirst_u32(desc->cb4_i8[2]);
        const uint32_t cb3 = hix2_readfirst_u32(desc->cb4_i8[3]);
        XPtr2 x2_base = reinterpret_cast<XPtr2>(x_base);
        const uint32_t x2o0 = xo0 * 2u;
        const uint32_t x2o1 = xo1 * 2u;
        const uint32_t x2o2 = xo2 * 2u;
        const uint32_t x2o3 = xo3 * 2u;
        uint32_t wi = lo;
        if ((wi < hi) && ((wi & 1u) != 0u)) {
            const uint32_t w = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q0, q1;
            hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
            auto dot_u2 = [&](int32_t& a, uint32_t x2o) __attribute__((always_inline)) {
                const uint2 xv = x2_base[x2o + wi];
                a = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), a);
                a = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), a);
            };
            dot_u2(acc0, x2o0);
            if constexpr (MFixed > 1u) dot_u2(acc1, x2o1);
            if constexpr (MFixed > 2u) dot_u2(acc2, x2o2);
            if constexpr (MFixed > 3u) dot_u2(acc3, x2o3);
            ++wi;
        }
        for (; wi + 4u <= hi; wi += 4u) {
            const uint32_t w0 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid);
            const uint32_t w3 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid);
            const uint32_t v4i = wi >> 1;
            {
                uint32_t q0, q1, q2, q3;
                hix2_v5_unpack_i4_2(w0, cb0, cb1, cb2, cb3, q0, q1);
                hix2_v5_unpack_i4_2(w1, cb0, cb1, cb2, cb3, q2, q3);
                auto dot_xa = [&](int32_t& a, uint32_t xo) __attribute__((always_inline)) {
                    const uint4 xv = x_base[xo + v4i];
                    a = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), a);
                    a = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), a);
                    a = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), a);
                    a = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), a);
                };
                dot_xa(acc0, xo0);
                if constexpr (MFixed > 1u) dot_xa(acc1, xo1);
                if constexpr (MFixed > 2u) dot_xa(acc2, xo2);
                if constexpr (MFixed > 3u) dot_xa(acc3, xo3);
            }
            {
                uint32_t q0, q1, q2, q3;
                hix2_v5_unpack_i4_2(w2, cb0, cb1, cb2, cb3, q0, q1);
                hix2_v5_unpack_i4_2(w3, cb0, cb1, cb2, cb3, q2, q3);
                auto dot_xb = [&](int32_t& a, uint32_t xo) __attribute__((always_inline)) {
                    const uint4 xv = x_base[xo + v4i + 1u];
                    a = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), a);
                    a = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), a);
                    a = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), a);
                    a = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), a);
                };
                dot_xb(acc0, xo0);
                if constexpr (MFixed > 1u) dot_xb(acc1, xo1);
                if constexpr (MFixed > 2u) dot_xb(acc2, xo2);
                if constexpr (MFixed > 3u) dot_xb(acc3, xo3);
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q0, q1;
            hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
            auto dot_u2 = [&](int32_t& a, uint32_t x2o) __attribute__((always_inline)) {
                const uint2 xv = x2_base[x2o + wi];
                a = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), a);
                a = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), a);
            };
            dot_u2(acc0, x2o0);
            if constexpr (MFixed > 1u) dot_u2(acc1, x2o1);
            if constexpr (MFixed > 2u) dot_u2(acc2, x2o2);
            if constexpr (MFixed > 3u) dot_u2(acc3, x2o3);
        }
    } else if (nb == 3u) {
        const uint32_t n_grp = k_cols >> 5;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (n_grp * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? n_grp : (n_grp * (split_idx + 1u)) / n_splits;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        for (uint32_t gi = lo; gi < hi; ++gi) {
            const uint32_t w0 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + sub_tid);
            {
                uint32_t q[4];
                hix2_v5_unpack_i3_4_lo(w0, w1, cb3_pos, cb3_neg, q);
                auto dot_lo = [&](int32_t& a, uint32_t xo) __attribute__((always_inline)) {
                    const uint4 xa = x_base[xo + gi * 2u + 0u];
                    a = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa.x), a);
                    a = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa.y), a);
                    a = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa.z), a);
                    a = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa.w), a);
                };
                dot_lo(acc0, xo0);
                if constexpr (MFixed > 1u) dot_lo(acc1, xo1);
                if constexpr (MFixed > 2u) dot_lo(acc2, xo2);
                if constexpr (MFixed > 3u) dot_lo(acc3, xo3);
            }
            {
                uint32_t q[4];
                hix2_v5_unpack_i3_4_hi(w1, w2, cb3_pos, cb3_neg, q);
                auto dot_hi = [&](int32_t& a, uint32_t xo) __attribute__((always_inline)) {
                    const uint4 xb = x_base[xo + gi * 2u + 1u];
                    a = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xb.x), a);
                    a = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xb.y), a);
                    a = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xb.z), a);
                    a = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xb.w), a);
                };
                dot_hi(acc0, xo0);
                if constexpr (MFixed > 1u) dot_hi(acc1, xo1);
                if constexpr (MFixed > 2u) dot_hi(acc2, xo2);
                if constexpr (MFixed > 3u) dot_hi(acc3, xo3);
            }
        }
    } else {
        const uint32_t nw = k_cols >> 4;
        const uint32_t lo = (n_splits <= 1u) ? 0u : (nw * split_idx) / n_splits;
        const uint32_t hi = (n_splits <= 1u) ? nw : (nw * (split_idx + 1u)) / n_splits;
        const uint32_t cb2_i8 = desc->cb2_i8;
        uint32_t wi = lo;
        for (; wi + 2u <= hi; wi += 2u) {
            const uint32_t w0 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid);
            const uint32_t ws[2] = { w0, w1 };
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                uint32_t q[4];
                hix2_v5_unpack_i2_4(ws[j], cb2_i8, q);
                auto dot_i2 = [&](int32_t& a, uint32_t xo) __attribute__((always_inline)) {
                    const uint4 xv = x_base[xo + wi + j];
                    a = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xv.x), a);
                    a = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xv.y), a);
                    a = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xv.z), a);
                    a = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xv.w), a);
                };
                dot_i2(acc0, xo0);
                if constexpr (MFixed > 1u) dot_i2(acc1, xo1);
                if constexpr (MFixed > 2u) dot_i2(acc2, xo2);
                if constexpr (MFixed > 3u) dot_i2(acc3, xo3);
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<true>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q[4];
            hix2_v5_unpack_i2_4(w, cb2_i8, q);
            auto dot_i2 = [&](int32_t& a, uint32_t xo) __attribute__((always_inline)) {
                const uint4 xv = x_base[xo + wi];
                a = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xv.x), a);
                a = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xv.y), a);
                a = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xv.z), a);
                a = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xv.w), a);
            };
            dot_i2(acc0, xo0);
            if constexpr (MFixed > 1u) dot_i2(acc1, xo1);
            if constexpr (MFixed > 2u) dot_i2(acc2, xo2);
            if constexpr (MFixed > 3u) dot_i2(acc3, xo3);
        }
    }
    return { acc0, acc1, acc2, acc3 };
}

template <uint32_t MFixed, bool XInLds>
__device__ __forceinline__ V5DotAcc4 verify_v5_dot_m_fn(
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t g,
    uint64_t x_src,
    uint32_t xr0,
    uint32_t xr1,
    uint32_t xr2,
    uint32_t xr3,
    uint32_t sub_tid,
    uint32_t split_idx,
    uint32_t n_splits) {
    return verify_v5_dot_block64_range_m<MFixed, XInLds>(
        desc, g, x_src, xr0, xr1, xr2, xr3, sub_tid, split_idx, n_splits);
}

template <bool XInLds = false, bool AllowSingleRowFast = true>
__device__ __forceinline__ void verify_v5_dot_m(
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t g,
    uint64_t x_src,
    uint32_t m_active,
    const uint32_t (&x_row_idx)[4],
    uint32_t sub_tid,
    uint32_t split_idx,
    uint32_t n_splits,
    int32_t& acc0,
    int32_t& acc1,
    int32_t& acc2,
    int32_t& acc3) {
    V5DotAcc4 res;
    switch (m_active) {
        case 1u:
            res = verify_v5_dot_m_fn<1u, XInLds>(desc, g, x_src, x_row_idx[0], 0u, 0u, 0u, sub_tid, split_idx, n_splits);
            break;
        case 2u:
            res = verify_v5_dot_m_fn<2u, XInLds>(desc, g, x_src, x_row_idx[0], x_row_idx[1], 0u, 0u, sub_tid, split_idx, n_splits);
            break;
        case 3u:
            res = verify_v5_dot_m_fn<3u, XInLds>(desc, g, x_src, x_row_idx[0], x_row_idx[1], x_row_idx[2], 0u, sub_tid, split_idx, n_splits);
            break;
        default:
            res = verify_v5_dot_m_fn<4u, XInLds>(desc, g, x_src, x_row_idx[0], x_row_idx[1], x_row_idx[2], x_row_idx[3], sub_tid, split_idx, n_splits);
            break;
    }
    acc0 = res.a0;
    acc1 = res.a1;
    acc2 = res.a2;
    acc3 = res.a3;
}

template <bool SingleRow = false>
__device__ __forceinline__ void verify_v5_dot_block64_range_m4(
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t g,
    uint64_t x_i8_va,
    uint32_t m_active,
    const uint32_t (&x_row_idx)[4],
    uint32_t sub_tid,
    uint32_t split_idx,
    uint32_t n_splits,
    int32_t& acc0,
    int32_t& acc1,
    int32_t& acc2,
    int32_t& acc3) {
    if constexpr (SingleRow) {
        verify_v5_dot_m<false>(desc, g, x_i8_va, 1u, x_row_idx, sub_tid, split_idx, n_splits, acc0, acc1, acc2, acc3);
    } else {
        verify_v5_dot_m<false>(desc, g, x_i8_va, m_active, x_row_idx, sub_tid, split_idx, n_splits, acc0, acc1, acc2, acc3);
    }
}

template <bool SingleRow = false>
__device__ __forceinline__ void verify_v5_store_m4(
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t g,
    uint32_t sub_tid,
    uint64_t x_sc_va,
    uint64_t out_va,
    uint64_t out_stride_elems,
    uint64_t out_base_off_elems,
    uint32_t m_active,
    const uint32_t (&x_row_idx)[4],
    const uint32_t (&out_row_idx)[4],
    int32_t acc0,
    int32_t acc1,
    int32_t acc2,
    int32_t acc3) {
    const uint32_t row = g * 64u + sub_tid;
    if (row >= desc->r_total) return;
    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
    G_CPTR(float) xs_p = reinterpret_cast<G_CPTR(float)>(x_sc_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va) + out_base_off_elems + row;
    out_p[static_cast<uint64_t>(out_row_idx[0]) * out_stride_elems] =
        v_scale_to_f16(acc0, rs, xs_p[x_row_idx[0]]);
    if constexpr (!SingleRow) {
        if (m_active > 1u) {
            out_p[static_cast<uint64_t>(out_row_idx[1]) * out_stride_elems] =
                v_scale_to_f16(acc1, rs, xs_p[x_row_idx[1]]);
        }
        if (m_active > 2u) {
            out_p[static_cast<uint64_t>(out_row_idx[2]) * out_stride_elems] =
                v_scale_to_f16(acc2, rs, xs_p[x_row_idx[2]]);
        }
        if (m_active > 3u) {
            out_p[static_cast<uint64_t>(out_row_idx[3]) * out_stride_elems] =
                v_scale_to_f16(acc3, rs, xs_p[x_row_idx[3]]);
        }
    }
}

template <bool SingleRow = false, bool UseLdsX = false, uint32_t Splits = 1u, bool AllowSingleRowFast = false, typename BodyFn>
__device__ __forceinline__ void verify_v5_gemm_sk_dispatch_impl(
    uint32_t tot,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    L_PTR(int32_t) s_red,
    L_CPTR(uint4) x_lds,
    BodyFn&& resolve_work) {
    if constexpr (Splits <= 1u) {
        const uint32_t sub_id = tid >> 6;
        const uint32_t sub_tid = tid & 63u;
        for (uint32_t gi = sub_id * mega_ctas + cta; gi < tot; gi += mega_ctas * 4u) {
            uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull;
            uint64_t out_stride_elems = 0ull, out_base_off = 0ull;
            uint32_t g = 0u, m_act = 0u;
            uint32_t x_rows[4] = {0u, 0u, 0u, 0u};
            uint32_t out_rows[4] = {0u, 0u, 0u, 0u};
            resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, out_stride_elems, out_base_off, g, m_act, x_rows, out_rows);
            G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
            const uint32_t row = g * 64u + sub_tid;
            if (row < desc->r_total) {
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                const uint32_t m_eff = (AllowSingleRowFast && m_act == 1u) ? 1u : m_act;
                if constexpr (UseLdsX) {
                    verify_v5_dot_m<true, AllowSingleRowFast>(desc, g, x_i8_va, m_eff, x_rows, sub_tid, 0u, 1u, a0, a1, a2, a3);
                } else {
                    verify_v5_dot_m<false, AllowSingleRowFast>(desc, g, x_i8_va, m_eff, x_rows, sub_tid, 0u, 1u, a0, a1, a2, a3);
                }
                if constexpr (AllowSingleRowFast) {
                    if (m_act == 1u) {
                        verify_v5_store_m4<true>(desc, g, sub_tid, x_sc_va, out_va, out_stride_elems, out_base_off, 1u, x_rows, out_rows, a0, a1, a2, a3);
                    } else {
                        verify_v5_store_m4<false>(desc, g, sub_tid, x_sc_va, out_va, out_stride_elems, out_base_off, m_act, x_rows, out_rows, a0, a1, a2, a3);
                    }
                } else {
                    verify_v5_store_m4<false>(desc, g, sub_tid, x_sc_va, out_va, out_stride_elems, out_base_off, m_act, x_rows, out_rows, a0, a1, a2, a3);
                }
            }
        }
    } else if constexpr (Splits == 2u) {
        const uint32_t sub_id = tid >> 7;
        const uint32_t sk = (tid >> 6) & 1u;
        const uint32_t sub_tid = tid & 63u;
        const uint32_t full2 = v_uniform_u32((tot / (mega_ctas * 2u)) * (mega_ctas * 2u));
        const uint32_t rem2 = v_uniform_u32(tot - full2);
        const uint32_t end2 = (rem2 > 0u && rem2 <= mega_ctas) ? full2 : tot;
        const uint32_t sub_off = sub_id * mega_ctas;
        for (uint32_t gi0 = cta; gi0 < end2; gi0 += mega_ctas * 2u) {
            const uint32_t gi = gi0 + sub_off;
            uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull;
            uint64_t out_stride_elems = 0ull, out_base_off = 0ull;
            uint32_t g = 0u, m_act = 0u, row = 0u;
            uint32_t x_rows[4] = {0u, 0u, 0u, 0u};
            uint32_t out_rows[4] = {0u, 0u, 0u, 0u};
            bool valid = false;
            G_CPTR(Hix2Hi2V5Desc) desc = nullptr;
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (gi < end2) {
                resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, out_stride_elems, out_base_off, g, m_act, x_rows, out_rows);
                desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
                row = g * 64u + sub_tid;
                valid = (row < desc->r_total);
                if (valid) {
                    if constexpr (UseLdsX) {
                        verify_v5_dot_m<true, AllowSingleRowFast>(desc, g, x_i8_va, m_act, x_rows, sub_tid, sk, 2u, a0, a1, a2, a3);
                    } else {
                        verify_v5_dot_m<false, AllowSingleRowFast>(desc, g, x_i8_va, m_act, x_rows, sub_tid, sk, 2u, a0, a1, a2, a3);
                    }
                }
            }
            if (sk != 0u) {
                const uint32_t slot = sub_id * 64u + sub_tid;
                s_red[0u * 192u + slot] = a0;
                if (m_act > 1u || gi < end2) s_red[1u * 192u + slot] = a1;
                if (m_act > 2u || gi < end2) s_red[2u * 192u + slot] = a2;
                if (m_act > 3u || gi < end2) s_red[3u * 192u + slot] = a3;
            }
            __syncthreads();
            if (gi < end2 && sk == 0u && valid) {
                const uint32_t slot = sub_id * 64u + sub_tid;
                const int32_t s0 = a0 + s_red[0u * 192u + slot];
                const int32_t s1 = (m_act > 1u) ? (a1 + s_red[1u * 192u + slot]) : 0;
                const int32_t s2 = (m_act > 2u) ? (a2 + s_red[2u * 192u + slot]) : 0;
                const int32_t s3 = (m_act > 3u) ? (a3 + s_red[3u * 192u + slot]) : 0;
                verify_v5_store_m4(desc, g, sub_tid, x_sc_va, out_va, out_stride_elems, out_base_off, m_act, x_rows, out_rows, s0, s1, s2, s3);
            }
            if (gi0 + mega_ctas * 2u < end2) __syncthreads();
        }
        if (end2 < tot) {
            if (end2 > 0u) __syncthreads();
            const uint32_t sk4 = tid >> 6;
            const uint32_t gi = full2 + cta;
            if (gi < tot) {
                uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull;
                uint64_t out_stride_elems = 0ull, out_base_off = 0ull;
                uint32_t g = 0u, m_act = 0u;
                uint32_t x_rows[4] = {0u, 0u, 0u, 0u};
                uint32_t out_rows[4] = {0u, 0u, 0u, 0u};
                resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, out_stride_elems, out_base_off, g, m_act, x_rows, out_rows);
                G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
                const uint32_t row = g * 64u + sub_tid;
                const bool valid = (row < desc->r_total);
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                if (valid) {
                    if constexpr (UseLdsX) {
                        verify_v5_dot_m<true, AllowSingleRowFast>(desc, g, x_i8_va, m_act, x_rows, sub_tid, sk4, 4u, a0, a1, a2, a3);
                    } else {
                        verify_v5_dot_m<false, AllowSingleRowFast>(desc, g, x_i8_va, m_act, x_rows, sub_tid, sk4, 4u, a0, a1, a2, a3);
                    }
                }
                if (sk4 > 0u) {
                    const uint32_t slot = (sk4 - 1u) * 64u + sub_tid;
                    s_red[0u * 192u + slot] = a0;
                    s_red[1u * 192u + slot] = a1;
                    s_red[2u * 192u + slot] = a2;
                    s_red[3u * 192u + slot] = a3;
                }
                __syncthreads();
                if (sk4 == 0u && valid) {
                    const int32_t s0 = a0 + s_red[0u * 192u + sub_tid] + s_red[0u * 192u + 64u + sub_tid] + s_red[0u * 192u + 128u + sub_tid];
                    const int32_t s1 = (m_act > 1u) ? (a1 + s_red[1u * 192u + sub_tid] + s_red[1u * 192u + 64u + sub_tid] + s_red[1u * 192u + 128u + sub_tid]) : 0;
                    const int32_t s2 = (m_act > 2u) ? (a2 + s_red[2u * 192u + sub_tid] + s_red[2u * 192u + 64u + sub_tid] + s_red[2u * 192u + 128u + sub_tid]) : 0;
                    const int32_t s3 = (m_act > 3u) ? (a3 + s_red[3u * 192u + sub_tid] + s_red[3u * 192u + 64u + sub_tid] + s_red[3u * 192u + 128u + sub_tid]) : 0;
                    verify_v5_store_m4(desc, g, sub_tid, x_sc_va, out_va, out_stride_elems, out_base_off, m_act, x_rows, out_rows, s0, s1, s2, s3);
                }
            }
        }
    } else {
        const uint32_t sk = tid >> 6;
        const uint32_t sub_tid = tid & 63u;
        for (uint32_t gi = cta; gi < tot; gi += mega_ctas) {
            uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull;
            uint64_t out_stride_elems = 0ull, out_base_off = 0ull;
            uint32_t g = 0u, m_act = 0u;
            uint32_t x_rows[4] = {0u, 0u, 0u, 0u};
            uint32_t out_rows[4] = {0u, 0u, 0u, 0u};
            resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, out_stride_elems, out_base_off, g, m_act, x_rows, out_rows);
            G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
            const uint32_t row = g * 64u + sub_tid;
            const bool valid = (row < desc->r_total);
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (valid) {
                if constexpr (UseLdsX) {
                    verify_v5_dot_m<true, AllowSingleRowFast>(desc, g, x_i8_va, m_act, x_rows, sub_tid, sk, 4u, a0, a1, a2, a3);
                } else {
                    verify_v5_dot_m<false, AllowSingleRowFast>(desc, g, x_i8_va, m_act, x_rows, sub_tid, sk, 4u, a0, a1, a2, a3);
                }
            }
            if (sk > 0u) {
                const uint32_t slot = (sk - 1u) * 64u + sub_tid;
                s_red[0u * 192u + slot] = a0;
                s_red[1u * 192u + slot] = a1;
                s_red[2u * 192u + slot] = a2;
                s_red[3u * 192u + slot] = a3;
            }
            __syncthreads();
            if (sk == 0u && valid) {
                const int32_t s0 = a0 + s_red[0u * 192u + sub_tid] + s_red[0u * 192u + 64u + sub_tid] + s_red[0u * 192u + 128u + sub_tid];
                const int32_t s1 = (m_act > 1u) ? (a1 + s_red[1u * 192u + sub_tid] + s_red[1u * 192u + 64u + sub_tid] + s_red[1u * 192u + 128u + sub_tid]) : 0;
                const int32_t s2 = (m_act > 2u) ? (a2 + s_red[2u * 192u + sub_tid] + s_red[2u * 192u + 64u + sub_tid] + s_red[2u * 192u + 128u + sub_tid]) : 0;
                const int32_t s3 = (m_act > 3u) ? (a3 + s_red[3u * 192u + sub_tid] + s_red[3u * 192u + 64u + sub_tid] + s_red[3u * 192u + 128u + sub_tid]) : 0;
                verify_v5_store_m4(desc, g, sub_tid, x_sc_va, out_va, out_stride_elems, out_base_off, m_act, x_rows, out_rows, s0, s1, s2, s3);
            }
            if (gi + mega_ctas < tot) __syncthreads();
        }
    }
}

template <uint32_t Splits, bool AllowSingleRowFast = false, typename BodyFn>
__device__ __forceinline__ void verify_v5_gemm_sk_dispatch(
    uint32_t tot,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    L_PTR(int32_t) s_red,
    BodyFn&& resolve_work) {
    verify_v5_gemm_sk_dispatch_impl<false, false, Splits, AllowSingleRowFast>(
        tot, cta, mega_ctas, tid, s_red, nullptr, resolve_work);
}

template <uint32_t Splits, bool AllowSingleRowFast = false, typename BodyFn>
__device__ __forceinline__ void verify_v5_gemm_sk_dispatch_lds(
    uint32_t tot,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    L_PTR(int32_t) s_red,
    L_CPTR(uint4) x_lds,
    BodyFn&& resolve_work) {
    verify_v5_gemm_sk_dispatch_impl<false, true, Splits, AllowSingleRowFast>(
        tot, cta, mega_ctas, tid, s_red, x_lds, resolve_work);
}

template <bool AllowSingleRowFast = true, bool UseLdsX = false, typename BodyFn>
__device__ __forceinline__ void verify_v5_gemm_sk_dispatch_bal(
    uint32_t tot,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    L_PTR(int32_t) s_red,
    L_CPTR(uint4) x_lds,
    BodyFn&& resolve_work) {
    const uint32_t stride_g = v_uniform_u32(mega_ctas * 4u);
    const uint32_t full = v_uniform_u32((tot / stride_g) * stride_g);
    const uint32_t rem = v_uniform_u32(tot - full);
    if (full > 0u) {
        verify_v5_gemm_sk_dispatch_impl<false, UseLdsX, 1u, AllowSingleRowFast>(
            full, cta, mega_ctas, tid, s_red, x_lds, resolve_work);
    }
    if (rem > 0u) {
        if (rem > mega_ctas * 2u) {
            verify_v5_gemm_sk_dispatch_impl<false, UseLdsX, 1u, AllowSingleRowFast>(
                rem, cta, mega_ctas, tid, s_red, x_lds,
                [&](uint32_t gi, uint64_t& xi8, uint64_t& xsc, uint64_t& dva,
                    uint64_t& ova, uint64_t& ostr, uint64_t& ooff,
                    uint32_t& g, uint32_t& m_act, uint32_t (&xr)[4], uint32_t (&orr)[4]) {
                    resolve_work(full + gi, xi8, xsc, dva, ova, ostr, ooff, g, m_act, xr, orr);
                });
        } else {
            const uint32_t tail_splits = v_uniform_u32((rem <= mega_ctas) ? 4u : 2u);
            const uint32_t sub_id = (tail_splits == 4u) ? 0u : (tid >> 7);
            const uint32_t sk = (tail_splits == 4u) ? (tid >> 6) : ((tid >> 6) & 1u);
            const uint32_t sub_tid = tid & 63u;
            const uint32_t t_idx = (tail_splits == 4u) ? cta : (cta + sub_id * mega_ctas);
            const uint32_t gi = full + t_idx;
            uint64_t x_i8_va = 0ull, x_sc_va = 0ull, desc_va = 0ull, out_va = 0ull;
            uint64_t out_stride_elems = 0ull, out_base_off = 0ull;
            uint32_t g = 0u, m_act = 0u, row = 0u;
            uint32_t x_rows[4] = {0u, 0u, 0u, 0u};
            uint32_t out_rows[4] = {0u, 0u, 0u, 0u};
            bool valid = false;
            G_CPTR(Hix2Hi2V5Desc) desc = nullptr;
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (t_idx < rem) {
                resolve_work(gi, x_i8_va, x_sc_va, desc_va, out_va, out_stride_elems, out_base_off, g, m_act, x_rows, out_rows);
                desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
                row = g * 64u + sub_tid;
                valid = (row < desc->r_total);
                if (valid) {
                    if constexpr (UseLdsX) {
                        verify_v5_dot_m<true, AllowSingleRowFast>(desc, g, x_i8_va, m_act, x_rows, sub_tid, sk, tail_splits, a0, a1, a2, a3);
                    } else {
                        verify_v5_dot_m<false, AllowSingleRowFast>(desc, g, x_i8_va, m_act, x_rows, sub_tid, sk, tail_splits, a0, a1, a2, a3);
                    }
                }
            }
            if (sk > 0u) {
                const uint32_t slot = ((tail_splits == 4u) ? (sk - 1u) : sub_id) * 64u + sub_tid;
                s_red[0u * 192u + slot] = a0;
                s_red[1u * 192u + slot] = a1;
                s_red[2u * 192u + slot] = a2;
                s_red[3u * 192u + slot] = a3;
            }
            __syncthreads();
            if (t_idx < rem && sk == 0u && valid) {
                int32_t s0 = a0 + s_red[0u * 192u + sub_id * 64u + sub_tid];
                int32_t s1 = (m_act > 1u) ? (a1 + s_red[1u * 192u + sub_id * 64u + sub_tid]) : 0;
                int32_t s2 = (m_act > 2u) ? (a2 + s_red[2u * 192u + sub_id * 64u + sub_tid]) : 0;
                int32_t s3 = (m_act > 3u) ? (a3 + s_red[3u * 192u + sub_id * 64u + sub_tid]) : 0;
                if (tail_splits == 4u) {
                    s0 += s_red[0u * 192u + 64u + sub_tid] + s_red[0u * 192u + 128u + sub_tid];
                    if (m_act > 1u) s1 += s_red[1u * 192u + 64u + sub_tid] + s_red[1u * 192u + 128u + sub_tid];
                    if (m_act > 2u) s2 += s_red[2u * 192u + 64u + sub_tid] + s_red[2u * 192u + 128u + sub_tid];
                    if (m_act > 3u) s3 += s_red[3u * 192u + 64u + sub_tid] + s_red[3u * 192u + 128u + sub_tid];
                }
                verify_v5_store_m4(desc, g, sub_tid, x_sc_va, out_va, out_stride_elems, out_base_off, m_act, x_rows, out_rows, s0, s1, s2, s3);
            }
        }
    }
}

template <bool AllowSingleRowFast = true, typename BodyFn>
__device__ __forceinline__ void verify_v5_gemm_dispatch(
    uint32_t tot,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    BodyFn&& resolve_work) {
    verify_v5_gemm_sk_dispatch<1u, AllowSingleRowFast>(tot, cta, mega_ctas, tid, nullptr, resolve_work);
}

__device__ __forceinline__ uint32_t verify_v5_dense_grid_sk_out(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t desc_va,
    uint64_t out_va,
    uint32_t m_tokens,
    uint32_t H,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    L_PTR(uint4) s_xi8,
    L_PTR(uint4) s_xi8_full,
    L_PTR(int32_t) s_red) {
    (void)lds_step_gen;
    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    const uint32_t gr_o = v_uniform_u32((H + 63u) >> 6);
    const uint32_t k_v4 = v_uniform_u32(desc->k_cols >> 4);
    const uint32_t tot_x4 = v_uniform_u32(m_tokens * k_v4);
    uint32_t s_grid = (gr_o > 0u) ? ((mega_ctas * 4u) / gr_o) : 1u;
    if (s_grid > 24u) s_grid = 24u;
    const bool use_grid_fuse = (static_cast<uint32_t>(desc->rot_out) <= 1u) &&
                               (H == 2048u) && ((H & 7u) == 0u) &&
                               (((st->s_va | st->sub_out_va | desc->row_scale_va) & 15ull) == 0ull) &&
                               ((st->verify_logits_va & 15ull) == 0ull) &&
                               (s_grid > 1u) &&
                               (desc->k_cols >= s_grid * 32u) &&
                               (static_cast<uint64_t>(st->vocab_size) >= static_cast<uint64_t>(s_grid * H));
    if (use_grid_fuse) {
        const bool lds_ok = (tot_x4 <= 1024u);
        if (lds_ok) {
            G_CPTR(uint4) x4_g = reinterpret_cast<G_CPTR(uint4)>(x_i8_va);
            for (uint32_t p = tid; p < tot_x4; p += kVerifyThreads) s_xi8_full[p] = x4_g[p];
            __syncthreads();
        }
        const uint32_t sub_id = tid >> 6;
        const uint32_t sub_tid = tid & 63u;
        const uint32_t tot_blks = v_uniform_u32(gr_o * s_grid);
        const uint32_t x_rows[4] = {0u, 1u, 2u, 3u};
        G_PTR(int32_t) part_buf = reinterpret_cast<G_PTR(int32_t)>(st->verify_logits_va);
        for (uint32_t gi = cta * 4u + sub_id; gi < tot_blks; gi += mega_ctas * 4u) {
            const uint32_t sg = gi / gr_o;
            const uint32_t g = gi - sg * gr_o;
            const uint32_t row = g * 64u + sub_tid;
            if (row < desc->r_total && row < H) {
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                if (lds_ok) {
                    verify_v5_dot_m<true, false>(desc, g, 0ull, m_tokens, x_rows, sub_tid, sg, s_grid, a0, a1, a2, a3);
                } else {
                    verify_v5_dot_m<false, false>(desc, g, x_i8_va, m_tokens, x_rows, sub_tid, sg, s_grid, a0, a1, a2, a3);
                }
                const uint64_t sg_off = static_cast<uint64_t>(sg) * m_tokens * H + row;
                part_buf[sg_off + 0ull * H] = a0;
                if (m_tokens > 1u) part_buf[sg_off + 1ull * H] = a1;
                if (m_tokens > 2u) part_buf[sg_off + 2ull * H] = a2;
                if (m_tokens > 3u) part_buf[sg_off + 3ull * H] = a3;
            }
        }
        verify_grid_sync(state_va, lds_step_gen);

        const uint32_t tot_out = v_uniform_u32(m_tokens * H);
        const uint32_t g_stride = v_uniform_u32(mega_ctas * kVerifyThreads);
        G_CPTR(int32_t) part_c = reinterpret_cast<G_CPTR(int32_t)>(st->verify_logits_va);
        G_CPTR(float) rs_p = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        G_CPTR(float) xs_p = reinterpret_cast<G_CPTR(float)>(x_sc_va);
        G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va);
        const uint64_t m_stride_elems = static_cast<uint64_t>(tot_out);
        for (uint32_t idx = cta * kVerifyThreads + tid; idx < tot_out; idx += g_stride) {
            const uint32_t t = idx / H;
            const uint32_t row = idx - t * H;
            int32_t sum = 0;
            for (uint32_t sp = 0u; sp < s_grid; ++sp) {
                sum += part_c[static_cast<uint64_t>(sp) * m_stride_elems + idx];
            }
            out_p[idx] = v_scale_to_f16(sum, rs_p[row], xs_p[t]);
        }
        return 1u;
    }

    const bool lds_ok = (tot_x4 <= 960u);
    if (lds_ok) {
        G_CPTR(uint4) x4_g = reinterpret_cast<G_CPTR(uint4)>(x_i8_va);
        for (uint32_t p = tid; p < tot_x4; p += kVerifyThreads) s_xi8[p] = x4_g[p];
        __syncthreads();
    }
    L_CPTR(uint4) x_lds_ptr = s_xi8;
    auto resolve_dense = [&](uint32_t gi, uint64_t& xi8, uint64_t& xsc, uint64_t& dva,
                             uint64_t& ova, uint64_t& ostr, uint64_t& ooff,
                             uint32_t& g, uint32_t& m_act, uint32_t (&xr)[4], uint32_t (&orr)[4]) {
        xi8 = lds_ok ? 0ull : x_i8_va; xsc = x_sc_va; dva = desc_va;
        ova = out_va; ostr = H; ooff = 0ull; g = gi; m_act = m_tokens;
        for (uint32_t t = 0u; t < 4u; ++t) { xr[t] = t; orr[t] = t; }
    };
    if (lds_ok) {
        verify_v5_gemm_sk_dispatch_bal<true, true>(gr_o, cta, mega_ctas, tid, s_red, x_lds_ptr, resolve_dense);
    } else {
        verify_v5_gemm_sk_dispatch_bal<true, false>(gr_o, cta, mega_ctas, tid, s_red, nullptr, resolve_dense);
    }
    return 1u;
}

__device__ __forceinline__ void verify_v5_unrot128_rows(
    uint64_t va,
    uint32_t n_rows,
    uint32_t row_stride_elems,
    uint32_t sub_off_elems,
    uint32_t n_cols,
    uint32_t row_off,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    const uint32_t tiles = n_cols >> 7;
    const uint32_t tot_t = n_rows * tiles;
    for (uint32_t wt = global_wave; wt < tot_t; wt += total_waves) {
        const uint32_t r = wt / tiles;
        const uint32_t t = wt - r * tiles;
        const uint32_t tile_col = t * 128u + lane * 4u;
        const uint64_t off = static_cast<uint64_t>(r) * row_stride_elems + sub_off_elems + tile_col;
        const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(va) + off);
        const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
        float a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
        hix2_fwht128_wave32_regs(a, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] *= hix2_rademacher_sign(HIX2_SEED_ROW, row_off + tile_col + static_cast<uint32_t>(i));
        }
        *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(va) + off) =
            make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
    }
}

__device__ __forceinline__ void verify_hc_sublayer_in_m(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    uint32_t m_tokens,
    uint64_t hc_norm_va,
    uint64_t hc_down_va,
    uint64_t hc_up_va,
    uint64_t hc_inj_va,
    uint64_t out_va,
    L_PTR(float) lds_red,
    L_PTR(uint4) s_x4,
    L_PTR(uint16_t) s_u16,
    bool s_hat_ready) {
    const uint32_t cta = v_uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t tid = v_phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
    const uint32_t H = v_uniform_u32(st->hidden_size);
    const uint32_t HC = v_uniform_u32(st->hc_count);
    const uint32_t HCH = v_uniform_u32(HC * H);
    const uint32_t R_hc = v_uniform_u32(st->hc_lowrank);
    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
    const float inv_hc = st->inv_hc;
    const float eps = st->rms_eps;
    const uint32_t global_wave = v_uniform_u32(cta * kVerifyWaves + wave);
    const uint32_t total_waves = v_uniform_u32(mega_ctas * kVerifyWaves);

    // 1. Optional hc_norm over (t, c) in [m_tokens * HC]
    if (!s_hat_ready) {
        const uint32_t tot_tc = v_uniform_u32(m_tokens * HC);
        const bool fast_v4 = (H == 2048u) && (((st->s_va | hc_norm_va | st->s_hat_va) & 15ull) == 0ull);
        for (uint32_t tc = cta; tc < tot_tc; tc += mega_ctas) {
            const uint32_t t = tc / HC;
            const uint32_t c = tc - t * HC;
            const uint64_t off = (static_cast<uint64_t>(t) * HC + c) * H;
            G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + off;
            G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(hc_norm_va) + static_cast<uint64_t>(c) * H;
            G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + off;
            if (fast_v4) {
                const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x)[tid];
                const uint32_t xw[4] = { x4.x, x4.y, x4.z, x4.w };
                float sq = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float a, b;
                    hix2_unpack_h2_word(xw[k], a, b);
                    sq += a * a + b * b;
                }
                const float inv_rms = rsqrtf(v_block_sum_256(sq, lds_red) / static_cast<float>(H) + eps);
                const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(w)[tid];
                const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
                uint32_t ow[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float x0, x1, w0, w1;
                    hix2_unpack_h2_word(xw[k], x0, x1);
                    hix2_unpack_h2_word(ww[k], w0, w1);
                    ow[k] = hix2_pack_h2_bits((x0 * inv_rms) * (1.0f + w0), (x1 * inv_rms) * (1.0f + w1));
                }
                reinterpret_cast<G_PTR(uint4)>(out)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            } else {
                float sq = 0.0f;
                for (uint32_t i = tid; i < H; i += 256u) {
                    const float v = hix2_h_bits2f(x[i]);
                    sq += v * v;
                }
                const float inv_rms = rsqrtf(v_block_sum_256(sq, lds_red) / static_cast<float>(H) + eps);
                for (uint32_t i = tid; i < H; i += 256u) {
                    out[i] = hix2_f2h_bits((hix2_h_bits2f(x[i]) * inv_rms) * (1.0f + hix2_h_bits2f(w[i])));
                }
            }
            if (tc + mega_ctas < tot_tc) __syncthreads();
        }
        verify_grid_sync<true, false>(state_va, lds_step_gen);
    }

    // 2. hc_down_silu_inj: s_hat[m, HCH] -> hc_u[m, R_hc] (+ optional hc_inj[m, HC])
    {
        const uint32_t total_rows = v_uniform_u32(R_hc + ((hc_inj_va != 0ull) ? HC : 0u));
        const bool can_hc_v4 = ((HCH & 7u) == 0u) &&
                               (((st->s_hat_va | hc_down_va) & 15ull) == 0ull) &&
                               (hc_inj_va == 0ull || (hc_inj_va & 15ull) == 0ull);
        const uint32_t n_v4 = HCH >> 3;
        if (can_hc_v4 && total_rows >= mega_ctas) {
            G_CPTR(uint4) x_u4_base = reinterpret_cast<G_CPTR(uint4)>(st->s_hat_va);
            for (uint32_t row = cta; row < total_rows; row += mega_ctas) {
                const bool is_inj = (row >= R_hc);
                const uint32_t w_row = is_inj ? (row - R_hc) : row;
                const uint64_t w_va = is_inj ? hc_inj_va : hc_down_va;
                G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(w_row) * n_v4;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t p = tid; p < n_v4; p += kVerifyThreads) {
                    const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
                    {
                        const uint4 xv = x_u4_base[p];
                        a0 = hix2_dot2_u32(xv.x, wv.x, a0); a0 = hix2_dot2_u32(xv.y, wv.y, a0);
                        a0 = hix2_dot2_u32(xv.z, wv.z, a0); a0 = hix2_dot2_u32(xv.w, wv.w, a0);
                    }
                    if (m_tokens > 1u) {
                        const uint4 xv = x_u4_base[n_v4 + p];
                        a1 = hix2_dot2_u32(xv.x, wv.x, a1); a1 = hix2_dot2_u32(xv.y, wv.y, a1);
                        a1 = hix2_dot2_u32(xv.z, wv.z, a1); a1 = hix2_dot2_u32(xv.w, wv.w, a1);
                    }
                    if (m_tokens > 2u) {
                        const uint4 xv = x_u4_base[2u * n_v4 + p];
                        a2 = hix2_dot2_u32(xv.x, wv.x, a2); a2 = hix2_dot2_u32(xv.y, wv.y, a2);
                        a2 = hix2_dot2_u32(xv.z, wv.z, a2); a2 = hix2_dot2_u32(xv.w, wv.w, a2);
                    }
                    if (m_tokens > 3u) {
                        const uint4 xv = x_u4_base[3u * n_v4 + p];
                        a3 = hix2_dot2_u32(xv.x, wv.x, a3); a3 = hix2_dot2_u32(xv.y, wv.y, a3);
                        a3 = hix2_dot2_u32(xv.z, wv.z, a3); a3 = hix2_dot2_u32(xv.w, wv.w, a3);
                    }
                }
                a0 = hix2_wave_sum_f32(a0);
                if (m_tokens > 1u) a1 = hix2_wave_sum_f32(a1);
                if (m_tokens > 2u) a2 = hix2_wave_sum_f32(a2);
                if (m_tokens > 3u) a3 = hix2_wave_sum_f32(a3);
                if (lane == 0u) {
                    smem.gemv.pair_red[0][wave] = a0;
                    if (m_tokens > 1u) smem.gemv.pair_red[1][wave] = a1;
                    if (m_tokens > 2u) smem.gemv.pair_red[2][wave] = a2;
                    if (m_tokens > 3u) smem.gemv.pair_red[3][wave] = a3;
                }
                __syncthreads();
                if (wave < m_tokens && lane < 8u) {
                    float val = smem.gemv.pair_red[wave][lane];
                    val += __shfl_xor(val, 4, 32);
                    val += __shfl_xor(val, 2, 32);
                    val += __shfl_xor(val, 1, 32);
                    if (lane == 0u) {
                        const float gemv_f16 = hix2_round_f16_f(val);
                        if (is_inj) {
                            reinterpret_cast<G_PTR(uint16_t)>(st->hc_inj_va)[static_cast<uint64_t>(wave) * HC + w_row] = hix2_f2h_bits(gemv_f16);
                        } else {
                            const float v = gemv_f16 * inv_hc;
                            reinterpret_cast<G_PTR(uint16_t)>(st->hc_u_va)[static_cast<uint64_t>(wave) * R_hc + w_row] =
                                hix2_f2h_bits(v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E)));
                        }
                    }
                }
                if (row + mega_ctas < total_rows) __syncthreads();
            }
        } else if (can_hc_v4 && n_v4 <= 1024u) {
            const uint32_t half = tid >> 7;
            const uint32_t htid = tid & 127u;
            const uint32_t hwave = htid >> 5;
            const uint32_t hlane = htid & 31u;
            const uint32_t chunk_v4 = (m_tokens <= 1u) ? 1024u : ((m_tokens <= 2u) ? 512u : 256u); // fits m <= 4 in 16 KiB LDS!
            const uint32_t n_chunks = (n_v4 + chunk_v4 - 1u) / chunk_v4;
            const uint32_t max_pairs = v_uniform_u32((total_rows + 1u) >> 1);
            const uint32_t iters = v_uniform_u32((max_pairs + mega_ctas - 1u) / mega_ctas);
            for (uint32_t it = 0u; it < iters; ++it) {
                const uint32_t row = (it * mega_ctas + cta) * 2u + half;
                const bool active = (row < total_rows);
                const bool is_inj = active && (row >= R_hc);
                const uint32_t w_row = is_inj ? (row - R_hc) : row;
                const uint64_t w_va = is_inj ? hc_inj_va : hc_down_va;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                    const uint32_t c_start = ch * chunk_v4;
                    const uint32_t c_len = (c_start + chunk_v4 <= n_v4) ? chunk_v4 : (n_v4 - c_start);
                    if (it > 0u || ch > 0u) __syncthreads();
                    for (uint32_t idx = tid; idx < m_tokens * c_len; idx += kVerifyThreads) {
                        const uint32_t t = idx / c_len;
                        const uint32_t p = idx - t * c_len;
                        G_CPTR(uint4) xr = reinterpret_cast<G_CPTR(uint4)>(st->s_hat_va) + static_cast<uint64_t>(t) * n_v4 + c_start;
                        s_x4[t * c_len + p] = xr[p];
                    }
                    __syncthreads();
                    if (active) {
                        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(w_row) * n_v4 + c_start;
                        uint32_t p = htid;
                        for (; p + 128u < c_len; p += 256u) {
                            const uint4 wv0 = hix2_load_u4_slc(&w_u4[p]);
                            const uint4 wv1 = hix2_load_u4_slc(&w_u4[p + 128u]);
                            {
                                const uint4 xv0 = s_x4[p];
                                const uint4 xv1 = s_x4[p + 128u];
                                a0 = hix2_dot2_u32(xv0.x, wv0.x, a0); a0 = hix2_dot2_u32(xv0.y, wv0.y, a0);
                                a0 = hix2_dot2_u32(xv0.z, wv0.z, a0); a0 = hix2_dot2_u32(xv0.w, wv0.w, a0);
                                a0 = hix2_dot2_u32(xv1.x, wv1.x, a0); a0 = hix2_dot2_u32(xv1.y, wv1.y, a0);
                                a0 = hix2_dot2_u32(xv1.z, wv1.z, a0); a0 = hix2_dot2_u32(xv1.w, wv1.w, a0);
                            }
                            if (m_tokens > 1u) {
                                const uint4 xv0 = s_x4[c_len + p];
                                const uint4 xv1 = s_x4[c_len + p + 128u];
                                a1 = hix2_dot2_u32(xv0.x, wv0.x, a1); a1 = hix2_dot2_u32(xv0.y, wv0.y, a1);
                                a1 = hix2_dot2_u32(xv0.z, wv0.z, a1); a1 = hix2_dot2_u32(xv0.w, wv0.w, a1);
                                a1 = hix2_dot2_u32(xv1.x, wv1.x, a1); a1 = hix2_dot2_u32(xv1.y, wv1.y, a1);
                                a1 = hix2_dot2_u32(xv1.z, wv1.z, a1); a1 = hix2_dot2_u32(xv1.w, wv1.w, a1);
                            }
                            if (m_tokens > 2u) {
                                const uint4 xv0 = s_x4[2u * c_len + p];
                                const uint4 xv1 = s_x4[2u * c_len + p + 128u];
                                a2 = hix2_dot2_u32(xv0.x, wv0.x, a2); a2 = hix2_dot2_u32(xv0.y, wv0.y, a2);
                                a2 = hix2_dot2_u32(xv0.z, wv0.z, a2); a2 = hix2_dot2_u32(xv0.w, wv0.w, a2);
                                a2 = hix2_dot2_u32(xv1.x, wv1.x, a2); a2 = hix2_dot2_u32(xv1.y, wv1.y, a2);
                                a2 = hix2_dot2_u32(xv1.z, wv1.z, a2); a2 = hix2_dot2_u32(xv1.w, wv1.w, a2);
                            }
                            if (m_tokens > 3u) {
                                const uint4 xv0 = s_x4[3u * c_len + p];
                                const uint4 xv1 = s_x4[3u * c_len + p + 128u];
                                a3 = hix2_dot2_u32(xv0.x, wv0.x, a3); a3 = hix2_dot2_u32(xv0.y, wv0.y, a3);
                                a3 = hix2_dot2_u32(xv0.z, wv0.z, a3); a3 = hix2_dot2_u32(xv0.w, wv0.w, a3);
                                a3 = hix2_dot2_u32(xv1.x, wv1.x, a3); a3 = hix2_dot2_u32(xv1.y, wv1.y, a3);
                                a3 = hix2_dot2_u32(xv1.z, wv1.z, a3); a3 = hix2_dot2_u32(xv1.w, wv1.w, a3);
                            }
                        }
                        if (p < c_len) {
                            const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
                            {
                                const uint4 xv = s_x4[p];
                                a0 = hix2_dot2_u32(xv.x, wv.x, a0); a0 = hix2_dot2_u32(xv.y, wv.y, a0);
                                a0 = hix2_dot2_u32(xv.z, wv.z, a0); a0 = hix2_dot2_u32(xv.w, wv.w, a0);
                            }
                            if (m_tokens > 1u) {
                                const uint4 xv = s_x4[c_len + p];
                                a1 = hix2_dot2_u32(xv.x, wv.x, a1); a1 = hix2_dot2_u32(xv.y, wv.y, a1);
                                a1 = hix2_dot2_u32(xv.z, wv.z, a1); a1 = hix2_dot2_u32(xv.w, wv.w, a1);
                            }
                            if (m_tokens > 2u) {
                                const uint4 xv = s_x4[2u * c_len + p];
                                a2 = hix2_dot2_u32(xv.x, wv.x, a2); a2 = hix2_dot2_u32(xv.y, wv.y, a2);
                                a2 = hix2_dot2_u32(xv.z, wv.z, a2); a2 = hix2_dot2_u32(xv.w, wv.w, a2);
                            }
                            if (m_tokens > 3u) {
                                const uint4 xv = s_x4[3u * c_len + p];
                                a3 = hix2_dot2_u32(xv.x, wv.x, a3); a3 = hix2_dot2_u32(xv.y, wv.y, a3);
                                a3 = hix2_dot2_u32(xv.z, wv.z, a3); a3 = hix2_dot2_u32(xv.w, wv.w, a3);
                            }
                        }
                    }
                }
                a0 = v_block_sum_128_half(a0, half, hwave, hlane, &lds_red[half * 4u]);
                if (m_tokens > 1u) { __syncthreads(); a1 = v_block_sum_128_half(a1, half, hwave, hlane, &lds_red[half * 4u]); }
                if (m_tokens > 2u) { __syncthreads(); a2 = v_block_sum_128_half(a2, half, hwave, hlane, &lds_red[half * 4u]); }
                if (m_tokens > 3u) { __syncthreads(); a3 = v_block_sum_128_half(a3, half, hwave, hlane, &lds_red[half * 4u]); }
                if (active && htid == 0u) {
                    const uint32_t d_stride = is_inj ? HC : R_hc;
                    const uint64_t dst_va = is_inj ? st->hc_inj_va : st->hc_u_va;
                    auto store_row_t = [&](uint32_t t, float val) __attribute__((always_inline)) {
                        const float gemv_f16 = hix2_round_f16_f(val);
                        if (is_inj) {
                            reinterpret_cast<G_PTR(uint16_t)>(dst_va)[static_cast<uint64_t>(t) * d_stride + w_row] = hix2_f2h_bits(gemv_f16);
                        } else {
                            const float v = gemv_f16 * inv_hc;
                            reinterpret_cast<G_PTR(uint16_t)>(dst_va)[static_cast<uint64_t>(t) * d_stride + w_row] =
                                hix2_f2h_bits(v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E)));
                        }
                    };
                    store_row_t(0u, a0);
                    if (m_tokens > 1u) store_row_t(1u, a1);
                    if (m_tokens > 2u) store_row_t(2u, a2);
                    if (m_tokens > 3u) store_row_t(3u, a3);
                }
            }
        } else {
            const uint32_t n_pairs = HCH >> 1;
            for (uint32_t t = 0u; t < m_tokens; ++t) {
                G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st->s_hat_va) + static_cast<uint64_t>(t) * n_pairs;
                for (uint32_t row = global_wave; row < total_rows; row += total_waves) {
                    const bool is_inj = (row >= R_hc);
                    const uint32_t w_row = is_inj ? (row - R_hc) : row;
                    const uint64_t w_va = is_inj ? hc_inj_va : hc_down_va;
                    G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(w_va) + static_cast<uint64_t>(w_row) * n_pairs;
                    float acc = 0.0f;
                    for (uint32_t p = lane; p < n_pairs; p += 32u) acc = hix2_dot2_u32(x_u32[p], w_u32[p], acc);
                    acc = hix2_wave_sum_f32(acc);
                    if (lane == 0u) {
                        const float gemv_f16 = hix2_round_f16_f(acc);
                        if (is_inj) {
                            reinterpret_cast<G_PTR(uint16_t)>(st->hc_inj_va)[static_cast<uint64_t>(t) * HC + w_row] = hix2_f2h_bits(gemv_f16);
                        } else {
                            const float v = gemv_f16 * inv_hc;
                            reinterpret_cast<G_PTR(uint16_t)>(st->hc_u_va)[static_cast<uint64_t>(t) * R_hc + w_row] =
                                hix2_f2h_bits(v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E)));
                        }
                    }
                }
            }
        }
        verify_grid_sync<true, false>(state_va, lds_step_gen);
    }

    // 3. hc_up_gate_mix across (t, i) streaming hc_up_va ONCE for all m tokens!
    {
        G_CPTR(uint16_t) u_base = reinterpret_cast<G_CPTR(uint16_t)>(st->hc_u_va);
        const bool use_lds = (m_tokens * R_hc <= 1024u);
        if (use_lds) {
            for (uint32_t p = tid; p < m_tokens * R_hc; p += 256u) {
                s_u16[p] = u_base[p];
            }
            __syncthreads();
        }
        G_CPTR(uint16_t) up_base = reinterpret_cast<G_CPTR(uint16_t)>(hc_up_va);
        G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(st->s_hat_va);
        G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(out_va);
        L_CPTR(uint4) su_u4 = reinterpret_cast<L_CPTR(uint4)>(s_u16);
        L_CPTR(uint32_t) su_u32 = reinterpret_cast<L_CPTR(uint32_t)>(s_u16);
        const uint32_t r_v4 = R_hc >> 3;
        const uint32_t r_pairs = R_hc >> 1;
        const bool can_v4 = use_lds && ((R_hc & 7u) == 0u) && ((hc_up_va & 15ull) == 0ull);
        const bool can_u32 = use_lds && ((R_hc & 1u) == 0u) && ((hc_up_va & 3ull) == 0ull);

        if (HC == 4u && can_v4 && r_v4 == 4u && ((reinterpret_cast<uint64_t>(up_base) & 15ull) == 0ull)) {
            const uint32_t c_ch = lane >> 3;
            const uint32_t i_slot = (lane >> 2) & 1u;
            const uint32_t p = lane & 3u;
            const uint4 xv0 = su_u4[p];
            const uint4 xv1 = (m_tokens > 1u) ? su_u4[4u + p] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xv2 = (m_tokens > 2u) ? su_u4[8u + p] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xv3 = (m_tokens > 3u) ? su_u4[12u + p] : make_uint4(0u, 0u, 0u, 0u);
            G_CPTR(uint4) up_u4 = reinterpret_cast<G_CPTR(uint4)>(up_base);
            for (uint32_t i_base = global_wave * 2u; i_base < H; i_base += total_waves * 2u) {
                const uint32_t i = i_base + i_slot;
                const bool i_valid = (i < H);
                const uint4 wv = i_valid
                    ? hix2_load_u4_slc(&up_u4[(static_cast<uint64_t>(c_ch) * H + i) * 4u + p])
                    : make_uint4(0u, 0u, 0u, 0u);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                d0 = hix2_dot2_u32(xv0.x, wv.x, d0); d0 = hix2_dot2_u32(xv0.y, wv.y, d0);
                d0 = hix2_dot2_u32(xv0.z, wv.z, d0); d0 = hix2_dot2_u32(xv0.w, wv.w, d0);
                if (m_tokens > 1u) {
                    d1 = hix2_dot2_u32(xv1.x, wv.x, d1); d1 = hix2_dot2_u32(xv1.y, wv.y, d1);
                    d1 = hix2_dot2_u32(xv1.z, wv.z, d1); d1 = hix2_dot2_u32(xv1.w, wv.w, d1);
                }
                if (m_tokens > 2u) {
                    d2 = hix2_dot2_u32(xv2.x, wv.x, d2); d2 = hix2_dot2_u32(xv2.y, wv.y, d2);
                    d2 = hix2_dot2_u32(xv2.z, wv.z, d2); d2 = hix2_dot2_u32(xv2.w, wv.w, d2);
                }
                if (m_tokens > 3u) {
                    d3 = hix2_dot2_u32(xv3.x, wv.x, d3); d3 = hix2_dot2_u32(xv3.y, wv.y, d3);
                    d3 = hix2_dot2_u32(xv3.z, wv.z, d3); d3 = hix2_dot2_u32(xv3.w, wv.w, d3);
                }
                d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
                if (m_tokens > 1u) { d1 += __shfl_xor(d1, 1, 32); d1 += __shfl_xor(d1, 2, 32); }
                if (m_tokens > 2u) { d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32); }
                if (m_tokens > 3u) { d3 += __shfl_xor(d3, 1, 32); d3 += __shfl_xor(d3, 2, 32); }

                auto mix_c = [&](uint32_t t, float dt) __attribute__((always_inline)) -> float {
                    if (p != 0u || !i_valid) return 0.0f;
                    const float gl = hix2_round_f16_f(dt);
                    const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                    const uint16_t shb = s_hat_base[(static_cast<uint64_t>(t) * 4u + c_ch) * H + i];
                    return sig * hix2_h_bits2f(shb);
                };
                float m0 = mix_c(0u, d0);
                float m1 = (m_tokens > 1u) ? mix_c(1u, d1) : 0.0f;
                float m2 = (m_tokens > 2u) ? mix_c(2u, d2) : 0.0f;
                float m3 = (m_tokens > 3u) ? mix_c(3u, d3) : 0.0f;
                m0 += __shfl_xor(m0, 8, 32); m0 += __shfl_xor(m0, 16, 32);
                if (m_tokens > 1u) { m1 += __shfl_xor(m1, 8, 32); m1 += __shfl_xor(m1, 16, 32); }
                if (m_tokens > 2u) { m2 += __shfl_xor(m2, 8, 32); m2 += __shfl_xor(m2, 16, 32); }
                if (m_tokens > 3u) { m3 += __shfl_xor(m3, 8, 32); m3 += __shfl_xor(m3, 16, 32); }
                if ((lane & 27u) == 0u && i_valid) {
                    out_base[0ull * H + i] = hix2_f2h_bits(m0 * inv_hc);
                    if (m_tokens > 1u) out_base[1ull * H + i] = hix2_f2h_bits(m1 * inv_hc);
                    if (m_tokens > 2u) out_base[2ull * H + i] = hix2_f2h_bits(m2 * inv_hc);
                    if (m_tokens > 3u) out_base[3ull * H + i] = hix2_f2h_bits(m3 * inv_hc);
                }
            }
        } else if (HC == 4u && can_v4 && r_v4 <= 32u && ((reinterpret_cast<uint64_t>(up_base) & 15ull) == 0ull)) {
            const uint32_t h_stride_v4 = H * r_v4;
            const bool lane_act = (lane < r_v4);
            const uint4 xv0 = lane_act ? su_u4[lane] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xv1 = (lane_act && m_tokens > 1u) ? su_u4[r_v4 + lane] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xv2 = (lane_act && m_tokens > 2u) ? su_u4[2u * r_v4 + lane] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xv3 = (lane_act && m_tokens > 3u) ? su_u4[3u * r_v4 + lane] : make_uint4(0u, 0u, 0u, 0u);
            uint4 wvs[4] = { {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u} };
            if (global_wave < H && lane_act) {
                G_CPTR(uint4) w0_u4 = reinterpret_cast<G_CPTR(uint4)>(up_base) + static_cast<uint64_t>(global_wave) * r_v4;
                wvs[0] = hix2_load_u4_slc(&w0_u4[0u * h_stride_v4 + lane]);
                wvs[1] = hix2_load_u4_slc(&w0_u4[1u * h_stride_v4 + lane]);
                wvs[2] = hix2_load_u4_slc(&w0_u4[2u * h_stride_v4 + lane]);
                wvs[3] = hix2_load_u4_slc(&w0_u4[3u * h_stride_v4 + lane]);
            }
            for (uint32_t i = global_wave; i < H; i += total_waves) {
                float d0c0 = 0.0f, d0c1 = 0.0f, d0c2 = 0.0f, d0c3 = 0.0f;
                float d1c0 = 0.0f, d1c1 = 0.0f, d1c2 = 0.0f, d1c3 = 0.0f;
                float d2c0 = 0.0f, d2c1 = 0.0f, d2c2 = 0.0f, d2c3 = 0.0f;
                float d3c0 = 0.0f, d3c1 = 0.0f, d3c2 = 0.0f, d3c3 = 0.0f;
                if (lane_act) {
                    auto dot4c = [&](const uint4& xv, float& c0, float& c1, float& c2, float& c3) __attribute__((always_inline)) {
                        c0 = hix2_dot2_u32(xv.x, wvs[0].x, c0); c0 = hix2_dot2_u32(xv.y, wvs[0].y, c0);
                        c0 = hix2_dot2_u32(xv.z, wvs[0].z, c0); c0 = hix2_dot2_u32(xv.w, wvs[0].w, c0);
                        c1 = hix2_dot2_u32(xv.x, wvs[1].x, c1); c1 = hix2_dot2_u32(xv.y, wvs[1].y, c1);
                        c1 = hix2_dot2_u32(xv.z, wvs[1].z, c1); c1 = hix2_dot2_u32(xv.w, wvs[1].w, c1);
                        c2 = hix2_dot2_u32(xv.x, wvs[2].x, c2); c2 = hix2_dot2_u32(xv.y, wvs[2].y, c2);
                        c2 = hix2_dot2_u32(xv.z, wvs[2].z, c2); c2 = hix2_dot2_u32(xv.w, wvs[2].w, c2);
                        c3 = hix2_dot2_u32(xv.x, wvs[3].x, c3); c3 = hix2_dot2_u32(xv.y, wvs[3].y, c3);
                        c3 = hix2_dot2_u32(xv.z, wvs[3].z, c3); c3 = hix2_dot2_u32(xv.w, wvs[3].w, c3);
                    };
                    dot4c(xv0, d0c0, d0c1, d0c2, d0c3);
                    if (m_tokens > 1u) dot4c(xv1, d1c0, d1c1, d1c2, d1c3);
                    if (m_tokens > 2u) dot4c(xv2, d2c0, d2c1, d2c2, d2c3);
                    if (m_tokens > 3u) dot4c(xv3, d3c0, d3c1, d3c2, d3c3);
                }
                const uint32_t next_i = i + total_waves;
                if (next_i < H && lane_act) {
                    G_CPTR(uint4) wn_u4 = reinterpret_cast<G_CPTR(uint4)>(up_base) + static_cast<uint64_t>(next_i) * r_v4;
                    wvs[0] = hix2_load_u4_slc(&wn_u4[0u * h_stride_v4 + lane]);
                    wvs[1] = hix2_load_u4_slc(&wn_u4[1u * h_stride_v4 + lane]);
                    wvs[2] = hix2_load_u4_slc(&wn_u4[2u * h_stride_v4 + lane]);
                    wvs[3] = hix2_load_u4_slc(&wn_u4[3u * h_stride_v4 + lane]);
                }
                hix2_wave_sum4_f32(d0c0, d0c1, d0c2, d0c3);
                if (m_tokens > 1u) hix2_wave_sum4_f32(d1c0, d1c1, d1c2, d1c3);
                if (m_tokens > 2u) hix2_wave_sum4_f32(d2c0, d2c1, d2c2, d2c3);
                if (m_tokens > 3u) hix2_wave_sum4_f32(d3c0, d3c1, d3c2, d3c3);
                if (lane == 0u) {
                    auto finish_t = [&](uint32_t t, float dc0, float dc1, float dc2, float dc3) __attribute__((always_inline)) {
                        const float ds[4] = { dc0, dc1, dc2, dc3 };
                        float mix_acc = 0.0f;
                        #pragma unroll
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            const float gl = hix2_round_f16_f(ds[c]);
                            const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                            const uint16_t shb = s_hat_base[(static_cast<uint64_t>(t) * 4u + c) * H + i];
                            mix_acc = fmaf(sig, hix2_h_bits2f(shb), mix_acc);
                        }
                        out_base[static_cast<uint64_t>(t) * H + i] = hix2_f2h_bits(mix_acc * inv_hc);
                    };
                    finish_t(0u, d0c0, d0c1, d0c2, d0c3);
                    if (m_tokens > 1u) finish_t(1u, d1c0, d1c1, d1c2, d1c3);
                    if (m_tokens > 2u) finish_t(2u, d2c0, d2c1, d2c2, d2c3);
                    if (m_tokens > 3u) finish_t(3u, d3c0, d3c1, d3c2, d3c3);
                }
            }
        } else {
        for (uint32_t i = global_wave; i < H; i += total_waves) {
            float mix_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t c = 0u; c < HC; ++c) {
                const uint64_t up_row_idx = static_cast<uint64_t>(c) * H + i;
                G_CPTR(uint16_t) up_row = up_base + up_row_idx * R_hc;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if (can_v4 && ((reinterpret_cast<uint64_t>(up_row) & 15ull) == 0ull)) {
                    G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(up_row);
                    for (uint32_t p = lane; p < r_v4; p += 32u) {
                        const uint4 wv = hix2_load_u4_slc(&w_u4[p]);
                        {
                            const uint4 xv = su_u4[p];
                            d0 = hix2_dot2_u32(xv.x, wv.x, d0); d0 = hix2_dot2_u32(xv.y, wv.y, d0);
                            d0 = hix2_dot2_u32(xv.z, wv.z, d0); d0 = hix2_dot2_u32(xv.w, wv.w, d0);
                        }
                        if (m_tokens > 1u) {
                            const uint4 xv = su_u4[r_v4 + p];
                            d1 = hix2_dot2_u32(xv.x, wv.x, d1); d1 = hix2_dot2_u32(xv.y, wv.y, d1);
                            d1 = hix2_dot2_u32(xv.z, wv.z, d1); d1 = hix2_dot2_u32(xv.w, wv.w, d1);
                        }
                        if (m_tokens > 2u) {
                            const uint4 xv = su_u4[2u * r_v4 + p];
                            d2 = hix2_dot2_u32(xv.x, wv.x, d2); d2 = hix2_dot2_u32(xv.y, wv.y, d2);
                            d2 = hix2_dot2_u32(xv.z, wv.z, d2); d2 = hix2_dot2_u32(xv.w, wv.w, d2);
                        }
                        if (m_tokens > 3u) {
                            const uint4 xv = su_u4[3u * r_v4 + p];
                            d3 = hix2_dot2_u32(xv.x, wv.x, d3); d3 = hix2_dot2_u32(xv.y, wv.y, d3);
                            d3 = hix2_dot2_u32(xv.z, wv.z, d3); d3 = hix2_dot2_u32(xv.w, wv.w, d3);
                        }
                    }
                } else if (can_u32) {
                    G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(up_row);
                    for (uint32_t p = lane; p < r_pairs; p += 32u) {
                        const uint32_t wv = w_u32[p];
                        d0 = hix2_dot2_u32(su_u32[p], wv, d0);
                        if (m_tokens > 1u) d1 = hix2_dot2_u32(su_u32[r_pairs + p], wv, d1);
                        if (m_tokens > 2u) d2 = hix2_dot2_u32(su_u32[2u * r_pairs + p], wv, d2);
                        if (m_tokens > 3u) d3 = hix2_dot2_u32(su_u32[3u * r_pairs + p], wv, d3);
                    }
                } else {
                    for (uint32_t p = lane; p < R_hc; p += 32u) {
                        const float wf = hix2_h_bits2f(up_row[p]);
                        d0 += hix2_h_bits2f(u_base[p]) * wf;
                        if (m_tokens > 1u) d1 += hix2_h_bits2f(u_base[R_hc + p]) * wf;
                        if (m_tokens > 2u) d2 += hix2_h_bits2f(u_base[2u * R_hc + p]) * wf;
                        if (m_tokens > 3u) d3 += hix2_h_bits2f(u_base[3u * R_hc + p]) * wf;
                    }
                }
                d0 = hix2_wave_sum_f32(d0);
                if (m_tokens > 1u) d1 = hix2_wave_sum_f32(d1);
                if (m_tokens > 2u) d2 = hix2_wave_sum_f32(d2);
                if (m_tokens > 3u) d3 = hix2_wave_sum_f32(d3);
                if (lane == 0u) {
                    const float ds[4] = { d0, d1, d2, d3 };
                    for (uint32_t t = 0u; t < m_tokens; ++t) {
                        const float gl = hix2_round_f16_f(ds[t]);
                        const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                        const uint16_t shb = s_hat_base[(static_cast<uint64_t>(t) * HC + c) * H + i];
                        mix_acc[t] += sig * hix2_h_bits2f(shb);
                    }
                }
            }
            if (lane == 0u) {
                for (uint32_t t = 0u; t < m_tokens; ++t) {
                    out_base[static_cast<uint64_t>(t) * H + i] = hix2_f2h_bits(mix_acc[t] * inv_hc);
                }
            }
        }
        }
    }
    verify_grid_sync<true, false>(state_va, lds_step_gen);
}

__device__ __forceinline__ void verify_hc_combine_m(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    uint32_t m_tokens,
    uint64_t next_norm_va = 0ull,
    L_PTR(float) lds_red = nullptr,
    uint32_t attn_s_grid = 1u,
    uint64_t attn_desc_va = 0ull,
    uint64_t attn_x_sc_va = 0ull) {
    const uint32_t cta = v_uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t tid = v_phase_u32(static_cast<uint32_t>(threadIdx.x));
    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
    const uint32_t H = v_uniform_u32(st->hidden_size);
    const uint32_t HC = v_uniform_u32(st->hc_count);
    const uint32_t HCH = v_uniform_u32(HC * H);
    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
    const uint32_t tot_tc = v_uniform_u32(m_tokens * HC);
    const float inv_hc = st->inv_hc;
    const float eps = st->rms_eps;
    G_CPTR(uint16_t) inj_p = reinterpret_cast<G_CPTR(uint16_t)>(st->hc_inj_va);
    G_CPTR(float) attn_rs = (attn_s_grid > 1u)
        ? reinterpret_cast<G_CPTR(float)>(reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(attn_desc_va)->row_scale_va)
        : nullptr;
    G_CPTR(float) attn_xs_p = (attn_s_grid > 1u) ? reinterpret_cast<G_CPTR(float)>(attn_x_sc_va) : nullptr;
    const bool fast_v4 = (H == 2048u) &&
                         (((st->s_va | st->sub_out_va) & 15ull) == 0ull) &&
                         (attn_s_grid <= 1u || (reinterpret_cast<uint64_t>(attn_rs) & 15ull) == 0ull);
    const bool fast_hat_v4 = fast_v4 && (next_norm_va != 0ull) && (((st->s_hat_va | next_norm_va) & 15ull) == 0ull);
    const uint64_t m_stride_u4 = static_cast<uint64_t>(m_tokens) * (H >> 2);
    for (uint32_t tc = cta; tc < tot_tc; tc += mega_ctas) {
        const uint32_t t = tc / HC;
        const uint32_t c = tc - t * HC;
        const float alpha = 2.0f / (1.0f + hw_exp2_f32(-(hix2_h_bits2f(inj_p[static_cast<uint64_t>(t) * HC + c]) * inv_hc) * HIX2_LOG2E));
        const uint64_t s_off = static_cast<uint64_t>(t) * HCH + static_cast<uint64_t>(c) * H;
        const uint64_t sub_off = static_cast<uint64_t>(t) * H;
        if (fast_v4) {
            const uint4 sc4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + s_off)[tid];
            uint4 sb4;
            if (attn_s_grid > 1u) {
                int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                G_CPTR(uint4) p_base = reinterpret_cast<G_CPTR(uint4)>(st->verify_logits_va) +
                                       static_cast<uint64_t>(t) * (H >> 2) + static_cast<uint64_t>(tid) * 2u;
                for (uint32_t sp = 0u; sp < attn_s_grid; ++sp) {
                    const uint4 p0 = p_base[static_cast<uint64_t>(sp) * m_stride_u4 + 0u];
                    const uint4 p1 = p_base[static_cast<uint64_t>(sp) * m_stride_u4 + 1u];
                    acc[0] += static_cast<int32_t>(p0.x); acc[1] += static_cast<int32_t>(p0.y);
                    acc[2] += static_cast<int32_t>(p0.z); acc[3] += static_cast<int32_t>(p0.w);
                    acc[4] += static_cast<int32_t>(p1.x); acc[5] += static_cast<int32_t>(p1.y);
                    acc[6] += static_cast<int32_t>(p1.z); acc[7] += static_cast<int32_t>(p1.w);
                }
                const float xs_t = attn_xs_p[t];
                const float4 rs0 = reinterpret_cast<G_CPTR(float4)>(attn_rs)[tid * 2u + 0u];
                const float4 rs1 = reinterpret_cast<G_CPTR(float4)>(attn_rs)[tid * 2u + 1u];
                const float rsv[8] = { rs0.x, rs0.y, rs0.z, rs0.w, rs1.x, rs1.y, rs1.z, rs1.w };
                uint32_t aw[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint16_t h0 = v_scale_to_f16(acc[2 * j + 0], rsv[2 * j + 0], xs_t);
                    const uint16_t h1 = v_scale_to_f16(acc[2 * j + 1], rsv[2 * j + 1], xs_t);
                    aw[j] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                }
                sb4 = make_uint4(aw[0], aw[1], aw[2], aw[3]);
            } else {
                sb4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(st->sub_out_va) + sub_off)[tid];
            }
            const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
            const uint32_t sbw[4] = { sb4.x, sb4.y, sb4.z, sb4.w };
            uint32_t ow[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float c0, c1, s0, s1;
                hix2_unpack_h2_word(scw[j], c0, c1);
                hix2_unpack_h2_word(sbw[j], s0, s1);
                ow[j] = hix2_pack_h2_bits(c0 + alpha * s0, c1 + alpha * s1);
            }
            reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(st->s_va) + s_off)[tid] =
                make_uint4(ow[0], ow[1], ow[2], ow[3]);
            if (fast_hat_v4) {
                float sq = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v0, v1;
                    hix2_unpack_h2_word(ow[j], v0, v1);
                    sq += v0 * v0 + v1 * v1;
                }
                const float inv_rms = rsqrtf(v_block_sum_256(sq, lds_red) / static_cast<float>(H) + eps);
                G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va) + static_cast<uint64_t>(c) * H;
                const uint4 w4 = reinterpret_cast<G_CPTR(uint4)>(nw)[tid];
                const uint32_t ww[4] = { w4.x, w4.y, w4.z, w4.w };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v0, v1, w0, w1;
                    hix2_unpack_h2_word(ow[j], v0, v1);
                    hix2_unpack_h2_word(ww[j], w0, w1);
                    ow[j] = hix2_pack_h2_bits((v0 * inv_rms) * (1.0f + w0), (v1 * inv_rms) * (1.0f + w1));
                }
                reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + s_off)[tid] =
                    make_uint4(ow[0], ow[1], ow[2], ow[3]);
            } else if (next_norm_va != 0ull) {
                G_CPTR(uint16_t) sc = reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + s_off;
                G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va) + static_cast<uint64_t>(c) * H;
                G_PTR(uint16_t) sh_out = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + s_off;
                float sq = 0.0f;
                for (uint32_t i = tid; i < H; i += 256u) {
                    const float v = hix2_h_bits2f(sc[i]);
                    sq += v * v;
                }
                const float inv_rms = rsqrtf(v_block_sum_256(sq, lds_red) / static_cast<float>(H) + eps);
                for (uint32_t i = tid; i < H; i += 256u) {
                    sh_out[i] = hix2_f2h_bits((hix2_h_bits2f(sc[i]) * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
                }
            }
        } else {
            G_PTR(uint16_t) sc = reinterpret_cast<G_PTR(uint16_t)>(st->s_va) + s_off;
            G_CPTR(uint16_t) sb = reinterpret_cast<G_CPTR(uint16_t)>(st->sub_out_va) + sub_off;
            float sq = 0.0f;
            for (uint32_t i = tid; i < H; i += 256u) {
                const uint16_t nv = hix2_f2h_bits(hix2_h_bits2f(sc[i]) + alpha * hix2_h_bits2f(sb[i]));
                sc[i] = nv;
                if (next_norm_va != 0ull) {
                    const float vf = hix2_h_bits2f(nv);
                    sq += vf * vf;
                }
            }
            if (next_norm_va != 0ull) {
                G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va) + static_cast<uint64_t>(c) * H;
                G_PTR(uint16_t) sh_out = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + s_off;
                const float inv_rms = rsqrtf(v_block_sum_256(sq, lds_red) / static_cast<float>(H) + eps);
                for (uint32_t i = tid; i < H; i += 256u) {
                    sh_out[i] = hix2_f2h_bits((hix2_h_bits2f(sc[i]) * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
                }
            }
        }
        if (next_norm_va != 0ull && tc + mega_ctas < tot_tc) __syncthreads();
    }
    verify_grid_sync<true, false>(state_va, lds_step_gen);
}

__device__ __forceinline__ void verify_qsa_idx_topk_select_cta(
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
        v_phase_u32(static_cast<uint32_t>(threadIdx.x)),
        reinterpret_cast<G_PTR(uint32_t)>(sel_blocks_va),
        reinterpret_cast<G_PTR(uint32_t)>(sel_counts_va),
        s_hist, s_prefix_ok, s_thresh, s_gt_count);
}

__device__ __forceinline__ void verify_qsa_idx_topk_cta(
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
    const uint32_t tid = v_phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t n_vis = (pos + 1u) / compress_ratio;
    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(sel_blocks_va);
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(sel_counts_va);
    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) sel_blocks[b] = b;
        if (tid == 0u) sel_counts[0] = n_vis;
        return;
    }
    hix2_qwen4_idx_score_blocks_256(
        reinterpret_cast<G_CPTR(uint16_t)>(q_idx_va),
        reinterpret_cast<G_CPTR(uint16_t)>(k_comp_va),
        reinterpret_cast<G_PTR(uint32_t)>(scores_scratch_va),
        n_vis, idx_n_heads, idx_scale, tid, s_q);
    verify_qsa_idx_topk_select_cta(scores_scratch_va, sel_blocks_va, sel_counts_va, n_vis, max_sel, s_hist, s_prefix_ok, s_thresh, s_gt_count);
}

__device__ __forceinline__ void qwen4_verify_megakernel_impl(Hix2Qwen4VerifyLaunchArgs launch_args) {
    __shared__ struct {
        uint64_t state_va;
        uint64_t seen_seq;
        uint64_t t0_clk;
        uint64_t prof_clk;
        uint32_t step_gen;
        uint32_t cmd;
        uint32_t m_tokens;
        uint32_t slot_idx;
        uint32_t pos_start;
        uint32_t base_bank;
        uint32_t b_in0;
        uint32_t b_out0;
        uint32_t b_out1;
        uint32_t b_out2;
        uint32_t b_out3;
        uint32_t num_layers;
        uint32_t use_sparse;
        uint32_t need_full_logits;
        uint32_t kv_mode;
        uint32_t ple_buf_idx;
        uint32_t cta;
        uint32_t tokens[4];
        float softcap;
        uint32_t moe_n_uniq;
        uint32_t attn_s_grid;
    } s_loop;

#define V_PHASE_CTA_TID \
    const uint64_t state_va = v_uniform_u64(s_loop.state_va); \
    const uint32_t cta = v_uniform_u32(s_loop.cta); \
    const uint32_t tid = v_phase_u32(static_cast<uint32_t>(threadIdx.x))

#define V_PHASE_WAVES \
    V_PHASE_CTA_TID; \
    const uint32_t wave = tid >> 5; \
    const uint32_t lane = tid & 31u; \
    const uint32_t global_wave = v_uniform_u32(cta * kVerifyWaves + wave); \
    const uint32_t total_waves = v_uniform_u32(uniform_vst(state_va)->mega_ctas * kVerifyWaves)

    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        G_CPTR(Hix2Qwen4VerifyState) init_st = reinterpret_cast<G_CPTR(Hix2Qwen4VerifyState)>(launch_args.state_va);
        G_CPTR(Hix2Qwen4VerifyStepPacket) init_pkt = reinterpret_cast<G_CPTR(Hix2Qwen4VerifyStepPacket)>(init_st->step_pkt_va);
        const uint32_t init_cmd = __hip_atomic_load(&init_pkt->cmd, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        s_loop.state_va = launch_args.state_va;
        s_loop.seen_seq = 0ull;
        s_loop.cmd = (init_cmd == HIX2_QWEN4_VERIFY_CMD_RUN_ONCE) ? HIX2_QWEN4_VERIFY_CMD_RUN_ONCE : 0u;
        s_loop.m_tokens = 2u;
        s_loop.slot_idx = 0u;
        s_loop.pos_start = 0u;
        s_loop.base_bank = 0u;
        s_loop.use_sparse = 0u;
        s_loop.need_full_logits = 0u;
        s_loop.kv_mode = 0u;
        s_loop.ple_buf_idx = 0u;
        s_loop.cta = static_cast<uint32_t>(blockIdx.x);
        s_loop.tokens[0] = 0u; s_loop.tokens[1] = 0u; s_loop.tokens[2] = 0u; s_loop.tokens[3] = 0u;
        s_loop.softcap = 0.0f;
        s_loop.moe_n_uniq = 0u;
        if (init_cmd == HIX2_QWEN4_VERIFY_CMD_RUN_ONCE) {
            const uint64_t t0 = (static_cast<uint32_t>(blockIdx.x) == 0u) ? gpu_wall_clock64() : 0ull;
            s_loop.t0_clk = t0;
            s_loop.prof_clk = t0;
            s_loop.step_gen = hix2_load_u32_glc(reinterpret_cast<G_CPTR(uint32_t)>(init_st->barrier_gen_va));
        } else {
            s_loop.t0_clk = 0ull;
            s_loop.prof_clk = 0ull;
            s_loop.step_gen = 0u;
        }
    }
    __syncthreads();

    #pragma nounroll
    while (true) {
        if (v_uniform_u32(s_loop.cmd) != HIX2_QWEN4_VERIFY_CMD_RUN_ONCE) {
            if (v_uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
                G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(v_uniform_u64(s_loop.state_va));
                G_PTR(Hix2Qwen4VerifyStepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4VerifyStepPacket)>(st->step_pkt_va);
                const uint64_t cur_seen = s_loop.seen_seq;
                do {
                    const uint64_t next_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    if (next_seq > cur_seen) break;
                    __builtin_amdgcn_s_sleep(1);
                } while (true);
                s_loop.t0_clk = gpu_wall_clock64();
                s_loop.prof_clk = s_loop.t0_clk;
            }
            verify_grid_sync<true, true, true>(v_uniform_u64(s_loop.state_va), &s_loop.step_gen);
            if (__builtin_expect(hix2_mega_sync_aborted(s_loop.step_gen), 0)) {
                if (v_uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(v_uniform_u64(s_loop.state_va));
                    G_PTR(Hix2Qwen4VerifyStepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4VerifyStepPacket)>(st->step_pkt_va);
                    const uint64_t abort_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    pkt->status = HIX2_QWEN4_STEP_STATUS_ABORT;
                    pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                    __hip_atomic_store(&pkt->done_seq, abort_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
                break;
            }
        }

        {
            V_PHASE_CTA_TID;
            G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
            G_PTR(Hix2Qwen4VerifyStepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4VerifyStepPacket)>(st->step_pkt_va);
            if (tid == 0u) {
                const uint32_t cmd = __hip_atomic_load(&pkt->cmd, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                s_loop.cmd = cmd;
                if (cmd != HIX2_QWEN4_VERIFY_CMD_SHUTDOWN) {
                    s_loop.seen_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    const uint32_t raw_m = __hip_atomic_load(&pkt->m_tokens, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.m_tokens = (raw_m < 1u) ? 1u : ((raw_m > 4u) ? 4u : raw_m);
                    s_loop.slot_idx = __hip_atomic_load(&pkt->slot_idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.pos_start = __hip_atomic_load(&pkt->pos_start, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    const uint32_t bb = __hip_atomic_load(&pkt->base_bank, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) % HIX2_QWEN4_VERIFY_BANKS;
                    s_loop.base_bank = bb;
                    s_loop.b_in0 = verify_in_bank(bb, 0u);
                    s_loop.b_out0 = verify_out_bank(bb, 0u);
                    s_loop.b_out1 = verify_out_bank(bb, 1u);
                    s_loop.b_out2 = verify_out_bank(bb, 2u);
                    s_loop.b_out3 = verify_out_bank(bb, 3u);
                    s_loop.num_layers = st->num_layers;
                    s_loop.use_sparse = __hip_atomic_load(&pkt->use_sparse, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.need_full_logits = __hip_atomic_load(&pkt->need_full_logits, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.kv_mode = __hip_atomic_load(&pkt->kv_mode, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.ple_buf_idx = __hip_atomic_load(&pkt->ple_buf_idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.softcap = pkt->softcap;
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        s_loop.tokens[t] = __hip_atomic_load(&pkt->tokens[t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    }
                }
            }
            __syncthreads();
            if (v_uniform_u32(s_loop.cmd) == HIX2_QWEN4_VERIFY_CMD_SHUTDOWN) break;

            // 1. Multi-token Embed INT8 + HC expand -> s_va[m_tokens, HC, H]
            const uint32_t m_tok = v_uniform_u32(s_loop.m_tokens);
            const uint32_t H = v_uniform_u32(st->hidden_size);
            const uint32_t HC = v_uniform_u32(st->hc_count);
            const uint32_t HCH = v_uniform_u32(HC * H);
            const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
            const uint32_t g_stride = v_uniform_u32(mega_ctas * kVerifyThreads);
            const uint32_t tot_mh = v_uniform_u32(m_tok * H);
            G_CPTR(uint16_t) row_sc = reinterpret_cast<G_CPTR(uint16_t)>(st->embed_row_scale_va);
            G_PTR(uint16_t) s_dst = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
            for (uint32_t idx = cta * kVerifyThreads + tid; idx < tot_mh; idx += g_stride) {
                const uint32_t t = idx / H;
                const uint32_t i = idx - t * H;
                const uint32_t tok = s_loop.tokens[t];
                uint16_t hb = 0u;
                if (tok < st->vocab_size) {
                    const float sc = hix2_h_bits2f(row_sc[tok]);
                    G_CPTR(int8_t) emb_row = reinterpret_cast<G_CPTR(int8_t)>(st->embed_row_i8_va) + static_cast<uint64_t>(tok) * H;
                    hb = hix2_f2h_bits(static_cast<float>(emb_row[i]) * sc);
                }
                for (uint32_t c = 0u; c < HC; ++c) {
                    s_dst[static_cast<uint64_t>(t) * HCH + static_cast<uint64_t>(c) * H + i] = hb;
                }
            }
            verify_grid_sync(state_va, &s_loop.step_gen);
            verify_prof_mark(state_va, 0u, cta, tid, &s_loop.prof_clk);
        }

        // Helpers before layer loop
        auto get_sls = [&](uint32_t bank, uint32_t l_cur) -> G_CPTR(Hix2Qwen4MegaSlotLayerState) {
            G_CPTR(Hix2Qwen4VerifyState) st_l = uniform_vst(v_uniform_u64(s_loop.state_va));
            const uint32_t sl_idx = v_uniform_u32(s_loop.slot_idx);
            const uint32_t nl = v_uniform_u32(s_loop.num_layers);
            return reinterpret_cast<G_CPTR(Hix2Qwen4MegaSlotLayerState)>(
                v_uniform_u64(reinterpret_cast<uint64_t>(
                    &reinterpret_cast<G_CPTR(Hix2Qwen4MegaSlotLayerState)>(st_l->slot_layer_states_va[bank])[
                        static_cast<uint64_t>(sl_idx) * nl + l_cur])));
        };
        auto get_lay = [&](uint32_t l_cur) -> G_CPTR(Hix2Qwen4MegaLayerDesc) {
            G_CPTR(Hix2Qwen4VerifyState) st_l = uniform_vst(v_uniform_u64(s_loop.state_va));
            return reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(
                v_uniform_u64(reinterpret_cast<uint64_t>(
                    &reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(st_l->layers_va)[l_cur])));
        };

        // 2. Transformer Layer Loop
        bool s_hat_ready = false;
        #pragma nounroll
        for (uint32_t l = 0u; l < v_uniform_u32(s_loop.num_layers); l = v_uniform_u32(l + 1u)) {
            // 2a. Optional PLE across m_tokens with 3-bank ple_conv_state progression
            if (v_uniform_u32(get_lay(l)->has_ple) != 0u) {
                s_hat_ready = false;
                V_PHASE_WAVES;
                G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                const uint32_t H = v_uniform_u32(st->hidden_size);
                const uint32_t HC = v_uniform_u32(st->hc_count);
                const uint32_t HCH = v_uniform_u32(HC * H);
                const uint32_t ple_dim = v_uniform_u32(st->ple_embed_dim);
                const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                const uint32_t ple_idx = v_uniform_u32(lay->ple_idx);

                if (v_uniform_u32(st->use_async_ple) != 0u) {
                    if (cta == 0u && tid == 0u) {
                        const uint64_t sig_va = reinterpret_cast<G_CPTR(uint64_t)>(st->ple_ready_sigs_va)[ple_idx];
                        G_PTR(int64_t) sig_p = reinterpret_cast<G_PTR(int64_t)>(sig_va);
                        while (__hip_atomic_load(sig_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                }

                const uint64_t ple_e_stride = ((static_cast<uint64_t>(m_tokens) * ple_dim * 2ull) + 255ull) & ~255ull;
                const uint64_t ple_base_va = (v_uniform_u32(st->use_async_ple) != 0u)
                    ? st->ple_stage_buf_vas[v_uniform_u32(s_loop.ple_buf_idx) & 1u]
                    : st->ple_e_va;
                const uint64_t ple_e_va = v_uniform_u64(ple_base_va + static_cast<uint64_t>(ple_idx) * ple_e_stride);

                dense_gemm_f16_lds_m(ple_e_va, lay->ple_key_proj_va, st->ple_key_va, m_tokens, HCH, ple_dim, HCH, 0u, cta, mega_ctas, tid, global_wave, total_waves, lane, smem.gemv.xs4);
                dense_gemm_f16_lds_m(ple_e_va, lay->ple_value_proj_va, st->ple_val_va, m_tokens, H, ple_dim, H, 0u, cta, mega_ctas, tid, global_wave, total_waves, lane, smem.gemv.xs4);
                verify_grid_sync<true, false>(state_va, &s_loop.step_gen);

                // ple_gate over [m_tokens * HC] streams
                const uint32_t tot_tc = v_uniform_u32(m_tokens * HC);
                for (uint32_t tc = cta; tc < tot_tc; tc += mega_ctas) {
                    const uint32_t t = tc / HC;
                    const uint32_t s = tc - t * HC;
                    const uint64_t str_off = (static_cast<uint64_t>(t) * HC + s) * H;
                    hix2_qwen4_ple_gate_stream(
                        reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + str_off,
                        reinterpret_cast<G_CPTR(uint16_t)>(st->ple_key_va) + str_off,
                        reinterpret_cast<G_CPTR(uint16_t)>(st->ple_val_va) + static_cast<uint64_t>(t) * H,
                        reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_key_va) + static_cast<uint64_t>(s) * H,
                        reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_query_va) + static_cast<uint64_t>(s) * H,
                        reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_conv_va) + static_cast<uint64_t>(s) * H,
                        reinterpret_cast<G_PTR(uint16_t)>(st->ple_gated_va) + str_off,
                        reinterpret_cast<G_PTR(uint16_t)>(st->ple_conv_in_va) + str_off,
                        H, st->rms_eps, tid, smem.red);
                    if (tc + mega_ctas < tot_tc) __syncthreads();
                }
                verify_grid_sync<true, false>(state_va, &s_loop.step_gen);

                // ple_conv_add per channel across t=0..m-1 in registers + write bank checkpoints
                const uint32_t K = v_uniform_u32(st->ple_conv_kernel_size);
                const uint32_t dil = v_uniform_u32(st->ple_dilation);
                const uint32_t state_len = (K - 1u) * dil;
                const uint32_t g_stride = v_uniform_u32(mega_ctas * kVerifyThreads);
                G_PTR(uint16_t) h_io = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                G_CPTR(uint16_t) gated = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_gated_va);
                G_CPTR(uint16_t) conv_in = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_conv_in_va);
                G_CPTR(uint16_t) conv_w_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_conv1d_va);

                G_CPTR(uint16_t) st_r = reinterpret_cast<G_CPTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_in0), l)->ple_conv_state_va);
                G_PTR(uint16_t) st_w0 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out0), l)->ple_conv_state_va);
                G_PTR(uint16_t) st_w1 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out1), l)->ple_conv_state_va);
                G_PTR(uint16_t) st_w2 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out2), l)->ple_conv_state_va);
                G_PTR(uint16_t) st_w3 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out3), l)->ple_conv_state_va);

                for (uint32_t c = cta * kVerifyThreads + tid; c < HCH; c += g_stride) {
                    G_CPTR(uint16_t) cw = conv_w_base + static_cast<uint64_t>(c) * K;
                    const uint64_t c_st_off = static_cast<uint64_t>(c) * state_len;
                    for (uint32_t t = 0u; t < m_tokens; ++t) {
                        const uint64_t ct = static_cast<uint64_t>(t) * HCH + c;
                        const uint16_t cin = conv_in[ct];
                        // Compute using either initial b_in0 (t=0) or previously updated bank
                        G_CPTR(uint16_t) cur_r = (t == 0u) ? st_r : ((t == 1u) ? st_w0 : ((t == 2u) ? st_w1 : st_w2));
                        G_PTR(uint16_t) cur_w = (t == 0u) ? st_w0 : ((t == 1u) ? st_w1 : ((t == 2u) ? st_w2 : st_w3));
                        float y = 0.0f;
                        for (uint32_t k = 0u; k < K; ++k) {
                            const int32_t src_t = -static_cast<int32_t>((K - 1u - k) * dil);
                            const float xv = (src_t < 0)
                                ? ((static_cast<int32_t>(state_len) + src_t >= 0) ? hix2_h_bits2f(cur_r[c_st_off + static_cast<uint32_t>(static_cast<int32_t>(state_len) + src_t)]) : 0.0f)
                                : hix2_h_bits2f(cin);
                            y += hix2_h_bits2f(cw[k]) * xv;
                        }
                        const float yr = hix2_round_f16_f(y);
                        const float act = yr / (1.0f + expf(-yr));
                        h_io[ct] = hix2_f2h_bits(hix2_h_bits2f(h_io[ct]) + hix2_h_bits2f(gated[ct]) + act);
                        for (uint32_t j = 0u; j < state_len; ++j) {
                            const int32_t src_t = 1 - static_cast<int32_t>(state_len) + static_cast<int32_t>(j);
                            cur_w[c_st_off + j] = (src_t < 0)
                                ? cur_r[c_st_off + static_cast<uint32_t>(static_cast<int32_t>(state_len) + src_t)]
                                : cin;
                        }
                    }
                }
                verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                verify_prof_mark(state_va, 1u, cta, tid, &s_loop.prof_clk);
            }

            // 2b. Attention HC sublayer input -> blk_in_va & hc_inj_va
            {
                const uint64_t state_va = v_uniform_u64(s_loop.state_va);
                G_CPTR(Hix2Qwen4VerifyState) st_l = uniform_vst(state_va);
                G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                verify_hc_sublayer_in_m(
                    state_va, &s_loop.step_gen, v_uniform_u32(s_loop.m_tokens),
                    lay->attn_hc_norm_va, lay->attn_hc_down_va, lay->attn_hc_up_va, lay->attn_hc_inj_va,
                    st_l->blk_in_va, smem.hc.lds_red, smem.hc.s_x4, smem.hc.s_u16, s_hat_ready);
                verify_prof_mark(state_va, 2u, s_loop.cta, static_cast<uint32_t>(threadIdx.x), &s_loop.prof_clk);
            }

            // 2c. Attention: GDN OR QSA
            if (v_uniform_u32(get_lay(l)->attn_type) == HIX2_QWEN4_ATTN_GDN) {
                // Wave G1: FWHT quant(s) for m tokens + in_proj_a/in_proj_b weight-reused
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const bool z_matched = v5_quant_matches_v(lay->gdn_qkv_descs_va, lay->gdn_z_descs_va);
                    const uint32_t n_fwht = (z_matched ? 1u : 2u) * m_tokens;
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t H = v_uniform_u32(st->hidden_size);
                    const uint32_t h_v = v_uniform_u32(st->linear_num_value_heads);

                    for (uint32_t task = cta; task < n_fwht; task += mega_ctas) {
                        if (task < m_tokens) {
                            G_CPTR(Hix2Hi2V5Desc) dqkv = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->gdn_qkv_descs_va);
                            verify_v5_fwht_quant_row(
                                st->blk_in_va, dqkv->inv_col_scale_va, st->x_i8_va, st->x_sc_va,
                                task, task, dqkv->k_cols, static_cast<uint32_t>(dqkv->rot_in),
                                HIX2_ACT_SWIGLU_NONE, dqkv->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else {
                            G_CPTR(Hix2Hi2V5Desc) dz = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->gdn_z_descs_va);
                            const uint32_t t = task - m_tokens;
                            verify_v5_fwht_quant_row(
                                st->blk_in_va, dz->inv_col_scale_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va,
                                t, t, dz->k_cols, static_cast<uint32_t>(dz->rot_in),
                                HIX2_ACT_SWIGLU_NONE, dz->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        }
                        if (task + mega_ctas < n_fwht) __syncthreads();
                    }

                    if (mega_ctas > n_fwht) {
                        const uint32_t rem_ctas = v_uniform_u32(mega_ctas - n_fwht);
                        const uint32_t ab_rows = v_uniform_u32(2u * h_v);
                        if ((H & 7u) == 0u &&
                            ((st->blk_in_va | lay->gdn_in_proj_a_va | lay->gdn_in_proj_b_va) & 15ull) == 0ull &&
                            rem_ctas >= ab_rows) {
                            if (cta >= n_fwht && cta < n_fwht + ab_rows) {
                                const uint32_t r_ab = v_uniform_u32(cta - n_fwht);
                                const bool is_b = (r_ab >= h_v);
                                const uint32_t r_idx = is_b ? (r_ab - h_v) : r_ab;
                                const uint64_t w_va = is_b ? lay->gdn_in_proj_b_va : lay->gdn_in_proj_a_va;
                                const uint64_t out_va = is_b ? st->gdn_b_va : st->gdn_a_va;
                                const uint32_t n_v4 = v_uniform_u32(H >> 3);
                                G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                                G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(r_idx) * n_v4;
                                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                                for (uint32_t p = tid; p < n_v4; p += kVerifyThreads) {
                                    const uint4 wv = hix2_load_u4_slc(&w4[p]);
                                    {
                                        const uint4 xv = x4[p];
                                        s0 = hix2_dot2_u32(xv.x, wv.x, s0); s0 = hix2_dot2_u32(xv.y, wv.y, s0);
                                        s0 = hix2_dot2_u32(xv.z, wv.z, s0); s0 = hix2_dot2_u32(xv.w, wv.w, s0);
                                    }
                                    if (m_tokens > 1u) {
                                        const uint4 xv = x4[n_v4 + p];
                                        s1 = hix2_dot2_u32(xv.x, wv.x, s1); s1 = hix2_dot2_u32(xv.y, wv.y, s1);
                                        s1 = hix2_dot2_u32(xv.z, wv.z, s1); s1 = hix2_dot2_u32(xv.w, wv.w, s1);
                                    }
                                    if (m_tokens > 2u) {
                                        const uint4 xv = x4[2u * n_v4 + p];
                                        s2 = hix2_dot2_u32(xv.x, wv.x, s2); s2 = hix2_dot2_u32(xv.y, wv.y, s2);
                                        s2 = hix2_dot2_u32(xv.z, wv.z, s2); s2 = hix2_dot2_u32(xv.w, wv.w, s2);
                                    }
                                    if (m_tokens > 3u) {
                                        const uint4 xv = x4[3u * n_v4 + p];
                                        s3 = hix2_dot2_u32(xv.x, wv.x, s3); s3 = hix2_dot2_u32(xv.y, wv.y, s3);
                                        s3 = hix2_dot2_u32(xv.z, wv.z, s3); s3 = hix2_dot2_u32(xv.w, wv.w, s3);
                                    }
                                }
                                s0 = hix2_wave_sum_f32(s0);
                                if (m_tokens > 1u) s1 = hix2_wave_sum_f32(s1);
                                if (m_tokens > 2u) s2 = hix2_wave_sum_f32(s2);
                                if (m_tokens > 3u) s3 = hix2_wave_sum_f32(s3);
                                if (lane == 0u) {
                                    smem.gemv.pair_red[0][wave] = s0;
                                    if (m_tokens > 1u) smem.gemv.pair_red[1][wave] = s1;
                                    if (m_tokens > 2u) smem.gemv.pair_red[2][wave] = s2;
                                    if (m_tokens > 3u) smem.gemv.pair_red[3][wave] = s3;
                                }
                                __syncthreads();
                                if (wave < m_tokens && lane < 8u) {
                                    float acc = smem.gemv.pair_red[wave][lane];
                                    acc += __shfl_xor(acc, 4, 32);
                                    acc += __shfl_xor(acc, 2, 32);
                                    acc += __shfl_xor(acc, 1, 32);
                                    if (lane == 0u) {
                                        reinterpret_cast<G_PTR(uint16_t)>(out_va)[static_cast<uint64_t>(wave) * h_v + r_idx] = hix2_f2h_bits(acc);
                                    }
                                }
                            }
                        } else if (cta >= n_fwht) {
                            const uint32_t g_w = v_uniform_u32((cta - n_fwht) * kVerifyWaves + wave);
                            const uint32_t g_tw = v_uniform_u32(rem_ctas * kVerifyWaves);
                            dense_gemm_f16_lds_m(st->blk_in_va, lay->gdn_in_proj_a_va, st->gdn_a_va, m_tokens, h_v, H, h_v, 0u, cta, mega_ctas, tid, g_w, g_tw, lane, smem.gemv.xs4);
                            dense_gemm_f16_lds_m(st->blk_in_va, lay->gdn_in_proj_b_va, st->gdn_b_va, m_tokens, h_v, H, h_v, 0u, cta, mega_ctas, tid, g_w, g_tw, lane, smem.gemv.xs4);
                        }
                        verify_grid_sync(state_va, &s_loop.step_gen);
                    } else {
                        verify_grid_sync(state_va, &s_loop.step_gen);
                        dense_gemm_f16_lds_m(st->blk_in_va, lay->gdn_in_proj_a_va, st->gdn_a_va, m_tokens, h_v, H, h_v, 0u, cta, mega_ctas, tid, global_wave, total_waves, lane, smem.gemv.xs4);
                        dense_gemm_f16_lds_m(st->blk_in_va, lay->gdn_in_proj_b_va, st->gdn_b_va, m_tokens, h_v, H, h_v, 0u, cta, mega_ctas, tid, global_wave, total_waves, lane, smem.gemv.xs4);
                        verify_grid_sync(state_va, &s_loop.step_gen);
                    }
                }

                // Wave G2: Weight-reused V5 GEMM for gdn_qkv and gdn_z across m tokens
                {
                    V_PHASE_CTA_TID;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t H = v_uniform_u32(st->hidden_size);
                    const uint32_t h_k = v_uniform_u32(st->linear_num_key_heads);
                    const uint32_t d_k = v_uniform_u32(st->linear_key_head_dim);
                    const uint32_t h_v = v_uniform_u32(st->linear_num_value_heads);
                    const uint32_t d_v = v_uniform_u32(st->linear_value_head_dim);
                    const uint32_t vdim = v_uniform_u32(h_v * d_v);
                    const uint32_t c_gdn = v_uniform_u32(2u * h_k * d_k + vdim);
                    const uint32_t gr_qkv = v_uniform_u32((c_gdn + 63u) >> 6);
                    const uint32_t gr_z = v_uniform_u32((vdim + 63u) >> 6);
                    const uint32_t gr_tot = v_uniform_u32(gr_qkv + gr_z);
                    const bool z_matched = v5_quant_matches_v(lay->gdn_qkv_descs_va, lay->gdn_z_descs_va);
                    const uint64_t z_i8_va = z_matched ? st->x_i8_va : st->aux_x_i8_0_va;
                    const uint64_t z_sc_va = z_matched ? st->x_sc_va : st->aux_x_sc_0_va;
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t k_v4 = v_uniform_u32(H >> 4);
                    const uint32_t tot_x4 = v_uniform_u32(m_tokens * k_v4);
                    const uint32_t n_bufs = z_matched ? 1u : 2u;
                    const bool lds_ok = ((H & 15u) == 0u) && (n_bufs * tot_x4 <= 960u);
                    if (lds_ok) {
                        G_CPTR(uint4) x4_0 = reinterpret_cast<G_CPTR(uint4)>(st->x_i8_va);
                        for (uint32_t p = tid; p < tot_x4; p += kVerifyThreads) smem.sk.x_i8[p] = x4_0[p];
                        if (!z_matched) {
                            G_CPTR(uint4) x4_1 = reinterpret_cast<G_CPTR(uint4)>(st->aux_x_i8_0_va);
                            for (uint32_t p = tid; p < tot_x4; p += kVerifyThreads) smem.sk.x_i8[tot_x4 + p] = x4_1[p];
                        }
                        __syncthreads();
                    }
                    L_CPTR(uint4) x_lds_ptr = smem.sk.x_i8;
                    auto resolve_gdn = [&](uint32_t gi, uint64_t& x_i8, uint64_t& x_sc, uint64_t& desc,
                                           uint64_t& out_va, uint64_t& out_stride, uint64_t& out_off,
                                           uint32_t& g, uint32_t& m_act, uint32_t (&xr)[4], uint32_t (&orr)[4]) {
                        if (gi < gr_qkv) {
                            x_i8 = lds_ok ? 0ull : st->x_i8_va; x_sc = st->x_sc_va;
                            desc = lay->gdn_qkv_descs_va; out_va = st->gdn_qkv_va;
                            out_stride = c_gdn; g = gi;
                        } else {
                            x_i8 = lds_ok ? (z_matched ? 0ull : static_cast<uint64_t>(tot_x4)) : z_i8_va;
                            x_sc = z_sc_va;
                            desc = lay->gdn_z_descs_va; out_va = st->gdn_z_va;
                            out_stride = vdim; g = gi - gr_qkv;
                        }
                        out_off = 0ull; m_act = m_tokens;
                        for (uint32_t t = 0u; t < 4u; ++t) { xr[t] = t; orr[t] = t; }
                    };
                    if (lds_ok) {
                        verify_v5_gemm_sk_dispatch_lds<2u>(gr_tot, cta, mega_ctas, tid, &smem.sk.s_red[0][0], x_lds_ptr, resolve_gdn);
                    } else {
                        verify_v5_gemm_sk_dispatch<2u>(gr_tot, cta, mega_ctas, tid, &smem.sk.s_red[0][0], resolve_gdn);
                    }
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    verify_prof_mark(state_va, 3u, cta, tid, &s_loop.prof_clk);
                }

                // Wave G3: optional unrot + 3-bank sequential gdn_conv_silu across t=0..m-1
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t h_k = v_uniform_u32(st->linear_num_key_heads);
                    const uint32_t d_k = v_uniform_u32(st->linear_key_head_dim);
                    const uint32_t h_v = v_uniform_u32(st->linear_num_value_heads);
                    const uint32_t d_v = v_uniform_u32(st->linear_value_head_dim);
                    const uint32_t vdim = v_uniform_u32(h_v * d_v);
                    const uint32_t c_gdn = v_uniform_u32(2u * h_k * d_k + vdim);
                    G_CPTR(Hix2Hi2V5Desc) dqkv = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->gdn_qkv_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dz = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->gdn_z_descs_va);
                    const bool rot_qkv = (dqkv->rot_out > 1u);
                    const bool rot_z = (dz->rot_out > 1u);
                    if (rot_qkv || rot_z) {
                        if (rot_qkv) verify_v5_unrot128_rows(st->gdn_qkv_va, m_tokens, c_gdn, 0u, c_gdn, dqkv->row_off, global_wave, total_waves, lane);
                        if (rot_z) verify_v5_unrot128_rows(st->gdn_z_va, m_tokens, vdim, 0u, vdim, dz->row_off, global_wave, total_waves, lane);
                        verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    }

                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t g_stride = v_uniform_u32(mega_ctas * kVerifyThreads);
                    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(st->gdn_qkv_va);
                    G_CPTR(uint16_t) cw_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_conv1d_va);
                    G_CPTR(uint16_t) st_r = reinterpret_cast<G_CPTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_in0), l)->gdn_conv_state_va);
                    G_PTR(uint16_t) st_w0 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out0), l)->gdn_conv_state_va);
                    G_PTR(uint16_t) st_w1 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out1), l)->gdn_conv_state_va);
                    G_PTR(uint16_t) st_w2 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out2), l)->gdn_conv_state_va);
                    G_PTR(uint16_t) st_w3 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out3), l)->gdn_conv_state_va);
                    const bool cw_aligned = ((lay->gdn_conv1d_va & 7ull) == 0ull);
                    for (uint32_t c = cta * kVerifyThreads + tid; c < c_gdn; c += g_stride) {
                        G_CPTR(uint16_t) cw = cw_base + static_cast<uint64_t>(c) * 4u;
                        const uint64_t cst_off = static_cast<uint64_t>(c) * 3u;
                        uint16_t h0 = st_r[cst_off + 0u];
                        uint16_t h1 = st_r[cst_off + 1u];
                        uint16_t h2 = st_r[cst_off + 2u];
                        uint16_t w0, w1, w2, w3;
                        if (cw_aligned) {
                            const uint2 cw2 = *reinterpret_cast<G_CPTR(uint2)>(cw);
                            w0 = static_cast<uint16_t>(cw2.x & 0xFFFFu);
                            w1 = static_cast<uint16_t>(cw2.x >> 16);
                            w2 = static_cast<uint16_t>(cw2.y & 0xFFFFu);
                            w3 = static_cast<uint16_t>(cw2.y >> 16);
                        } else {
                            w0 = cw[0]; w1 = cw[1]; w2 = cw[2]; w3 = cw[3];
                        }
                        const float fw0 = hix2_h_bits2f(w0);
                        const float fw1 = hix2_h_bits2f(w1);
                        const float fw2 = hix2_h_bits2f(w2);
                        const float fw3 = hix2_h_bits2f(w3);
                        for (uint32_t t = 0u; t < m_tokens; ++t) {
                            const uint64_t qoff = static_cast<uint64_t>(t) * c_gdn + c;
                            const uint16_t xb = qkv[qoff];
                            const float y = fw0 * hix2_h_bits2f(h0) + fw1 * hix2_h_bits2f(h1) +
                                            fw2 * hix2_h_bits2f(h2) + fw3 * hix2_h_bits2f(xb);
                            h0 = h1;
                            h1 = h2;
                            h2 = xb;
                            G_PTR(uint16_t) dst_s = (t == 0u) ? st_w0 : ((t == 1u) ? st_w1 : ((t == 2u) ? st_w2 : st_w3));
                            dst_s[cst_off + 0u] = h0;
                            dst_s[cst_off + 1u] = h1;
                            dst_s[cst_off + 2u] = h2;
                            qkv[qoff] = hix2_f2h_bits(y / (1.0f + expf(-y)));
                        }
                    }
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                }

                // Wave G4a: VGPR-resident GDN recurrence across t=0..m-1 reading b_in0 ONCE + writing 4 banks!
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t h_k = v_uniform_u32(st->linear_num_key_heads);
                    const uint32_t h_v = v_uniform_u32(st->linear_num_value_heads);
                    const uint32_t c_gdn = v_uniform_u32(2u * h_k * 128u + h_v * 128u);
                    const uint32_t total_halves = v_uniform_u32(h_v * 2u);
                    const uint32_t half = tid >> 7;
                    const uint32_t htid = tid & 127u;
                    const uint32_t hwave = htid >> 5;
                    const uint32_t hlane = htid & 31u;
                    const uint32_t k_off = v_uniform_u32(h_k * 128u);
                    const uint32_t v_off = v_uniform_u32(2u * k_off);
                    const uint32_t hv_per_hk = v_uniform_u32(h_v / h_k);
                    const float rms_eps = st->rms_eps;
                    const float q_scale = st->gdn_q_scale;

                    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(lay->gdn_a_log_va);
                    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_dt_bias_va);
                    G_CPTR(float) rec_r = reinterpret_cast<G_CPTR(float)>(get_sls(v_uniform_u32(s_loop.b_in0), l)->gdn_rec_state_va);
                    G_PTR(float) rec_w0 = reinterpret_cast<G_PTR(float)>(get_sls(v_uniform_u32(s_loop.b_out0), l)->gdn_rec_state_va);
                    G_PTR(float) rec_w1 = reinterpret_cast<G_PTR(float)>(get_sls(v_uniform_u32(s_loop.b_out1), l)->gdn_rec_state_va);
                    G_PTR(float) rec_w2 = reinterpret_cast<G_PTR(float)>(get_sls(v_uniform_u32(s_loop.b_out2), l)->gdn_rec_state_va);
                    G_PTR(float) rec_w3 = reinterpret_cast<G_PTR(float)>(get_sls(v_uniform_u32(s_loop.b_out3), l)->gdn_rec_state_va);
                    G_PTR(float) y_raw_base = reinterpret_cast<G_PTR(float)>(st->gdn_y_raw_va);
                    const uint32_t vdim = v_uniform_u32(h_v * 128u);

                    for (uint32_t half_idx = cta; half_idx < total_halves; half_idx = v_uniform_u32(half_idx + mega_ctas)) {
                        const uint32_t hv = v_uniform_u32(half_idx >> 1);
                        const uint32_t half_hv = v_uniform_u32(half_idx & 1u);
                        const uint32_t hk = v_uniform_u32(hv / hv_per_hk);
                        const uint32_t half_off = v_uniform_u32(half_hv * 64u);

                        // Stage q, k, v, decay, beta for all m tokens into smem.gdn_rec
                        for (uint32_t t = 0u; t < m_tokens; ++t) {
                            G_CPTR(uint16_t) qkv_row = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_qkv_va) + static_cast<uint64_t>(t) * c_gdn;
                            G_CPTR(uint16_t) a_row = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_a_va) + static_cast<uint64_t>(t) * h_v;
                            G_CPTR(uint16_t) b_row = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_b_va) + static_cast<uint64_t>(t) * h_v;
                            if (tid < 64u) {
                                smem.gdn_rec.s_v[t][tid] = hix2_h_bits2f(qkv_row[v_off + hv * 128u + half_off + tid]);
                            }
                            const uint32_t qk_off = (half == 0u) ? (hk * 128u + htid) : (k_off + hk * 128u + htid);
                            const float qk_val = hix2_h_bits2f(qkv_row[qk_off]);
                            const float sq_sum = hix2_wave_sum_f32(qk_val * qk_val);
                            if (hlane == 0u) smem.gdn_rec.s_red[half][hwave] = sq_sum;
                            if (htid == 0u) {
                                if (half == 0u) {
                                    const float neg_exp_a_log = -expf(a_log_p[hv]);
                                    const float x_dt = hix2_h_bits2f(a_row[hv]) + hix2_h_bits2f(dt_bias_p[hv]);
                                    const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
                                    smem.gdn_rec.s_decay[t] = expf(neg_exp_a_log * sp);
                                } else {
                                    smem.gdn_rec.s_beta[t] = 1.0f / (1.0f + expf(-hix2_h_bits2f(b_row[hv])));
                                }
                            }
                            __syncthreads();
                            const float red_sum = smem.gdn_rec.s_red[half][0] + smem.gdn_rec.s_red[half][1] +
                                                  smem.gdn_rec.s_red[half][2] + smem.gdn_rec.s_red[half][3];
                            if (half == 0u) {
                                smem.gdn_rec.s_q[t][htid] = qk_val * (rsqrtf(red_sum + rms_eps) * q_scale);
                            } else {
                                smem.gdn_rec.s_k[t][htid] = qk_val * rsqrtf(red_sum + rms_eps);
                            }
                            __syncthreads();
                        }

                        const uint64_t hv_row_off = (static_cast<uint64_t>(hv) * 128u + half_off + wave) * 128u;
                        G_CPTR(f32x4) sr_in = reinterpret_cast<G_CPTR(f32x4)>(rec_r + hv_row_off) + lane;
                        G_PTR(f32x4) sw0 = reinterpret_cast<G_PTR(f32x4)>(rec_w0 + hv_row_off) + lane;
                        G_PTR(f32x4) sw1 = reinterpret_cast<G_PTR(f32x4)>(rec_w1 + hv_row_off) + lane;
                        G_PTR(f32x4) sw2 = reinterpret_cast<G_PTR(f32x4)>(rec_w2 + hv_row_off) + lane;
                        G_PTR(f32x4) sw3 = reinterpret_cast<G_PTR(f32x4)>(rec_w3 + hv_row_off) + lane;
                        G_PTR(float) y_base_hv = y_raw_base + static_cast<uint64_t>(hv) * 128u + half_off + wave;

                        #pragma nounroll
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            const uint32_t st_idx = r * 8u * 32u;
                            f32x4 sr = sr_in[st_idx];
                            #pragma nounroll
                            for (uint32_t t = 0u; t < m_tokens; ++t) {
                                const float decay = smem.gdn_rec.s_decay[t];
                                const float beta = smem.gdn_rec.s_beta[t];
                                const f32x4 k4 = *reinterpret_cast<const f32x4*>(&smem.gdn_rec.s_k[t][lane * 4u]);
                                const f32x4 q4 = *reinterpret_cast<const f32x4*>(&smem.gdn_rec.s_q[t][lane * 4u]);
                                const float v_val = smem.gdn_rec.s_v[t][r * 8u + wave];
                                sr *= decay;
                                const float v_pred = hix2_wave_sum_f32(sr[0] * k4[0] + sr[1] * k4[1] + sr[2] * k4[2] + sr[3] * k4[3]);
                                sr += (beta * (v_val - v_pred)) * k4;
                                G_PTR(f32x4) sw_t = (t == 0u) ? sw0 : ((t == 1u) ? sw1 : ((t == 2u) ? sw2 : sw3));
                                sw_t[st_idx] = sr;
                                const float yj = hix2_wave_sum_f32(sr[0] * q4[0] + sr[1] * q4[1] + sr[2] * q4[2] + sr[3] * q4[3]);
                                if (lane == 0u) {
                                    y_base_hv[static_cast<uint64_t>(t) * vdim + r * 8u] = yj;
                                }
                            }
                        }
                        if (half_idx + mega_ctas < total_halves) __syncthreads();
                    }
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);

                    // Wave G4b: gdn_norm_gate across (t, hv)
                    const uint32_t half_tot = v_uniform_u32(m_tokens * h_v);
                    G_CPTR(float) y_raw_c = reinterpret_cast<G_CPTR(float)>(st->gdn_y_raw_va);
                    G_CPTR(uint16_t) z_p = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_z_va);
                    G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_norm_va);
                    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(st->gdn_out_va);
                    const uint32_t gate_type = v_uniform_u32(st->output_gate_type);
                    const float nw = hix2_h_bits2f(nw_p[htid]);
                    for (uint32_t base = cta * 2u; base < half_tot; base += mega_ctas * 2u) {
                        const uint32_t thv = base + half;
                        const bool active = (thv < half_tot);
                        const uint64_t elem_off = static_cast<uint64_t>(thv) * 128u + htid;
                        const float yv = active ? y_raw_c[elem_off] : 0.0f;
                        const float inv_rms_y = rsqrtf(v_block_sum_128_half(yv * yv, half, hwave, hlane, smem.gdn_rec.s_red[half]) / 128.0f + rms_eps);
                        if (active) {
                            const float zv = hix2_h_bits2f(z_p[elem_off]);
                            out_p[elem_off] = hix2_qwen4_gdn_norm_gate_elem(yv, inv_rms_y, nw, zv, gate_type);
                        }
                    }
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    verify_prof_mark(state_va, 4u, cta, tid, &s_loop.prof_clk);
                }

                // Wave G5: gdn_out -> FWHT quant [m] -> sub_out [m, H]
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t H = v_uniform_u32(st->hidden_size);
                    G_CPTR(Hix2Hi2V5Desc) dgdn_out = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->gdn_out_descs_va);
                    for (uint32_t t = cta; t < m_tokens; t += mega_ctas) {
                        verify_v5_fwht_quant_row(
                            st->gdn_out_va, dgdn_out->inv_col_scale_va, st->x_i8_va, st->x_sc_va,
                            t, t, dgdn_out->k_cols, static_cast<uint32_t>(dgdn_out->rot_in),
                            HIX2_ACT_SWIGLU_NONE, dgdn_out->col_off,
                            smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                    }
                    verify_grid_sync(state_va, &s_loop.step_gen);
                    const uint32_t gdn_sg = verify_v5_dense_grid_sk_out(
                        state_va, &s_loop.step_gen,
                        st->x_i8_va, st->x_sc_va, lay->gdn_out_descs_va, st->sub_out_va,
                        m_tokens, H, cta, mega_ctas, tid, smem.sk.x_i8, smem.sk.x_i8_full, &smem.sk.s_red[0][0]);
                    if (tid == 0u) s_loop.attn_s_grid = gdn_sg;
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    if (gdn_sg <= 1u && dgdn_out->rot_out > 1u) {
                        verify_v5_unrot128_rows(st->sub_out_va, m_tokens, H, 0u, H, dgdn_out->row_off, global_wave, total_waves, lane);
                        verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    }
                    verify_prof_mark(state_va, 5u, cta, tid, &s_loop.prof_clk);
                }
            } else {
                // QSA Attention across m tokens
                // Wave Q1: deduped FWHT quant(s) [m] + qsa_idx_qk FP16 GEMM [m]
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const bool k_match_q = v5_quant_matches_v(lay->qsa_q_descs_va, lay->qsa_k_descs_va);
                    const bool v_match_q = v5_quant_matches_v(lay->qsa_q_descs_va, lay->qsa_v_descs_va);
                    const bool v_match_k = (!k_match_q) && v5_quant_matches_v(lay->qsa_k_descs_va, lay->qsa_v_descs_va);
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t H = v_uniform_u32(st->hidden_size);
                    const uint32_t idx_rows = v_uniform_u32((st->indexer_n_heads + 1u) * st->indexer_head_dim);
                    const uint32_t n_groups = 1u + (k_match_q ? 0u : 1u) + ((!v_match_q && !v_match_k) ? 1u : 0u);
                    const uint32_t n_fwht = n_groups * m_tokens;

                    for (uint32_t task = cta; task < n_fwht; task += mega_ctas) {
                        const uint32_t grp = task / m_tokens;
                        const uint32_t t = task - grp * m_tokens;
                        if (grp == 0u) {
                            G_CPTR(Hix2Hi2V5Desc) dq = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_q_descs_va);
                            verify_v5_fwht_quant_row(
                                st->blk_in_va, dq->inv_col_scale_va, st->x_i8_va, st->x_sc_va,
                                t, t, dq->k_cols, static_cast<uint32_t>(dq->rot_in),
                                HIX2_ACT_SWIGLU_NONE, dq->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else if (grp == 1u && !k_match_q) {
                            G_CPTR(Hix2Hi2V5Desc) dk = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_k_descs_va);
                            verify_v5_fwht_quant_row(
                                st->blk_in_va, dk->inv_col_scale_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va,
                                t, t, dk->k_cols, static_cast<uint32_t>(dk->rot_in),
                                HIX2_ACT_SWIGLU_NONE, dk->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else {
                            G_CPTR(Hix2Hi2V5Desc) dv = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_v_descs_va);
                            verify_v5_fwht_quant_row(
                                st->blk_in_va, dv->inv_col_scale_va, st->aux_x_i8_1_va, st->aux_x_sc_1_va,
                                t, t, dv->k_cols, static_cast<uint32_t>(dv->rot_in),
                                HIX2_ACT_SWIGLU_NONE, dv->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        }
                        if (task + mega_ctas < n_fwht) __syncthreads();
                    }

                    if (mega_ctas > n_fwht) {
                        if (cta >= n_fwht) {
                            const uint32_t g_w = v_uniform_u32((cta - n_fwht) * kVerifyWaves + wave);
                            const uint32_t g_tw = v_uniform_u32((mega_ctas - n_fwht) * kVerifyWaves);
                            dense_gemm_f16_lds_m(st->blk_in_va, lay->qsa_idx_qk_va, st->qsa_idx_qk_va, m_tokens, idx_rows, H, idx_rows, 0u, cta, mega_ctas, tid, g_w, g_tw, lane, smem.gemv.xs4);
                        }
                        verify_grid_sync(state_va, &s_loop.step_gen);
                    } else {
                        verify_grid_sync(state_va, &s_loop.step_gen);
                        dense_gemm_f16_lds_m(st->blk_in_va, lay->qsa_idx_qk_va, st->qsa_idx_qk_va, m_tokens, idx_rows, H, idx_rows, 0u, cta, mega_ctas, tid, global_wave, total_waves, lane, smem.gemv.xs4);
                        verify_grid_sync(state_va, &s_loop.step_gen);
                    }
                }

                // Wave Q2: Q, K, V weight-reused V5 GEMMs + optional unrot across m tokens
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t h_q = v_uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = v_uniform_u32(st->num_key_value_heads);
                    const uint32_t D = v_uniform_u32(st->head_dim);
                    const uint32_t q_rows = v_uniform_u32(h_q * 2u * D);
                    const uint32_t kv_rows = v_uniform_u32(h_kv * D);
                    const uint32_t gr_q = v_uniform_u32((q_rows + 63u) >> 6);
                    const uint32_t gr_k = v_uniform_u32((kv_rows + 63u) >> 6);
                    const uint32_t gr_tot = v_uniform_u32(gr_q + gr_k + gr_k);
                    const bool k_match_q = v5_quant_matches_v(lay->qsa_q_descs_va, lay->qsa_k_descs_va);
                    const bool v_match_q = v5_quant_matches_v(lay->qsa_q_descs_va, lay->qsa_v_descs_va);
                    const bool v_match_k = (!k_match_q) && v5_quant_matches_v(lay->qsa_k_descs_va, lay->qsa_v_descs_va);
                    const uint64_t k_i8_va = k_match_q ? st->x_i8_va : st->aux_x_i8_0_va;
                    const uint64_t k_sc_va = k_match_q ? st->x_sc_va : st->aux_x_sc_0_va;
                    const uint64_t v_i8_va = v_match_q ? st->x_i8_va : (v_match_k ? st->aux_x_i8_0_va : st->aux_x_i8_1_va);
                    const uint64_t v_sc_va = v_match_q ? st->x_sc_va : (v_match_k ? st->aux_x_sc_0_va : st->aux_x_sc_1_va);
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t H = v_uniform_u32(st->hidden_size);
                    const uint32_t k_v4 = v_uniform_u32(H >> 4);
                    const uint32_t tot_x4 = v_uniform_u32(m_tokens * k_v4);
                    const uint32_t n_bufs = 1u + (k_match_q ? 0u : 1u) + ((!v_match_q && !v_match_k) ? 1u : 0u);
                    const bool lds_ok = ((H & 15u) == 0u) && (n_bufs * tot_x4 <= 960u);
                    if (lds_ok) {
                        G_CPTR(uint4) x4_0 = reinterpret_cast<G_CPTR(uint4)>(st->x_i8_va);
                        for (uint32_t p = tid; p < tot_x4; p += kVerifyThreads) smem.sk.x_i8[p] = x4_0[p];
                        uint32_t b_off = tot_x4;
                        if (!k_match_q) {
                            G_CPTR(uint4) x4_1 = reinterpret_cast<G_CPTR(uint4)>(st->aux_x_i8_0_va);
                            for (uint32_t p = tid; p < tot_x4; p += kVerifyThreads) smem.sk.x_i8[b_off + p] = x4_1[p];
                            b_off += tot_x4;
                        }
                        if (!v_match_q && !v_match_k) {
                            G_CPTR(uint4) x4_2 = reinterpret_cast<G_CPTR(uint4)>(st->aux_x_i8_1_va);
                            for (uint32_t p = tid; p < tot_x4; p += kVerifyThreads) smem.sk.x_i8[b_off + p] = x4_2[p];
                        }
                        __syncthreads();
                    }
                    const uint64_t k_lds_off = k_match_q ? 0ull : static_cast<uint64_t>(tot_x4);
                    const uint64_t v_lds_off = v_match_q ? 0ull : (v_match_k ? static_cast<uint64_t>(tot_x4) : static_cast<uint64_t>((k_match_q ? 1u : 2u) * tot_x4));
                    L_CPTR(uint4) x_lds_ptr = smem.sk.x_i8;

                    auto resolve_qsa = [&](uint32_t gi, uint64_t& x_i8, uint64_t& x_sc, uint64_t& desc,
                                           uint64_t& out_va, uint64_t& out_stride, uint64_t& out_off,
                                           uint32_t& g, uint32_t& m_act, uint32_t (&xr)[4], uint32_t (&orr)[4]) {
                        if (gi < gr_q) {
                            x_i8 = lds_ok ? 0ull : st->x_i8_va; x_sc = st->x_sc_va; desc = lay->qsa_q_descs_va;
                            out_va = st->qsa_q_gate_va; out_stride = q_rows; g = gi;
                        } else if (gi < gr_q + gr_k) {
                            x_i8 = lds_ok ? k_lds_off : k_i8_va; x_sc = k_sc_va; desc = lay->qsa_k_descs_va;
                            out_va = st->qsa_k_va; out_stride = kv_rows; g = gi - gr_q;
                        } else {
                            x_i8 = lds_ok ? v_lds_off : v_i8_va; x_sc = v_sc_va; desc = lay->qsa_v_descs_va;
                            out_va = st->qsa_v_va; out_stride = kv_rows; g = gi - gr_q - gr_k;
                        }
                        out_off = 0ull; m_act = m_tokens;
                        for (uint32_t t = 0u; t < 4u; ++t) { xr[t] = t; orr[t] = t; }
                    };
                    if (lds_ok) {
                        verify_v5_gemm_sk_dispatch_lds<2u>(gr_tot, cta, mega_ctas, tid, &smem.sk.s_red[0][0], x_lds_ptr, resolve_qsa);
                    } else {
                        verify_v5_gemm_sk_dispatch<2u>(gr_tot, cta, mega_ctas, tid, &smem.sk.s_red[0][0], resolve_qsa);
                    }
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);

                    G_CPTR(Hix2Hi2V5Desc) dq = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_q_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dk = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_k_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dv = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_v_descs_va);
                    const bool rq = (dq->rot_out > 1u), rk = (dk->rot_out > 1u), rv = (dv->rot_out > 1u);
                    if (rq || rk || rv) {
                        if (rq) verify_v5_unrot128_rows(st->qsa_q_gate_va, m_tokens, q_rows, 0u, q_rows, dq->row_off, global_wave, total_waves, lane);
                        if (rk) verify_v5_unrot128_rows(st->qsa_k_va, m_tokens, kv_rows, 0u, kv_rows, dk->row_off, global_wave, total_waves, lane);
                        if (rv) verify_v5_unrot128_rows(st->qsa_v_va, m_tokens, kv_rows, 0u, kv_rows, dv->row_off, global_wave, total_waves, lane);
                        verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    }
                    verify_prof_mark(state_va, 6u, cta, tid, &s_loop.prof_clk);
                }

                // Wave Q3: qsa_idx_prep + 3-bank qsa_idx_ring_commit + qsa_prep + qsa_idx_topk
                {
                    V_PHASE_CTA_TID;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t pos_start = v_uniform_u32(s_loop.pos_start);
                    const uint32_t R = v_uniform_u32(st->indexer_compress_ratio);
                    const uint32_t i_h = v_uniform_u32(st->indexer_n_heads);
                    const uint32_t i_d = v_uniform_u32(st->indexer_head_dim);
                    const uint32_t h_q = v_uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = v_uniform_u32(st->num_key_value_heads);
                    const uint32_t D = v_uniform_u32(st->head_dim);
                    const uint32_t rot_dim = v_uniform_u32(st->rotary_dim);
                    const uint32_t blk_sz = v_uniform_u32(st->block_size);
                    const float rope_theta = st->rope_theta;
                    const float eps = st->rms_eps;
                    const bool do_sparse = (v_uniform_u32(s_loop.use_sparse) != 0u);
                    const uint32_t half = tid >> 7;
                    const uint32_t htid = tid & 127u;
                    const uint32_t hwave = htid >> 5;
                    const uint32_t hlane = htid & 31u;
                    const uint32_t half_r = rot_dim >> 1;

                    // Q3a: Parallel q_idx across all [m_tokens * i_h] heads
                    {
                        const uint32_t idx0 = htid;
                        const uint32_t idx1 = htid + half_r;
                        const bool a0 = (htid < half_r) || (htid >= rot_dim);
                        const bool a1 = (htid < half_r);
                        const uint32_t tot_qh = v_uniform_u32(m_tokens * i_h);
                        G_CPTR(uint16_t) q_ln = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_idx_q_ln_va);
                        for (uint32_t base = cta * 2u; base < tot_qh; base += mega_ctas * 2u) {
                            const uint32_t th = base + half;
                            const bool active = (th < tot_qh);
                            float x0 = 0.0f, x1 = 0.0f;
                            uint16_t nw0 = 0u, nw1 = 0u;
                            uint32_t t = 0u, by = 0u;
                            if (active) {
                                t = th / i_h;
                                by = th - t * i_h;
                                const uint64_t qk_off = (static_cast<uint64_t>(t) * (i_h + 1u) + by) * 128u;
                                G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + qk_off;
                                if (a0) { x0 = hix2_h_bits2f(q_ptr[idx0]); nw0 = q_ln[idx0]; }
                                if (a1) { x1 = hix2_h_bits2f(q_ptr[idx1]); nw1 = q_ln[idx1]; }
                            }
                            const float inv_rms = rsqrtf(v_block_sum_128_half(x0 * x0 + x1 * x1, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 128.0f + eps);
                            if (active) {
                                float r0 = a0 ? hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw0))) : 0.0f;
                                float r1 = a1 ? hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw1))) : 0.0f;
                                v_apply_rope_128(htid, pos_start + t, rot_dim, rope_theta, r0, r1);
                                G_PTR(uint16_t) out_q = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_idx_q_va) + (static_cast<uint64_t>(t) * i_h + by) * 128u;
                                if (a0) out_q[idx0] = hix2_f2h_bits(r0);
                                if (a1) out_q[idx1] = hix2_f2h_bits(r1);
                            }
                        }

                        // CTA 0 sequential ring + k_comp progression across t=0..m-1 (writes all 4 banks)
                        if (cta == 0u && R <= 8u) {
                            G_CPTR(Hix2Qwen4MegaSlotLayerState) sls_in0 = get_sls(v_uniform_u32(s_loop.b_in0), l);
                            G_CPTR(uint16_t) ring_r = reinterpret_cast<G_CPTR(uint16_t)>(sls_in0->qsa_idx_k_ring_va);
                            G_PTR(uint16_t) ring_w0 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out0), l)->qsa_idx_k_ring_va);
                            G_PTR(uint16_t) ring_w1 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out1), l)->qsa_idx_k_ring_va);
                            G_PTR(uint16_t) ring_w2 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out2), l)->qsa_idx_k_ring_va);
                            G_PTR(uint16_t) ring_w3 = reinterpret_cast<G_PTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_out3), l)->qsa_idx_k_ring_va);
                            G_CPTR(uint16_t) k_ln = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_idx_k_ln_va);
                            for (uint32_t u = 0u; u < R; ++u) {
                                if (tid < 128u) smem.qsa_prep.idx_ring[u][tid] = ring_r[static_cast<uint64_t>(u) * 128u + tid];
                            }
                            __syncthreads();
                            for (uint32_t t = 0u; t < m_tokens; ++t) {
                                const uint32_t pos = pos_start + t;
                                G_CPTR(uint16_t) qk_k = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + (static_cast<uint64_t>(t) * (i_h + 1u) + i_h) * 128u;
                                if ((pos % R) == (R - 1u)) {
                                    float mean0 = 0.0f, mean1 = 0.0f;
                                    if (half == 0u) {
                                        for (uint32_t u = 0u; u < R; ++u) {
                                            if (u == R - 1u) {
                                                if (a0) mean0 += hix2_h_bits2f(qk_k[idx0]);
                                                if (a1) mean1 += hix2_h_bits2f(qk_k[idx1]);
                                            } else {
                                                if (a0) mean0 += hix2_h_bits2f(smem.qsa_prep.idx_ring[u][idx0]);
                                                if (a1) mean1 += hix2_h_bits2f(smem.qsa_prep.idx_ring[u][idx1]);
                                            }
                                        }
                                    }
                                    const float x0k = (half == 0u && a0) ? hix2_round_f16_f(mean0 / static_cast<float>(R)) : 0.0f;
                                    const float x1k = (half == 0u && a1) ? hix2_round_f16_f(mean1 / static_cast<float>(R)) : 0.0f;
                                    const float inv_rms_k = rsqrtf(v_block_sum_128_half(x0k * x0k + x1k * x1k, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 128.0f + eps);
                                    if (half == 0u) {
                                        float r0 = a0 ? hix2_round_f16_f((x0k * inv_rms_k) * (1.0f + hix2_h_bits2f(k_ln[idx0]))) : 0.0f;
                                        float r1 = a1 ? hix2_round_f16_f((x1k * inv_rms_k) * (1.0f + hix2_h_bits2f(k_ln[idx1]))) : 0.0f;
                                        const uint32_t base_pos = (pos / R) * R;
                                        v_apply_rope_128(htid, base_pos, rot_dim, rope_theta, r0, r1);
                                        const uint32_t blk = pos / R;
                                        G_PTR(uint16_t) out_k = reinterpret_cast<G_PTR(uint16_t)>(sls_in0->qsa_idx_k_comp_va) + static_cast<uint64_t>(blk) * 128u;
                                        if (a0) out_k[idx0] = hix2_f2h_bits(r0);
                                        if (a1) out_k[idx1] = hix2_f2h_bits(r1);
                                    }
                                }
                                if (tid < 128u) {
                                    smem.qsa_prep.idx_ring[pos % R][tid] = qk_k[tid];
                                }
                                __syncthreads();
                                if (tid < 128u) {
                                    G_PTR(uint16_t) dst_ring = (t == 0u) ? ring_w0 : ((t == 1u) ? ring_w1 : ((t == 2u) ? ring_w2 : ring_w3));
                                    for (uint32_t u = 0u; u < R; ++u) {
                                        dst_ring[static_cast<uint64_t>(u) * 128u + tid] = smem.qsa_prep.idx_ring[u][tid];
                                    }
                                }
                                if (t + 1u < m_tokens) __syncthreads();
                            }
                        }
                        verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    }

                    // Q3b: qsa_prep across all (t, h) + qsa_idx_topk for each t=0..m-1
                    {
                        const uint32_t q_stride = v_uniform_u32(h_q * D);
                        const uint32_t kv_stride = v_uniform_u32(h_kv * D);
                        const uint32_t qg_stride = v_uniform_u32(h_q * 2u * D);
                        const uint32_t n_heads_tot = v_uniform_u32(h_q + h_kv);
                        const uint32_t tot_th = v_uniform_u32(m_tokens * n_heads_tot);
                        const uint64_t pool_stride = static_cast<uint64_t>(h_kv) * blk_sz * D;
                        const uint32_t q_idx0 = (htid < half_r) ? htid : (half_r + htid);
                        const uint32_t q_idx1 = (htid < half_r) ? (htid + half_r) : (128u + htid);

                        for (uint32_t base = cta * 2u; base < tot_th; base += mega_ctas * 2u) {
                            const uint32_t th = base + half;
                            const bool active = (th < tot_th);
                            uint32_t t = 0u, by = 0u;
                            bool is_q = false;
                            float x0 = 0.0f, x1 = 0.0f;
                            uint16_t nw0 = 0u, nw1 = 0u;
                            if (active) {
                                t = th / n_heads_tot;
                                by = th - t * n_heads_tot;
                                is_q = (by < h_q);
                                if (is_q) {
                                    const uint32_t h = by;
                                    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_q_gate_va) + static_cast<uint64_t>(t) * qg_stride + static_cast<uint64_t>(h) * 512u;
                                    G_CPTR(uint16_t) g_ptr = q_ptr + 256u;
                                    G_PTR(uint16_t) g_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_gate_va) + static_cast<uint64_t>(t) * q_stride + static_cast<uint64_t>(h) * 256u;
                                    g_out[htid] = g_ptr[htid];
                                    g_out[htid + 128u] = g_ptr[htid + 128u];
                                    x0 = hix2_h_bits2f(q_ptr[q_idx0]);
                                    x1 = hix2_h_bits2f(q_ptr[q_idx1]);
                                    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_q_norm_va);
                                    nw0 = nw[q_idx0]; nw1 = nw[q_idx1];
                                } else {
                                    const uint32_t kh = by - h_q;
                                    G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_k_va) + static_cast<uint64_t>(t) * kv_stride + static_cast<uint64_t>(kh) * 256u;
                                    x0 = hix2_h_bits2f(k_ptr[q_idx0]);
                                    x1 = hix2_h_bits2f(k_ptr[q_idx1]);
                                    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_k_norm_va);
                                    nw0 = nw[q_idx0]; nw1 = nw[q_idx1];
                                }
                            }
                            const float inv_rms = rsqrtf(v_block_sum_128_half(x0 * x0 + x1 * x1, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 256.0f + eps);
                            if (active) {
                                float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw0)));
                                float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw1)));
                                const uint32_t pos = pos_start + t;
                                v_apply_rope_128(htid, pos, rot_dim, rope_theta, r0, r1);
                                if (is_q) {
                                    const uint32_t h = by;
                                    G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_q_va) + static_cast<uint64_t>(t) * q_stride + static_cast<uint64_t>(h) * 256u;
                                    q_out[q_idx0] = hix2_f2h_bits(r0);
                                    q_out[q_idx1] = hix2_f2h_bits(r1);
                                } else {
                                    const uint32_t kh = by - h_q;
                                    G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_v_va) + static_cast<uint64_t>(t) * kv_stride + static_cast<uint64_t>(kh) * 256u;
                                    const uint32_t blk = reinterpret_cast<G_CPTR(uint32_t)>(get_sls(v_uniform_u32(s_loop.b_in0), l)->qsa_block_table_va)[pos / blk_sz];
                                    const uint32_t slot = pos % blk_sz;
                                    const uint64_t pool_recs = static_cast<uint64_t>(h_kv) * blk_sz;
                                    if (v_uniform_u32(s_loop.kv_mode) == HIX2_KV_MODE_FP16) {
                                        const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride + (static_cast<uint64_t>(kh) * blk_sz + slot) * 256u;
                                        G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(lay->qsa_kv_pool_va) + dst_off;
                                        G_PTR(uint16_t) v_dst = k_dst + pool_stride;
                                        k_dst[q_idx0] = hix2_f2h_bits(r0);
                                        k_dst[q_idx1] = hix2_f2h_bits(r1);
                                        v_dst[htid] = v_ptr[htid];
                                        v_dst[htid + 128u] = v_ptr[htid + 128u];
                                    } else {
                                        constexpr uint64_t rec_bytes = 288ull;
                                        const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + static_cast<uint64_t>(kh) * blk_sz + slot;
                                        G_PTR(uint8_t) k_rec = reinterpret_cast<G_PTR(uint8_t)>(lay->qsa_kv_pool_va) + k_rec_idx * rec_bytes;
                                        G_PTR(uint8_t) v_rec = k_rec + pool_recs * rec_bytes;
                                        hix2_kv_quant_group32_write(r0, q_idx0 >> 5, q_idx0 & 31u, 256u, k_rec);
                                        hix2_kv_quant_group32_write(r1, q_idx1 >> 5, q_idx1 & 31u, 256u, k_rec);
                                        hix2_kv_quant_group32_write(hix2_h_bits2f(v_ptr[htid]), hwave, hlane, 256u, v_rec);
                                        hix2_kv_quant_group32_write(hix2_h_bits2f(v_ptr[htid + 128u]), hwave + 4u, hlane, 256u, v_rec);
                                    }
                                }
                            }
                        }

                        if (do_sparse) {
                            // Top-K selection: run per-token in parallel on CTA 0..m-1 (when <= max_sel or split scoring if > max_sel)
                            const uint32_t max_vis = (pos_start + m_tokens) / R;
                            if (max_vis > st->max_sel_blocks && i_h <= 4u && mega_ctas > m_tokens) {
                                // Cooperative multi-CTA block scoring for each token > max_sel
                                verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                                for (uint32_t t = 0u; t < m_tokens; ++t) {
                                    const uint32_t n_vis = (pos_start + t + 1u) / R;
                                    if (n_vis <= st->max_sel_blocks) continue;
                                    const uint32_t total_q4 = i_h * 16u;
                                    G_CPTR(uint4) q4_src = reinterpret_cast<G_CPTR(uint4)>(st->qsa_idx_q_va + static_cast<uint64_t>(t) * i_h * i_d * 2ull);
                                    for (uint32_t idx = tid; idx < total_q4; idx += kVerifyThreads) smem.topk.s_q[idx] = q4_src[idx];
                                    __syncthreads();
                                    const uint32_t sub = tid >> 4;
                                    const uint32_t slane = tid & 15u;
                                    G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(get_sls(v_uniform_u32(s_loop.b_in0), l)->qsa_idx_k_comp_va);
                                    G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(st->qsa_scores_va) + static_cast<uint64_t>(t) * st->qsa_score_stride;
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
                                        if (slane == 0u) scores_u32[b] = v_nonneg_f32_to_u32(sum_relu * st->qsa_idx_scale);
                                    }
                                    if (t + 1u < m_tokens) __syncthreads();
                                }
                                verify_grid_sync(state_va, &s_loop.step_gen);
                                if (cta < m_tokens) {
                                    const uint32_t t = cta;
                                    const uint32_t n_vis = (pos_start + t + 1u) / R;
                                    const uint64_t sb_t = st->qsa_sel_blocks_va + static_cast<uint64_t>(t) * st->max_sel_blocks * 4ull;
                                    const uint64_t sc_t = st->qsa_sel_counts_va + static_cast<uint64_t>(t) * 4ull;
                                    if (n_vis <= st->max_sel_blocks) {
                                        G_PTR(uint32_t) sel_b = reinterpret_cast<G_PTR(uint32_t)>(sb_t);
                                        for (uint32_t b = tid; b < n_vis; b += 256u) sel_b[b] = b;
                                        if (tid == 0u) reinterpret_cast<G_PTR(uint32_t)>(sc_t)[0] = n_vis;
                                    } else {
                                        const uint64_t s_off = static_cast<uint64_t>(t) * st->qsa_score_stride * 4ull;
                                        verify_qsa_idx_topk_select_cta(
                                            st->qsa_scores_va + s_off, sb_t, sc_t, n_vis, st->max_sel_blocks,
                                            smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                                    }
                                }
                            } else {
                                // Wait for CTA 0 k_comp before topk if needed, then run CTA t = 0..m-1 in parallel
                                verify_grid_sync(state_va, &s_loop.step_gen);
                                for (uint32_t t = cta; t < m_tokens; t += mega_ctas) {
                                    const uint64_t k_comp_va = get_sls(v_uniform_u32(s_loop.b_in0), l)->qsa_idx_k_comp_va;
                                    verify_qsa_idx_topk_cta(
                                        st->qsa_idx_q_va + static_cast<uint64_t>(t) * i_h * i_d * 2ull,
                                        k_comp_va,
                                        st->qsa_scores_va + static_cast<uint64_t>(t) * st->qsa_score_stride * 4ull,
                                        st->qsa_sel_blocks_va + static_cast<uint64_t>(t) * st->max_sel_blocks * 4ull,
                                        st->qsa_sel_counts_va + static_cast<uint64_t>(t) * 4ull,
                                        pos_start + t, i_h, R, st->max_sel_blocks, st->qsa_idx_scale,
                                        smem.topk.s_q, smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                                    if (t + mega_ctas < m_tokens) __syncthreads();
                                }
                            }
                        }
                        verify_grid_sync(state_va, &s_loop.step_gen);
                    }
                }

                // Wave Q4: QSA Attention across m tokens (causal pos_start + t, split-KV when span >= 128)
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t pos_start = v_uniform_u32(s_loop.pos_start);
                    const uint32_t use_sparse = v_uniform_u32(s_loop.use_sparse);
                    const uint32_t h_q = v_uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = v_uniform_u32(st->num_key_value_heads);
                    const uint32_t blk_sz = v_uniform_u32(st->block_size);
                    const uint32_t R = v_uniform_u32(st->indexer_compress_ratio);
                    const float attn_scale = st->qsa_attn_scale;
                    const uint32_t gqa_ratio = h_q / h_kv;
                    const uint64_t pool_recs = static_cast<uint64_t>(h_kv) * blk_sz;
                    const bool blk16 = (blk_sz == 16u);
                    constexpr float kLog2E = 1.4426950408889634f;
                    constexpr float kLn2 = 0.6931471805599453f;
                    const uint32_t q_stride = v_uniform_u32(h_q * 256u);
                    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(get_sls(v_uniform_u32(s_loop.b_in0), l)->qsa_block_table_va);
                    G_CPTR(uint8_t) kv_pool_bytes = reinterpret_cast<G_CPTR(uint8_t)>(lay->qsa_kv_pool_va);

                    const uint32_t max_seq_tot = pos_start + m_tokens;
                    const uint32_t span_max = (use_sparse != 0u) ? ((max_seq_tot < st->indexer_budget) ? max_seq_tot : st->indexer_budget) : max_seq_tot;
                    const bool is_sp = (use_sparse != 0u);
                    const bool is_fp16_kv = (v_uniform_u32(s_loop.kv_mode) == HIX2_KV_MODE_FP16);

                    if (span_max >= 128u) {
                        const uint32_t raw_sp = span_max / 64u;
                        const uint32_t n_splits = (raw_sp < 2u) ? 2u : ((raw_sp > 32u) ? 32u : raw_sp);
                        const uint32_t total_work = v_uniform_u32(m_tokens * h_q * n_splits);
                        for (uint32_t wid = global_wave; wid < total_work; wid += total_waves) {
                            const uint32_t mh = h_q * n_splits;
                            const uint32_t t = wid / mh;
                            const uint32_t rem = wid - t * mh;
                            const uint32_t sp = rem / h_q;
                            const uint32_t h = rem - sp * h_q;
                            const uint32_t kh = h / gqa_ratio;
                            const uint32_t pos = pos_start + t;
                            const uint32_t seq_len_t = pos + 1u;
                            G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_blocks_va + static_cast<uint64_t>(t) * st->max_sel_blocks * 4ull);
                            const uint32_t n_sel = is_sp ? reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_counts_va)[t] : 0u;
                            const uint32_t sel_items = n_sel * R;
                            const uint32_t tail_start = (seq_len_t / R) * R;
                            const uint32_t tail_len = (seq_len_t > tail_start) ? (seq_len_t - tail_start) : 0u;
                            const uint32_t total_items = is_sp ? (sel_items + tail_len) : seq_len_t;
                            const uint32_t chunk = (total_items + n_splits - 1u) / n_splits;
                            const uint32_t start = sp * chunk;
                            const uint32_t end = (start + chunk < total_items) ? (start + chunk) : total_items;

                            const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_q_va + (static_cast<uint64_t>(t) * q_stride + static_cast<uint64_t>(h) * 256u) * 2ull)[lane];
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
                                        u = 0u; ++si;
                                        if (idx + 1u < end && idx + 1u < sel_items) cur_sb_base = sb[si] * R;
                                    }
                                    if (kp > pos || kp >= seq_len_t) continue;
                                } else {
                                    kp = tail_start + (idx - sel_items);
                                }
                                if (is_fp16_kv) {
                                    hix2_qwen4_qsa_attend_pos_w32<false>(kp, kh, static_cast<int>(lane), blk_sz, blk16, true, attn_scale, q4, pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc);
                                } else {
                                    hix2_qwen4_qsa_attend_pos_w32<true>(kp, kh, static_cast<int>(lane), blk_sz, blk16, false, attn_scale, q4, pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc);
                                }
                            }
                            const uint64_t hs_idx = (static_cast<uint64_t>(t) * h_q + h) * n_splits + sp;
                            if (lane == 0u) {
                                G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(st->qsa_split_ml_va) + hs_idx * 2u;
                                ml[0] = (l_i > 0.0f) ? (m_i_log2 * kLn2) : -1.0e30f;
                                ml[1] = l_i;
                            }
                            G_PTR(f32x4) pacc4 = reinterpret_cast<G_PTR(f32x4)>(st->qsa_split_acc_va + (hs_idx * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
                            pacc4[0] = f32x4{acc[0], acc[1], acc[2], acc[3]};
                            pacc4[1] = f32x4{acc[4], acc[5], acc[6], acc[7]};
                        }
                        verify_grid_sync<true, false>(state_va, &s_loop.step_gen);

                        const uint32_t tot_mh_q = v_uniform_u32(m_tokens * h_q);
                        for (uint32_t th = global_wave; th < tot_mh_q; th += total_waves) {
                            const uint32_t t = th / h_q;
                            const uint32_t h = th - t * h_q;
                            const uint64_t base_hs = (static_cast<uint64_t>(t) * h_q + h) * n_splits;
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
                                    const f32x4 v0 = pa4[0]; const f32x4 v1 = pa4[1];
                                    a[0] += w * v0[0]; a[1] += w * v0[1]; a[2] += w * v0[2]; a[3] += w * v0[3];
                                    a[4] += w * v1[0]; a[5] += w * v1[1]; a[6] += w * v1[2]; a[7] += w * v1[3];
                                }
                            }
                            const float inv_l = (tot_l > 0.0f) ? __builtin_amdgcn_rcpf(tot_l) : 0.0f;
                            const uint64_t elem_off = static_cast<uint64_t>(t) * q_stride + static_cast<uint64_t>(h) * 256ull;
                            hix2_qwen4_qsa_gate_store_w32(st->qsa_gate_va, st->qsa_attn_out_va, elem_off, static_cast<int>(lane), inv_l, a);
                        }
                    } else {
                        const uint32_t tot_mh_q = v_uniform_u32(m_tokens * h_q);
                        for (uint32_t th = global_wave; th < tot_mh_q; th += total_waves) {
                            const uint32_t t = th / h_q;
                            const uint32_t h = th - t * h_q;
                            const uint32_t kh = h / gqa_ratio;
                            const uint32_t pos = pos_start + t;
                            const uint32_t seq_len_t = pos + 1u;
                            G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_blocks_va + static_cast<uint64_t>(t) * st->max_sel_blocks * 4ull);
                            const uint32_t n_sel = is_sp ? reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_counts_va)[t] : 0u;
                            const uint32_t sel_items = n_sel * R;
                            const uint32_t tail_start = (seq_len_t / R) * R;
                            const uint32_t tail_len = (seq_len_t > tail_start) ? (seq_len_t - tail_start) : 0u;
                            const uint32_t total_items = is_sp ? (sel_items + tail_len) : seq_len_t;
                            const uint64_t elem_off = static_cast<uint64_t>(t) * q_stride + static_cast<uint64_t>(h) * 256ull;
                            const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_q_va + elem_off * 2ull)[lane];
                            float m_i_log2 = -1.0e30f;
                            float l_i = 0.0f;
                            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                            uint32_t si = 0u, u = 0u;
                            uint32_t cur_sb_base = (is_sp && sel_items > 0u) ? (sb[0] * R) : 0u;
                            for (uint32_t idx = 0u; idx < total_items; ++idx) {
                                uint32_t kp;
                                if (!is_sp) {
                                    kp = idx;
                                } else if (idx < sel_items) {
                                    kp = cur_sb_base + u;
                                    if (++u == R) {
                                        u = 0u; ++si;
                                        if (idx + 1u < sel_items) cur_sb_base = sb[si] * R;
                                    }
                                    if (kp > pos || kp >= seq_len_t) continue;
                                } else {
                                    kp = tail_start + (idx - sel_items);
                                }
                                if (is_fp16_kv) {
                                    hix2_qwen4_qsa_attend_pos_w32<false>(kp, kh, static_cast<int>(lane), blk_sz, blk16, true, attn_scale, q4, pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc);
                                } else {
                                    hix2_qwen4_qsa_attend_pos_w32<true>(kp, kh, static_cast<int>(lane), blk_sz, blk16, false, attn_scale, q4, pool_recs, blk_tbl, kv_pool_bytes, m_i_log2, l_i, acc);
                                }
                            }
                            const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
                            hix2_qwen4_qsa_gate_store_w32(st->qsa_gate_va, st->qsa_attn_out_va, elem_off, static_cast<int>(lane), inv_l, acc);
                        }
                    }
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    verify_prof_mark(state_va, 7u, cta, tid, &s_loop.prof_clk);
                }

                // Wave Q5: qsa_attn_out -> FWHT quant [m] -> o_proj weight-reused V5 GEMM -> sub_out [m, H]
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t H = v_uniform_u32(st->hidden_size);
                    G_CPTR(Hix2Hi2V5Desc) do_p = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_o_descs_va);
                    for (uint32_t t = cta; t < m_tokens; t += mega_ctas) {
                        verify_v5_fwht_quant_row(
                            st->qsa_attn_out_va, do_p->inv_col_scale_va, st->x_i8_va, st->x_sc_va,
                            t, t, do_p->k_cols, static_cast<uint32_t>(do_p->rot_in),
                            HIX2_ACT_SWIGLU_NONE, do_p->col_off,
                            smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                    }
                    verify_grid_sync(state_va, &s_loop.step_gen);
                    const uint32_t qsa_sg = verify_v5_dense_grid_sk_out(
                        state_va, &s_loop.step_gen,
                        st->x_i8_va, st->x_sc_va, lay->qsa_o_descs_va, st->sub_out_va,
                        m_tokens, H, cta, mega_ctas, tid, smem.sk.x_i8, smem.sk.x_i8_full, &smem.sk.s_red[0][0]);
                    if (tid == 0u) s_loop.attn_s_grid = qsa_sg;
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    if (qsa_sg <= 1u && do_p->rot_out > 1u) {
                        verify_v5_unrot128_rows(st->sub_out_va, m_tokens, H, 0u, H, do_p->row_off, global_wave, total_waves, lane);
                        verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    }
                    verify_prof_mark(state_va, 8u, cta, tid, &s_loop.prof_clk);
                }
            }

            // 2d. Attention HC combine fused with MLP HC norm
            {
                const uint64_t state_va = v_uniform_u64(s_loop.state_va);
                G_CPTR(Hix2Qwen4VerifyState) st_l = uniform_vst(state_va);
                G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                const uint64_t attn_desc_va = (v_uniform_u32(lay->attn_type) == HIX2_QWEN4_ATTN_GDN)
                    ? lay->gdn_out_descs_va
                    : lay->qsa_o_descs_va;
                verify_hc_combine_m(
                    state_va, &s_loop.step_gen, v_uniform_u32(s_loop.m_tokens),
                    lay->mlp_hc_norm_va, smem.hc.lds_red,
                    v_uniform_u32(s_loop.attn_s_grid), attn_desc_va, st_l->x_sc_va);
                verify_prof_mark(state_va, 9u, s_loop.cta, static_cast<uint32_t>(threadIdx.x), &s_loop.prof_clk);
            }

            // 2e. MLP HC sublayer input -> blk_in_va & hc_inj_va (`s_hat` already computed by fused combine_norm)
            {
                const uint64_t state_va = v_uniform_u64(s_loop.state_va);
                G_CPTR(Hix2Qwen4VerifyState) st_l = uniform_vst(state_va);
                G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                verify_hc_sublayer_in_m(
                    state_va, &s_loop.step_gen, v_uniform_u32(s_loop.m_tokens),
                    lay->mlp_hc_norm_va, lay->mlp_hc_down_va, lay->mlp_hc_up_va, lay->mlp_hc_inj_va,
                    st_l->blk_in_va, smem.hc.lds_red, smem.hc.s_x4, smem.hc.s_u16, true);
                verify_prof_mark(state_va, 10u, s_loop.cta, static_cast<uint32_t>(threadIdx.x), &s_loop.prof_clk);
            }

            // 2f. MoE with Unique-Expert Deduplication across M=2..4 tokens
            {
                // Phase M1: Multi-token router logits + FWHT quant + router select + uniq dedup
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t H = v_uniform_u32(st->hidden_size);
                    const uint32_t n_exp = v_uniform_u32(st->n_routed_experts);
                    const uint32_t top_k = v_uniform_u32(st->top_k);
                    const uint32_t pairs = v_uniform_u32(m_tokens * top_k);
                    const bool pair_q = (v_uniform_u32(lay->w13_needs_pair_quant) != 0u);
                    const bool sh_up_matched = v5_quant_matches_v(lay->moe_sh_gate_descs_va, lay->moe_sh_up_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) w13_descs = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w13_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshg = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_gate_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshu = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_up_descs_va);

                    const uint32_t n_fwht_m1 = (1u + (sh_up_matched ? 0u : 1u) + (pair_q ? 0u : 1u)) * m_tokens;
                    for (uint32_t task = cta; task < n_fwht_m1; task += mega_ctas) {
                        const uint32_t grp = task / m_tokens;
                        const uint32_t t = task - grp * m_tokens;
                        if (grp == 0u) {
                            verify_v5_fwht_quant_row(
                                st->blk_in_va, dshg->inv_col_scale_va, st->sh_x_i8_va, st->sh_x_sc_va,
                                t, t, dshg->k_cols, static_cast<uint32_t>(dshg->rot_in),
                                HIX2_ACT_SWIGLU_NONE, dshg->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else if (grp == 1u && !sh_up_matched) {
                            verify_v5_fwht_quant_row(
                                st->blk_in_va, dshu->inv_col_scale_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va,
                                t, t, dshu->k_cols, static_cast<uint32_t>(dshu->rot_in),
                                HIX2_ACT_SWIGLU_NONE, dshu->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else {
                            verify_v5_fwht_quant_row(
                                st->blk_in_va, w13_descs[0].inv_col_scale_va, st->x_i8_va, st->x_sc_va,
                                t, t, H, static_cast<uint32_t>(w13_descs[0].rot_in),
                                HIX2_ACT_SWIGLU_NONE, w13_descs[0].col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        }
                        if (task + mega_ctas < n_fwht_m1) __syncthreads();
                    }

                    if (mega_ctas > n_fwht_m1) {
                        const uint32_t rem_ctas = v_uniform_u32(mega_ctas - n_fwht_m1);
                        const uint32_t n_v4 = v_uniform_u32(H >> 3);
                        const bool fast_gate = ((H & 7u) == 0u) && (((st->blk_in_va | lay->moe_gate_va) & 15ull) == 0ull) &&
                                               (m_tokens * n_v4 <= 1024u);
                        const uint32_t ctas_1w = v_uniform_u32((n_exp + kVerifyWaves - 1u) / kVerifyWaves);
                        if (cta >= n_fwht_m1) {
                            const uint32_t g_w = v_uniform_u32((cta - n_fwht_m1) * kVerifyWaves + wave);
                            const uint32_t g_tw = v_uniform_u32(rem_ctas * kVerifyWaves);
                            if (fast_gate) {
                                if (cta < n_fwht_m1 + ctas_1w) {
                                    G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                                    for (uint32_t p = tid; p < m_tokens * n_v4; p += kVerifyThreads) smem.gemv.xs4[p] = x4[p];
                                    __syncthreads();
                                    G_PTR(float) log_p = reinterpret_cast<G_PTR(float)>(st->r_out_va);
                                    for (uint32_t e = g_w; e < n_exp; e += g_tw) {
                                        G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * n_v4;
                                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                                        for (uint32_t p = lane; p < n_v4; p += 32u) {
                                            const uint4 wv = hix2_load_u4_slc(&gw4[p]);
                                            { const uint4 xv = smem.gemv.xs4[p]; a0 = hix2_dot2_u32(xv.x, wv.x, a0); a0 = hix2_dot2_u32(xv.y, wv.y, a0); a0 = hix2_dot2_u32(xv.z, wv.z, a0); a0 = hix2_dot2_u32(xv.w, wv.w, a0); }
                                            if (m_tokens > 1u) { const uint4 xv = smem.gemv.xs4[n_v4 + p]; a1 = hix2_dot2_u32(xv.x, wv.x, a1); a1 = hix2_dot2_u32(xv.y, wv.y, a1); a1 = hix2_dot2_u32(xv.z, wv.z, a1); a1 = hix2_dot2_u32(xv.w, wv.w, a1); }
                                            if (m_tokens > 2u) { const uint4 xv = smem.gemv.xs4[2u * n_v4 + p]; a2 = hix2_dot2_u32(xv.x, wv.x, a2); a2 = hix2_dot2_u32(xv.y, wv.y, a2); a2 = hix2_dot2_u32(xv.z, wv.z, a2); a2 = hix2_dot2_u32(xv.w, wv.w, a2); }
                                            if (m_tokens > 3u) { const uint4 xv = smem.gemv.xs4[3u * n_v4 + p]; a3 = hix2_dot2_u32(xv.x, wv.x, a3); a3 = hix2_dot2_u32(xv.y, wv.y, a3); a3 = hix2_dot2_u32(xv.z, wv.z, a3); a3 = hix2_dot2_u32(xv.w, wv.w, a3); }
                                        }
                                        a0 = hix2_wave_sum_f32(a0);
                                        if (m_tokens > 1u) a1 = hix2_wave_sum_f32(a1);
                                        if (m_tokens > 2u) a2 = hix2_wave_sum_f32(a2);
                                        if (m_tokens > 3u) a3 = hix2_wave_sum_f32(a3);
                                        if (lane == 0u) {
                                            log_p[e] = a0;
                                            if (m_tokens > 1u) log_p[n_exp + e] = a1;
                                            if (m_tokens > 2u) log_p[2u * n_exp + e] = a2;
                                            if (m_tokens > 3u) log_p[3u * n_exp + e] = a3;
                                        }
                                    }
                                }
                            } else {
                                const uint32_t h_words = H >> 1;
                                G_PTR(float) log_p = reinterpret_cast<G_PTR(float)>(st->r_out_va);
                                for (uint32_t t = 0u; t < m_tokens; ++t) {
                                    G_CPTR(uint32_t) x32 = reinterpret_cast<G_CPTR(uint32_t)>(st->blk_in_va) + static_cast<uint64_t>(t) * h_words;
                                    for (uint32_t e = g_w; e < n_exp; e += g_tw) {
                                        G_CPTR(uint32_t) gw = reinterpret_cast<G_CPTR(uint32_t)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * h_words;
                                        float a = 0.0f;
                                        for (uint32_t w = lane; w < h_words; w += 32u) a = hix2_dot2_u32(x32[w], gw[w], a);
                                        a = hix2_wave_sum_f32(a);
                                        if (lane == 0u) log_p[static_cast<uint64_t>(t) * n_exp + e] = a;
                                    }
                                }
                            }
                        }
                        verify_grid_sync(state_va, &s_loop.step_gen);
                    } else {
                        verify_grid_sync(state_va, &s_loop.step_gen);
                        const uint32_t h_words = H >> 1;
                        G_PTR(float) log_p = reinterpret_cast<G_PTR(float)>(st->r_out_va);
                        for (uint32_t t = 0u; t < m_tokens; ++t) {
                            G_CPTR(uint32_t) x32 = reinterpret_cast<G_CPTR(uint32_t)>(st->blk_in_va) + static_cast<uint64_t>(t) * h_words;
                            for (uint32_t e = global_wave; e < n_exp; e += total_waves) {
                                G_CPTR(uint32_t) gw = reinterpret_cast<G_CPTR(uint32_t)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * h_words;
                                float a = 0.0f;
                                for (uint32_t w = lane; w < h_words; w += 32u) a = hix2_dot2_u32(x32[w], gw[w], a);
                                a = hix2_wave_sum_f32(a);
                                if (lane == 0u) log_p[static_cast<uint64_t>(t) * n_exp + e] = a;
                            }
                        }
                        verify_grid_sync(state_va, &s_loop.step_gen);
                    }

                    if (cta == 0u) {
                        if (n_exp <= 256u) {
                            smem.router.uniq_map[tid] = 0xFFu;
                            if (wave < m_tokens) {
                                const uint32_t t = wave;
                                G_CPTR(float) log_p = reinterpret_cast<G_CPTR(float)>(st->r_out_va) + static_cast<uint64_t>(t) * n_exp;
                                for (uint32_t j = 0u; j < ((n_exp + 31u) >> 5); ++j) {
                                    const uint32_t e = j * 32u + lane;
                                    if (e < n_exp) smem.router.s_logits[t][e] = log_p[e];
                                }
                                L_PTR(uint32_t) t_rids = smem.router.rids + t * top_k;
                                L_PTR(float) t_rwts = smem.router.rwts + t * top_k;
                                #if defined(HIX2_RDNA2)
                                hix2_qwen4_router_select_wave0_ptrs<false>(t_rids, t_rwts, n_exp, top_k, st->norm_topk_prob, lane, smem.router.s_logits[t]);
                                #else
                                hix2_qwen4_router_select_wave0_ptrs<true>(t_rids, t_rwts, n_exp, top_k, st->norm_topk_prob, lane, smem.router.s_logits[t]);
                                #endif
                                if (lane == 0u) {
                                    for (uint32_t k = 0u; k < top_k; ++k) {
                                        const uint32_t p = t * top_k + k;
                                        reinterpret_cast<G_PTR(uint32_t)>(st->router_ids_va)[p] = t_rids[k];
                                        reinterpret_cast<G_PTR(float)>(st->router_wts_va)[p] = t_rwts[k];
                                    }
                                }
                            }
                            __syncthreads();
                        } else {
                            for (uint32_t t = 0u; t < m_tokens; ++t) {
                                if (wave == 0u) {
                                    G_CPTR(float) log_p = reinterpret_cast<G_CPTR(float)>(st->r_out_va) + static_cast<uint64_t>(t) * n_exp;
                                    L_PTR(float) flat_logits = &smem.router.s_logits[0][0];
                                    for (uint32_t j = 0u; j < ((n_exp + 31u) >> 5); ++j) {
                                        const uint32_t e = j * 32u + lane;
                                        if (e < n_exp) flat_logits[e] = log_p[e];
                                    }
                                    L_PTR(uint32_t) t_rids = smem.router.rids + t * top_k;
                                    L_PTR(float) t_rwts = smem.router.rwts + t * top_k;
                                    #if defined(HIX2_RDNA2)
                                    hix2_qwen4_router_select_wave0_ptrs<false>(t_rids, t_rwts, n_exp, top_k, st->norm_topk_prob, lane, flat_logits);
                                    #else
                                    hix2_qwen4_router_select_wave0_ptrs<true>(t_rids, t_rwts, n_exp, top_k, st->norm_topk_prob, lane, flat_logits);
                                    #endif
                                    if (lane == 0u) {
                                        for (uint32_t k = 0u; k < top_k; ++k) {
                                            const uint32_t p = t * top_k + k;
                                            reinterpret_cast<G_PTR(uint32_t)>(st->router_ids_va)[p] = t_rids[k];
                                            reinterpret_cast<G_PTR(float)>(st->router_wts_va)[p] = t_rwts[k];
                                        }
                                    }
                                }
                                __syncthreads();
                            }
                        }
                        if (tid == 0u) {
                            uint32_t nu = 0u;
                            for (uint32_t p = 0u; p < pairs; ++p) {
                                const uint32_t eid = smem.router.rids[p] % n_exp;
                                const uint32_t tok = p / top_k;
                                uint32_t found = 0xFFFFFFFFu;
                                if (n_exp <= 256u) {
                                    const uint8_t m = smem.router.uniq_map[eid];
                                    if (m != 0xFFu) found = static_cast<uint32_t>(m);
                                } else {
                                    for (uint32_t u = 0u; u < nu; ++u) {
                                        if (smem.router.uniq_eids[u] == eid) { found = u; break; }
                                    }
                                }
                                if (found == 0xFFFFFFFFu && nu < 32u) {
                                    found = nu++;
                                    if (n_exp <= 256u) smem.router.uniq_map[eid] = static_cast<uint8_t>(found);
                                    smem.router.uniq_eids[found] = eid;
                                    smem.router.uniq_masks[found] = 0u;
                                    for (uint32_t tk = 0u; tk < 4u; ++tk) smem.router.uniq_pairs[found * 4u + tk] = 0xFFFFu;
                                }
                                if (found < 32u) {
                                    smem.router.uniq_masks[found] |= (1u << tok);
                                    smem.router.uniq_pairs[found * 4u + tok] = static_cast<uint16_t>(p);
                                }
                            }
                            for (uint32_t i = 1u; i < nu; ++i) {
                                const uint32_t ke = smem.router.uniq_eids[i];
                                const uint32_t km = smem.router.uniq_masks[i];
                                const uint32_t kc = __popc(km);
                                const uint16_t kp0 = smem.router.uniq_pairs[i * 4u + 0u];
                                const uint16_t kp1 = smem.router.uniq_pairs[i * 4u + 1u];
                                const uint16_t kp2 = smem.router.uniq_pairs[i * 4u + 2u];
                                const uint16_t kp3 = smem.router.uniq_pairs[i * 4u + 3u];
                                uint32_t j = i;
                                while (j > 0u && __popc(smem.router.uniq_masks[j - 1u]) < kc) {
                                    smem.router.uniq_eids[j] = smem.router.uniq_eids[j - 1u];
                                    smem.router.uniq_masks[j] = smem.router.uniq_masks[j - 1u];
                                    for (uint32_t tk = 0u; tk < 4u; ++tk) {
                                        smem.router.uniq_pairs[j * 4u + tk] = smem.router.uniq_pairs[(j - 1u) * 4u + tk];
                                    }
                                    --j;
                                }
                                smem.router.uniq_eids[j] = ke;
                                smem.router.uniq_masks[j] = km;
                                smem.router.uniq_pairs[j * 4u + 0u] = kp0;
                                smem.router.uniq_pairs[j * 4u + 1u] = kp1;
                                smem.router.uniq_pairs[j * 4u + 2u] = kp2;
                                smem.router.uniq_pairs[j * 4u + 3u] = kp3;
                            }
                            reinterpret_cast<G_PTR(uint32_t)>(st->moe_uniq_cnt_va)[0] = nu;
                            G_PTR(uint32_t) ue = reinterpret_cast<G_PTR(uint32_t)>(st->moe_uniq_eids_va);
                            G_PTR(uint32_t) um = reinterpret_cast<G_PTR(uint32_t)>(st->moe_uniq_masks_va);
                            G_PTR(uint16_t) up = reinterpret_cast<G_PTR(uint16_t)>(st->moe_uniq_pairs_va);
                            for (uint32_t u = 0u; u < nu; ++u) {
                                ue[u] = smem.router.uniq_eids[u];
                                um[u] = smem.router.uniq_masks[u];
                                for (uint32_t tk = 0u; tk < 4u; ++tk) up[u * 4u + tk] = smem.router.uniq_pairs[u * 4u + tk];
                            }
                        }
                    }
                    verify_grid_sync(state_va, &s_loop.step_gen);
                    verify_prof_mark(state_va, 11u, cta, tid, &s_loop.prof_clk);
                }

                // Phase M2 + M3: Deduped w13 + weight-reused sh_gate/sh_up + unrot
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t H = v_uniform_u32(st->hidden_size);
                    const uint32_t n_exp = v_uniform_u32(st->n_routed_experts);
                    const uint32_t top_k = v_uniform_u32(st->top_k);
                    const uint32_t pairs = v_uniform_u32(m_tokens * top_k);
                    const uint32_t inter = v_uniform_u32(st->intermediate_size);
                    const uint32_t sh_inter = v_uniform_u32(st->shared_expert_intermediate_size);
                    const bool pair_q = (v_uniform_u32(lay->w13_needs_pair_quant) != 0u);
                    const bool sh_up_matched = v5_quant_matches_v(lay->moe_sh_gate_descs_va, lay->moe_sh_up_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) w13_descs = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w13_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshg = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_gate_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshu = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_up_descs_va);
                    const uint32_t n_uniq = v_uniform_u32(reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_cnt_va)[0]);
                    G_CPTR(uint32_t) ue_g = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_eids_va);
                    G_CPTR(uint32_t) um_g = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_masks_va);
                    G_CPTR(uint16_t) up_g = reinterpret_cast<G_CPTR(uint16_t)>(st->moe_uniq_pairs_va);

                    if (pair_q) {
                        for (uint32_t pid = cta; pid < pairs; pid += mega_ctas) {
                            const uint32_t tok = pid / top_k;
                            const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va)[pid] % n_exp;
                            G_CPTR(Hix2Hi2V5Desc) de = &w13_descs[eid];
                            verify_v5_fwht_quant_row(
                                st->blk_in_va, de->inv_col_scale_va, st->x_i8_va, st->x_sc_va,
                                tok, pid, H, static_cast<uint32_t>(de->rot_in),
                                HIX2_ACT_SWIGLU_NONE, de->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                            if (pid + mega_ctas < pairs) __syncthreads();
                        }
                        verify_grid_sync(state_va, &s_loop.step_gen);
                    }

                    const uint32_t gr13 = v_uniform_u32((2u * inter + 63u) >> 6);
                    const uint32_t gr_sh = v_uniform_u32((sh_inter + 63u) >> 6);
                    const uint32_t tot_u13 = v_uniform_u32(n_uniq * gr13);
                    const uint32_t sh_blocks = v_uniform_u32(2u * gr_sh);
                    const uint32_t tot_m2 = v_uniform_u32(tot_u13 + sh_blocks);
                    const uint64_t sh_up_i8_va = sh_up_matched ? st->sh_x_i8_va : st->aux_x_i8_0_va;
                    const uint64_t sh_up_sc_va = sh_up_matched ? st->sh_x_sc_va : st->aux_x_sc_0_va;

                    auto resolve_m2 = [&](uint32_t gi, uint64_t& x_i8, uint64_t& x_sc, uint64_t& desc,
                                          uint64_t& out_va, uint64_t& out_stride, uint64_t& out_off,
                                          uint32_t& g, uint32_t& m_act, uint32_t (&xr)[4], uint32_t (&orr)[4]) {
                        if (gi < sh_blocks) {
                            if (gi < gr_sh) {
                                x_i8 = st->sh_x_i8_va; x_sc = st->sh_x_sc_va;
                                desc = lay->moe_sh_gate_descs_va;
                                out_off = 0ull; g = gi;
                            } else {
                                x_i8 = sh_up_i8_va; x_sc = sh_up_sc_va;
                                desc = lay->moe_sh_up_descs_va;
                                out_off = sh_inter; g = gi - gr_sh;
                            }
                            out_va = st->sh_gu_va; out_stride = 2u * sh_inter;
                            m_act = m_tokens;
                            for (uint32_t t = 0u; t < 4u; ++t) { xr[t] = t; orr[t] = t; }
                        } else {
                            const uint32_t rgi = gi - sh_blocks;
                            const uint32_t u = rgi / gr13;
                            g = rgi - u * gr13;
                            const uint32_t eid = ue_g[u];
                            const uint32_t mask = um_g[u];
                            x_i8 = st->x_i8_va; x_sc = st->x_sc_va;
                            desc = reinterpret_cast<uint64_t>(&w13_descs[eid]);
                            out_va = st->gu_va; out_stride = 2u * inter; out_off = 0ull;
                            uint32_t cnt = 0u;
                            for (uint32_t tk = 0u; tk < 4u; ++tk) {
                                if ((mask & (1u << tk)) != 0u) {
                                    const uint32_t pid = static_cast<uint32_t>(up_g[u * 4u + tk]);
                                    xr[cnt] = pair_q ? pid : tk;
                                    orr[cnt] = pid;
                                    ++cnt;
                                }
                            }
                            m_act = cnt;
                        }
                    };
                    (void)tot_u13;
                    verify_v5_gemm_sk_dispatch_bal<true, false>(tot_m2, cta, mega_ctas, tid, &smem.sk.s_red[0][0], nullptr, resolve_m2);
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);

                    const bool rw13 = (w13_descs[0].rot_out > 1u);
                    const bool rshg = (dshg->rot_out > 1u);
                    const bool rshu = (dshu->rot_out > 1u);
                    if (rw13 || rshg || rshu) {
                        if (rw13) verify_v5_unrot128_rows(st->gu_va, pairs, 2u * inter, 0u, 2u * inter, w13_descs[0].row_off, global_wave, total_waves, lane);
                        if (rshg) verify_v5_unrot128_rows(st->sh_gu_va, m_tokens, 2u * sh_inter, 0u, sh_inter, dshg->row_off, global_wave, total_waves, lane);
                        if (rshu) verify_v5_unrot128_rows(st->sh_gu_va, m_tokens, 2u * sh_inter, sh_inter, sh_inter, dshu->row_off, global_wave, total_waves, lane);
                        verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    }
                    verify_prof_mark(state_va, 12u, cta, tid, &s_loop.prof_clk);
                }

                // Phase M4 + M5 + M6: SwiGLU + FWHT quant + Deduped w2 + unrot
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t H = v_uniform_u32(st->hidden_size);
                    const uint32_t n_exp = v_uniform_u32(st->n_routed_experts);
                    const uint32_t top_k = v_uniform_u32(st->top_k);
                    const uint32_t pairs = v_uniform_u32(m_tokens * top_k);
                    const uint32_t inter = v_uniform_u32(st->intermediate_size);
                    const uint32_t sh_inter = v_uniform_u32(st->shared_expert_intermediate_size);
                    G_CPTR(Hix2Hi2V5Desc) w2_descs = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w2_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshd = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_down_descs_va);

                    const uint32_t tot_m4 = pairs + m_tokens;
                    for (uint32_t tk = cta; tk < tot_m4; tk += mega_ctas) {
                        if (tk < pairs) {
                            const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va)[tk] % n_exp;
                            G_CPTR(Hix2Hi2V5Desc) de = &w2_descs[eid];
                            verify_v5_fwht_quant_row(
                                st->gu_va, de->inv_col_scale_va, st->x_i8_va, st->x_sc_va,
                                tk, tk, inter, static_cast<uint32_t>(de->rot_in),
                                HIX2_ACT_SWIGLU_PLAIN, de->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        } else {
                            const uint32_t t = tk - pairs;
                            verify_v5_fwht_quant_row(
                                st->sh_gu_va, dshd->inv_col_scale_va, st->sh_x_i8_va, st->sh_x_sc_va,
                                t, t, sh_inter, static_cast<uint32_t>(dshd->rot_in),
                                HIX2_ACT_SWIGLU_PLAIN, dshd->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
                        }
                        if (tk + mega_ctas < tot_m4) __syncthreads();
                    }
                    verify_grid_sync(state_va, &s_loop.step_gen);
                    verify_prof_mark(state_va, 13u, cta, tid, &s_loop.prof_clk);

                    const uint32_t n_uniq = v_uniform_u32(reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_cnt_va)[0]);
                    G_CPTR(uint32_t) ue_g = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_eids_va);
                    G_CPTR(uint32_t) um_g = reinterpret_cast<G_CPTR(uint32_t)>(st->moe_uniq_masks_va);
                    G_CPTR(uint16_t) up_g = reinterpret_cast<G_CPTR(uint16_t)>(st->moe_uniq_pairs_va);
                    const uint32_t gr2 = v_uniform_u32((H + 63u) >> 6);
                    const uint32_t tot_u2 = v_uniform_u32(n_uniq * gr2);
                    const uint32_t tot_m5 = v_uniform_u32(tot_u2 + gr2);
                    (void)tot_u2;
                    verify_v5_gemm_sk_dispatch_bal<true, false>(tot_m5, cta, mega_ctas, tid, &smem.sk.s_red[0][0], nullptr,
                        [&](uint32_t gi, uint64_t& x_i8, uint64_t& x_sc, uint64_t& desc,
                            uint64_t& out_va, uint64_t& out_stride, uint64_t& out_off,
                            uint32_t& g, uint32_t& m_act, uint32_t (&xr)[4], uint32_t (&orr)[4]) {
                            if (gi < gr2) {
                                g = gi;
                                x_i8 = st->sh_x_i8_va; x_sc = st->sh_x_sc_va;
                                desc = lay->moe_sh_down_descs_va;
                                out_va = st->sh_out_va; out_stride = H; out_off = 0ull;
                                m_act = m_tokens;
                                for (uint32_t t = 0u; t < 4u; ++t) { xr[t] = t; orr[t] = t; }
                            } else {
                                const uint32_t rgi = gi - gr2;
                                const uint32_t u = rgi / gr2;
                                g = rgi - u * gr2;
                                const uint32_t eid = ue_g[u];
                                const uint32_t mask = um_g[u];
                                x_i8 = st->x_i8_va; x_sc = st->x_sc_va;
                                desc = reinterpret_cast<uint64_t>(&w2_descs[eid]);
                                out_va = st->r_out_va; out_stride = H; out_off = 0ull;
                                uint32_t cnt = 0u;
                                for (uint32_t tk = 0u; tk < 4u; ++tk) {
                                    if ((mask & (1u << tk)) != 0u) {
                                        const uint32_t pid = static_cast<uint32_t>(up_g[u * 4u + tk]);
                                        xr[cnt] = pid; orr[cnt] = pid; ++cnt;
                                    }
                                }
                                m_act = cnt;
                            }
                        });
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);

                    if (w2_descs[0].rot_out > 1u || dshd->rot_out > 1u) {
                        if (w2_descs[0].rot_out > 1u) verify_v5_unrot128_rows(st->r_out_va, pairs, H, 0u, H, w2_descs[0].row_off, global_wave, total_waves, lane);
                        if (dshd->rot_out > 1u) verify_v5_unrot128_rows(st->sh_out_va, m_tokens, H, 0u, H, dshd->row_off, global_wave, total_waves, lane);
                        verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    }
                    verify_prof_mark(state_va, 14u, cta, tid, &s_loop.prof_clk);
                }

                // Phase M7: Resolve next_norm_va + moe_hc_combine_norm
                {
                    V_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
                    G_CPTR(Hix2Qwen4MegaLayerDesc) lay = get_lay(l);
                    const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
                    const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
                    const uint32_t H = v_uniform_u32(st->hidden_size);
                    const uint32_t HC = v_uniform_u32(st->hc_count);
                    const uint32_t top_k = v_uniform_u32(st->top_k);
                    uint64_t next_norm_va = 0ull;
                    if (l + 1u < v_uniform_u32(s_loop.num_layers)) {
                        G_CPTR(Hix2Qwen4MegaLayerDesc) next_lay = get_lay(l + 1u);
                        if (v_uniform_u32(next_lay->has_ple) == 0u) next_norm_va = next_lay->attn_hc_norm_va;
                    } else {
                        next_norm_va = st->final_hc_norm_va;
                    }

                // Phase M7: moe_hc_combine_norm across (t, c) in [m_tokens * HC]
                {
                    const uint32_t HCH = v_uniform_u32(HC * H);
                    const uint32_t tot_tc = v_uniform_u32(m_tokens * HC);
                    const float inv_hc = st->inv_hc;
                    const float eps = st->rms_eps;
                    G_CPTR(uint16_t) sh_gw = reinterpret_cast<G_CPTR(uint16_t)>(lay->moe_sh_gate_w_va);
                    G_CPTR(uint16_t) inj_p = reinterpret_cast<G_CPTR(uint16_t)>(st->hc_inj_va);
                    const uint32_t nv4 = v_uniform_u32(H >> 3);
                    const bool fast_v4 = (H <= 2048u) && ((H & 7u) == 0u) && (top_k <= 16u) &&
                                         (((st->blk_in_va | st->sh_out_va | st->r_out_va | st->s_va | st->s_hat_va) & 15ull) == 0ull);
                    const bool active_v4 = (tid < nv4);
                    for (uint32_t tc = cta; tc < tot_tc; tc += mega_ctas) {
                        const uint32_t t = tc / HC;
                        const uint32_t c = tc - t * HC;
                        G_CPTR(uint16_t) x_t = reinterpret_cast<G_CPTR(uint16_t)>(st->blk_in_va) + static_cast<uint64_t>(t) * H;
                        G_CPTR(uint16_t) sh_t = reinterpret_cast<G_CPTR(uint16_t)>(st->sh_out_va) + static_cast<uint64_t>(t) * H;
                        G_CPTR(uint16_t) ro_t = reinterpret_cast<G_CPTR(uint16_t)>(st->r_out_va) + static_cast<uint64_t>(t * top_k) * H;
                        G_CPTR(float) rw_t = reinterpret_cast<G_CPTR(float)>(st->router_wts_va) + static_cast<uint64_t>(t) * top_k;
                        G_PTR(uint16_t) sc = reinterpret_cast<G_PTR(uint16_t)>(st->s_va) + static_cast<uint64_t>(t) * HCH + static_cast<uint64_t>(c) * H;
                        G_PTR(uint16_t) shat = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + static_cast<uint64_t>(t) * HCH + static_cast<uint64_t>(c) * H;
                        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va) + static_cast<uint64_t>(c) * H;

                        float sh_dot = 0.0f;
                        if (fast_v4) {
                            if (active_v4) {
                                const uint4 x4 = reinterpret_cast<G_CPTR(uint4)>(x_t)[tid];
                                const uint4 g4 = reinterpret_cast<G_CPTR(uint4)>(sh_gw)[tid];
                                sh_dot = hix2_dot2_u32(x4.x, g4.x, sh_dot);
                                sh_dot = hix2_dot2_u32(x4.y, g4.y, sh_dot);
                                sh_dot = hix2_dot2_u32(x4.z, g4.z, sh_dot);
                                sh_dot = hix2_dot2_u32(x4.w, g4.w, sh_dot);
                            }
                        } else {
                            for (uint32_t i = tid; i < H; i += 256u) {
                                sh_dot += hix2_h_bits2f(x_t[i]) * hix2_h_bits2f(sh_gw[i]);
                            }
                        }
                        const float sg = v_sigmoid_f32(v_block_sum_256(sh_dot, smem.moe_comb.lds_red));
                        const float alpha = 2.0f / (1.0f + hw_exp2_f32(-(hix2_h_bits2f(inj_p[static_cast<uint64_t>(t) * HC + c]) * inv_hc) * HIX2_LOG2E));

                        if (fast_v4) {
                            uint32_t vbw[4] = {0u, 0u, 0u, 0u};
                            float sq = 0.0f;
                            if (active_v4) {
                                float acc[8];
                                const uint4 sv4 = reinterpret_cast<G_CPTR(uint4)>(sh_t)[tid];
                                const uint32_t sw[4] = { sv4.x, sv4.y, sv4.z, sv4.w };
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    float a, b;
                                    hix2_unpack_h2_word(sw[j], a, b);
                                    acc[2 * j] = sg * a; acc[2 * j + 1] = sg * b;
                                }
                                for (uint32_t k = 0u; k < top_k; ++k) {
                                    const float w = rw_t[k];
                                    const uint4 rv = reinterpret_cast<G_CPTR(uint4)>(ro_t + static_cast<uint64_t>(k) * H)[tid];
                                    const uint32_t rwords[4] = { rv.x, rv.y, rv.z, rv.w };
                                    #pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        float a, b;
                                        hix2_unpack_h2_word(rwords[j], a, b);
                                        acc[2 * j] += w * a; acc[2 * j + 1] += w * b;
                                    }
                                }
                                const uint4 sc4 = reinterpret_cast<G_CPTR(uint4)>(sc)[tid];
                                const uint32_t scw[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    float c0, c1;
                                    hix2_unpack_h2_word(scw[j], c0, c1);
                                    vbw[j] = hix2_pack_h2_bits(c0 + alpha * hix2_round_f16_f(acc[2 * j]), c1 + alpha * hix2_round_f16_f(acc[2 * j + 1]));
                                    if (next_norm_va != 0ull) {
                                        float f0, f1;
                                        hix2_unpack_h2_word(vbw[j], f0, f1);
                                        sq += f0 * f0 + f1 * f1;
                                    }
                                }
                                reinterpret_cast<G_PTR(uint4)>(sc)[tid] = make_uint4(vbw[0], vbw[1], vbw[2], vbw[3]);
                            }
                            if (next_norm_va != 0ull) {
                                const float inv_rms = rsqrtf(v_block_sum_256(sq, smem.moe_comb.lds_red) / static_cast<float>(H) + eps);
                                if (active_v4) {
                                    const uint4 nw4 = reinterpret_cast<G_CPTR(uint4)>(nw)[tid];
                                    const uint32_t nww[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                                    uint32_t ow[4];
                                    #pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        float f0, f1, w0, w1;
                                        hix2_unpack_h2_word(vbw[j], f0, f1);
                                        hix2_unpack_h2_word(nww[j], w0, w1);
                                        ow[j] = hix2_pack_h2_bits((f0 * inv_rms) * (1.0f + w0), (f1 * inv_rms) * (1.0f + w1));
                                    }
                                    reinterpret_cast<G_PTR(uint4)>(shat)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                                }
                            }
                        } else {
                            float sq = 0.0f;
                            for (uint32_t i = tid; i < H; i += 256u) {
                                float acc = sg * hix2_h_bits2f(sh_t[i]);
                                for (uint32_t k = 0u; k < top_k; ++k) acc += rw_t[k] * hix2_h_bits2f(ro_t[static_cast<uint64_t>(k) * H + i]);
                                const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(sc[i]) + alpha * hix2_round_f16_f(acc));
                                sc[i] = vb;
                                if (next_norm_va != 0ull) {
                                    const float v = hix2_h_bits2f(vb);
                                    sq += v * v;
                                }
                            }
                            if (next_norm_va != 0ull) {
                                const float inv_rms = rsqrtf(v_block_sum_256(sq, smem.moe_comb.lds_red) / static_cast<float>(H) + eps);
                                for (uint32_t i = tid; i < H; i += 256u) {
                                    shat[i] = hix2_f2h_bits((hix2_h_bits2f(sc[i]) * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
                                }
                            }
                        }
                        if (tc + mega_ctas < tot_tc) __syncthreads();
                    }
                    verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                    s_hat_ready = (next_norm_va != 0ull);
                }
                }
            }
        } // end layer loop

        // 3. Final HC down_up -> final_h_va[m_tokens, H] (s_va untouched for MTP!)
        {
            const uint64_t state_va = v_uniform_u64(s_loop.state_va);
            G_CPTR(Hix2Qwen4VerifyState) st_f = uniform_vst(state_va);
            verify_hc_sublayer_in_m(
                state_va, &s_loop.step_gen, v_uniform_u32(s_loop.m_tokens),
                st_f->final_hc_norm_va, st_f->final_hc_down_va, st_f->final_hc_up_va, 0ull,
                st_f->final_h_va, smem.hc.lds_red, smem.hc.s_x4, smem.hc.s_u16, s_hat_ready);
        }

        // 4. Multi-row LM Head (weight-reused across m_tokens) + Multi-row Greedy Argmax
        {
            V_PHASE_WAVES;
            G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(state_va);
            const uint32_t m_tokens = v_uniform_u32(s_loop.m_tokens);
            const uint32_t mega_ctas = v_uniform_u32(st->mega_ctas);
            const uint32_t vocab_size = v_uniform_u32(st->vocab_size);
            G_CPTR(Hix2Hi2V5Desc) dlm = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(st->lm_head_descs_va);
            const bool need_full = (v_uniform_u32(s_loop.need_full_logits) != 0u);
            const float softcap = s_loop.softcap;

            for (uint32_t t = cta; t < m_tokens; t += mega_ctas) {
                verify_v5_fwht_quant_row(
                    st->final_h_va, dlm->inv_col_scale_va, st->x_i8_va, st->x_sc_va,
                    t, t, dlm->k_cols, static_cast<uint32_t>(dlm->rot_in),
                    HIX2_ACT_SWIGLU_NONE, dlm->col_off,
                    smem.fwht.lds_fwht, smem.fwht.s_am, smem.fwht.lds_tiles);
            }
            verify_grid_sync(state_va, &s_loop.step_gen);

            const uint32_t gr_lm = v_uniform_u32((vocab_size + 63u) >> 6);
            const uint32_t rot_out = static_cast<uint32_t>(dlm->rot_out);
            const uint32_t k_v4 = v_uniform_u32(dlm->k_cols >> 4);
            const uint32_t tot_x4 = v_uniform_u32(m_tokens * k_v4);
            const bool lds_ok = ((dlm->k_cols & 15u) == 0u) && (tot_x4 <= 512u);
            if (lds_ok) {
                G_CPTR(uint4) x4_g = reinterpret_cast<G_CPTR(uint4)>(st->x_i8_va);
                for (uint32_t p = tid; p < tot_x4; p += kVerifyThreads) smem.lm.x_i8[p] = x4_g[p];
            }
            if (!need_full && tid < 32u) {
                smem.lm.val[tid >> 3][tid & 7u] = -1.0e30f;
                smem.lm.idx[tid >> 3][tid & 7u] = 0u;
            }
            if (lds_ok || !need_full) __syncthreads();
            const uint32_t x_rows[4] = { 0u, 1u, 2u, 3u };
            G_CPTR(float) xs_p = reinterpret_cast<G_CPTR(float)>(st->x_sc_va);
            const float xs0 = xs_p[0];
            const float xs1 = (m_tokens > 1u) ? xs_p[1] : 0.0f;
            const float xs2 = (m_tokens > 2u) ? xs_p[2] : 0.0f;
            const float xs3 = (m_tokens > 3u) ? xs_p[3] : 0.0f;

            float bv0 = -1.0e30f, bv1 = -1.0e30f, bv2 = -1.0e30f, bv3 = -1.0e30f;
            uint32_t bi0 = 0u, bi1 = 0u, bi2 = 0u, bi3 = 0u;
            bool lm_lds_reduced = false;

            if (rot_out <= 1u) {
                const uint32_t sub_id = tid >> 6;
                const uint32_t sub_tid = tid & 63u;
                G_PTR(float) logits_p = reinterpret_cast<G_PTR(float)>(st->verify_logits_va);
                auto emit_lm_t = [&](uint32_t t, uint32_t row, int32_t acc, float xs_t, float rs, float& bv, uint32_t& bi) __attribute__((always_inline)) {
                    float lg = static_cast<float>(acc) * (rs * xs_t);
                    asm volatile("" : "+v"(lg));
                    if (isnan(lg)) lg = -1.0e30f;
                    if (need_full) {
                        if (softcap > 0.0f) lg = tanhf(lg / softcap) * softcap;
                        logits_p[static_cast<uint64_t>(t) * vocab_size + row] = lg;
                    } else if (lg > bv || (lg == bv && row < bi)) {
                        bv = lg; bi = row;
                    }
                };
                const uint32_t stride_g = v_uniform_u32(mega_ctas * 4u);
                const uint32_t g_full = v_uniform_u32((gr_lm / stride_g) * stride_g);
                const uint32_t rem = v_uniform_u32(gr_lm - g_full);
                for (uint32_t g = sub_id * mega_ctas + cta; g < g_full; g += stride_g) {
                    const uint32_t row = g * 64u + sub_tid;
                    if (row < dlm->r_total && row < vocab_size) {
                        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        if (lds_ok) {
                            verify_v5_dot_m<true, false>(dlm, g, 0ull, m_tokens, x_rows, sub_tid, 0u, 1u, a0, a1, a2, a3);
                        } else {
                            verify_v5_dot_m<false, false>(dlm, g, st->x_i8_va, m_tokens, x_rows, sub_tid, 0u, 1u, a0, a1, a2, a3);
                        }
                        const float rs = reinterpret_cast<G_CPTR(float)>(dlm->row_scale_va)[row];
                        emit_lm_t(0u, row, a0, xs0, rs, bv0, bi0);
                        if (m_tokens > 1u) emit_lm_t(1u, row, a1, xs1, rs, bv1, bi1);
                        if (m_tokens > 2u) emit_lm_t(2u, row, a2, xs2, rs, bv2, bi2);
                        if (m_tokens > 3u) emit_lm_t(3u, row, a3, xs3, rs, bv3, bi3);
                    }
                }
                if (rem > 0u) {
                    if (rem > mega_ctas * 2u) {
                        const uint32_t g = g_full + sub_id * mega_ctas + cta;
                        const uint32_t row = g * 64u + sub_tid;
                        if (g < gr_lm && row < dlm->r_total && row < vocab_size) {
                            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                            if (lds_ok) {
                                verify_v5_dot_m<true, false>(dlm, g, 0ull, m_tokens, x_rows, sub_tid, 0u, 1u, a0, a1, a2, a3);
                            } else {
                                verify_v5_dot_m<false, false>(dlm, g, st->x_i8_va, m_tokens, x_rows, sub_tid, 0u, 1u, a0, a1, a2, a3);
                            }
                            const float rs = reinterpret_cast<G_CPTR(float)>(dlm->row_scale_va)[row];
                            emit_lm_t(0u, row, a0, xs0, rs, bv0, bi0);
                            if (m_tokens > 1u) emit_lm_t(1u, row, a1, xs1, rs, bv1, bi1);
                            if (m_tokens > 2u) emit_lm_t(2u, row, a2, xs2, rs, bv2, bi2);
                            if (m_tokens > 3u) emit_lm_t(3u, row, a3, xs3, rs, bv3, bi3);
                        }
                    } else {
                        const uint32_t tail_splits = v_uniform_u32((rem <= mega_ctas) ? 4u : 2u);
                        const uint32_t p_id = (tail_splits == 4u) ? 0u : (sub_id >> 1);
                        const uint32_t sk = (tail_splits == 4u) ? sub_id : (sub_id & 1u);
                        const uint32_t t_idx = (tail_splits == 4u) ? cta : (cta + p_id * mega_ctas);
                        const uint32_t g = g_full + t_idx;
                        const uint32_t row = g * 64u + sub_tid;
                        const bool valid = (t_idx < rem) && (row < dlm->r_total) && (row < vocab_size);
                        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        if (valid) {
                            if (lds_ok) {
                                verify_v5_dot_m<true, false>(dlm, g, 0ull, m_tokens, x_rows, sub_tid, sk, tail_splits, a0, a1, a2, a3);
                            } else {
                                verify_v5_dot_m<false, false>(dlm, g, st->x_i8_va, m_tokens, x_rows, sub_tid, sk, tail_splits, a0, a1, a2, a3);
                            }
                        }
                        if (sk > 0u) {
                            const uint32_t slot = ((tail_splits == 4u) ? (sk - 1u) : p_id) * 64u + sub_tid;
                            smem.lm.s_red[0][slot] = a0;
                            if (m_tokens > 1u) smem.lm.s_red[1][slot] = a1;
                            if (m_tokens > 2u) smem.lm.s_red[2][slot] = a2;
                            if (m_tokens > 3u) smem.lm.s_red[3][slot] = a3;
                        }
                        __syncthreads();
                        if (sk == 0u && valid) {
                            const float rs = reinterpret_cast<G_CPTR(float)>(dlm->row_scale_va)[row];
                            int32_t s0 = a0 + smem.lm.s_red[0][p_id * 64u + sub_tid];
                            int32_t s1 = (m_tokens > 1u) ? (a1 + smem.lm.s_red[1][p_id * 64u + sub_tid]) : 0;
                            int32_t s2 = (m_tokens > 2u) ? (a2 + smem.lm.s_red[2][p_id * 64u + sub_tid]) : 0;
                            int32_t s3 = (m_tokens > 3u) ? (a3 + smem.lm.s_red[3][p_id * 64u + sub_tid]) : 0;
                            if (tail_splits == 4u) {
                                s0 += smem.lm.s_red[0][64u + sub_tid] + smem.lm.s_red[0][128u + sub_tid];
                                if (m_tokens > 1u) s1 += smem.lm.s_red[1][64u + sub_tid] + smem.lm.s_red[1][128u + sub_tid];
                                if (m_tokens > 2u) s2 += smem.lm.s_red[2][64u + sub_tid] + smem.lm.s_red[2][128u + sub_tid];
                                if (m_tokens > 3u) s3 += smem.lm.s_red[3][64u + sub_tid] + smem.lm.s_red[3][128u + sub_tid];
                            }
                            emit_lm_t(0u, row, s0, xs0, rs, bv0, bi0);
                            if (m_tokens > 1u) emit_lm_t(1u, row, s1, xs1, rs, bv1, bi1);
                            if (m_tokens > 2u) emit_lm_t(2u, row, s2, xs2, rs, bv2, bi2);
                            if (m_tokens > 3u) emit_lm_t(3u, row, s3, xs3, rs, bv3, bi3);
                        }
                    }
                }
            } else if (rot_out == 128u && (vocab_size & 127u) == 0u) {
                const uint32_t sub_id = tid >> 6;
                const uint32_t sub_tid = tid & 63u;
                const uint32_t pair_id = sub_id >> 1;
                const uint32_t pair_half = sub_id & 1u;
                const uint32_t row_off = dlm->row_off;
                const uint32_t t_w = wave >> 1;
                const uint32_t p_w = wave & 1u;
                G_PTR(float) logits_p = reinterpret_cast<G_PTR(float)>(st->verify_logits_va);
                float bvw = -1.0e30f;
                uint32_t biw = 0u;
                for (uint32_t g_base = cta * 4u; g_base < gr_lm; g_base += mega_ctas * 4u) {
                    const uint32_t g = g_base + sub_id;
                    const uint32_t row = g * 64u + sub_tid;
                    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
                    if (g < gr_lm && row < dlm->r_total && row < vocab_size) {
                        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        if (lds_ok) {
                            verify_v5_dot_m<true, false>(dlm, g, 0ull, m_tokens, x_rows, sub_tid, 0u, 1u, a0, a1, a2, a3);
                        } else {
                            verify_v5_dot_m<false, false>(dlm, g, st->x_i8_va, m_tokens, x_rows, sub_tid, 0u, 1u, a0, a1, a2, a3);
                        }
                        const float rs = reinterpret_cast<G_CPTR(float)>(dlm->row_scale_va)[row];
                        l0 = static_cast<float>(a0) * (rs * xs0);
                        if (m_tokens > 1u) l1 = static_cast<float>(a1) * (rs * xs1);
                        if (m_tokens > 2u) l2 = static_cast<float>(a2) * (rs * xs2);
                        if (m_tokens > 3u) l3 = static_cast<float>(a3) * (rs * xs3);
                    }
                    if (g < gr_lm) {
                        const uint32_t u_col = pair_half * 64u + sub_tid;
                        smem.lm.unrot[0][pair_id][u_col] = l0;
                        if (m_tokens > 1u) smem.lm.unrot[1][pair_id][u_col] = l1;
                        if (m_tokens > 2u) smem.lm.unrot[2][pair_id][u_col] = l2;
                        if (m_tokens > 3u) smem.lm.unrot[3][pair_id][u_col] = l3;
                    }
                    __syncthreads();
                    if (t_w < m_tokens && (g_base + p_w * 2u) < gr_lm) {
                        float a[4];
                        const float4 lv = *reinterpret_cast<const float4*>(&smem.lm.unrot[t_w][p_w][lane * 4u]);
                        a[0] = lv.x; a[1] = lv.y; a[2] = lv.z; a[3] = lv.w;
                        hix2_fwht128_wave32_regs(a, lane);
                        const uint32_t base_r = (g_base + p_w * 2u) * 64u + lane * 4u;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float u = a[i] * hix2_rademacher_sign(HIX2_SEED_ROW, row_off + base_r + static_cast<uint32_t>(i));
                            if (isnan(u)) u = -1.0e30f;
                            const uint32_t r = base_r + static_cast<uint32_t>(i);
                            if (need_full) {
                                if (softcap > 0.0f) u = tanhf(u / softcap) * softcap;
                                a[i] = u;
                            } else if (u > bvw || (u == bvw && r < biw)) {
                                bvw = u; biw = r;
                            }
                        }
                        if (need_full) {
                            *reinterpret_cast<G_PTR(float4)>(logits_p + static_cast<uint64_t>(t_w) * vocab_size + base_r) =
                                make_float4(a[0], a[1], a[2], a[3]);
                        }
                    }
                    if (g_base + mega_ctas * 4u < gr_lm) __syncthreads();
                }
                if (!need_full) {
                    if (t_w < m_tokens) {
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            const float ov = __shfl_xor(bvw, off, 32);
                            const uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(biw), off, 32));
                            if (ov > bvw || (ov == bvw && oi < biw)) { bvw = ov; biw = oi; }
                        }
                        if (lane == 0u) {
                            smem.lm.val[t_w][p_w] = bvw;
                            smem.lm.idx[t_w][p_w] = biw;
                        }
                    }
                    lm_lds_reduced = true;
                }
            } else {
                const uint32_t sub_id = tid >> 6;
                const uint32_t sub_tid = tid & 63u;
                G_PTR(float) logits_p = reinterpret_cast<G_PTR(float)>(st->verify_logits_va);
                for (uint32_t g = cta * 4u + sub_id; g < gr_lm; g += mega_ctas * 4u) {
                    const uint32_t row = g * 64u + sub_tid;
                    if (row < dlm->r_total && row < vocab_size) {
                        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        if (lds_ok) {
                            verify_v5_dot_m<true, false>(dlm, g, 0ull, m_tokens, x_rows, sub_tid, 0u, 1u, a0, a1, a2, a3);
                        } else {
                            verify_v5_dot_m<false, false>(dlm, g, st->x_i8_va, m_tokens, x_rows, sub_tid, 0u, 1u, a0, a1, a2, a3);
                        }
                        const float rs = reinterpret_cast<G_CPTR(float)>(dlm->row_scale_va)[row];
                        if (m_tokens > 0u) logits_p[row] = static_cast<float>(a0) * (rs * xs0);
                        if (m_tokens > 1u) logits_p[vocab_size + row] = static_cast<float>(a1) * (rs * xs1);
                        if (m_tokens > 2u) logits_p[2ull * vocab_size + row] = static_cast<float>(a2) * (rs * xs2);
                        if (m_tokens > 3u) logits_p[3ull * vocab_size + row] = static_cast<float>(a3) * (rs * xs3);
                    }
                }
                verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                // Unrot f32 logits[0..m_tokens-1] in place
                const uint32_t tiles = vocab_size >> 7;
                const uint32_t tot_wt = m_tokens * tiles;
                for (uint32_t wt = global_wave; wt < tot_wt; wt += total_waves) {
                    const uint32_t t = wt / tiles;
                    const uint32_t tile = wt - t * tiles;
                    const uint32_t tile_col = tile * 128u + lane * 4u;
                    const uint64_t off = static_cast<uint64_t>(t) * vocab_size + tile_col;
                    const float4 iv = *reinterpret_cast<G_CPTR(float4)>(logits_p + off);
                    float a[4] = { iv.x, iv.y, iv.z, iv.w };
                    hix2_fwht128_wave32_regs(a, lane);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] *= hix2_rademacher_sign(HIX2_SEED_ROW, dlm->row_off + tile_col + static_cast<uint32_t>(i));
                    *reinterpret_cast<G_PTR(float4)>(logits_p + off) = make_float4(a[0], a[1], a[2], a[3]);
                }
                verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
                const uint32_t g_stride = v_uniform_u32(mega_ctas * kVerifyThreads);
                if (!need_full) {
                    for (uint32_t row = cta * kVerifyThreads + tid; row < vocab_size; row += g_stride) {
                        {
                            float lg = logits_p[row];
                            if (isnan(lg)) lg = -1.0e30f;
                            if (lg > bv0 || (lg == bv0 && row < bi0)) { bv0 = lg; bi0 = row; }
                        }
                        if (m_tokens > 1u) {
                            float lg = logits_p[vocab_size + row];
                            if (isnan(lg)) lg = -1.0e30f;
                            if (lg > bv1 || (lg == bv1 && row < bi1)) { bv1 = lg; bi1 = row; }
                        }
                        if (m_tokens > 2u) {
                            float lg = logits_p[2ull * vocab_size + row];
                            if (isnan(lg)) lg = -1.0e30f;
                            if (lg > bv2 || (lg == bv2 && row < bi2)) { bv2 = lg; bi2 = row; }
                        }
                        if (m_tokens > 3u) {
                            float lg = logits_p[3ull * vocab_size + row];
                            if (isnan(lg)) lg = -1.0e30f;
                            if (lg > bv3 || (lg == bv3 && row < bi3)) { bv3 = lg; bi3 = row; }
                        }
                    }
                } else if (softcap > 0.0f) {
                    for (uint32_t idx = cta * kVerifyThreads + tid; idx < m_tokens * vocab_size; idx += g_stride) {
                        float lg = logits_p[idx];
                        if (isnan(lg)) lg = -1.0e30f;
                        logits_p[idx] = tanhf(lg / softcap) * softcap;
                    }
                }
            }

            if (!need_full) {
                if (!lm_lds_reduced) {
                    auto red_wave_t = [&](uint32_t t, float bv, uint32_t bi) __attribute__((always_inline)) {
                        if (t >= m_tokens) return;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            const float ov = __shfl_xor(bv, off, 32);
                            const uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bi), off, 32));
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) {
                            smem.lm.val[t][wave] = bv;
                            smem.lm.idx[t][wave] = bi;
                        }
                    };
                    red_wave_t(0u, bv0, bi0);
                    red_wave_t(1u, bv1, bi1);
                    red_wave_t(2u, bv2, bi2);
                    red_wave_t(3u, bv3, bi3);
                }
                __syncthreads();
                if (tid < m_tokens) {
                    G_CPTR(Hix2Qwen4VerifyState) st_arg = uniform_vst(v_uniform_u64(s_loop.state_va));
                    const uint32_t t = tid;
                    float c_val = smem.lm.val[t][0];
                    uint32_t c_idx = smem.lm.idx[t][0];
                    for (uint32_t w = 1u; w < kVerifyWaves; ++w) {
                        if (smem.lm.val[t][w] > c_val || (smem.lm.val[t][w] == c_val && smem.lm.idx[t][w] < c_idx)) {
                            c_val = smem.lm.val[t][w];
                            c_idx = smem.lm.idx[t][w];
                        }
                    }
                    reinterpret_cast<G_PTR(float)>(st_arg->argmax_val_va)[static_cast<uint64_t>(t) * mega_ctas + cta] = c_val;
                    reinterpret_cast<G_PTR(uint32_t)>(st_arg->argmax_idx_va)[static_cast<uint64_t>(t) * mega_ctas + cta] = c_idx;
                }
            }
            verify_grid_sync<true, false>(state_va, &s_loop.step_gen);
            verify_prof_mark(state_va, 15u, cta, tid, &s_loop.prof_clk);
        }

        if (__builtin_expect(hix2_mega_sync_aborted(s_loop.step_gen), 0)) {
            if (v_uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
                G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(v_uniform_u64(s_loop.state_va));
                G_PTR(Hix2Qwen4VerifyStepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4VerifyStepPacket)>(st->step_pkt_va);
                pkt->status = HIX2_QWEN4_STEP_STATUS_ABORT;
                pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                __hip_atomic_store(&pkt->done_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            break;
        }

        // Reduce per-CTA argmax -> pkt->preds[0..m-1] and notify host!
        if (v_uniform_u32(s_loop.cta) == 0u) {
            G_CPTR(Hix2Qwen4VerifyState) st = uniform_vst(v_uniform_u64(s_loop.state_va));
            G_PTR(Hix2Qwen4VerifyStepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4VerifyStepPacket)>(st->step_pkt_va);
            const uint32_t tid = v_phase_u32(static_cast<uint32_t>(threadIdx.x));
            if (v_uniform_u32(s_loop.need_full_logits) == 0u && tid < v_uniform_u32(s_loop.m_tokens)) {
                const uint32_t t = tid;
                const uint32_t mc = v_uniform_u32(st->mega_ctas);
                G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va) + static_cast<uint64_t>(t) * mc;
                G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va) + static_cast<uint64_t>(t) * mc;
                float g_val = hix2_load_f32_glc(&av[0]);
                uint32_t g_idx = hix2_load_u32_glc(&ai[0]);
                for (uint32_t c = 1u; c < mc; ++c) {
                    const float cv = hix2_load_f32_glc(&av[c]);
                    const uint32_t ci = hix2_load_u32_glc(&ai[c]);
                    if (cv > g_val || (cv == g_val && ci < g_idx)) { g_val = cv; g_idx = ci; }
                }
                pkt->preds[t] = g_idx;
            }
            __syncthreads();
            if (tid == 0u) {
                pkt->status = HIX2_QWEN4_STEP_STATUS_OK;
                pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                __hip_atomic_store(&pkt->done_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        __syncthreads();
        if (v_uniform_u32(s_loop.cmd) == HIX2_QWEN4_VERIFY_CMD_RUN_ONCE) break;
    }

#undef V_PHASE_WAVES
#undef V_PHASE_CTA_TID
}

}  // namespace

extern "C" __global__ __launch_bounds__(kVerifyThreads)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
__attribute__((amdgpu_waves_per_eu(12, 16)))
#else
__attribute__((amdgpu_waves_per_eu(8, 16)))
#endif
void hix2_qwen4_verify_megakernel(Hix2Qwen4VerifyLaunchArgs launch_args) {
    qwen4_verify_megakernel_impl(launch_args);
}
