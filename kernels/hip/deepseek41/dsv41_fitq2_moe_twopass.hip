// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Hot-expert two-pass FITQ 2.0 MoE prefill kernels for DeepSeek-V4.1:
//   1. hix2_ds41_fitq2_moe_partition_hot:
//      Scans sorted BM=64 cta_info[], picks up to max_hot_slots hottest
//      eligible packed FITQ 2.0 experts with M_e >= min_hot_tokens, and
//      partitions CTAs into disjoint hot_cta_info[] (pad = slot_idx) and
//      cold_cta_info[] arrays with zero D2H sync.
//   2. hix2_ds41_fitq2_moe_{fq0p5..fq1p5,v4_lo,v4_hi}_decode_hot_to_i8:
//      Decodes rows [r0..r0+ns, K] of each selected hot expert once into
//      contiguous signed int8[slot][ns, K] (pre-XORed for fq5/fq5p5/fq6).
//   3. hix2_ds41_fitq2_moe_i8_gemm_a8_bm64_bn128:
//      Pure signed int8 x int8 64x128 GEMM over decoded hot-expert slots
//      reading sorted_ids_va / hot_cta_info_va / per-expert shift_c & unit.

#include "hix2_kir_fitq2.h"

struct Hix2Ds41Fitq2MoePartitionArgs {
    uint64_t descs_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t hot_cta_info_va;
    uint64_t hot_num_ctas_va;
    uint64_t cold_cta_info_va;
    uint64_t cold_num_ctas_va;
    uint64_t hot_slot_eids_va;
    uint64_t num_hot_va;
    uint32_t expert_mod;
    uint32_t max_hot_slots;
    uint32_t min_hot_tokens;
    uint32_t eligible_mask;
};
static_assert(sizeof(Hix2Ds41Fitq2MoePartitionArgs) == 88, "Hix2Ds41Fitq2MoePartitionArgs size");

struct Hix2Ds41Fitq2MoeDecodeHotArgs {
    uint64_t descs_va;
    uint64_t hot_slot_eids_va;
    uint64_t num_hot_va;
    uint64_t w_i8_base_va;
    uint64_t slot_bytes;
    uint32_t r0;
    uint32_t ns;
    uint32_t n_kt;
    uint32_t expert_mod;
};
static_assert(sizeof(Hix2Ds41Fitq2MoeDecodeHotArgs) == 56, "Hix2Ds41Fitq2MoeDecodeHotArgs size");

struct Hix2Ds41Fitq2MoeI8GemmArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t x_sum_va;
    uint64_t sorted_ids_va;
    uint64_t hot_cta_info_va;
    uint64_t hot_num_ctas_va;
    uint64_t descs_va;
    uint64_t w_i8_base_va;
    uint64_t slot_bytes;
    uint64_t out_va;
    uint32_t x_src_div;
    uint32_t expert_mod;
    uint32_t r0;
    uint32_t ns;
    uint32_t K;
    uint32_t out_stride;
    uint32_t out_f32;
    uint32_t _pad;
};
static_assert(sizeof(Hix2Ds41Fitq2MoeI8GemmArgs) == 112, "Hix2Ds41Fitq2MoeI8GemmArgs size");

namespace hix2_kir {

inline constexpr int kDs41MoeTwopassMinBlocks = kTargetArch.has_wmma_i8 ? 1 : 2;
inline constexpr uint32_t kDs41MoeTwopassMaxExperts = 512u;

__device__ __forceinline__ float fitq2_moe_shift_c_for_code(uint32_t code) {
    switch (code) {
        case HIX2_FITQ_CODE_FQ0P5:  return -384.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ0P75: return -256.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ1:    return -1920.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ1P25: return -3840.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ1P5:  return -3840.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ1P75: return -3840.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ2:    return -5760.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ2P5:  return -5760.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ3:    return -4864.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ3P5:  return -5376.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ4:    return -7296.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ4P5:  return -7296.0f / 256.0f;
        case HIX2_FITQ_CODE_FQ5:    return (32768.0f - 29312.0f) / 256.0f;
        case HIX2_FITQ_CODE_FQ5P5:  return (32768.0f - 24960.0f) / 256.0f;
        case HIX2_FITQ_CODE_FQ6:    return (32768.0f - 30720.0f) / 256.0f;
        default:                    return 0.0f;
    }
}

template <uint32_t CodeId>
__device__ __forceinline__ void ds41_fitq2_moe_decode_hot_impl(const Hix2Ds41Fitq2MoeDecodeHotArgs& args) {
    const uint32_t slot = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_hot = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_hot_va));
    if (slot >= num_hot) return;

    const uint32_t eid = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(args.hot_slot_eids_va)[slot]);
    if (args.expert_mod == 0u || eid >= args.expert_mod) return;

    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.descs_va) + eid;
    const uint32_t code = hix2_readfirst_u32(desc->code);
    if (!fitq2_matches_code<CodeId>(code)) return;

    const uint32_t ns = hix2_readfirst_u32(args.ns);
    const uint32_t n_kt = hix2_readfirst_u32(args.n_kt);
    if (ns == 0u || n_kt == 0u) return;

    const uint32_t r0 = hix2_readfirst_u32(args.r0);
    const uint32_t n_rt_total = desc->r_total >> 4;
    const uint32_t rt0 = r0 >> 4;
    const uint32_t n_rt_chunk = (ns + 15u) >> 4;
    const uint32_t total_tiles = n_rt_chunk * n_kt;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tile_idx = static_cast<uint32_t>(blockIdx.x) * 16u + (tid >> 4);
    if (tile_idx >= total_tiles) return;

    // Vary kt fastest so 16 half-waves write contiguous 256-byte row segments.
    const uint32_t rt_loc = tile_idx / n_kt;
    const uint32_t kt = tile_idx - rt_loc * n_kt;
    const uint32_t tile_r = rt0 + rt_loc;
    if (tile_r >= n_rt_total) return;

    const uint32_t r = tid & 15u;
    const uint32_t half_base = tid & 16u;
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);

    G_CPTR(uint32_t) qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->qdata_va);
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_words = k_cols >> 2;

    uint32_t q[4];
    if constexpr (fitq2_is_v4_template<CodeId>()) {
        fitq2_decode_tile_row_v4<CodeId, false, false, true>(
            qdata_u32, tile_r, n_rt_total, kt, r, half_base, plan, dyn, 0u, q);
    } else {
        fitq2_decode_tile_row<CodeId, false, false>(
            qdata_u32, tile_r, n_rt_total, kt, k_cols, r, half_base, plan, q);
    }

    const uint32_t out_row = rt_loc * 16u + r;
    if (out_row < ns) {
        const uint64_t slot_va = args.w_i8_base_va + static_cast<uint64_t>(slot) * args.slot_bytes;
        G_PTR(uint4) out_p = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint32_t)>(slot_va) +
            static_cast<uint64_t>(out_row) * k_words +
            static_cast<uint64_t>(kt) * 4u);
        *out_p = make_uint4(q[0], q[1], q[2], q[3]);
    }
}

template <bool HasWmma>
__device__ __forceinline__ void ds41_fitq2_moe_i8_gemm_bm64_bn128_impl(const Hix2Ds41Fitq2MoeI8GemmArgs& args) {
    const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.hot_num_ctas_va));
    if (static_cast<uint32_t>(blockIdx.x) >= n_ctas) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.hot_cta_info_va)[blockIdx.x];
    const uint32_t eid = (args.expert_mod > 0u) ? (static_cast<uint32_t>(ci.eid) % args.expert_mod) : 0u;
    const uint32_t start = static_cast<uint32_t>(ci.start);
    const uint32_t raw_count = static_cast<uint32_t>(ci.count);
    const uint32_t count = (raw_count > 64u) ? 64u : raw_count;
    const uint32_t slot = static_cast<uint32_t>(ci.pad);
    const uint32_t rt = static_cast<uint32_t>(blockIdx.y);
    const uint32_t ns = args.ns;
    if (count == 0u || rt * 128u >= ns) return;

    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.descs_va) + eid;
    const uint32_t code = hix2_readfirst_u32(desc->code);
    const float shift_c = fitq2_moe_shift_c_for_code(code);
    const float unit = __builtin_bit_cast(float, desc->pad[0]);
    const uint32_t r0 = args.r0;
    const uint32_t out_stride = args.out_stride;
    const uint32_t max_col = ((out_stride > r0) && ((out_stride - r0) < ns)) ? (out_stride - r0) : ((out_stride > r0) ? ns : 0u);
    if (max_col == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = args.K;
    const uint32_t k_words = k_cols >> 2;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t out_f32 = args.out_f32;

    G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    G_CPTR(uint32_t) wi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.w_i8_base_va + static_cast<uint64_t>(slot) * args.slot_bytes);
    G_CPTR(float) xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(int32_t) xsum_base = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va);
    G_CPTR(float) eff_sc_ptr = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va) + r0;

    __shared__ uint32_t out_pid_lds[64];
    __shared__ uint32_t src_row_lds[64];
    if (tid < 64u) {
        if (tid < count) {
            const uint32_t pid = reinterpret_cast<G_CPTR(uint32_t)>(args.sorted_ids_va)[start + tid];
            out_pid_lds[tid] = pid;
            src_row_lds[tid] = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
        } else {
            out_pid_lds[tid] = 0u;
            src_row_lds[tid] = 0u;
        }
    }
    __syncthreads();

    if constexpr (HasWmma) {
    using MoeI32x4 = int __attribute__((ext_vector_type(4)));
    using MoeI32x8 = int __attribute__((ext_vector_type(8)));
    __shared__ __attribute__((aligned(16))) struct {
        uint32_t x[2][64][16];
        uint32_t w[2][128][16];
    } smem;
    __shared__ float2 sh_xmeta[64];

    const uint32_t wm = wave >> 2;
    const uint32_t wn = wave & 3u;
    const uint32_t l16 = lane & 15u;
    const uint32_t sw_l16 = l16 & 3u;
    const uint32_t m0_w = wm * 32u + l16;
    const uint32_t m1_w = m0_w + 16u;
    const uint32_t n0_w = wn * 32u + l16;
    const uint32_t n1_w = n0_w + 16u;

    const uint32_t a_m = tid >> 2;
    const uint32_t a_k = tid & 3u;
    const uint32_t a_sw_off = (a_k ^ (a_m & 3u)) << 2;
    const bool a_m_ok = (a_m < count);
    const uint32_t a_sr = a_m_ok ? src_row_lds[a_m] : 0u;

    const uint32_t w_rr = tid >> 1;
    const uint32_t w_kt0 = tid & 1u;
    const uint32_t w_row = rt * 128u + w_rr;
    const bool w_row_ok = (w_row < ns);

    float facc00[8] = {};
    float facc01[8] = {};
    float facc10[8] = {};
    float facc11[8] = {};

    auto stage_load_rdna3 = [&](uint32_t st, uint32_t kt_base, uint32_t n_kt) __attribute__((always_inline)) {
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (a_m_ok && a_k < n_kt) {
            xv = *reinterpret_cast<G_CPTR(uint4)>(
                xi_base + static_cast<uint64_t>(a_sr) * k_words + static_cast<uint64_t>(kt_base + a_k) * 4u);
        }
        uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
        if (w_row_ok) {
            if (w_kt0 < n_kt) {
                wv0 = *reinterpret_cast<G_CPTR(uint4)>(
                    wi_base + static_cast<uint64_t>(w_row) * k_words + static_cast<uint64_t>(kt_base + w_kt0) * 4u);
            }
            if ((w_kt0 + 2u) < n_kt) {
                wv1 = *reinterpret_cast<G_CPTR(uint4)>(
                    wi_base + static_cast<uint64_t>(w_row) * k_words + static_cast<uint64_t>(kt_base + w_kt0 + 2u) * 4u);
            }
        }
        *reinterpret_cast<uint4*>(&smem.x[st][a_m][a_sw_off]) = xv;
        const uint32_t w_sw0 = (w_kt0 ^ (w_rr & 3u)) << 2;
        const uint32_t w_sw1 = ((w_kt0 + 2u) ^ (w_rr & 3u)) << 2;
        *reinterpret_cast<uint4*>(&smem.w[st][w_rr][w_sw0]) = wv0;
        *reinterpret_cast<uint4*>(&smem.w[st][w_rr][w_sw1]) = wv1;
    };

    for (uint32_t kb = 0u; kb < k_blk; ++kb) {
        MoeI32x8 acc[2][2] = {};
        const uint32_t kt_b = kb * 8u;
        const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;
        if (tid < 64u) {
            if (tid < count) {
                const uint64_t blk_off = static_cast<uint64_t>(src_row_lds[tid]) * k_blk + kb;
                sh_xmeta[tid] = make_float2(unit * xsc_base[blk_off], shift_c * static_cast<float>(xsum_base[blk_off]));
            } else {
                sh_xmeta[tid] = make_float2(0.0f, 0.0f);
            }
        }
        const uint32_t n_kt0 = ((kt_e - kt_b) < 4u) ? (kt_e - kt_b) : 4u;
        if (n_kt0 > 0u) {
            stage_load_rdna3(0u, kt_b, n_kt0);
            __syncthreads();
        }
        #pragma unroll 1
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t kt_base = kt_b + kh * 4u;
            if (kt_base >= kt_e) break;
            const uint32_t n_kt = ((kt_e - kt_base) < 4u) ? (kt_e - kt_base) : 4u;
            const uint32_t next_base = kt_base + 4u;
            const bool has_next = (kh == 0u && next_base < kt_e);
            if (has_next) {
                stage_load_rdna3(1u, next_base, ((kt_e - next_base) < 4u) ? (kt_e - next_base) : 4u);
            }
            {
                KirSetPrioScope<1> prio_wmma;
                #pragma nounroll
                for (uint32_t ks = 0u; ks < n_kt; ++ks) {
                    const uint32_t k_off = (ks ^ sw_l16) << 2;
                    const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.x[kh][m0_w][k_off]);
                    const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.x[kh][m1_w][k_off]);
                    const uint4 wv0 = *reinterpret_cast<const uint4*>(&smem.w[kh][n0_w][k_off]);
                    const uint4 wv1 = *reinterpret_cast<const uint4*>(&smem.w[kh][n1_w][k_off]);
                    const MoeI32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
                    const MoeI32x4 a1 = {static_cast<int>(av1.x), static_cast<int>(av1.y), static_cast<int>(av1.z), static_cast<int>(av1.w)};
                    const MoeI32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
                    const MoeI32x4 b1 = {static_cast<int>(wv1.x), static_cast<int>(wv1.y), static_cast<int>(wv1.z), static_cast<int>(wv1.w)};
                    kir_sched_group<kir_sched_mask::kDsRead, 4, 1>();
                    acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, acc[0][0], false);
                    acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, acc[0][1], false);
                    acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, acc[1][0], false);
                    acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, acc[1][1], false);
                    kir_sched_group<kir_mma_sched_mask(), 4, 1>();
                }
            }
            if (has_next) __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row_off_l = (static_cast<uint32_t>(i) << 1) | (lane >> 4);
            const float2 xm0 = sh_xmeta[wm * 32u + row_off_l];
            const float2 xm1 = sh_xmeta[wm * 32u + 16u + row_off_l];
            facc00[i] += (static_cast<float>(acc[0][0][i]) + xm0.y) * xm0.x;
            facc01[i] += (static_cast<float>(acc[0][1][i]) + xm0.y) * xm0.x;
            facc10[i] += (static_cast<float>(acc[1][0][i]) + xm1.y) * xm1.x;
            facc11[i] += (static_cast<float>(acc[1][1][i]) + xm1.y) * xm1.x;
        }
        if (kb + 1u < k_blk) __syncthreads();
    }

    const uint32_t wmma_col_l = lane & 15u;
    uint32_t col_sub[2];
    bool store_sub[2];
    float es_sub[2];
    #pragma unroll
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        col_sub[sub] = rt * 128u + (wn * 2u + sub) * 16u + wmma_col_l;
        store_sub[sub] = (col_sub[sub] < max_col);
        es_sub[sub] = store_sub[sub] ? eff_sc_ptr[col_sub[sub]] : 1.0f;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t row_l = (static_cast<uint32_t>(i) << 1) | (lane >> 4);
        const uint32_t m_loc0 = wm * 32u + row_l;
        if (m_loc0 < count) {
            const uint64_t row_off0 = static_cast<uint64_t>(out_pid_lds[m_loc0]) * out_stride + r0;
            if (store_sub[0]) fitq_store_elem(args.out_va, row_off0 + col_sub[0], out_f32, facc00[i] * es_sub[0]);
            if (store_sub[1]) fitq_store_elem(args.out_va, row_off0 + col_sub[1], out_f32, facc01[i] * es_sub[1]);
        }
        const uint32_t m_loc1 = m_loc0 + 16u;
        if (m_loc1 < count) {
            const uint64_t row_off1 = static_cast<uint64_t>(out_pid_lds[m_loc1]) * out_stride + r0;
            if (store_sub[0]) fitq_store_elem(args.out_va, row_off1 + col_sub[0], out_f32, facc10[i] * es_sub[0]);
            if (store_sub[1]) fitq_store_elem(args.out_va, row_off1 + col_sub[1], out_f32, facc11[i] * es_sub[1]);
        }
    }
    } else {
    __shared__ __attribute__((aligned(16))) struct {
        uint32_t s_a[64][36];
        uint32_t lds_w[32][132];
    } smem_bn128;
    __shared__ float sh_xsc[64];
    __shared__ int32_t sh_xsum[64];

    const uint32_t x_tm = tid >> 2;
    const uint32_t x_kw4 = (tid & 3u) * 4u;
    const uint32_t x_sr = (x_tm < count) ? src_row_lds[x_tm] : 0u;
    const uint32_t p8_rr0 = tid >> 2;
    const uint32_t p8_kw4 = (tid & 3u) * 4u;
    const uint32_t m_base_wave = wave * 8u;
    const uint32_t a_m_lane4 = m_base_wave + (lane & 3u);
    const uint32_t c_col_base = lane * 4u;

    float facc[8][4] = {};
    for (uint32_t kb = 0u; kb < k_blk; ++kb) {
        if (tid < 64u) {
            if (tid < count) {
                const uint64_t blk_off = static_cast<uint64_t>(src_row_lds[tid]) * k_blk + kb;
                sh_xsc[tid] = xsc_base[blk_off];
                sh_xsum[tid] = xsum_base[blk_off];
            } else {
                sh_xsc[tid] = 0.0f;
                sh_xsum[tid] = 0;
            }
        }
        const uint32_t kt_b = kb * 8u;
        const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;
        const uint32_t n_k4_kb = kt_e - kt_b; // each K-tile is 16 int8 = 4 uint32 words

        #pragma unroll 1
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t kt_base = kt_b + kh * 4u;
            if (kt_base >= kt_e) break;
            const uint32_t n_kt_kh = ((kt_e - kt_base) < 4u) ? (kt_e - kt_base) : 4u;
            const uint32_t n_kw_kh = n_kt_kh * 4u;
            const uint32_t kw_off = kh * 16u;

            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (x_tm < count && x_kw4 < n_kw_kh) {
                xv = *reinterpret_cast<G_CPTR(uint4)>(
                    xi_base + static_cast<uint64_t>(x_sr) * k_words +
                    static_cast<uint64_t>(kt_base) * 4u + x_kw4);
            }
            uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t r0_w = rt * 128u + p8_rr0;
            const uint32_t r1_w = r0_w + 64u;
            if (p8_kw4 < n_kw_kh) {
                if (r0_w < ns) {
                    wv0 = *reinterpret_cast<G_CPTR(uint4)>(
                        wi_base + static_cast<uint64_t>(r0_w) * k_words +
                        static_cast<uint64_t>(kt_base) * 4u + p8_kw4);
                }
                if (r1_w < ns) {
                    wv1 = *reinterpret_cast<G_CPTR(uint4)>(
                        wi_base + static_cast<uint64_t>(r1_w) * k_words +
                        static_cast<uint64_t>(kt_base) * 4u + p8_kw4);
                }
            }
            *reinterpret_cast<uint4*>(&smem_bn128.s_a[x_tm][kw_off + x_kw4]) = xv;
            smem_bn128.lds_w[kw_off + p8_kw4 + 0u][p8_rr0] = wv0.x;
            smem_bn128.lds_w[kw_off + p8_kw4 + 1u][p8_rr0] = wv0.y;
            smem_bn128.lds_w[kw_off + p8_kw4 + 2u][p8_rr0] = wv0.z;
            smem_bn128.lds_w[kw_off + p8_kw4 + 3u][p8_rr0] = wv0.w;
            smem_bn128.lds_w[kw_off + p8_kw4 + 0u][p8_rr0 + 64u] = wv1.x;
            smem_bn128.lds_w[kw_off + p8_kw4 + 1u][p8_rr0 + 64u] = wv1.y;
            smem_bn128.lds_w[kw_off + p8_kw4 + 2u][p8_rr0 + 64u] = wv1.z;
            smem_bn128.lds_w[kw_off + p8_kw4 + 3u][p8_rr0 + 64u] = wv1.w;
        }
        __syncthreads();

        auto run_sdot_half = [&](auto mi_half_tag) __attribute__((always_inline)) {
            constexpr uint32_t MI_H = decltype(mi_half_tag)::value;
            constexpr uint32_t m_half_off = MI_H * 4u;
            if (m_base_wave + m_half_off >= count) return;
            int32_t acc[4][4] = {};
            #pragma unroll 1
            for (uint32_t k4 = 0u; k4 < n_k4_kb; ++k4) {
                fitq2_sdot_4x4_k4(
                    smem_bn128.lds_w, smem_bn128.s_a,
                    k4 * 4u, m_half_off, a_m_lane4, c_col_base, acc);
            }
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                const uint32_t m_loc = m_base_wave + m_half_off + mi;
                const float us = unit * sh_xsc[m_loc];
                const float sc_corr = shift_c * static_cast<float>(sh_xsum[m_loc]);
                #pragma unroll
                for (uint32_t ci = 0u; ci < 4u; ++ci) {
                    facc[m_half_off + mi][ci] += (static_cast<float>(acc[mi][ci]) + sc_corr) * us;
                }
            }
        };
        struct MiTag0 { enum : uint32_t { value = 0u }; };
        struct MiTag1 { enum : uint32_t { value = 1u }; };
        run_sdot_half(MiTag0{});
        __builtin_amdgcn_sched_barrier(0);
        run_sdot_half(MiTag1{});
        if (kb + 1u < k_blk) __syncthreads();
    }

    const uint32_t col_base = rt * 128u + lane * 4u;
    float es_c[4];
    bool store_c[4];
    #pragma unroll
    for (uint32_t ci = 0u; ci < 4u; ++ci) {
        const uint32_t col = col_base + ci;
        store_c[ci] = (col < max_col);
        es_c[ci] = store_c[ci] ? eff_sc_ptr[col] : 1.0f;
    }
    #pragma unroll
    for (uint32_t mi = 0u; mi < 8u; ++mi) {
        const uint32_t m_loc = m_base_wave + mi;
        if (m_loc < count) {
            const uint64_t row_off = static_cast<uint64_t>(out_pid_lds[m_loc]) * out_stride + r0;
            #pragma unroll
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                if (store_c[ci]) {
                    fitq_store_elem(args.out_va, row_off + col_base + ci, out_f32, facc[mi][ci] * es_c[ci]);
                }
            }
        }
    }
    }
}

} // namespace hix2_kir

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_ds41_fitq2_moe_partition_hot(Hix2Ds41Fitq2MoePartitionArgs args) {
    __shared__ uint32_t s_cnt[hix2_kir::kDs41MoeTwopassMaxExperts];
    __shared__ int32_t s_picked[hix2_kir::kDs41MoeTwopassMaxExperts];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t emod = args.expert_mod;
    for (uint32_t e = tid; e < hix2_kir::kDs41MoeTwopassMaxExperts; e += 256u) {
        s_cnt[e] = 0u;
        s_picked[e] = -1;
    }
    __syncthreads();

    if (tid != 0u) return;

    G_PTR(uint32_t) hot_n_ptr = reinterpret_cast<G_PTR(uint32_t)>(args.hot_num_ctas_va);
    G_PTR(uint32_t) cold_n_ptr = reinterpret_cast<G_PTR(uint32_t)>(args.cold_num_ctas_va);
    G_PTR(uint32_t) num_hot_ptr = reinterpret_cast<G_PTR(uint32_t)>(args.num_hot_va);
    G_CPTR(Hix2MoeCtaInfo) src_ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va);
    G_PTR(Hix2MoeCtaInfo) hot_ci = reinterpret_cast<G_PTR(Hix2MoeCtaInfo)>(args.hot_cta_info_va);
    G_PTR(Hix2MoeCtaInfo) cold_ci = reinterpret_cast<G_PTR(Hix2MoeCtaInfo)>(args.cold_cta_info_va);
    G_PTR(uint32_t) slot_eids = reinterpret_cast<G_PTR(uint32_t)>(args.hot_slot_eids_va);
    G_CPTR(Hix2FitqDesc) descs = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.descs_va);

    const uint32_t n_ctas = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va);
    if (emod == 0u || emod > hix2_kir::kDs41MoeTwopassMaxExperts || args.max_hot_slots == 0u || args.eligible_mask == 0u) {
        for (uint32_t i = 0u; i < n_ctas; ++i) cold_ci[i] = src_ci[i];
        hot_n_ptr[0] = 0u;
        cold_n_ptr[0] = n_ctas;
        num_hot_ptr[0] = 0u;
        return;
    }

    for (uint32_t i = 0u; i < n_ctas; ++i) {
        const Hix2MoeCtaInfo ci = src_ci[i];
        const uint32_t eid = static_cast<uint32_t>(ci.eid) % emod;
        const uint32_t cnt = (static_cast<uint32_t>(ci.count) > 64u) ? 64u : static_cast<uint32_t>(ci.count);
        if (cnt == 0u) continue;
        const uint32_t code = descs[eid].code;
        if (code < 32u && ((args.eligible_mask & (1u << code)) != 0u)) {
            s_cnt[eid] += cnt;
        }
    }

    uint32_t num_hot = 0u;
    const uint32_t max_slots = (args.max_hot_slots < emod) ? args.max_hot_slots : emod;
    for (uint32_t s = 0u; s < max_slots; ++s) {
        uint32_t best_cnt = 0u;
        int32_t best_e = -1;
        for (uint32_t e = 0u; e < emod; ++e) {
            if (s_picked[e] >= 0) continue;
            const uint32_t c = s_cnt[e];
            if (c >= args.min_hot_tokens && c > best_cnt) {
                best_cnt = c;
                best_e = static_cast<int32_t>(e);
            }
        }
        if (best_e < 0) break;
        s_picked[best_e] = static_cast<int32_t>(num_hot);
        slot_eids[num_hot] = static_cast<uint32_t>(best_e);
        num_hot += 1u;
    }

    uint32_t hot_n = 0u;
    uint32_t cold_n = 0u;
    for (uint32_t i = 0u; i < n_ctas; ++i) {
        const Hix2MoeCtaInfo ci = src_ci[i];
        const uint32_t eid = static_cast<uint32_t>(ci.eid) % emod;
        const int32_t slot = s_picked[eid];
        if (slot >= 0) {
            Hix2MoeCtaInfo h = ci;
            h.pad = slot;
            hot_ci[hot_n++] = h;
        } else {
            cold_ci[cold_n++] = ci;
        }
    }

    hot_n_ptr[0] = hot_n;
    cold_n_ptr[0] = cold_n;
    num_hot_ptr[0] = num_hot;
}

#define HIX2_DS41_MOE_DECODE_HOT(NAME, CODE_ID) \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_ds41_fitq2_moe_##NAME##_decode_hot_to_i8(Hix2Ds41Fitq2MoeDecodeHotArgs args) { \
    hix2_kir::ds41_fitq2_moe_decode_hot_impl<CODE_ID>(args); \
}

HIX2_DS41_MOE_DECODE_HOT(fq0p5, HIX2_FITQ_CODE_FQ0P5)
HIX2_DS41_MOE_DECODE_HOT(fq0p75, HIX2_FITQ_CODE_FQ0P75)
HIX2_DS41_MOE_DECODE_HOT(fq1, HIX2_FITQ_CODE_FQ1)
HIX2_DS41_MOE_DECODE_HOT(fq1p25, HIX2_FITQ_CODE_FQ1P25)
HIX2_DS41_MOE_DECODE_HOT(fq1p5, HIX2_FITQ_CODE_FQ1P5)
HIX2_DS41_MOE_DECODE_HOT(v4_lo, hix2_kir::kFitq2V4LoId)
HIX2_DS41_MOE_DECODE_HOT(v4_hi, hix2_kir::kFitq2V4HiId)

extern "C" __global__ __launch_bounds__(256, hix2_kir::kDs41MoeTwopassMinBlocks)
void hix2_ds41_fitq2_moe_i8_gemm_a8_bm64_bn128(Hix2Ds41Fitq2MoeI8GemmArgs args) {
    hix2_kir::ds41_fitq2_moe_i8_gemm_bm64_bn128_impl<hix2_kir::kTargetArch.has_wmma_i8>(args);
}
