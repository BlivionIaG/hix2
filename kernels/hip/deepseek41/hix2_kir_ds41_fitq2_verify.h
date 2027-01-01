#pragma once
// SPDX-License-Identifier: Apache-2.0
// Four- and eight-row verifiers for packed DS4.1 dense and shared FFN projections.
#include "../../../abi/common/hix2_quant_abi.h"
#include "../quant/hix2_kir_fitq2.h"
#include "../common/hix2_kir_mall.h"

namespace hix2_kir {

// Reconstruct a uniform read-only AMDGPU constant-space pointer (s_load_* via K$).
// Caller guarantees `addr` is uniform across all 32 lanes of the Wave32 and read-only.
template <typename T>
__device__ __forceinline__ const T __attribute__((address_space(4)))* ds41_uniform_cptr(uint64_t addr) {
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32)));
    return reinterpret_cast<const T __attribute__((address_space(4)))*>(
        (static_cast<uint64_t>(hi) << 32) | lo);
}

// Load a 16-byte activation tile through AMDGPU scalar cache (s_load_dwordx4 / s_load_b128).
// Caller guarantees `base + idx` is uniform across all 32 lanes of the Wave32 and read-only.
__device__ __forceinline__ uint4 ds41_sload_u4(
    const uint4 __attribute__((address_space(4)))* base, uint64_t idx) {
    return *ds41_uniform_cptr<uint4>(reinterpret_cast<uint64_t>(base + idx));
}

// The one-token CTA-SK4 kernel accumulates blocks 0,4,8,... into
// partial 0, then reduces partials 0 through 3 from left to right.
// The original tiled kernels use a single partial in ascending K order.
template <bool split4>
struct Ds41VerifySum {
    float partial[split4 ? 4 : 1] = {};

    __device__ __forceinline__ void add(uint32_t i, float x) {
        partial[split4 ? (i & 3u) : 0u] += x;
    }

    __device__ __forceinline__ float finish() const {
        if constexpr (split4)
            return ((partial[0] + partial[1]) + partial[2]) + partial[3];
        return partial[0];
    }
};

// Each Wave32 decodes one 128-element K block for the same 32 output
// channels. Reuse every unpacked weight for up to eight input rows. Exchange
// integer dot products in LDS, then assign a row per wave for the ordered
// accumulation. Never add split floating-point partials in a different order.
template <uint32_t CodeId, uint32_t rows = 4, uint32_t max_rows = 8, bool split4 = false>
__device__ __forceinline__ void ds41_verify_tile(const Hix2FitqGemvA8Args& args) {
    static_assert(rows == 4 || rows == 8, "one Wave32 per row");
    constexpr uint32_t blocks = 8;
    constexpr uint32_t channels = 32;
    __shared__ int32_t dots[rows][blocks][channels];
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * channels + lane;
    G_CPTR(Hix2FitqDesc) d = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    const uint32_t k = d->k_cols;
    const uint32_t n = d->r_total;
    const uint32_t first_row = blockIdx.y * rows;
    if (args.m_tokens == 0u || args.m_tokens > max_rows || first_row >= args.m_tokens || args.router_ids_va || d->code != CodeId ||
        (k & 127u) || (n & 31u) || blockIdx.x >= n / channels || args.out_stride < n) return;

    const uint32_t row = first_row + wave;
    const uint32_t loads = args.m_tokens - first_row;
    const uint32_t nk = k / 128u;
    const uint32_t tiles = k / 16u;
    const uint32_t r = lane & 15u;
    const uint32_t half = lane & 16u;
    const uint32_t tile = col / 16u;
    const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half);
    const float unit = fitq2_desc_unit<CodeId>(d);
    G_CPTR(uint32_t) weights = reinterpret_cast<G_CPTR(uint32_t)>(d->qdata_va);
    const uint4 __attribute__((address_space(4)))* x =
        reinterpret_cast<const uint4 __attribute__((address_space(4)))*>(args.x_i8_va);
    G_CPTR(float) scales = reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + (row < args.m_tokens ? row : 0u) * nk;
    G_CPTR(int32_t) sums = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va) + (row < args.m_tokens ? row : 0u) * nk;

    Ds41VerifySum<split4> acc;
    for (uint32_t start = 0; start < nk; start += blocks) {
        const uint32_t count = nk - start < blocks ? nk - start : blocks;
        if (start) __syncthreads();
        #pragma unroll 1
        for (uint32_t b = 0; b < blocks; b += rows) {
            const uint32_t slot = wave + b;
            if (slot >= count) continue;
            const uint32_t begin = (start + slot) * 8u;
            int32_t dot[rows] = {};
            #pragma unroll 1
            for (uint32_t off = 0; off < 8u; ++off) {
                uint4 activations[rows];
                #pragma unroll
                for (uint32_t m = 0; m < rows; ++m) {
                    const uint32_t src = first_row + (m < loads ? m : 0u);
                    activations[m] = ds41_sload_u4(x, static_cast<uint64_t>(src) * tiles + begin + off);
                }
                __builtin_amdgcn_sched_barrier(0);
                uint32_t q[4];
                fitq2_decode_tile_row<CodeId, false, false>(
                    weights, tile, n >> 4u, begin + off, k, r, half, plan, q);
                #pragma unroll
                for (uint32_t m = 0; m < rows; ++m) {
                    dot[m] += fitq_dot16_u4(q, activations[m]);
                }
            }
            #pragma unroll
            for (uint32_t m = 0; m < rows; ++m)
                dots[m][slot][lane] = dot[m];
        }
        __syncthreads();
        const uint32_t __attribute__((address_space(4)))* sc_p =
            ds41_uniform_cptr<uint32_t>(reinterpret_cast<uint64_t>(scales + start));
        const uint32_t __attribute__((address_space(4)))* sm_p =
            ds41_uniform_cptr<uint32_t>(reinterpret_cast<uint64_t>(sums + start));
        #pragma unroll
        for (uint32_t i = 0; i < blocks; ++i) {
            if (i < count)
                acc.add(i, fitq2_blk_contrib<CodeId>(dots[wave][i][lane], unit,
                                                __uint_as_float(sc_p[i]), static_cast<int32_t>(sm_p[i])));
        }
    }
    if (row >= args.m_tokens) return;
    const float scale = reinterpret_cast<G_CPTR(float)>(d->eff_scale_va)[col];
    fitq_store_elem(args.out_va, static_cast<uint64_t>(row) * args.out_stride + col,
                    args.out_f32, acc.finish() * scale);
}

} // namespace hix2_kir

namespace hix2_kir {
template <bool split4 = false>
__device__ __forceinline__ void ds41_verify_groups_lo(const Hix2FitqGemvA8GroupedArgs& args) {
    constexpr uint32_t id = kFitq2V4LoId;
    __shared__ int32_t dots[8][4][32];
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * 32u + lane;
    const uint32_t count = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    for (uint32_t g = blockIdx.y; g < count; g += gridDim.y) {
        G_CPTR(Hix2MoeUniqueGroup) group = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g;
        const uint32_t eid = hix2_readfirst_u32(group->eid);
        const uint32_t entries = hix2_readfirst_u32(group->count);
        // Hix2MoeUniqueGroup ABI is fixed at 24B (xrow[8], out_pid[8]); larger m splits across groups.
        if (static_cast<int32_t>(eid) < 0 || !entries || entries > 8u) continue;
        G_CPTR(Hix2FitqDesc) d = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va) + eid;
        const uint32_t code = hix2_readfirst_u32(d->code);
        if (!fitq2_matches_code<id>(code)) continue;
        const uint32_t n = d->r_total;
        const uint32_t k = d->k_cols;
        if (blockIdx.x * 32u >= n) continue;
        const uint32_t tiles = k >> 4u;
        const uint32_t nk = (k + 127u) >> 7u;
        const uint32_t r = lane & 15u;
        const uint32_t half = lane & 16u;
        const Fitq2V4Dyn dyn = fitq2_make_v4_dyn<id>(code);
        const Fitq2LanePlan plan = fitq2_make_lane_plan_v4(r, half, dyn);
        const float unit = fitq2_desc_unit<id>(d);
        G_CPTR(uint32_t) weights = reinterpret_cast<G_CPTR(uint32_t)>(d->qdata_va);
        const uint4 __attribute__((address_space(4)))* x =
            reinterpret_cast<const uint4 __attribute__((address_space(4)))*>(args.x_i8_va);
        if (entries <= 4u) {
            const uint32_t rows = entries;
            const uint32_t op = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(group->out_pid)[0]);
            const uint32_t xr = args.x_is_pid ? op : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(group->xrow)[0]);
            const uint32_t first = ((xr >> (8u * wave)) & 255u) * nk;
            Ds41VerifySum<split4> acc;
            for (uint32_t start = 0; start < nk; start += 4u) {
                const uint32_t begin = (start + wave) * 8u;
                int32_t sum[4] = {};
                const uint32_t end = begin + 8u < tiles ? begin + 8u : tiles;
                if (col < n && begin < end) {
                    const uint64_t stride = static_cast<uint64_t>(n >> 4u) * dyn.w();
                    G_CPTR(uint32_t) ptr = weights + begin * stride + (col >> 4u) * dyn.w();
                    Fitq2LoWords next = fitq2_next_lo(ptr, r, dyn);
                    #pragma unroll 1
                    for (uint32_t kt = begin; kt < end; ++kt) {
                        const uint4 x0 = ds41_sload_u4(x, static_cast<uint64_t>(xr & 255u) * tiles + kt);
                        const Fitq2LoWords current = next;
                        if (kt + 1u < end) {
                            ptr += stride;
                            next = fitq2_next_lo(ptr, r, dyn);
                        }
                        uint4 x1 = {};
                        if (rows > 1u) x1 = ds41_sload_u4(x, static_cast<uint64_t>((xr >> 8u) & 255u) * tiles + kt);
                        uint32_t q[4];
                        fitq2_decode_tile_row_v4<id, false, false, true, true>(
                            weights, col >> 4u, n >> 4u, kt, r, half, plan, dyn, 0u, q, current);
                        sum[0] += fitq_dot16_u4(q, x0);
                        if (rows > 1u) sum[1] += fitq_dot16_u4(q, x1);
                        #pragma unroll
                        for (uint32_t m = 2; m < 4u; ++m) {
                            if (m < rows) {
                                const uint32_t row = (xr >> (8u * m)) & 255u;
                                sum[m] += fitq_dot16_u4(q, ds41_sload_u4(x, static_cast<uint64_t>(row) * tiles + kt));
                            }
                        }
                    }
                }
                const bool gather = wave < rows && lane < 4u && start + lane < nk;
                const uint32_t meta = first + start + lane;
                const float sc = gather ? reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[meta] : 0.0f;
                const int32_t xs = gather ? reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va)[meta] : 0;
                __syncthreads();
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m)
                    dots[m][wave][lane] = sum[m];
                __syncthreads();
                if (wave < rows) {
                    #pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        if (start + i < nk) {
                            const float scale = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(sc), i));
                            const int32_t total = __builtin_amdgcn_readlane(xs, i);
                            acc.add(i, fitq2_blk_contrib<id>(dots[wave][i][lane], unit, scale, total, dyn.kShiftC));
                        }
                    }
                }
            }
            if (wave < rows && col < n) {
                const uint32_t row = (op >> (8u * wave)) & 255u;
                const float scale = reinterpret_cast<G_CPTR(float)>(d->eff_scale_va)[col];
                fitq_store_elem(args.out_va, static_cast<uint64_t>(row) * args.out_stride + col, args.out_f32, acc.finish() * scale);
            }
        } else {
            // Single weight pass for entries in [5..8] (avoids 2x weight HBM traffic vs part=0/1 loop).
            const uint32_t op0 = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(group->out_pid)[0]);
            const uint32_t op1 = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(group->out_pid)[1]);
            const uint32_t xr0 = args.x_is_pid ? op0 : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(group->xrow)[0]);
            const uint32_t xr1 = args.x_is_pid ? op1 : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(group->xrow)[1]);
            const uint32_t rows1 = entries - 4u;
            const uint32_t first0 = ((xr0 >> (8u * wave)) & 255u) * nk;
            const uint32_t first1 = ((xr1 >> (8u * wave)) & 255u) * nk;
            Ds41VerifySum<split4> acc0;
            Ds41VerifySum<split4> acc1;
            for (uint32_t start = 0; start < nk; start += 4u) {
                const uint32_t begin = (start + wave) * 8u;
                int32_t sum0[4] = {};
                int32_t sum1[4] = {};
                const uint32_t end = begin + 8u < tiles ? begin + 8u : tiles;
                if (col < n && begin < end) {
                    const uint64_t stride = static_cast<uint64_t>(n >> 4u) * dyn.w();
                    G_CPTR(uint32_t) ptr = weights + begin * stride + (col >> 4u) * dyn.w();
                    Fitq2LoWords next = fitq2_next_lo(ptr, r, dyn);
                    #pragma unroll 1
                    for (uint32_t kt = begin; kt < end; ++kt) {
                        const uint4 x0 = ds41_sload_u4(x, static_cast<uint64_t>(xr0 & 255u) * tiles + kt);
                        const uint4 x1 = ds41_sload_u4(x, static_cast<uint64_t>((xr0 >> 8u) & 255u) * tiles + kt);
                        const Fitq2LoWords current = next;
                        if (kt + 1u < end) {
                            ptr += stride;
                            next = fitq2_next_lo(ptr, r, dyn);
                        }
                        uint32_t q[4];
                        fitq2_decode_tile_row_v4<id, false, false, true, true>(
                            weights, col >> 4u, n >> 4u, kt, r, half, plan, dyn, 0u, q, current);
                        sum0[0] += fitq_dot16_u4(q, x0);
                        sum0[1] += fitq_dot16_u4(q, x1);
                        sum0[2] += fitq_dot16_u4(q, ds41_sload_u4(x, static_cast<uint64_t>((xr0 >> 16u) & 255u) * tiles + kt));
                        sum0[3] += fitq_dot16_u4(q, ds41_sload_u4(x, static_cast<uint64_t>((xr0 >> 24u) & 255u) * tiles + kt));
                        sum1[0] += fitq_dot16_u4(q, ds41_sload_u4(x, static_cast<uint64_t>(xr1 & 255u) * tiles + kt));
                        #pragma unroll
                        for (uint32_t m = 1; m < 4u; ++m) {
                            if (m < rows1) {
                                const uint32_t row = (xr1 >> (8u * m)) & 255u;
                                sum1[m] += fitq_dot16_u4(q, ds41_sload_u4(x, static_cast<uint64_t>(row) * tiles + kt));
                            }
                        }
                    }
                }
                const bool g_lane = lane < 4u && start + lane < nk;
                const uint32_t meta0 = first0 + start + lane;
                const uint32_t meta1 = first1 + start + lane;
                const float sc0 = g_lane ? reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[meta0] : 0.0f;
                const int32_t xs0 = g_lane ? reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va)[meta0] : 0;
                const float sc1 = (wave < rows1 && g_lane) ? reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[meta1] : 0.0f;
                const int32_t xs1 = (wave < rows1 && g_lane) ? reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va)[meta1] : 0;
                __syncthreads();
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    dots[m][wave][lane] = sum0[m];
                    dots[4u + m][wave][lane] = sum1[m];
                }
                __syncthreads();
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    if (start + i < nk) {
                        const float s0 = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(sc0), i));
                        const int32_t t0 = __builtin_amdgcn_readlane(xs0, i);
                        acc0.add(i, fitq2_blk_contrib<id>(dots[wave][i][lane], unit, s0, t0, dyn.kShiftC));
                        if (wave < rows1) {
                            const float s1 = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(sc1), i));
                            const int32_t t1 = __builtin_amdgcn_readlane(xs1, i);
                            acc1.add(i, fitq2_blk_contrib<id>(dots[4u + wave][i][lane], unit, s1, t1, dyn.kShiftC));
                        }
                    }
                }
            }
            if (col < n) {
                const float scale = reinterpret_cast<G_CPTR(float)>(d->eff_scale_va)[col];
                const uint32_t row0 = (op0 >> (8u * wave)) & 255u;
                fitq_store_elem(args.out_va, static_cast<uint64_t>(row0) * args.out_stride + col, args.out_f32, acc0.finish() * scale);
                if (wave < rows1) {
                    const uint32_t row1 = (op1 >> (8u * wave)) & 255u;
                    fitq_store_elem(args.out_va, static_cast<uint64_t>(row1) * args.out_stride + col, args.out_f32, acc1.finish() * scale);
                }
            }
        }
    }
}
} // namespace hix2_kir

namespace hix2_kir {
template <uint32_t rows, int unroll_k, uint32_t max_rows = 8>
__device__ __forceinline__ void ds41_verify_plain8(const Hix2FitqGemvA8Args& args) {
    G_CPTR(Hix2FitqDesc) d = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    const uint32_t n = d->r_total;
    const uint32_t k = d->k_cols;
    const uint32_t first_row = blockIdx.y * rows;
    if (args.router_ids_va || args.m_tokens == 0u || args.m_tokens > max_rows ||
        args.m_tokens <= first_row || d->code != HIX2_FITQ_CODE_V2_PLAIN8 ||
        (k & 127u) || (n & 31u) || blockIdx.x >= n / 32u || args.out_stride < n) return;
    const uint32_t lane = threadIdx.x & 7u;
    const uint32_t c = blockIdx.x * 32u + (threadIdx.x >> 3);
    const uint32_t nt = k >> 4;
    const uint32_t nb = k >> 7;
    G_CPTR(uint4) w = reinterpret_cast<G_CPTR(uint4)>(d->qdata_va) + c * nt;
    G_CPTR(uint4) x = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + first_row * nt;
    G_CPTR(float) scales = reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + first_row * nb;
    float sums[2][rows] = {};
    // Single branchless clamped loop: shares x/scale across ch=0,1, keeps <=48v on gfx1010/1030/1100.
    // Tail rows re-read src=0 (guaranteed valid since first_row < m_tokens); epilogue skips out-of-bounds stores.
    G_CPTR(uint4) w0 = w;
    G_CPTR(uint4) w1 = w + 16u * nt;
    #pragma unroll 1
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t t = b * 8u + lane;
        const uint4 q0 = w0[t];
        const uint4 q1 = w1[t];
        const uint32_t v0[4] = {q0.x ^ 0x80808080u, q0.y ^ 0x80808080u, q0.z ^ 0x80808080u, q0.w ^ 0x80808080u};
        const uint32_t v1[4] = {q1.x ^ 0x80808080u, q1.y ^ 0x80808080u, q1.z ^ 0x80808080u, q1.w ^ 0x80808080u};
        #pragma unroll
        for (uint32_t m = 0; m < rows; ++m) {
            const uint32_t src = (first_row + m < args.m_tokens) ? m : 0u;
            const uint4 xm = x[src * nt + t];
            const float sm = scales[src * nb + b];
            sums[0][m] += static_cast<float>(fitq_dot16_u4(v0, xm)) * sm;
            sums[1][m] += static_cast<float>(fitq_dot16_u4(v1, xm)) * sm;
        }
    }
    #pragma unroll
    for (uint32_t ch = 0; ch < 2; ++ch) {
        const uint32_t col = c + ch * 16u;
        const float scale = reinterpret_cast<G_CPTR(float)>(d->eff_scale_va)[col];
        #pragma unroll
        for (uint32_t m = 0; m < rows; ++m) {
            float a = sums[ch][m];
            a += hix2_shfl_xor_f32<4>(a);
            a += hix2_shfl_xor_f32<2>(a);
            a += hix2_shfl_xor_f32<1>(a);
            if (lane == m && first_row + m < args.m_tokens)
                fitq_store_elem(args.out_va, static_cast<uint64_t>(first_row + m) * args.out_stride + col,
                                args.out_f32, a * scale);
        }
    }
}
} // namespace hix2_kir

namespace hix2_kir {
template <uint32_t Code>
__device__ __forceinline__ void expand_tile(const Hix2FitqGemvA8Args& args) {
    G_CPTR(Hix2FitqDesc) d = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    const uint32_t n = d->r_total;
    const uint32_t k = d->k_cols;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t = blockIdx.y * 8u + (threadIdx.x >> 5);
    if (d->code != Code || n % 32u || k % 128u || blockIdx.x >= n / 32u || t >= k / 16u) return;
    const uint32_t r = lane & 15u;
    const uint32_t half = lane & 16u;
    const auto plan = fitq2_make_lane_plan<Code>(r,half);
    uint32_t q[4];
    fitq2_decode_tile_row<Code, false, false>(
        reinterpret_cast<G_CPTR(uint32_t)>(d->qdata_va),
        blockIdx.x * 2u + (lane >> 4), n >> 4, t, k, r, half, plan, q);
    G_PTR(uint4) dst = reinterpret_cast<G_PTR(uint4)>(args.out_va);
    dst[(blockIdx.x * (k >> 4) + t) * 32u + lane] = uint4{q[0],q[1],q[2],q[3]};
}

// Eight waves compute eight consecutive integer dot products in parallel.
// Four waves then accumulate those blocks in the scalar K order.
template <uint32_t Code>
__device__ __forceinline__ void verify_bytes(const Hix2FitqGemvA8Args& args) {
    G_CPTR(Hix2FitqDesc) d = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    const uint32_t n = d->r_total;
    const uint32_t k = d->k_cols;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t first = blockIdx.y * 4u;
    if (d->code != Code || n % 32u || k % 128u || blockIdx.x >= n / 32u || first >= args.m_tokens ||
        args.m_tokens < 4u || args.m_tokens > 8u || args.router_ids_va || args.out_stride < n) return;
    __shared__ int32_t dots[4][8][32];
    const uint32_t nk = k >> 7;
    const uint32_t row = first + wave;
    const uint32_t m_count = args.m_tokens - first;
    G_CPTR(uint4) w = reinterpret_cast<G_CPTR(uint4)>(d->qdata_va) + blockIdx.x * nk * 256u + lane;
    G_CPTR(uint4) x = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + first * nk * 8u;
    G_CPTR(float) sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(int32_t) sums = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va);
    const float unit = fitq2_desc_unit<Code>(d);
    float acc = 0.0f;
    for (uint32_t base = 0; base < nk; base += 8u) {
        int32_t sum[4] = {};
        if (base + wave < nk) {
            #pragma unroll 2
            for (uint32_t off = 0; off < 8u; ++off) {
                const uint32_t t = (base + wave) * 8u + off;
                const uint4 a = w[t * 32u];
                const uint32_t q[4] = {a.x,a.y,a.z,a.w};
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m)
                    if (m < m_count) sum[m] += fitq_dot16_u4(q, x[m * nk * 8u + t]);
            }
        }
        if (base) __syncthreads();
        #pragma unroll
        for (uint32_t m = 0; m < 4u; ++m) dots[m][wave][lane] = sum[m];
        __syncthreads();
        if (wave < 4u && row < args.m_tokens) {
            #pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (base+b < nk) {
                    const uint32_t j = row * nk + base + b;
                    acc += fitq2_blk_contrib<Code>(dots[wave][b][lane], unit, sc[j], sums[j]);
                }
            }
        }
    }
    if (wave >= 4u || row >= args.m_tokens) return;
    const uint32_t col = blockIdx.x * 32u + lane;
    const float scale = reinterpret_cast<G_CPTR(float)>(d->eff_scale_va)[col];
    fitq_store_elem(args.out_va, static_cast<uint64_t>(row)*args.out_stride+col,args.out_f32,acc*scale);
}
} // namespace hix2_kir
