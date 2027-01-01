// HIX2-KIR: Hy4.1-Flash dense BF16 linear/LM-head, embed gather, plain SwiGLU,
// residual add, latent KV store (FP16/INT8 linear or SWA ring), and TP-slice argmax.
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "../../../abi/common/hix2_quant_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_tiles.h"
#include "hix2_fwht.h"
#include "hix2_kir_act_quant.h"
#include "hix2_kir_quant.h"
#include "hix2_kir_codec_policy.h"

// Unquantized BF16 GEMV with optional BF16 bias and FP16/BF16/F32 input, FP16/F32 output.
// flags: bit0 = out_is_f32, bit1 = x_is_bf16, bit2 = has_bias, bit3 = x_is_f32.
// Vectorized 8-elem (16B) loads along K when aligned; scalar fallback for tails.
// Grid: ((n_out + 3) / 4, m_tokens, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_bf16_gemv(Hix2Hy41DenseArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;

    const bool out_f32 = (a.flags & 1u) != 0u;
    const bool x_bf16 = (a.flags & 2u) != 0u;
    const bool has_bias = (a.flags & 4u) != 0u && a.bias_va != 0ull;
    const bool x_f32 = (a.flags & 8u) != 0u;

    G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va) + static_cast<uint64_t>(n) * a.k_in;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.k_in;
    G_CPTR(float) x_row_f32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * a.k_in;

    float acc = 0.0f;
    if (!x_f32 && ((a.k_in & 7u) == 0u) && (((reinterpret_cast<uint64_t>(w_row) | reinterpret_cast<uint64_t>(x_row)) & 15ull) == 0ull)) {
        const uint32_t k_vec = a.k_in >> 3;
        G_CPTR(hix2_kir::kir_u32x4) w_v = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(w_row);
        G_CPTR(uint4) x_v = reinterpret_cast<G_CPTR(uint4)>(x_row);
        for (uint32_t kv = lane; kv < k_vec; kv += 32u) {
            const hix2_kir::kir_u32x4 wq = hix2_kir::kir_load_u32x4_slc(w_v + kv);
            const uint4 xq = x_v[kv];
            const uint32_t ws[4] = { wq[0], wq[1], wq[2], wq[3] };
            const uint32_t xs[4] = { xq.x, xq.y, xq.z, xq.w };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t x0 = static_cast<uint16_t>(xs[j] & 0xFFFFu);
                const uint16_t x1 = static_cast<uint16_t>(xs[j] >> 16);
                const float fx0 = x_bf16 ? hix2_bf16_bits2f(x0) : hix2_kir::f16_bits_to_f32(x0);
                const float fx1 = x_bf16 ? hix2_bf16_bits2f(x1) : hix2_kir::f16_bits_to_f32(x1);
                acc = fmaf(fx0, hix2_bf16_bits2f(static_cast<uint16_t>(ws[j] & 0xFFFFu)), acc);
                acc = fmaf(fx1, hix2_bf16_bits2f(static_cast<uint16_t>(ws[j] >> 16)), acc);
            }
        }
    } else {
        for (uint32_t k = lane; k < a.k_in; k += 32u) {
            const float xv = x_f32 ? x_row_f32[k] : (x_bf16 ? hix2_bf16_bits2f(x_row[k]) : hix2_kir::f16_bits_to_f32(x_row[k]));
            const float wv = hix2_bf16_bits2f(w_row[k]);
            acc = fmaf(xv, wv, acc);
        }
    }
    acc = hix2_kir::wave_sum_f32(acc);
    if (lane == 0u) {
        if (has_bias) {
            acc += hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va)[n]);
        }
        const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.n_out;
        const uint64_t idx = static_cast<uint64_t>(m) * out_stride + (a.out_row_offset + n);
        if (out_f32) {
            reinterpret_cast<G_PTR(float)>(a.out_va)[idx] = acc;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[idx] = hix2_kir::f32_to_f16_bits_rn(acc);
        }
    }
}

// Multi-token tiled BF16 GEMM: 8 tokens x 4 output rows per CTA, LDS-caching X per 64-K tile.
// Reuses each BF16 weight load across 8 tokens (8x less HBM traffic vs GEMV on prefill/verify).
// Grid: ((n_out + 3) / 4, (m_tokens + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_bf16_gemm(Hix2Hy41DenseArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 8u;

    const bool out_f32 = (a.flags & 1u) != 0u;
    const bool x_bf16 = (a.flags & 2u) != 0u;
    const bool has_bias = (a.flags & 4u) != 0u && a.bias_va != 0ull;
    const bool x_f32 = (a.flags & 8u) != 0u;

    G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va) + static_cast<uint64_t>(n) * a.k_in;

    // Fast zero-LDS, zero-barrier 16B vectorized path for aligned FP16/BF16 activations.
    if (!x_f32 && ((a.k_in & 7u) == 0u) && (((a.w_va | a.x_va) & 15ull) == 0ull)) {
        if (n >= a.n_out || m0 >= a.m_tokens) return;
        const uint32_t n_m = ((a.m_tokens - m0) < 8u) ? (a.m_tokens - m0) : 8u;
        const uint32_t k_vec = a.k_in >> 3;
        G_CPTR(hix2_kir::kir_u32x4) w_v = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(w_row);
        G_CPTR(uint4) x_v = reinterpret_cast<G_CPTR(uint4)>(a.x_va) + static_cast<uint64_t>(m0) * k_vec;
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        if (n_m == 8u && !x_bf16) {
            for (uint32_t kv = lane; kv < k_vec; kv += 32u) {
                const hix2_kir::kir_u32x4 wq = hix2_kir::kir_load_u32x4_slc(w_v + kv);
                const float wf0 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[0] & 0xFFFFu));
                const float wf1 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[0] >> 16));
                const float wf2 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[1] & 0xFFFFu));
                const float wf3 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[1] >> 16));
                const float wf4 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[2] & 0xFFFFu));
                const float wf5 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[2] >> 16));
                const float wf6 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[3] & 0xFFFFu));
                const float wf7 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[3] >> 16));
                #pragma unroll
                for (uint32_t rm = 0u; rm < 8u; ++rm) {
                    const uint4 xq = x_v[static_cast<uint64_t>(rm) * k_vec + kv];
                    float a_r = acc[rm];
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.x & 0xFFFFu)), wf0, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.x >> 16)), wf1, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.y & 0xFFFFu)), wf2, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.y >> 16)), wf3, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.z & 0xFFFFu)), wf4, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.z >> 16)), wf5, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.w & 0xFFFFu)), wf6, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.w >> 16)), wf7, a_r);
                    acc[rm] = a_r;
                }
            }
        } else if (n_m == 7u && !x_bf16) {
            for (uint32_t kv = lane; kv < k_vec; kv += 32u) {
                const hix2_kir::kir_u32x4 wq = hix2_kir::kir_load_u32x4_slc(w_v + kv);
                const float wf0 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[0] & 0xFFFFu));
                const float wf1 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[0] >> 16));
                const float wf2 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[1] & 0xFFFFu));
                const float wf3 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[1] >> 16));
                const float wf4 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[2] & 0xFFFFu));
                const float wf5 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[2] >> 16));
                const float wf6 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[3] & 0xFFFFu));
                const float wf7 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[3] >> 16));
                #pragma unroll
                for (uint32_t rm = 0u; rm < 7u; ++rm) {
                    const uint4 xq = x_v[static_cast<uint64_t>(rm) * k_vec + kv];
                    float a_r = acc[rm];
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.x & 0xFFFFu)), wf0, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.x >> 16)), wf1, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.y & 0xFFFFu)), wf2, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.y >> 16)), wf3, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.z & 0xFFFFu)), wf4, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.z >> 16)), wf5, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.w & 0xFFFFu)), wf6, a_r);
                    a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.w >> 16)), wf7, a_r);
                    acc[rm] = a_r;
                }
            }
        } else {
            for (uint32_t kv = lane; kv < k_vec; kv += 32u) {
                const hix2_kir::kir_u32x4 wq = hix2_kir::kir_load_u32x4_slc(w_v + kv);
                const float wf0 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[0] & 0xFFFFu));
                const float wf1 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[0] >> 16));
                const float wf2 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[1] & 0xFFFFu));
                const float wf3 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[1] >> 16));
                const float wf4 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[2] & 0xFFFFu));
                const float wf5 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[2] >> 16));
                const float wf6 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[3] & 0xFFFFu));
                const float wf7 = hix2_bf16_bits2f(static_cast<uint16_t>(wq[3] >> 16));
                #pragma unroll
                for (uint32_t rm = 0u; rm < 8u; ++rm) {
                    if (rm < n_m) {
                        const uint4 xq = x_v[static_cast<uint64_t>(rm) * k_vec + kv];
                        float a_r = acc[rm];
                        if (x_bf16) {
                            a_r = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(xq.x & 0xFFFFu)), wf0, a_r);
                            a_r = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(xq.x >> 16)), wf1, a_r);
                            a_r = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(xq.y & 0xFFFFu)), wf2, a_r);
                            a_r = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(xq.y >> 16)), wf3, a_r);
                            a_r = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(xq.z & 0xFFFFu)), wf4, a_r);
                            a_r = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(xq.z >> 16)), wf5, a_r);
                            a_r = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(xq.w & 0xFFFFu)), wf6, a_r);
                            a_r = fmaf(hix2_bf16_bits2f(static_cast<uint16_t>(xq.w >> 16)), wf7, a_r);
                        } else {
                            a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.x & 0xFFFFu)), wf0, a_r);
                            a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.x >> 16)), wf1, a_r);
                            a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.y & 0xFFFFu)), wf2, a_r);
                            a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.y >> 16)), wf3, a_r);
                            a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.z & 0xFFFFu)), wf4, a_r);
                            a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.z >> 16)), wf5, a_r);
                            a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.w & 0xFFFFu)), wf6, a_r);
                            a_r = fmaf(hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(xq.w >> 16)), wf7, a_r);
                        }
                        acc[rm] = a_r;
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t rm = 0u; rm < 8u; ++rm) {
            acc[rm] = hix2_kir::wave_sum_f32(acc[rm]);
        }
        if (lane == 0u) {
            const float bv = has_bias ? hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va)[n]) : 0.0f;
            const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.n_out;
            G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(a.out_va);
            G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
            #pragma unroll
            for (uint32_t rm = 0u; rm < 8u; ++rm) {
                if (rm < n_m) {
                    const float v = acc[rm] + bv;
                    const uint64_t idx = static_cast<uint64_t>(m0 + rm) * out_stride + (a.out_row_offset + n);
                    if (out_f32) {
                        o32[idx] = v;
                    } else {
                        o16[idx] = hix2_kir::f32_to_f16_bits_rn(v);
                    }
                }
            }
        }
        return;
    }

    // Fallback LDS path for x_f32 or unaligned pointers / odd K.
    __shared__ float s_x[8][65];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    G_CPTR(uint16_t) x_base16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(float) x_base32 = reinterpret_cast<G_CPTR(float)>(a.x_va);
    const uint32_t k_tiles = (a.k_in + 63u) >> 6;

    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t k_base = kt << 6;
        #pragma unroll
        for (uint32_t idx = tid; idx < 512u; idx += 128u) {
            const uint32_t rm = idx >> 6;
            const uint32_t rk = idx & 63u;
            const uint32_t m = m0 + rm;
            const uint32_t k = k_base + rk;
            float xv = 0.0f;
            if (m < a.m_tokens && k < a.k_in) {
                const uint64_t off = static_cast<uint64_t>(m) * a.k_in + k;
                xv = x_f32 ? x_base32[off] : (x_bf16 ? hix2_bf16_bits2f(x_base16[off]) : hix2_kir::f16_bits_to_f32(x_base16[off]));
            }
            s_x[rm][rk] = xv;
        }
        __syncthreads();
        if (n < a.n_out) {
            const uint32_t k0 = k_base + (lane << 1);
            if (k0 + 1u < a.k_in) {
                const uint32_t wp = hix2_kir::kir_load_u32_slc(reinterpret_cast<G_CPTR(uint32_t)>(w_row + k0));
                const float w0 = hix2_bf16_bits2f(static_cast<uint16_t>(wp & 0xFFFFu));
                const float w1 = hix2_bf16_bits2f(static_cast<uint16_t>(wp >> 16));
                const uint32_t rk0 = lane << 1;
                const uint32_t rk1 = rk0 + 1u;
                acc0 = fmaf(w1, s_x[0][rk1], fmaf(w0, s_x[0][rk0], acc0));
                acc1 = fmaf(w1, s_x[1][rk1], fmaf(w0, s_x[1][rk0], acc1));
                acc2 = fmaf(w1, s_x[2][rk1], fmaf(w0, s_x[2][rk0], acc2));
                acc3 = fmaf(w1, s_x[3][rk1], fmaf(w0, s_x[3][rk0], acc3));
                acc4 = fmaf(w1, s_x[4][rk1], fmaf(w0, s_x[4][rk0], acc4));
                acc5 = fmaf(w1, s_x[5][rk1], fmaf(w0, s_x[5][rk0], acc5));
                acc6 = fmaf(w1, s_x[6][rk1], fmaf(w0, s_x[6][rk0], acc6));
                acc7 = fmaf(w1, s_x[7][rk1], fmaf(w0, s_x[7][rk0], acc7));
            } else if (k0 < a.k_in) {
                const float w0 = hix2_bf16_bits2f(w_row[k0]);
                const uint32_t rk0 = lane << 1;
                acc0 = fmaf(w0, s_x[0][rk0], acc0);
                acc1 = fmaf(w0, s_x[1][rk0], acc1);
                acc2 = fmaf(w0, s_x[2][rk0], acc2);
                acc3 = fmaf(w0, s_x[3][rk0], acc3);
                acc4 = fmaf(w0, s_x[4][rk0], acc4);
                acc5 = fmaf(w0, s_x[5][rk0], acc5);
                acc6 = fmaf(w0, s_x[6][rk0], acc6);
                acc7 = fmaf(w0, s_x[7][rk0], acc7);
            }
        }
        __syncthreads();
    }

    if (n < a.n_out) {
        acc0 = hix2_kir::wave_sum_f32(acc0);
        acc1 = hix2_kir::wave_sum_f32(acc1);
        acc2 = hix2_kir::wave_sum_f32(acc2);
        acc3 = hix2_kir::wave_sum_f32(acc3);
        acc4 = hix2_kir::wave_sum_f32(acc4);
        acc5 = hix2_kir::wave_sum_f32(acc5);
        acc6 = hix2_kir::wave_sum_f32(acc6);
        acc7 = hix2_kir::wave_sum_f32(acc7);
        if (lane == 0u) {
            const float bv = has_bias ? hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va)[n]) : 0.0f;
            const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.n_out;
            const float vals[8] = { acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 };
            G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(a.out_va);
            G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
            #pragma unroll
            for (uint32_t rm = 0u; rm < 8u; ++rm) {
                const uint32_t m = m0 + rm;
                if (m < a.m_tokens) {
                    const float v = vals[rm] + bv;
                    const uint64_t idx = static_cast<uint64_t>(m) * out_stride + (a.out_row_offset + n);
                    if (out_f32) {
                        o32[idx] = v;
                    } else {
                        o16[idx] = hix2_kir::f32_to_f16_bits_rn(v);
                    }
                }
            }
        }
    }
}

// True 2D register-tiled BF16 GEMM (BM=64 x BN=64, 4x4/thread, K_TILE=32, 4.5 KiB LDS).
// In-tile warp-4 dynamic INT8 quantization + Wave32 sdot4 (kir_dot4_i8) + ds_read_b128!
// Zero extra kernel launches, zero extra scratch, handles full BF16 range (1e-38..3e38).
// Grid: ((n_out + 63) / 64, (m_tokens + 63) / 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_bf16_gemm_bm64n64(Hix2Hy41DenseArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tm = tid >> 4;   // 0..15 (rows tm*4..tm*4+3)
    const uint32_t tn = tid & 15u;  // 0..15 (cols tn*4..tn*4+3)
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.y) * 64u;
    const uint32_t n0 = static_cast<uint32_t>(blockIdx.x) * 64u;

    const bool out_f32 = (a.flags & 1u) != 0u;
    const bool x_bf16 = (a.flags & 2u) != 0u;
    const bool has_bias = (a.flags & 4u) != 0u && a.bias_va != 0ull;
    const bool x_f32 = (a.flags & 8u) != 0u;

    __shared__ __attribute__((aligned(16))) uint32_t s_x[16][64];
    __shared__ __attribute__((aligned(16))) uint32_t s_w[16][64];
    __shared__ float s_xsc[64];
    __shared__ float s_wsc[64];
    float acc[4][4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) acc[i][j] = 0.0f;
    }

    auto pack_i8x4 = [](float v0, float v1, float v2, float v3, float inv_sc) -> uint32_t {
        const int32_t q0 = static_cast<int32_t>(fminf(fmaxf(rintf(v0 * inv_sc), -127.0f), 127.0f));
        const int32_t q1 = static_cast<int32_t>(fminf(fmaxf(rintf(v1 * inv_sc), -127.0f), 127.0f));
        const int32_t q2 = static_cast<int32_t>(fminf(fmaxf(rintf(v2 * inv_sc), -127.0f), 127.0f));
        const int32_t q3 = static_cast<int32_t>(fminf(fmaxf(rintf(v3 * inv_sc), -127.0f), 127.0f));
        return (static_cast<uint32_t>(q0) & 0xFFu) |
               ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
               ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
               ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    };

    G_CPTR(uint16_t) w_base = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_CPTR(uint16_t) x_base16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(float) x_base32 = reinterpret_cast<G_CPTR(float)>(a.x_va);
    const bool fast_k = ((a.k_in & 63u) == 0u) && (((a.w_va | a.x_va) & 15ull) == 0ull);
    const uint32_t r_ld = tid >> 2;   // 0..63
    const uint32_t kq_ld = tid & 3u;  // 0..3 (16 elems = 4 int8x4 words per thread, 64 elems per row!)
    const uint32_t gm_ld = m0 + r_ld;
    const uint32_t gn_ld = n0 + r_ld;
    const uint32_t k_tiles = (a.k_in + 63u) >> 6;
    const uint32_t k_vec8 = a.k_in >> 3;
    G_CPTR(hix2_kir::kir_u32x4) w_v4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(w_base);
    G_CPTR(uint4) x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_base16);

    #pragma unroll 1
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        if (fast_k) {
            const uint32_t kv0 = (kt << 3) + kq_ld;
            // Issue BOTH W and X global loads up front so memory latency overlaps cleanly!
            hix2_kir::kir_u32x4 w0 = { 0u, 0u, 0u, 0u }, w1 = { 0u, 0u, 0u, 0u };
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            if (gn_ld < a.n_out) {
                const uint64_t row_v = static_cast<uint64_t>(gn_ld) * k_vec8;
                w0 = hix2_kir::kir_load_u32x4_slc(w_v4 + row_v + kv0);
                w1 = hix2_kir::kir_load_u32x4_slc(w_v4 + row_v + kv0 + 4u);
            }
            if (gm_ld < a.m_tokens && !x_f32) {
                const uint64_t row_v = static_cast<uint64_t>(gm_ld) * k_vec8;
                q0 = x_v4[row_v + kv0];
                q1 = x_v4[row_v + kv0 + 4u];
            }
            {
                float wf[16];
                float wmax = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    wf[2u * i + 0u] = hix2_bf16_bits2f(static_cast<uint16_t>(w0[i] & 0xFFFFu));
                    wf[2u * i + 1u] = hix2_bf16_bits2f(static_cast<uint16_t>(w0[i] >> 16));
                    wf[8u + 2u * i + 0u] = hix2_bf16_bits2f(static_cast<uint16_t>(w1[i] & 0xFFFFu));
                    wf[8u + 2u * i + 1u] = hix2_bf16_bits2f(static_cast<uint16_t>(w1[i] >> 16));
                    wmax = fmaxf(wmax, fmaxf(
                        fmaxf(fabsf(wf[2u * i + 0u]), fabsf(wf[2u * i + 1u])),
                        fmaxf(fabsf(wf[8u + 2u * i + 0u]), fabsf(wf[8u + 2u * i + 1u]))));
                }
                wmax = fmaxf(wmax, hix2_shfl_xor_f32<2>(wmax));
                wmax = fmaxf(wmax, hix2_shfl_xor_f32<1>(wmax));
                const float wsc = (wmax > 0.0f) ? (wmax * (1.0f / 127.0f)) : 0.0f;
                const float winv = (wsc > 0.0f) ? (1.0f / wsc) : 0.0f;
                s_w[kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[0], wf[1], wf[2], wf[3], winv) : 0u;
                s_w[kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[4], wf[5], wf[6], wf[7], winv) : 0u;
                s_w[8u + kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[8], wf[9], wf[10], wf[11], winv) : 0u;
                s_w[8u + kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[12], wf[13], wf[14], wf[15], winv) : 0u;
                if (kq_ld == 0u) s_wsc[r_ld] = wsc;
            }
            {
                float xf[16] = {};
                float xmax = 0.0f;
                if (x_f32) {
                    if (gm_ld < a.m_tokens) {
                        G_CPTR(float4) xf4 = reinterpret_cast<G_CPTR(float4)>(x_base32 + static_cast<uint64_t>(gm_ld) * a.k_in);
                        const float4 a0 = xf4[kv0 * 2u], a1 = xf4[kv0 * 2u + 1u];
                        const float4 b0 = xf4[(kv0 + 4u) * 2u], b1 = xf4[(kv0 + 4u) * 2u + 1u];
                        xf[0]=a0.x; xf[1]=a0.y; xf[2]=a0.z; xf[3]=a0.w; xf[4]=a1.x; xf[5]=a1.y; xf[6]=a1.z; xf[7]=a1.w;
                        xf[8]=b0.x; xf[9]=b0.y; xf[10]=b0.z; xf[11]=b0.w; xf[12]=b1.x; xf[13]=b1.y; xf[14]=b1.z; xf[15]=b1.w;
                        #pragma unroll
                        for (uint32_t i = 0u; i < 16u; ++i) xmax = fmaxf(xmax, fabsf(xf[i]));
                    }
                } else {
                    const uint32_t rw0[4] = { q0.x, q0.y, q0.z, q0.w };
                    const uint32_t rw1[4] = { q1.x, q1.y, q1.z, q1.w };
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint16_t a0 = static_cast<uint16_t>(rw0[i] & 0xFFFFu), a1 = static_cast<uint16_t>(rw0[i] >> 16);
                        const uint16_t b0 = static_cast<uint16_t>(rw1[i] & 0xFFFFu), b1 = static_cast<uint16_t>(rw1[i] >> 16);
                        xf[2u * i + 0u] = x_bf16 ? hix2_bf16_bits2f(a0) : hix2_kir::f16_bits_to_f32(a0);
                        xf[2u * i + 1u] = x_bf16 ? hix2_bf16_bits2f(a1) : hix2_kir::f16_bits_to_f32(a1);
                        xf[8u + 2u * i + 0u] = x_bf16 ? hix2_bf16_bits2f(b0) : hix2_kir::f16_bits_to_f32(b0);
                        xf[8u + 2u * i + 1u] = x_bf16 ? hix2_bf16_bits2f(b1) : hix2_kir::f16_bits_to_f32(b1);
                        xmax = fmaxf(xmax, fmaxf(
                            fmaxf(fabsf(xf[2u * i + 0u]), fabsf(xf[2u * i + 1u])),
                            fmaxf(fabsf(xf[8u + 2u * i + 0u]), fabsf(xf[8u + 2u * i + 1u]))));
                    }
                }
                xmax = fmaxf(xmax, hix2_shfl_xor_f32<2>(xmax));
                xmax = fmaxf(xmax, hix2_shfl_xor_f32<1>(xmax));
                const float xsc = (xmax > 0.0f) ? (xmax * (1.0f / 127.0f)) : 0.0f;
                const float xinv = (xsc > 0.0f) ? (1.0f / xsc) : 0.0f;
                s_x[kq_ld * 2u + 0u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[0], xf[1], xf[2], xf[3], xinv) : 0u;
                s_x[kq_ld * 2u + 1u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[4], xf[5], xf[6], xf[7], xinv) : 0u;
                s_x[8u + kq_ld * 2u + 0u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[8], xf[9], xf[10], xf[11], xinv) : 0u;
                s_x[8u + kq_ld * 2u + 1u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[12], xf[13], xf[14], xf[15], xinv) : 0u;
                if (kq_ld == 0u) s_xsc[r_ld] = xsc;
            }
        } else {
            const uint32_t kb0 = (kt << 6) + (kq_ld << 3);
            {
                float wf[16] = {};
                float wmax = 0.0f;
                if (gn_ld < a.n_out) {
                    const uint64_t row = static_cast<uint64_t>(gn_ld) * a.k_in;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (kb0 + i < a.k_in) { wf[i] = hix2_bf16_bits2f(w_base[row + kb0 + i]); wmax = fmaxf(wmax, fabsf(wf[i])); }
                        if (kb0 + 32u + i < a.k_in) { wf[8u + i] = hix2_bf16_bits2f(w_base[row + kb0 + 32u + i]); wmax = fmaxf(wmax, fabsf(wf[8u + i])); }
                    }
                }
                wmax = fmaxf(wmax, hix2_shfl_xor_f32<2>(wmax));
                wmax = fmaxf(wmax, hix2_shfl_xor_f32<1>(wmax));
                const float wsc = (wmax > 0.0f) ? (wmax * (1.0f / 127.0f)) : 0.0f;
                const float winv = (wsc > 0.0f) ? (1.0f / wsc) : 0.0f;
                s_w[kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[0], wf[1], wf[2], wf[3], winv) : 0u;
                s_w[kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[4], wf[5], wf[6], wf[7], winv) : 0u;
                s_w[8u + kq_ld * 2u + 0u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[8], wf[9], wf[10], wf[11], winv) : 0u;
                s_w[8u + kq_ld * 2u + 1u][r_ld] = (winv > 0.0f) ? pack_i8x4(wf[12], wf[13], wf[14], wf[15], winv) : 0u;
                if (kq_ld == 0u) s_wsc[r_ld] = wsc;
            }
            {
                float xf[16] = {};
                float xmax = 0.0f;
                if (gm_ld < a.m_tokens) {
                    const uint64_t row = static_cast<uint64_t>(gm_ld) * a.k_in;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (kb0 + i < a.k_in) {
                            xf[i] = x_f32 ? x_base32[row + kb0 + i] : (x_bf16 ? hix2_bf16_bits2f(x_base16[row + kb0 + i]) : hix2_kir::f16_bits_to_f32(x_base16[row + kb0 + i]));
                            xmax = fmaxf(xmax, fabsf(xf[i]));
                        }
                        if (kb0 + 32u + i < a.k_in) {
                            xf[8u + i] = x_f32 ? x_base32[row + kb0 + 32u + i] : (x_bf16 ? hix2_bf16_bits2f(x_base16[row + kb0 + 32u + i]) : hix2_kir::f16_bits_to_f32(x_base16[row + kb0 + 32u + i]));
                            xmax = fmaxf(xmax, fabsf(xf[8u + i]));
                        }
                    }
                }
                xmax = fmaxf(xmax, hix2_shfl_xor_f32<2>(xmax));
                xmax = fmaxf(xmax, hix2_shfl_xor_f32<1>(xmax));
                const float xsc = (xmax > 0.0f) ? (xmax * (1.0f / 127.0f)) : 0.0f;
                const float xinv = (xsc > 0.0f) ? (1.0f / xsc) : 0.0f;
                s_x[kq_ld * 2u + 0u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[0], xf[1], xf[2], xf[3], xinv) : 0u;
                s_x[kq_ld * 2u + 1u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[4], xf[5], xf[6], xf[7], xinv) : 0u;
                s_x[8u + kq_ld * 2u + 0u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[8], xf[9], xf[10], xf[11], xinv) : 0u;
                s_x[8u + kq_ld * 2u + 1u][r_ld] = (xinv > 0.0f) ? pack_i8x4(xf[12], xf[13], xf[14], xf[15], xinv) : 0u;
                if (kq_ld == 0u) s_xsc[r_ld] = xsc;
            }
        }
        __syncthreads();

        int32_t t_acc[4][4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) t_acc[i][j] = 0;
        }
        #pragma unroll
        for (uint32_t kp = 0u; kp < 16u; ++kp) {
            const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[kp][tm * 4u]);
            const uint4 wv = *reinterpret_cast<const uint4*>(&s_w[kp][tn * 4u]);
            t_acc[0][0] = hix2_kir::kir_dot4_i8(xv.x, wv.x, t_acc[0][0]);
            t_acc[0][1] = hix2_kir::kir_dot4_i8(xv.x, wv.y, t_acc[0][1]);
            t_acc[0][2] = hix2_kir::kir_dot4_i8(xv.x, wv.z, t_acc[0][2]);
            t_acc[0][3] = hix2_kir::kir_dot4_i8(xv.x, wv.w, t_acc[0][3]);
            t_acc[1][0] = hix2_kir::kir_dot4_i8(xv.y, wv.x, t_acc[1][0]);
            t_acc[1][1] = hix2_kir::kir_dot4_i8(xv.y, wv.y, t_acc[1][1]);
            t_acc[1][2] = hix2_kir::kir_dot4_i8(xv.y, wv.z, t_acc[1][2]);
            t_acc[1][3] = hix2_kir::kir_dot4_i8(xv.y, wv.w, t_acc[1][3]);
            t_acc[2][0] = hix2_kir::kir_dot4_i8(xv.z, wv.x, t_acc[2][0]);
            t_acc[2][1] = hix2_kir::kir_dot4_i8(xv.z, wv.y, t_acc[2][1]);
            t_acc[2][2] = hix2_kir::kir_dot4_i8(xv.z, wv.z, t_acc[2][2]);
            t_acc[2][3] = hix2_kir::kir_dot4_i8(xv.z, wv.w, t_acc[2][3]);
            t_acc[3][0] = hix2_kir::kir_dot4_i8(xv.w, wv.x, t_acc[3][0]);
            t_acc[3][1] = hix2_kir::kir_dot4_i8(xv.w, wv.y, t_acc[3][1]);
            t_acc[3][2] = hix2_kir::kir_dot4_i8(xv.w, wv.z, t_acc[3][2]);
            t_acc[3][3] = hix2_kir::kir_dot4_i8(xv.w, wv.w, t_acc[3][3]);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float sx = s_xsc[tm * 4u + i];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                acc[i][j] = fmaf(static_cast<float>(t_acc[i][j]), sx * s_wsc[tn * 4u + j], acc[i][j]);
            }
        }
        __syncthreads();
    }

    const uint32_t out_stride = (a.out_stride != 0u) ? a.out_stride : a.n_out;
    G_CPTR(uint16_t) bias = reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va);
    G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(a.out_va);
    G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t gm = m0 + tm * 4u + i;
        if (gm >= a.m_tokens) continue;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t gn = n0 + tn * 4u + j;
            if (gn < a.n_out) {
                const float v = acc[i][j] + (has_bias ? hix2_bf16_bits2f(bias[gn]) : 0.0f);
                const uint64_t idx = static_cast<uint64_t>(gm) * out_stride + (a.out_row_offset + gn);
                if (out_f32) o32[idx] = v;
                else o16[idx] = hix2_kir::f32_to_f16_bits_rn(v);
            }
        }
    }
}

// Gather BF16 token embeddings into FP16 (optionally broadcast across `aux_u32` iHC streams).
// aux_va = token_ids (uint32_t[m_tokens]), w_va = embed_table BF16 [vocab, k_in].
// Grid: ((k_in + 255) / 256, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_embed_gather_bf16(Hix2Hy41DenseArgs a) {
    const uint32_t d = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (d >= a.k_in || m >= a.m_tokens) return;

    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(a.aux_va)[m];
    uint16_t val = 0u;
    if (tok >= a.out_row_offset && tok < a.out_row_offset + a.n_out) {
        const uint32_t local = tok - a.out_row_offset;
        const uint16_t bf = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va)[static_cast<uint64_t>(local) * a.k_in + d];
        val = hix2_kir::f32_to_f16_bits_rn(hix2_bf16_bits2f(bf));
    }
    const uint32_t streams = (a.aux_u32 > 0u) ? a.aux_u32 : 1u;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    for (uint32_t s = 0u; s < streams; ++s) {
        out[(static_cast<uint64_t>(m) * streams + s) * a.k_in + d] = val;
    }
}

// Plain SwiGLU (no clamp) for dense layer 0, shared experts, and DFly2.1 dense MLP.
// x_va = gate [m, n_out], w_va = up [m, n_out], out_va = silu(g)*u [m, n_out] (FP16).
// Grid: ((n_out + 255) / 256, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_swiglu_plain(Hix2Hy41DenseArgs a) {
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;
    const uint64_t idx = static_cast<uint64_t>(m) * a.n_out + n;
    const float g = hix2_kir::f16_bits_to_f32(reinterpret_cast<G_CPTR(uint16_t)>(a.x_va)[idx]);
    const float u = hix2_kir::f16_bits_to_f32(reinterpret_cast<G_CPTR(uint16_t)>(a.w_va)[idx]);
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[idx] = hix2_kir::f32_to_f16_bits_rn(hix2_kir::silu_f32(g) * u);
}

// Elementwise FP32-accumulated add: out[i] = x[i] + w[i] (FP16/F32 selected by flags & 1).
// When flags & 2 is set, copies FP16 x[i] -> out[i] (used for GPU-only indexer tail copy).
// Grid: ((n_out + 255) / 256, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_add_f16(Hix2Hy41DenseArgs a) {
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;
    const uint64_t idx = static_cast<uint64_t>(m) * a.n_out + n;
    if ((a.flags & 2u) != 0u) {
        reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[idx] = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va)[idx];
        return;
    }
    const float xv = hix2_kir::f16_bits_to_f32(reinterpret_cast<G_CPTR(uint16_t)>(a.x_va)[idx]);
    const float wv = ((a.flags & 1u) != 0u)
        ? reinterpret_cast<G_CPTR(float)>(a.w_va)[idx]
        : hix2_kir::f16_bits_to_f32(reinterpret_cast<G_CPTR(uint16_t)>(a.w_va)[idx]);
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[idx] = hix2_kir::f32_to_f16_bits_rn(xv + wv);
}

// Store compressed latent KV row [kv_lora + qk_rope] into linear or SWA ring slot.
// Supports FP16 (is_int8=0) and per-row symmetric INT8 + FP16 scale (is_int8=1).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_kv_store(Hix2Hy41KvStoreArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    // Avoid multi-CTA races on the same SWA ring slot when a prefill chunk exceeds ring_cap.
    if (a.ring_cap > 0u && (static_cast<uint64_t>(m) + a.ring_cap) < static_cast<uint64_t>(a.m_tokens)) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride = a.kv_lora + a.qk_rope;
    const uint32_t raw_slot = a.slot_base + m;
    const uint32_t slot = (a.ring_cap > 0u) ? (raw_slot % a.ring_cap) : raw_slot;

    G_CPTR(uint16_t) kv_in = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_in_va) + static_cast<uint64_t>(m) * a.kv_lora;
    G_CPTR(uint16_t) kr_in = reinterpret_cast<G_CPTR(uint16_t)>(a.k_rope_va) + static_cast<uint64_t>(m) * a.qk_rope;

    if (a.is_int8 == 0u) {
        G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(a.cache_va) + static_cast<uint64_t>(slot) * stride;
        for (uint32_t d = tid; d < a.kv_lora; d += 256u) dst[d] = kv_in[d];
        for (uint32_t d = tid; d < a.qk_rope; d += 256u) dst[a.kv_lora + d] = kr_in[d];
        return;
    }
    if (a.scale_va == 0ull) return;

    __shared__ float s_max[8];
    __shared__ float s_inv;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    float amax = 0.0f;
    for (uint32_t d = tid; d < stride; d += 256u) {
        const uint16_t b = (d < a.kv_lora) ? kv_in[d] : kr_in[d - a.kv_lora];
        const float v = hix2_kir::f16_bits_to_f32(b);
        if (__builtin_isfinite(v)) amax = fmaxf(amax, fabsf(v));
    }
    const float w_max = hix2_kir::wave_max_f32(amax);
    if (lane == 0u) s_max[wave] = w_max;
    __syncthreads();
    if (tid == 0u) {
        float gmax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (__builtin_isfinite(s_max[w])) gmax = fmaxf(gmax, s_max[w]);
        }
        constexpr float kFp16MinSub = 5.9604644775390625e-8f; // 2^-24
        constexpr float kFp16Max = 65504.0f;
        float sc = kFp16MinSub;
        if (gmax > 0.0f && __builtin_isfinite(gmax)) {
            const float raw_sc = gmax * (1.0f / 127.0f);
            sc = (raw_sc > kFp16MinSub) ? fminf(raw_sc, kFp16Max) : kFp16MinSub;
        }
        const uint16_t sc_h = hix2_kir::f32_to_f16_bits_rn(sc);
        reinterpret_cast<G_PTR(uint16_t)>(a.scale_va)[slot] = sc_h;
        const float sc_q = hix2_kir::f16_bits_to_f32(sc_h);
        s_inv = (gmax > 0.0f && sc_q > 0.0f && __builtin_isfinite(sc_q)) ? (1.0f / sc_q) : 0.0f;
    }
    __syncthreads();

    const float inv = s_inv;
    G_PTR(int8_t) dst = reinterpret_cast<G_PTR(int8_t)>(a.cache_va) + static_cast<uint64_t>(slot) * stride;
    for (uint32_t d = tid; d < stride; d += 256u) {
        const uint16_t b = (d < a.kv_lora) ? kv_in[d] : kr_in[d - a.kv_lora];
        const float v = hix2_kir::f16_bits_to_f32(b);
        int8_t q = 0;
        if (__builtin_isnan(v)) {
            q = 0;
        } else if (__builtin_isinf(v)) {
            q = (v > 0.0f) ? static_cast<int8_t>(127) : static_cast<int8_t>(-127);
        } else if (inv > 0.0f) {
            const float qf = rintf(v * inv);
            const float qc = __builtin_isfinite(qf)
                ? fminf(fmaxf(qf, -127.0f), 127.0f)
                : ((v > 0.0f) ? 127.0f : -127.0f);
            q = static_cast<int8_t>(static_cast<int32_t>(qc));
        }
        dst[d] = q;
    }
}

// TP-vocab-slice FP32 greedy argmax returning (best_val, global_idx = row_offset + local_idx).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_argmax_f32(Hix2Hy41ArgmaxArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (a.n_vocab == 0u) {
        if (tid == 0u) {
            reinterpret_cast<G_PTR(float)>(a.out_val_va)[m] = -__builtin_inff();
            reinterpret_cast<G_PTR(uint32_t)>(a.out_idx_va)[m] = 0xffffffffu;
        }
        return;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    auto is_better = [](float cand_v, uint32_t cand_i, float cur_v, uint32_t cur_i) -> bool {
        if (cand_i == 0xffffffffu || __builtin_isnan(cand_v)) return false;
        if (cur_i == 0xffffffffu) return true;
        return (cand_v > cur_v) || (cand_v == cur_v && cand_i < cur_i);
    };

    G_CPTR(float) row = reinterpret_cast<G_CPTR(float)>(a.logits_va) + static_cast<uint64_t>(m) * a.n_vocab;
    float best_v = -__builtin_inff();
    uint32_t best_i = 0xffffffffu;
    if ((reinterpret_cast<uintptr_t>(row) & 15ull) == 0ull) {
        const uint32_t n_v4 = a.n_vocab >> 2;
        G_CPTR(float4) row_v4 = reinterpret_cast<G_CPTR(float4)>(row);
        for (uint32_t iv = tid; iv < n_v4; iv += 256u) {
            const float4 fv = row_v4[iv];
            const uint32_t i0 = iv << 2;
            if (is_better(fv.x, i0 + 0u, best_v, best_i)) { best_v = fv.x; best_i = i0 + 0u; }
            if (is_better(fv.y, i0 + 1u, best_v, best_i)) { best_v = fv.y; best_i = i0 + 1u; }
            if (is_better(fv.z, i0 + 2u, best_v, best_i)) { best_v = fv.z; best_i = i0 + 2u; }
            if (is_better(fv.w, i0 + 3u, best_v, best_i)) { best_v = fv.w; best_i = i0 + 3u; }
        }
        const uint32_t tail = n_v4 << 2;
        for (uint32_t i = tail + tid; i < a.n_vocab; i += 256u) {
            const float v = row[i];
            if (is_better(v, i, best_v, best_i)) { best_v = v; best_i = i; }
        }
    } else {
        for (uint32_t i = tid; i < a.n_vocab; i += 256u) {
            const float v = row[i];
            if (is_better(v, i, best_v, best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    float ov16 = hix2_shfl_xor_f32<16>(best_v); uint32_t oi16 = hix2_shfl_xor_u32<16>(best_i);
    if (is_better(ov16, oi16, best_v, best_i)) { best_v = ov16; best_i = oi16; }
    float ov8 = hix2_shfl_xor_f32<8>(best_v); uint32_t oi8 = hix2_shfl_xor_u32<8>(best_i);
    if (is_better(ov8, oi8, best_v, best_i)) { best_v = ov8; best_i = oi8; }
    float ov4 = hix2_shfl_xor_f32<4>(best_v); uint32_t oi4 = hix2_shfl_xor_u32<4>(best_i);
    if (is_better(ov4, oi4, best_v, best_i)) { best_v = ov4; best_i = oi4; }
    float ov2 = hix2_shfl_xor_f32<2>(best_v); uint32_t oi2 = hix2_shfl_xor_u32<2>(best_i);
    if (is_better(ov2, oi2, best_v, best_i)) { best_v = ov2; best_i = oi2; }
    float ov1 = hix2_shfl_xor_f32<1>(best_v); uint32_t oi1 = hix2_shfl_xor_u32<1>(best_i);
    if (is_better(ov1, oi1, best_v, best_i)) { best_v = ov1; best_i = oi1; }
    if (lane == 0u) { s_val[wave] = best_v; s_idx[wave] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_val[0];
        uint32_t gi = s_idx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (is_better(s_val[w], s_idx[w], gv, gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        reinterpret_cast<G_PTR(float)>(a.out_val_va)[m] = (gi == 0xffffffffu) ? -__builtin_inff() : gv;
        reinterpret_cast<G_PTR(uint32_t)>(a.out_idx_va)[m] = (gi == 0xffffffffu) ? 0xffffffffu : (a.row_offset + gi);
    }
}

// Split contiguous [m_tokens * aux_u32, n_out + k_in] FP16 tensor into head/tail parts:
//   out_va = [rows, n_out], aux_va = [rows, k_in].
// Used for Q [M*H, 192+64] -> (q_nope, q_rope) and KV_a [M, 512+64] -> (kv_lat, k_rope).
// Routed through hix2-kir uniform buffer descriptors + raw_buffer_{load,store}_b32.
// Requires even (n_out, k_in) and 4-byte row alignment (satisfied by all Hy4.1 shapes).
// Grid: ((n_out + k_in + 255) / 256, m_tokens * aux_u32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_split_pair_f16(Hix2Hy41DenseArgs a) {
    const uint32_t d = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t row = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_rows = a.m_tokens * ((a.aux_u32 > 0u) ? a.aux_u32 : 1u);
    const uint32_t total_d = a.n_out + a.k_in;
    if (((a.n_out | a.k_in) & 1u) != 0u) return;
    if ((d & 1u) != 0u || d >= total_d || row >= n_rows) return;
    const uint32_t total_bytes = total_d * 2u;
    const uint32_t out_bytes = a.n_out * 2u;
    const uint32_t aux_bytes = a.k_in * 2u;
    const auto src_rsrc = hix2_kir::kir_uniform_srsrc(
        a.x_va + static_cast<uint64_t>(row) * total_bytes, total_bytes);
    const uint32_t packed = hix2_kir::kir_raw_buffer_load_b32<hix2_kir::KirCoherency::CACHE_ALL>(
        src_rsrc, d * 2u, 0u);
    if (d < a.n_out) {
        const auto out_rsrc = hix2_kir::kir_uniform_srsrc(
            a.out_va + static_cast<uint64_t>(row) * out_bytes, out_bytes);
        hix2_kir::kir_raw_buffer_store_b32<hix2_kir::KirCoherency::CACHE_ALL>(
            packed, out_rsrc, d * 2u, 0u);
    } else {
        const auto aux_rsrc = hix2_kir::kir_uniform_srsrc(
            a.aux_va + static_cast<uint64_t>(row) * aux_bytes, aux_bytes);
        hix2_kir::kir_raw_buffer_store_b32<hix2_kir::KirCoherency::CACHE_ALL>(
            packed, aux_rsrc, (d - a.n_out) * 2u, 0u);
    }
}

// Convert contiguous V2_PLAIN8 u8 weights to signed int8 (XOR 0x80) for i8_gemm_a8_bm64_bn128.
// Reuses Hix2Hy41DenseArgs: w_va = src u8*, out_va = dst i8*, n_out = ns, k_in = k_cols (both mult of 16).
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_xor80_u8_to_i8(Hix2Hy41DenseArgs a) {
    const uint64_t total_u4 = (static_cast<uint64_t>(a.n_out) * static_cast<uint64_t>(a.k_in)) >> 4;
    G_CPTR(uint4) src = reinterpret_cast<G_CPTR(uint4)>(a.w_va);
    G_PTR(uint4) dst = reinterpret_cast<G_PTR(uint4)>(a.out_va);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ull;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
         i < total_u4; i += stride) {
        const uint4 v = src[i];
        dst[i] = make_uint4(v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u);
    }
}

// High-occupancy V2_PLAIN8 verify GEMV (2 <= m <= 8, 8 channels/CTA, 16 lanes/channel, 2 blk128/iter).
// Grid: (n / 8, 1, 1), Block: (128, 1, 1). Requires n % 8 == 0, k % 256 == 0.
extern "C" __global__ __launch_bounds__(128, 4)
void hix2_hy41_plain8_m8(Hix2FitqGemvA8Args args) {
    G_CPTR(Hix2FitqDesc) d = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    const uint32_t n = d->r_total;
    const uint32_t k = d->k_cols;
    if (args.router_ids_va || args.m_tokens < 2u || args.m_tokens > 8u ||
        d->code != HIX2_FITQ_CODE_V2_PLAIN8 || (k & 255u) || (n & 7u) || args.out_stride < n) return;
    const uint32_t half_wave = static_cast<uint32_t>(threadIdx.x) >> 4;
    const uint32_t h_lane = static_cast<uint32_t>(threadIdx.x) & 15u;
    const uint32_t col = static_cast<uint32_t>(blockIdx.x) * 8u + half_wave;
    if (col >= n) return;
    const uint32_t b_sub = h_lane >> 3;
    const uint32_t t_in_b = h_lane & 7u;
    const uint32_t nt = k >> 4;
    const uint32_t nb = k >> 7;
    G_CPTR(hix2_kir::kir_u32x4) w_row = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(d->qdata_va) + static_cast<uint64_t>(col) * nt;
    G_CPTR(uint4) x_i8 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);

    float sums[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (args.m_tokens == 8u) {
        #pragma unroll 1
        for (uint32_t b = b_sub; b < nb; b += 2u) {
            const uint32_t t = b * 8u + t_in_b;
            const hix2_kir::kir_u32x4 q = hix2_kir::kir_load_u32x4_slc(w_row + t);
            const uint32_t v0 = q[0] ^ 0x80808080u;
            const uint32_t v1 = q[1] ^ 0x80808080u;
            const uint32_t v2 = q[2] ^ 0x80808080u;
            const uint32_t v3 = q[3] ^ 0x80808080u;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                const uint4 xm = x_i8[static_cast<uint64_t>(m) * nt + t];
                int32_t dot = hix2_kir::kir_dot4_i8(v0, xm.x, 0);
                dot = hix2_kir::kir_dot4_i8(v1, xm.y, dot);
                dot = hix2_kir::kir_dot4_i8(v2, xm.z, dot);
                dot = hix2_kir::kir_dot4_i8(v3, xm.w, dot);
                sums[m] = fmaf(static_cast<float>(dot), x_sc[static_cast<uint64_t>(m) * nb + b], sums[m]);
            }
        }
    } else {
        #pragma unroll 1
        for (uint32_t b = b_sub; b < nb; b += 2u) {
            const uint32_t t = b * 8u + t_in_b;
            const hix2_kir::kir_u32x4 q = hix2_kir::kir_load_u32x4_slc(w_row + t);
            const uint32_t v0 = q[0] ^ 0x80808080u;
            const uint32_t v1 = q[1] ^ 0x80808080u;
            const uint32_t v2 = q[2] ^ 0x80808080u;
            const uint32_t v3 = q[3] ^ 0x80808080u;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < args.m_tokens) {
                    const uint4 xm = x_i8[static_cast<uint64_t>(m) * nt + t];
                    int32_t dot = hix2_kir::kir_dot4_i8(v0, xm.x, 0);
                    dot = hix2_kir::kir_dot4_i8(v1, xm.y, dot);
                    dot = hix2_kir::kir_dot4_i8(v2, xm.z, dot);
                    dot = hix2_kir::kir_dot4_i8(v3, xm.w, dot);
                    sums[m] = fmaf(static_cast<float>(dot), x_sc[static_cast<uint64_t>(m) * nb + b], sums[m]);
                }
            }
        }
    }

    const float eff_sc = reinterpret_cast<G_CPTR(float)>(d->eff_scale_va)[col];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        float a = sums[m];
        a += hix2_shfl_xor_f32<8>(a);
        a += hix2_shfl_xor_f32<4>(a);
        a += hix2_shfl_xor_f32<2>(a);
        a += hix2_shfl_xor_f32<1>(a);
        if (h_lane == m && m < args.m_tokens) {
            const uint64_t idx = static_cast<uint64_t>(m) * args.out_stride + col;
            if (args.out_f32) {
                reinterpret_cast<G_PTR(float)>(args.out_va)[idx] = a * eff_sc;
            } else {
                reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[idx] = hix2_kir::f32_to_f16_bits_rn(a * eff_sc);
            }
        }
    }
}

// High-occupancy Wave32 per-128-column activation quantizer (bit-exact parity with fitq2_quant_a8_blk128_impl).
// Grid: (k_blk, n_rows, 1), Block: (32, 1, 1), 0B LDS. Supports rot_in in {1, 128}.
extern "C" __global__ __launch_bounds__(32)
void hix2_hy41_quant_a8_blk128_fast(Hix2FitqQuantA8Blk128Args args) {
    const uint32_t kb = static_cast<uint32_t>(blockIdx.x);
    const uint32_t row = static_cast<uint32_t>(blockIdx.y);
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    if (row >= args.n_rows || kb >= k_blk) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t rot_in = (args.rot_in > 1u) ? args.rot_in : 1u;

    G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * stride;
    G_CPTR(uint32_t) sig = (rot_in > 1u && args.sign_in_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(args.sign_in_va)
        : nullptr;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) +
        (static_cast<uint64_t>(row) * k_cols >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(args.out_sc_va) +
        static_cast<uint64_t>(row) * k_blk;
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va) +
        static_cast<uint64_t>(row) * k_blk;

    const uint32_t col = kb * 128u + lane * 4u;
    float v[4];
    hix2_kir::kir_load_unpacked_signed4(xp, sig, col, k_cols, rot_in == 128u, v);
    if (rot_in == 128u) hix2_fwht_block_wave32_regs(v, lane, 128u);
    hix2_kir::kir_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
}

// High-occupancy Wave32 output Hadamard unrotation (1 CTA per 128-col tile, 0B LDS).
// Grid: (n_cols / 128, n_rows, 1), Block: (32, 1, 1).
// Standard mode (expert_mod != 0xFFFFFFFFu): in-place unrot on y_va (rot_out in 2..128).
// Fused residual-add mode (expert_mod == 0xFFFFFFFFu && is_f32 == 0u):
//   descs_va = add_va, eids_va = dst_va; computes fp16(unrot(y_va)) + add_va -> dst_va.
extern "C" __global__ __launch_bounds__(32)
void hix2_hy41_unrot_out_fast(Hix2FitqUnrotOutArgs args) {
    const uint32_t b128 = static_cast<uint32_t>(blockIdx.x);
    const uint32_t row = static_cast<uint32_t>(blockIdx.y);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t col = b128 * 128u + lane * 4u;
    if (row >= args.n_rows || col + 3u >= args.n_cols) return;

    const uint32_t stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    const uint64_t row_off = static_cast<uint64_t>(row) * stride;
    G_CPTR(uint32_t) osig = (args.out_signs_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(args.out_signs_va)
        : nullptr;

    if (args.expert_mod == 0xffffffffu && args.is_f32 == 0u) {
        const uint2 yv = hix2_kir::kir_load_h4_bits(reinterpret_cast<G_CPTR(uint16_t)>(args.y_va) + row_off + col);
        float v[4];
        hix2_unpack_h2_word(yv.x, v[0], v[1]);
        hix2_unpack_h2_word(yv.y, v[2], v[3]);
        if (args.rot_out > 1u) {
            hix2_fwht_block_wave32_regs(v, lane, args.rot_out);
            if (osig != nullptr) {
                const uint32_t sw = osig[col >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    v[i] = hix2_apply_sign_word(v[i], sw, col + i);
                }
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            v[i] = hix2_kir::f16_bits_to_f32(hix2_kir::f32_to_f16_bits_rn(v[i]));
        }
        const uint2 av = hix2_kir::kir_load_h4_bits(reinterpret_cast<G_CPTR(uint16_t)>(args.descs_va) + row_off + col);
        float a0, a1, a2, a3;
        hix2_unpack_h2_word(av.x, a0, a1);
        hix2_unpack_h2_word(av.y, a2, a3);
        v[0] += a0; v[1] += a1; v[2] += a2; v[3] += a3;
        hix2_kir::kir_store_unrot4(args.eids_va, row_off + col, 0u, v);
        return;
    }

    if (args.rot_out <= 1u) return;
    hix2_kir::kir_unrot_out_128_tile<false, hix2_kir::KirSignMode::SignWordPtr>(
        args.y_va, args.y_va, nullptr, row_off + col, col, 0u, 0u, args.is_f32, lane, args.rot_out, osig, true);
}

// High-occupancy Wave32 MoE unrotate + weighted top-K reduction (1 CTA per 128-col tile, 0B LDS).
// Grid: (n_cols / 128, n_tokens, 1), Block: (32, 1, 1). Exact parity with fitq_moe_unrot_reduce_impl.
extern "C" __global__ __launch_bounds__(32)
void hix2_hy41_moe_unrot_reduce_fast(Hix2FitqMoeUnrotReduceArgs args) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t tok = static_cast<uint32_t>(blockIdx.y);
    if (tok >= args.n_tokens) return;

    const uint32_t b128 = static_cast<uint32_t>(blockIdx.x);
    const uint32_t col = b128 * 128u + lane * 4u;
    if (col + 3u >= args.n_cols) return;

    const uint32_t y_stride = (args.y_stride != 0u) ? args.y_stride : args.n_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    G_CPTR(int32_t) sids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va);
    G_CPTR(int32_t) eids = reinterpret_cast<G_CPTR(int32_t)>(args.eids_va);
    G_CPTR(float) wts = reinterpret_cast<G_CPTR(float)>(args.weights_va);
    G_CPTR(Hix2FitqDesc) descs = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.descs_va);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t t_base = static_cast<uint64_t>(tok) * args.top_k;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        const int32_t pid = (sids != nullptr) ? sids[t_base + k] : static_cast<int32_t>(t_base + k);
        const int32_t eid = hix2_kir::kir_resolve_local_eid(eids[t_base + k], args.expert_mod);
        if (pid < 0 || eid < 0) continue;
        const float wt = wts[t_base + k];
        const Hix2FitqDesc desc = descs[eid];
        const uint64_t p_off = static_cast<uint64_t>(pid) * y_stride + col;

        float v[4];
        if (args.y_f32 != 0u) {
            const float4 fv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(args.y_pairs_va) + p_off);
            v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
        } else {
            const uint2 hv = hix2_kir::kir_load_h4_bits(reinterpret_cast<G_CPTR(uint16_t)>(args.y_pairs_va) + p_off);
            hix2_unpack_h2_word(hv.x, v[0], v[1]);
            hix2_unpack_h2_word(hv.y, v[2], v[3]);
        }
        if (desc.rot_out > 1u) {
            hix2_fwht_block_wave32_regs(v, lane, desc.rot_out);
            if (desc.out_signs_va != 0ull) {
                const uint32_t sw = reinterpret_cast<G_CPTR(uint32_t)>(desc.out_signs_va)[col >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = hix2_apply_sign_word(v[i], sw, col + i);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) acc[i] += wt * v[i];
    }

    const uint64_t out_off = static_cast<uint64_t>(tok) * out_stride + col;
    if (args.accum != 0u) {
        if (args.out_f32 != 0u) {
            const float4 prev = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(args.out_va) + out_off);
            acc[0] += prev.x; acc[1] += prev.y; acc[2] += prev.z; acc[3] += prev.w;
        } else {
            const uint2 prev = hix2_kir::kir_load_h4_bits(reinterpret_cast<G_CPTR(uint16_t)>(args.out_va) + out_off);
            float p0, p1, p2, p3;
            hix2_unpack_h2_word(prev.x, p0, p1);
            hix2_unpack_h2_word(prev.y, p2, p3);
            acc[0] += p0; acc[1] += p1; acc[2] += p2; acc[3] += p3;
        }
    }
    hix2_kir::kir_store_unrot4(args.out_va, out_off, args.out_f32, acc);
}

// High-occupancy Wave32 clamped SwiGLU + unrot128 + re-rot128 + blk128 INT8 quant (0B LDS).
// Grid: (k_cols / 128, n_pairs, 1), Block: (32, 1, 1).
// Exact parity with fitq2_swiglu_load_unrot128_group<true> + hix2_fwht_block_wave32_regs + kir_quantize_blk128_wave32.
extern "C" __global__ __launch_bounds__(32)
void hix2_hy41_clamped_swiglu_quant_fast(Hix2FitqClampedSwigluQuantA8Args a) {
    const Hix2FitqSwigluQuantA8Args args = a.swiglu;
    const uint32_t kb = static_cast<uint32_t>(blockIdx.x);
    const uint32_t p = static_cast<uint32_t>(blockIdx.y);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    if (p >= args.n_pairs || kb >= k_blk) return;

    int32_t eid = 0;
    if (args.sorted_ids_va != 0ull) {
        eid = hix2_kir::kir_resolve_local_eid(
            reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[p],
            args.expert_mod);
        if (eid < 0) {
            if (lane == 0u) {
                reinterpret_cast<G_PTR(float)>(args.out_sc_va)[static_cast<uint64_t>(p) * k_blk + kb] = 0.0f;
                reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va)[static_cast<uint64_t>(p) * k_blk + kb] = 0;
            }
            return;
        }
    }

    uint32_t w13_rot_out = 1u;
    G_CPTR(uint32_t) w13_osig = nullptr;
    if (args.w13_descs_va != 0ull) {
        G_CPTR(Hix2FitqDesc) d13 = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.w13_descs_va) + eid;
        w13_rot_out = (d13->rot_out > 1u) ? d13->rot_out : 1u;
        w13_osig = (d13->out_signs_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(d13->out_signs_va) : nullptr;
    }

    uint32_t w2_rot_in = 1u;
    G_CPTR(uint32_t) w2_isig = nullptr;
    if (args.w2_descs_va != 0ull) {
        G_CPTR(Hix2FitqDesc) d2 = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.w2_descs_va) + eid;
        w2_rot_in = (d2->rot_in > 1u) ? d2->rot_in : 1u;
        w2_isig = (d2->sign_in_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(d2->sign_in_va) : nullptr;
    }
    if (w2_rot_in != 1u && w2_rot_in != 128u) return;

    const uint32_t stride = (args.gate_up_stride != 0u) ? args.gate_up_stride : (2u * k_cols);
    G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_up_va) + static_cast<uint64_t>(p) * stride;
    G_CPTR(uint16_t) up = gp + k_cols;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) +
        (static_cast<uint64_t>(p) * k_cols >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(args.out_sc_va) +
        static_cast<uint64_t>(p) * k_blk;
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va) +
        static_cast<uint64_t>(p) * k_blk;

    const uint32_t col = kb * 128u + lane * 4u;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (col + 3u < k_cols) {
        const uint2 gv = hix2_kir::kir_load_h4_bits(gp + col);
        const uint2 uv = hix2_kir::kir_load_h4_bits(up + col);
        hix2_unpack_h2_word(gv.x, g[0], g[1]);
        hix2_unpack_h2_word(gv.y, g[2], g[3]);
        hix2_unpack_h2_word(uv.x, u[0], u[1]);
        hix2_unpack_h2_word(uv.y, u[2], u[3]);
    }
    if (w13_rot_out > 1u) {
        hix2_fwht_block_wave32_regs(g, lane, w13_rot_out);
        hix2_fwht_block_wave32_regs(u, lane, w13_rot_out);
        if (w13_osig != nullptr && col + 3u < k_cols) {
            const uint32_t gs = w13_osig[col >> 5];
            const uint32_t ucol = k_cols + col;
            const uint32_t us = w13_osig[ucol >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                g[i] = hix2_apply_sign_word(g[i], gs, col + i);
                u[i] = hix2_apply_sign_word(u[i], us, ucol + i);
            }
        }
    }
    const uint32_t isw = (w2_rot_in > 1u && w2_isig != nullptr && col + 3u < k_cols) ? w2_isig[col >> 5] : 0u;
    const float limit = a.limit;
    float v[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        float gv = g[i];
        float uv = u[i];
        if (limit > 0.0f) {
            gv = fminf(gv, limit);
            uv = fminf(fmaxf(uv, -limit), limit);
        }
        float val = (gv / (1.0f + expf(-gv))) * uv;
        val = hix2_round_f16_f(val);
        if (w2_rot_in > 1u && w2_isig != nullptr) val = hix2_apply_sign_word(val, isw, col + i);
        v[i] = val;
    }
    if (w2_rot_in == 128u) hix2_fwht_block_wave32_regs(v, lane, 128u);
    hix2_kir::kir_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
}

// Single-pass expanded-bytes multi-token GEMV (m=2..8) with 4-way K-split and 0 LDS inside K-loop.
// Grid: (n / 32, 1, 1), Block: (128, 1, 1). Reads each weight tile ONCE across all m tokens.
extern "C" __global__ __launch_bounds__(128, 8)
void hix2_hy41_verify_bytes_m8(Hix2FitqGemvA8Args args) {
    G_CPTR(Hix2FitqDesc) d = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    const uint32_t n = d->r_total;
    const uint32_t k = d->k_cols;
    if (args.router_ids_va || args.m_tokens < 2u || args.m_tokens > 8u ||
        (n & 31u) || (k & 127u) || args.out_stride < n) return;

    float shift_c;
    switch (d->code) {
        case HIX2_FITQ_CODE_FQ6:   shift_c = (32768.0f - 30720.0f) / 256.0f; break;
        case HIX2_FITQ_CODE_FQ5P5: shift_c = (32768.0f - 24960.0f) / 256.0f; break;
        case HIX2_FITQ_CODE_FQ5:   shift_c = (32768.0f - 29312.0f) / 256.0f; break;
        case HIX2_FITQ_CODE_FQ4:   shift_c = -7296.0f / 256.0f; break;
        default: return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nk = k >> 7;
    const uint32_t nt = k >> 4;
    const float unit = __builtin_bit_cast(float, d->pad[0]);

    G_CPTR(hix2_kir::kir_u32x4) w =
        reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(d->qdata_va) +
        static_cast<uint64_t>(blockIdx.x) * nk * 256u + lane;
    G_CPTR(uint4) x = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    G_CPTR(float) sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(int32_t) xsum = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va);

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (args.m_tokens == 8u) {
        for (uint32_t b = wave; b < nk; b += 4u) {
            int32_t dot[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            #pragma unroll 1
            for (uint32_t off = 0u; off < 8u; ++off) {
                const uint32_t t = b * 8u + off;
                const hix2_kir::kir_u32x4 a = hix2_kir::kir_load_u32x4_slc(w + t * 32u);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    const uint4 xm = x[static_cast<uint64_t>(m) * nt + t];
                    int32_t dm = dot[m];
                    dm = hix2_kir::kir_dot4_i8(a[0], xm.x, dm);
                    dm = hix2_kir::kir_dot4_i8(a[1], xm.y, dm);
                    dm = hix2_kir::kir_dot4_i8(a[2], xm.z, dm);
                    dm = hix2_kir::kir_dot4_i8(a[3], xm.w, dm);
                    dot[m] = dm;
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                const uint32_t j = m * nk + b;
                acc[m] += (static_cast<float>(dot[m]) + shift_c * static_cast<float>(xsum[j])) * (unit * sc[j]);
            }
        }
    } else {
        for (uint32_t b = wave; b < nk; b += 4u) {
            int32_t dot[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            #pragma unroll 1
            for (uint32_t off = 0u; off < 8u; ++off) {
                const uint32_t t = b * 8u + off;
                const hix2_kir::kir_u32x4 a = hix2_kir::kir_load_u32x4_slc(w + t * 32u);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < args.m_tokens) {
                        const uint4 xm = x[static_cast<uint64_t>(m) * nt + t];
                        int32_t dm = dot[m];
                        dm = hix2_kir::kir_dot4_i8(a[0], xm.x, dm);
                        dm = hix2_kir::kir_dot4_i8(a[1], xm.y, dm);
                        dm = hix2_kir::kir_dot4_i8(a[2], xm.z, dm);
                        dm = hix2_kir::kir_dot4_i8(a[3], xm.w, dm);
                        dot[m] = dm;
                    }
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < args.m_tokens) {
                    const uint32_t j = m * nk + b;
                    acc[m] += (static_cast<float>(dot[m]) + shift_c * static_cast<float>(xsum[j])) * (unit * sc[j]);
                }
            }
        }
    }

    __shared__ float s_acc[4][8][32];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        s_acc[wave][m][lane] = acc[m];
    }
    __syncthreads();

    if (wave == 0u) {
        const uint32_t col = static_cast<uint32_t>(blockIdx.x) * 32u + lane;
        const float eff_sc = reinterpret_cast<G_CPTR(float)>(d->eff_scale_va)[col];
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < args.m_tokens) {
                const float tot = ((s_acc[0][m][lane] + s_acc[1][m][lane]) + s_acc[2][m][lane]) + s_acc[3][m][lane];
                const uint64_t idx = static_cast<uint64_t>(m) * args.out_stride + col;
                if (args.out_f32) {
                    reinterpret_cast<G_PTR(float)>(args.out_va)[idx] = tot * eff_sc;
                } else {
                    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[idx] = hix2_kir::f32_to_f16_bits_rn(tot * eff_sc);
                }
            }
        }
    }
}
