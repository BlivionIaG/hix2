// HIX2-KIR: Hy4.1-Flash dense BF16 linear/LM-head, embed gather, plain SwiGLU,
// residual add, latent KV store (FP16/INT8 linear or SWA ring), and TP-slice argmax.
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mall.h"
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"

// Unquantized BF16 GEMV with optional BF16 bias and FP16/BF16 input, FP16/F32 output.
// flags: bit0 = out_is_f32, bit1 = x_is_bf16, bit2 = has_bias.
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

    G_CPTR(uint16_t) w_row = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va) + static_cast<uint64_t>(n) * a.k_in;
    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.k_in;

    float acc = 0.0f;
    for (uint32_t k = lane; k < a.k_in; k += 32u) {
        const uint16_t xb = x_row[k];
        const float xv = x_bf16 ? hix2_bf16_bits2f(xb) : hix2_kir::f16_bits_to_f32(xb);
        const float wv = hix2_bf16_bits2f(w_row[k]);
        acc = fmaf(xv, wv, acc);
    }
    acc = hix2_kir::wave_sum_f32(acc);
    if (lane == 0u) {
        if (has_bias) {
            acc += hix2_bf16_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.bias_va)[n]);
        }
        const uint64_t idx = static_cast<uint64_t>(m) * a.n_out + (a.out_row_offset + n);
        if (out_f32) {
            reinterpret_cast<G_PTR(float)>(a.out_va)[idx] = acc;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[idx] = hix2_kir::f32_to_f16_bits_rn(acc);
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
// Grid: ((n_out + 255) / 256, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_add_f16(Hix2Hy41DenseArgs a) {
    const uint32_t n = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (n >= a.n_out || m >= a.m_tokens) return;
    const uint64_t idx = static_cast<uint64_t>(m) * a.n_out + n;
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

    __shared__ float s_max[8];
    __shared__ float s_inv;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    float amax = 0.0f;
    for (uint32_t d = tid; d < stride; d += 256u) {
        const uint16_t b = (d < a.kv_lora) ? kv_in[d] : kr_in[d - a.kv_lora];
        amax = fmaxf(amax, fabsf(hix2_kir::f16_bits_to_f32(b)));
    }
    const float w_max = hix2_kir::wave_max_f32(amax);
    if (lane == 0u) s_max[wave] = w_max;
    __syncthreads();
    if (tid == 0u) {
        float gmax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) gmax = fmaxf(gmax, s_max[w]);
        const float sc = (gmax > 1.0e-8f) ? (gmax / 127.0f) : 1.0f;
        reinterpret_cast<G_PTR(uint16_t)>(a.scale_va)[slot] = hix2_kir::f32_to_f16_bits_rn(sc);
        s_inv = 1.0f / sc;
    }
    __syncthreads();

    const float inv = s_inv;
    G_PTR(int8_t) dst = reinterpret_cast<G_PTR(int8_t)>(a.cache_va) + static_cast<uint64_t>(slot) * stride;
    for (uint32_t d = tid; d < stride; d += 256u) {
        const uint16_t b = (d < a.kv_lora) ? kv_in[d] : kr_in[d - a.kv_lora];
        const float qf = rintf(hix2_kir::f16_bits_to_f32(b) * inv);
        const float qc = fminf(fmaxf(qf, -127.0f), 127.0f);
        dst[d] = static_cast<int8_t>(static_cast<int32_t>(qc));
    }
}

// TP-vocab-slice FP32 greedy argmax returning (best_val, global_idx = row_offset + local_idx).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_argmax_f32(Hix2Hy41ArgmaxArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    G_CPTR(float) row = reinterpret_cast<G_CPTR(float)>(a.logits_va) + static_cast<uint64_t>(m) * a.n_vocab;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < a.n_vocab; i += 256u) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    float ov16 = hix2_shfl_xor_f32<16>(best_v); uint32_t oi16 = hix2_shfl_xor_u32<16>(best_i);
    if (ov16 > best_v || (ov16 == best_v && oi16 < best_i)) { best_v = ov16; best_i = oi16; }
    float ov8 = hix2_shfl_xor_f32<8>(best_v); uint32_t oi8 = hix2_shfl_xor_u32<8>(best_i);
    if (ov8 > best_v || (ov8 == best_v && oi8 < best_i)) { best_v = ov8; best_i = oi8; }
    float ov4 = hix2_shfl_xor_f32<4>(best_v); uint32_t oi4 = hix2_shfl_xor_u32<4>(best_i);
    if (ov4 > best_v || (ov4 == best_v && oi4 < best_i)) { best_v = ov4; best_i = oi4; }
    float ov2 = hix2_shfl_xor_f32<2>(best_v); uint32_t oi2 = hix2_shfl_xor_u32<2>(best_i);
    if (ov2 > best_v || (ov2 == best_v && oi2 < best_i)) { best_v = ov2; best_i = oi2; }
    float ov1 = hix2_shfl_xor_f32<1>(best_v); uint32_t oi1 = hix2_shfl_xor_u32<1>(best_i);
    if (ov1 > best_v || (ov1 == best_v && oi1 < best_i)) { best_v = ov1; best_i = oi1; }
    if (lane == 0u) { s_val[wave] = best_v; s_idx[wave] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float gv = s_val[0];
        uint32_t gi = s_idx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        reinterpret_cast<G_PTR(float)>(a.out_val_va)[m] = gv;
        reinterpret_cast<G_PTR(uint32_t)>(a.out_idx_va)[m] = a.row_offset + gi;
    }
}
