#include "hix2_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__gfx1030__)
#define HIX2_RDNA2 1
#define G_PTR(T) T __attribute__((address_space(1))) *
#define G_CPTR(T) const T __attribute__((address_space(1))) *
#else
#define G_PTR(T) T*
#define G_CPTR(T) const T*
#endif

static constexpr int kWave = 32;
static constexpr uint32_t kSeedCol = HIX2_SEED_COL;
static constexpr uint32_t kHashMul = HIX2_HASH_MUL;
static constexpr uint32_t kHeadDim = 128u;
static constexpr uint32_t kDRel = 16u;
static constexpr uint32_t kRecBytesI8 = HIX2_KV_INT8_HEAD_BYTES;

using v2h = __fp16 __attribute__((ext_vector_type(2)));
using v4u32 = uint32_t __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t readfirst_u32(uint32_t v) {
#if defined(HIX2_RDNA2)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ float hw_exp2_f32(float x) {
#if defined(HIX2_RDNA2)
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ void store_nt_f32(float* p, float v) {
#if defined(HIX2_RDNA2)
    __builtin_nontemporal_store(v, reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(p)));
#else
    *p = v;
#endif
}

__device__ __forceinline__ void store_nt_f4(float* p, float a, float b, float c, float d) {
    const f32x4 v = f32x4{a, b, c, d};
#if defined(HIX2_RDNA2)
    __builtin_nontemporal_store(v, reinterpret_cast<G_PTR(f32x4)>(reinterpret_cast<uint64_t>(p)));
#else
    *reinterpret_cast<f32x4*>(p) = v;
#endif
}

__device__ __forceinline__ v2h as_v2h(uint32_t x) {
    return __builtin_bit_cast(v2h, x);
}

__device__ __forceinline__ uint16_t f2h_bits(float v) {
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

__device__ __forceinline__ float h_bits2f(uint16_t b) {
    return __half2float(__builtin_bit_cast(__half, b));
}

__device__ __forceinline__ float round_f16_f(float v) {
    return h_bits2f(f2h_bits(v));
}

__device__ __forceinline__ uint32_t pack_h2_bits(float lo, float hi) {
    return static_cast<uint32_t>(f2h_bits(lo)) | (static_cast<uint32_t>(f2h_bits(hi)) << 16);
}

__device__ __forceinline__ void unpack_h2_word(uint32_t word, float& lo, float& hi) {
    lo = h_bits2f(static_cast<uint16_t>(word & 0xFFFFu));
    hi = h_bits2f(static_cast<uint16_t>(word >> 16));
}

template <int Mask>
__device__ __forceinline__ float shfl_xor_f32(float v) {
#if defined(HIX2_RDNA2)
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (Mask << 10) | 0x1F));
#else
    return __shfl_xor(v, Mask, kWave);
#endif
}

__device__ __forceinline__ float wave_sum(float v) {
    v += shfl_xor_f32<16>(v);
    v += shfl_xor_f32<8>(v);
    v += shfl_xor_f32<4>(v);
    v += shfl_xor_f32<2>(v);
    v += shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ int sdot4_i8(int32_t a, int32_t b, int32_t c) {
#if defined(HIX2_RDNA2)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    int acc = c;
    for (int i = 0; i < 4; ++i) {
        const int av = static_cast<int8_t>((ua >> (i * 8)) & 0xFFu);
        const int bv = static_cast<int8_t>((ub >> (i * 8)) & 0xFFu);
        acc += av * bv;
    }
    return acc;
#endif
}

__device__ __forceinline__ uint32_t v_perm_u32(uint32_t src0, uint32_t src1, uint32_t sel) {
#if defined(HIX2_RDNA2)
    return __builtin_amdgcn_perm(src0, src1, sel);
#else
    uint32_t out = 0u;
    for (int b = 0; b < 4; ++b) {
        const uint32_t idx = (sel >> (b * 8)) & 0xFFu;
        uint32_t byte_val = 0u;
        if (idx < 4u) {
            byte_val = (src1 >> (idx * 8u)) & 0xFFu;
        } else if (idx < 8u) {
            byte_val = (src0 >> ((idx - 4u) * 8u)) & 0xFFu;
        } else if (idx == 0x0Cu) {
            byte_val = 0x00u;
        } else if (idx >= 0x0Du) {
            byte_val = 0xFFu;
        }
        out |= (byte_val << (b * 8));
    }
    return out;
#endif
}

__device__ __forceinline__ float dot2_u32(uint32_t a, uint32_t b, float acc) {
#if defined(HIX2_RDNA2)
    return __builtin_amdgcn_fdot2(as_v2h(a), as_v2h(b), acc, false);
#else
    float a0, a1, b0, b1;
    unpack_h2_word(a, a0, a1);
    unpack_h2_word(b, b0, b1);
    return acc + a0 * b0 + a1 * b1;
#endif
}

__device__ __forceinline__ uint4 load_uint4_slc(const uint4* __restrict__ p, uint32_t use_slc) {
#if defined(HIX2_RDNA2)
    if (use_slc != 0u) {
        const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
#endif
    (void)use_slc;
    return *p;
}

__device__ __forceinline__ uint32_t load_u32_slc(const uint32_t* __restrict__ p) {
#if defined(HIX2_RDNA2)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t compute_attn_split(uint32_t pos, uint32_t window, uint32_t* out_base_lo, uint32_t* out_num_splits) {
    const uint32_t lo = (window > 0u && pos >= window) ? (pos - window + 1u) : 0u;
    const uint32_t span = (pos >= lo) ? (pos - lo + 1u) : 1u;
    uint32_t sh = 4u;
    while (sh < 14u && span > (64u << sh)) {
        ++sh;
    }
    const uint32_t split_kv = 1u << sh;
    const uint32_t base_lo = (lo / split_kv) * split_kv;
    const uint32_t num_splits = (pos >= base_lo) ? ((pos - base_lo) / split_kv + 1u) : 1u;
    *out_base_lo = base_lo;
    *out_num_splits = num_splits;
    return split_kv;
}

__device__ __forceinline__ uint32_t group8_absmax_and_sum(float v0, float v1, float v2, float v3, float& out_fsum) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    float fsum = v0 + v1 + v2 + v3;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o, kWave));
        fsum += __shfl_xor(fsum, o, kWave);
    }
    out_fsum = fsum;
    return __builtin_bit_cast(uint32_t, amax);
}

__device__ __forceinline__ int32_t quant_pack_q4(float v0, float v1, float v2, float v3, float inv_scale) {
    auto q1 = [inv_scale](float x) -> uint32_t {
        int q = static_cast<int>(rintf(x * inv_scale));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    const uint32_t p = q1(v0) | (q1(v1) << 8) | (q1(v2) << 16) | (q1(v3) << 24);
    return static_cast<int32_t>(p);
}

// ---------------------------------------------------------------------------
// 1. Batched Multi-Segment Dense GEMV (FP16 & W8A16 shared weights, batch-invariant)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_batched_dense_multi(Hix2BatchedDenseMultiArgs args) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint4 x_lds[HIX2_MAX_BATCH_DECODE][64];

    const uint32_t b_base = static_cast<uint32_t>(blockIdx.y) * HIX2_MAX_BATCH_DECODE;
    if (args.m_batch == 0u || b_base >= args.m_batch) return;
    const uint32_t B_rem = args.m_batch - b_base;
    const uint32_t B = (B_rem > HIX2_MAX_BATCH_DECODE) ? HIX2_MAX_BATCH_DECODE : B_rem;

    uint32_t tile_idx = static_cast<uint32_t>(blockIdx.x);
    uint32_t seg_i = 0u;
    for (; seg_i < args.num_segs; ++seg_i) {
        const uint32_t seg_tiles = (args.segs[seg_i].n_rows + 3u) >> 2;
        if (tile_idx < seg_tiles) break;
        tile_idx -= seg_tiles;
    }
    if (seg_i >= args.num_segs) return;

    const Hix2BatchedDenseSeg seg = args.segs[seg_i];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = tile_idx * 4u + wave;
    const bool row_valid = (row < seg.n_rows);
    const uint32_t k_cols = args.k_cols;

    float acc[HIX2_MAX_BATCH_DECODE];
    #pragma unroll
    for (uint32_t b = 0u; b < HIX2_MAX_BATCH_DECODE; ++b) acc[b] = 0.0f;

    if (seg.w_scale_va == 0u) {
        // FP16 path: 256 cols per iteration (32 uint4 per batch row)
        const uint32_t n_v4_tot = (k_cols + 7u) >> 3;
        const uint16_t* x_base = reinterpret_cast<const uint16_t*>(seg.x_va) + static_cast<uint64_t>(b_base) * seg.ldx;
        const uint4* w_row = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(seg.w_va) + static_cast<uint64_t>(row) * k_cols);

        for (uint32_t k_v4_base = 0u; k_v4_base < n_v4_tot; k_v4_base += 32u) {
            const uint32_t total_items = B * 32u;
            for (uint32_t idx = tid; idx < total_items; idx += 128u) {
                const uint32_t b = idx >> 5;
                const uint32_t lv4 = idx & 31u;
                const uint32_t gv4 = k_v4_base + lv4;
                x_lds[b][lv4] = (gv4 < n_v4_tot)
                    ? reinterpret_cast<const uint4*>(x_base + static_cast<uint64_t>(b) * seg.ldx)[gv4]
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t gv4 = k_v4_base + lane;
            const bool active_k = row_valid && (gv4 < n_v4_tot);
            const uint4 w4 = active_k ? load_uint4_slc(w_row + gv4, args.use_slc) : make_uint4(0u, 0u, 0u, 0u);

            if (active_k) {
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint4 xv = x_lds[b][lane];
                    float s = acc[b];
                    s = dot2_u32(xv.x, w4.x, s);
                    s = dot2_u32(xv.y, w4.y, s);
                    s = dot2_u32(xv.z, w4.z, s);
                    s = dot2_u32(xv.w, w4.w, s);
                    acc[b] = s;
                }
            }
            __syncthreads();
        }

        if (row_valid) {
            if (seg.out_f32 != 0u) {
                float* out_f = reinterpret_cast<float*>(seg.out_va) + static_cast<uint64_t>(b_base) * seg.ldo;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float tot = wave_sum(acc[b]);
                    if (lane == 0u) out_f[static_cast<uint64_t>(b) * seg.ldo + row] = tot;
                }
            } else {
                uint16_t* out_h = reinterpret_cast<uint16_t*>(seg.out_va) + static_cast<uint64_t>(b_base) * seg.ldo;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float tot = wave_sum(acc[b]);
                    if (lane == 0u) out_h[static_cast<uint64_t>(b) * seg.ldo + row] = f2h_bits(tot);
                }
            }
        }
    } else {
        // W8A16 path: 512 cols per iteration (32 u8-uint4 weight = 64 f16-uint4 x per batch row)
        const uint32_t n_v4_w = (k_cols + 15u) >> 4;
        const uint32_t n_v4_x = (k_cols + 7u) >> 3;
        const uint16_t* x_base = reinterpret_cast<const uint16_t*>(seg.x_va) + static_cast<uint64_t>(b_base) * seg.ldx;
        const uint4* w_row = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(seg.w_va) + static_cast<uint64_t>(row) * k_cols);

        for (uint32_t k_v4_base = 0u; k_v4_base < n_v4_w; k_v4_base += 32u) {
            const uint32_t x_v4_base = k_v4_base * 2u;
            const uint32_t total_items = B * 64u;
            for (uint32_t idx = tid; idx < total_items; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t lv4 = idx & 63u;
                const uint32_t gxv4 = x_v4_base + lv4;
                x_lds[b][lv4] = (gxv4 < n_v4_x)
                    ? reinterpret_cast<const uint4*>(x_base + static_cast<uint64_t>(b) * seg.ldx)[gxv4]
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t gv4_w = k_v4_base + lane;
            const bool active_k = row_valid && (gv4_w < n_v4_w);
            if (active_k) {
                const uint4 w4 = load_uint4_slc(w_row + gv4_w, args.use_slc);
                const uint32_t neg1152 = 0xE480E480u;
                auto dec_pair = [&](uint32_t w_u8_4, uint32_t sel) -> uint32_t {
#if defined(HIX2_RDNA2)
                    const __half2 h = __hadd2(
                        __builtin_bit_cast(__half2, v_perm_u32(0x64646464u, w_u8_4, sel)),
                        __builtin_bit_cast(__half2, neg1152));
                    return __builtin_bit_cast(uint32_t, h);
#else
                    const uint32_t i0 = sel & 0xFFu;
                    const uint32_t i1 = (sel >> 16) & 0xFFu;
                    const float v0 = static_cast<float>(static_cast<int32_t>((w_u8_4 >> (i0 * 8u)) & 0xFFu) - 128);
                    const float v1 = static_cast<float>(static_cast<int32_t>((w_u8_4 >> (i1 * 8u)) & 0xFFu) - 128);
                    return pack_h2_bits(v0, v1);
#endif
                };
                const uint32_t d0 = dec_pair(w4.x, 0x04010400u);
                const uint32_t d1 = dec_pair(w4.x, 0x04030402u);
                const uint32_t d2 = dec_pair(w4.y, 0x04010400u);
                const uint32_t d3 = dec_pair(w4.y, 0x04030402u);
                const uint32_t d4 = dec_pair(w4.z, 0x04010400u);
                const uint32_t d5 = dec_pair(w4.z, 0x04030402u);
                const uint32_t d6 = dec_pair(w4.w, 0x04010400u);
                const uint32_t d7 = dec_pair(w4.w, 0x04030402u);

                for (uint32_t b = 0u; b < B; ++b) {
                    const uint4 xa = x_lds[b][lane * 2u + 0u];
                    const uint4 xb = x_lds[b][lane * 2u + 1u];
                    float s = acc[b];
                    s = dot2_u32(xa.x, d0, s);
                    s = dot2_u32(xa.y, d1, s);
                    s = dot2_u32(xa.z, d2, s);
                    s = dot2_u32(xa.w, d3, s);
                    s = dot2_u32(xb.x, d4, s);
                    s = dot2_u32(xb.y, d5, s);
                    s = dot2_u32(xb.z, d6, s);
                    s = dot2_u32(xb.w, d7, s);
                    acc[b] = s;
                }
            }
            __syncthreads();
        }

        if (row_valid) {
            const float row_sc = reinterpret_cast<const float*>(seg.w_scale_va)[row];
            if (seg.out_f32 != 0u) {
                float* out_f = reinterpret_cast<float*>(seg.out_va) + static_cast<uint64_t>(b_base) * seg.ldo;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float tot = wave_sum(acc[b]) * row_sc;
                    if (lane == 0u) out_f[static_cast<uint64_t>(b) * seg.ldo + row] = tot;
                }
            } else {
                uint16_t* out_h = reinterpret_cast<uint16_t*>(seg.out_va) + static_cast<uint64_t>(b_base) * seg.ldo;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float tot = wave_sum(acc[b]) * row_sc;
                    if (lane == 0u) out_h[static_cast<uint64_t>(b) * seg.ldo + row] = f2h_bits(tot);
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 2. Batched Paged KV Prep (multi-sequence state + block tables): grid=(nkv, m_batch)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_batched_kv_prep_paged(Hix2BatchedKvPrepArgs args) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    __shared__ float lds_sq[4];

    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (kv_h >= args.num_kv_heads || b >= args.m_batch || d >= args.head_dim) return;

    const uint32_t pos = reinterpret_cast<const uint32_t*>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<const uint32_t*>(args.seq_ids_va)[b];
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t channels = args.num_kv_heads * args.head_dim;
    const uint32_t ch = kv_h * args.head_dim + d;
    const uint32_t rec_bytes_i8 = args.head_dim + 4u * (args.head_dim >> 5);
    const uint32_t* blk_tbl = reinterpret_cast<const uint32_t*>(args.block_table_va) + static_cast<uint64_t>(sid) * args.max_l_blocks;
    uint8_t* kv_pool = reinterpret_cast<uint8_t*>(args.kv_pool_va);

    #pragma nounroll
    for (uint32_t side = 0u; side < 2u; ++side) {
        const uint16_t* raw_ptr = reinterpret_cast<const uint16_t*>((side == 0u) ? args.k_raw_va : args.v_raw_va);
        float* st_ptr = reinterpret_cast<float*>((side == 0u) ? args.k_state_va : args.v_state_va) + static_cast<uint64_t>(sid) * 3u * channels;
        const float* w_ptr = reinterpret_cast<const float*>((side == 0u) ? args.k_w_va : args.v_w_va);
        const float* dyn_ptr = reinterpret_cast<const float*>((side == 0u) ? args.dyn_k_va : args.dyn_v_va);

        const float h1 = (pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
        const float h2 = (pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
        const float h3 = (pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;
        const float x0 = h_bits2f(raw_ptr[static_cast<uint64_t>(b) * channels + ch]);

        float val;
        if (args.is_dynamic == 0u) {
            val = (x0 * w_ptr[ch * 4u + 3u] + h1 * w_ptr[ch * 4u + 2u] +
                   h2 * w_ptr[ch * 4u + 1u] + h3 * w_ptr[ch * 4u + 0u] + x0) * rsqrtf(5.0f);
        } else {
            const uint64_t d_off = (static_cast<uint64_t>(b) * args.num_kv_heads + kv_h) * 4u;
            val = (x0 * (w_ptr[0u * channels + ch] + dyn_ptr[d_off + 0u]) +
                   h1 * (w_ptr[1u * channels + ch] + dyn_ptr[d_off + 1u]) +
                   h2 * (w_ptr[2u * channels + ch] + dyn_ptr[d_off + 2u]) +
                   h3 * (w_ptr[3u * channels + ch] + dyn_ptr[d_off + 3u]) + x0) * (1.0f / 3.0f);
        }

        const float wsum = wave_sum(val * val);
        __syncthreads();
        if (lane == 0u) lds_sq[wave] = wsum;
        __syncthreads();
        const float tot_sq = lds_sq[0] + lds_sq[1] + lds_sq[2] + lds_sq[3];
        const float mul = (side == 0u)
            ? fminf(1.0f, args.qk_clip / (sqrtf(tot_sq) + 1.0e-6f))
            : rsqrtf(tot_sq / static_cast<float>(args.head_dim) + args.rms_eps);
        const float norm_val = val * mul;

        const uint32_t eff_pos = (args.window > 0u) ? (pos & (args.window - 1u)) : pos;
        const uint32_t phys_blk = blk_tbl[eff_pos / args.block_size];
        const uint32_t slot = eff_pos % args.block_size;
        const uint64_t head_slot = ((static_cast<uint64_t>(phys_blk) * args.block_size + slot) * args.num_kv_heads + kv_h) * 2u + side;

        if (args.kv_mode == HIX2_KV_MODE_FP16) {
            reinterpret_cast<uint16_t*>(kv_pool)[head_slot * args.head_dim + d] = f2h_bits(norm_val);
        } else {
            float lo = norm_val, hi = norm_val;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                lo = fminf(lo, __shfl_xor(lo, off, kWave));
                hi = fmaxf(hi, __shfl_xor(hi, off, kWave));
            }
            const float zero = 0.5f * (lo + hi);
            const float scale = fmaxf((hi - lo) * (1.0f / 254.0f), 1.0e-6f);
            const uint32_t meta_word = pack_h2_bits(scale, zero);
            float s_q, z_q;
            unpack_h2_word(meta_word, s_q, z_q);
            int qi = static_cast<int>(rintf((norm_val - z_q) / s_q));
            qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
            const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
            const uint32_t base_l = (lane & 7u) * 4u;
            const uint32_t packed4 =
                __shfl(qb, static_cast<int>(base_l + 0u), kWave) |
                (__shfl(qb, static_cast<int>(base_l + 1u), kWave) << 8) |
                (__shfl(qb, static_cast<int>(base_l + 2u), kWave) << 16) |
                (__shfl(qb, static_cast<int>(base_l + 3u), kWave) << 24);
            uint8_t* rec = kv_pool + head_slot * rec_bytes_i8;
            if (lane < 8u) reinterpret_cast<uint32_t*>(rec + wave * 32u)[lane] = packed4;
            if (lane == 0u) *reinterpret_cast<uint32_t*>(rec + args.head_dim + wave * 4u) = meta_word;
        }

        st_ptr[0u * channels + ch] = x0;
        st_ptr[1u * channels + ch] = h1;
        st_ptr[2u * channels + ch] = h2;
    }
#endif
}

// ---------------------------------------------------------------------------
// 3. Batched Split-KV Paged Relative Attention: grid=(num_heads, max_splits_launch, m_batch)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(kWave)
void hix2_batched_rel_attn_split(Hix2BatchedAttnSplitArgs args) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t rel_lds[8];

    const uint32_t q_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t b = static_cast<uint32_t>(blockIdx.z);
    if (q_h >= args.num_heads || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<const uint32_t*>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<const uint32_t*>(args.seq_ids_va)[b];
    uint32_t base_lo = 0u, num_splits_b = 1u;
    const uint32_t split_kv = compute_attn_split(pos, args.window, &base_lo, &num_splits_b);
    if (s_idx >= num_splits_b) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lo = (args.window > 0u && pos >= args.window) ? (pos - args.window + 1u) : 0u;
    const uint32_t chunk_lo = base_lo + s_idx * split_kv;
    const uint32_t chunk_hi = chunk_lo + split_kv;
    const uint32_t p_lo = (lo > chunk_lo) ? lo : chunk_lo;
    const uint32_t p_hi = ((pos + 1u) < chunk_hi) ? (pos + 1u) : chunk_hi;

    const uint64_t split_slot = (static_cast<uint64_t>(b) * args.num_heads + q_h) * args.max_splits + s_idx;
    float* split_m = reinterpret_cast<float*>(args.split_m_va);
    float* split_l = reinterpret_cast<float*>(args.split_l_va);
    float* split_o = reinterpret_cast<float*>(args.split_o_va);

    if (p_lo >= p_hi) {
        if (lane == 0u) {
            split_m[split_slot] = -1.0e30f;
            split_l[split_slot] = 0.0f;
        }
        for (int i = 0; i < 4; ++i) {
            split_o[split_slot * args.head_dim + lane * 4u + i] = 0.0f;
        }
        return;
    }

    const uint32_t groups = args.num_heads / args.num_kv_heads;
    const uint32_t kv_h = q_h / groups;
    const float tau = (args.window == 0u)
        ? (1.0f + args.log_alpha * logf(fmaxf(static_cast<float>(pos + 1u) / args.log_n_floor, 1.0f)))
        : 1.0f;

    const uint16_t* q_raw = reinterpret_cast<const uint16_t*>(args.q_raw_va);
    const float* q_scale = reinterpret_cast<const float*>(args.q_scale_va);
    const uint64_t q_off = (static_cast<uint64_t>(b) * args.num_heads + q_h) * args.head_dim + lane * 4u;
    const uint64_t qs_off = static_cast<uint64_t>(q_h) * args.head_dim + lane * 4u;
    float qf[4];
    float q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qf[i] = h_bits2f(q_raw[q_off + i]) * q_scale[qs_off + i];
        q_sq += qf[i] * qf[i];
    }
    const float q_clip_mul = fminf(1.0f, args.qk_clip / (sqrtf(wave_sum(q_sq)) + 1.0e-6f));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float y = round_f16_f(qf[i] * q_clip_mul);
        if (args.window == 0u) y = round_f16_f(y * tau);
        qf[i] = y;
    }

    const uint16_t* rel_raw = reinterpret_cast<const uint16_t*>(args.rel_raw_va);
    const float* rel_scale = reinterpret_cast<const float*>(args.rel_scale_va);
    const uint64_t r_off = (static_cast<uint64_t>(b) * args.num_heads + q_h) * args.d_rel;
    const uint64_t rs_off = static_cast<uint64_t>(q_h) * args.d_rel;
    const float rv = (lane < args.d_rel) ? (h_bits2f(rel_raw[r_off + lane]) * rel_scale[rs_off + lane]) : 0.0f;
    const float r_clip_mul = fminf(1.0f, args.rel_clip / (sqrtf(wave_sum(rv * rv)) + 1.0e-6f));
    float rv_norm = (lane < args.d_rel) ? round_f16_f(rv * r_clip_mul) : 0.0f;
    if (args.window == 0u && lane < args.d_rel) rv_norm = round_f16_f(rv_norm * tau);
    const float rv_hi = __shfl_xor(rv_norm, 1, kWave);
    if ((lane & 1u) == 0u && (lane >> 1) < 8u) {
        rel_lds[lane >> 1] = pack_h2_bits(rv_norm, rv_hi);
    }
    __syncthreads();

    const float attn_scale = rsqrtf(static_cast<float>(args.head_dim));
    const uint32_t* rel_proj_u32 = reinterpret_cast<const uint32_t*>(args.rel_proj_t_va);
    const uint8_t* kv_pool = reinterpret_cast<const uint8_t*>(args.kv_pool_va);
    const uint32_t* blk_tbl = reinterpret_cast<const uint32_t*>(args.block_table_va) + static_cast<uint64_t>(sid) * args.max_l_blocks;
    const uint32_t rec_bytes_i8 = args.head_dim + 4u * (args.head_dim >> 5);

    uint32_t q_p0 = 0u, q_p1 = 0u;
    int32_t q_i8x4 = 0;
    float q_sc_g = 0.0f;
    float q_fsum_g = 0.0f;
    if (args.kv_mode == HIX2_KV_MODE_FP16) {
        q_p0 = pack_h2_bits(qf[0], qf[1]);
        q_p1 = pack_h2_bits(qf[2], qf[3]);
    } else {
        const float amax = __builtin_bit_cast(float, group8_absmax_and_sum(qf[0], qf[1], qf[2], qf[3], q_fsum_g));
        q_sc_g = amax * (1.0f / 127.0f);
        const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        q_i8x4 = quant_pack_q4(qf[0], qf[1], qf[2], qf[3], q_inv);
    }

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const uint32_t g_idx = lane >> 3;
    const uint32_t sub_lane = lane & 7u;

    for (uint32_t p = p_lo; p < p_hi; ++p) {
        const uint32_t eff_p = (args.window > 0u) ? (p & (args.window - 1u)) : p;
        const uint32_t phys_blk = blk_tbl[eff_p / args.block_size];
        const uint32_t slot = eff_p % args.block_size;
        const uint64_t k_head_slot = ((static_cast<uint64_t>(phys_blk) * args.block_size + slot) * args.num_kv_heads + kv_h) * 2u;

        float dot_qk;
        if (args.kv_mode == HIX2_KV_MODE_FP16) {
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(kv_pool) + k_head_slot * args.head_dim);
            const uint32_t kp0 = k_u32[lane * 2u + 0u];
            const uint32_t kp1 = k_u32[lane * 2u + 1u];
            float d_part = 0.0f;
            d_part = dot2_u32(q_p0, kp0, d_part);
            d_part = dot2_u32(q_p1, kp1, d_part);
            dot_qk = wave_sum(d_part);
        } else {
            const uint8_t* k_rec = kv_pool + k_head_slot * rec_bytes_i8;
            const int32_t k_i8x4 = reinterpret_cast<const int32_t*>(k_rec)[lane];
            const uint32_t k_meta = *reinterpret_cast<const uint32_t*>(k_rec + args.head_dim + g_idx * 4u);
            float k_sc, k_zp;
            unpack_h2_word(k_meta, k_sc, k_zp);
            int g_dot = sdot4_i8(q_i8x4, k_i8x4, 0);
            g_dot += __shfl_xor(g_dot, 4, kWave);
            g_dot += __shfl_xor(g_dot, 2, kWave);
            g_dot += __shfl_xor(g_dot, 1, kWave);
            const float g_prod = (q_sc_g * k_sc) * static_cast<float>(g_dot);
            const float g_val = (sub_lane == 0u) ? fmaf(k_zp, q_fsum_g, g_prod) : 0.0f;
            dot_qk = wave_sum(g_val);
        }

        float score = dot_qk * attn_scale;
        const uint32_t dist = pos - p;
        if (dist < args.rel_extent) {
            float rb_part = 0.0f;
            if (lane < (args.d_rel / 2u)) {
                const uint32_t r_w = rel_lds[lane];
                const uint32_t p_w = rel_proj_u32[static_cast<uint64_t>(dist) * (args.d_rel / 2u) + lane];
                rb_part = dot2_u32(r_w, p_w, 0.0f);
            }
            rb_part += __shfl_xor(rb_part, 1, kWave);
            rb_part += __shfl_xor(rb_part, 2, kWave);
            rb_part += __shfl_xor(rb_part, 4, kWave);
            score += __shfl(rb_part, 0, kWave);
        }

        const float new_m = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
        const float pv = expf(score - new_m);
        l_sum = l_sum * alpha + pv;

        if (args.kv_mode == HIX2_KV_MODE_FP16) {
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(kv_pool) + (k_head_slot + 1u) * args.head_dim);
            const uint32_t vp0 = v_u32[lane * 2u + 0u];
            const uint32_t vp1 = v_u32[lane * 2u + 1u];
            o0 = fmaf(o0, alpha, pv * h_bits2f(static_cast<uint16_t>(vp0 & 0xFFFFu)));
            o1 = fmaf(o1, alpha, pv * h_bits2f(static_cast<uint16_t>(vp0 >> 16)));
            o2 = fmaf(o2, alpha, pv * h_bits2f(static_cast<uint16_t>(vp1 & 0xFFFFu)));
            o3 = fmaf(o3, alpha, pv * h_bits2f(static_cast<uint16_t>(vp1 >> 16)));
        } else {
            const uint8_t* v_rec = kv_pool + (k_head_slot + 1u) * rec_bytes_i8;
            const uint32_t v_i8x4 = reinterpret_cast<const uint32_t*>(v_rec)[lane];
            const uint32_t v_meta = *reinterpret_cast<const uint32_t*>(v_rec + args.head_dim + g_idx * 4u);
            float v_sc, v_zp;
            unpack_h2_word(v_meta, v_sc, v_zp);
            const float vv0 = static_cast<float>(static_cast<int8_t>(v_i8x4 & 0xFFu)) * v_sc + v_zp;
            const float vv1 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 8) & 0xFFu)) * v_sc + v_zp;
            const float vv2 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 16) & 0xFFu)) * v_sc + v_zp;
            const float vv3 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 24) & 0xFFu)) * v_sc + v_zp;
            o0 = fmaf(o0, alpha, pv * vv0);
            o1 = fmaf(o1, alpha, pv * vv1);
            o2 = fmaf(o2, alpha, pv * vv2);
            o3 = fmaf(o3, alpha, pv * vv3);
        }
        m_max = new_m;
    }

    if (lane == 0u) {
        split_m[split_slot] = m_max;
        split_l[split_slot] = l_sum;
    }
    const uint64_t out_base = split_slot * args.head_dim + lane * 4u;
    split_o[out_base + 0u] = o0;
    split_o[out_base + 1u] = o1;
    split_o[out_base + 2u] = o2;
    split_o[out_base + 3u] = o3;
#endif
}

// ---------------------------------------------------------------------------
// 4. Batched Split-KV Reduce: grid=(num_heads, m_batch)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_batched_rel_attn_reduce(Hix2BatchedAttnReduceArgs args) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    const uint32_t q_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (q_h >= args.num_heads || b >= args.m_batch || d >= args.head_dim) return;

    const uint32_t pos = reinterpret_cast<const uint32_t*>(args.seq_pos_va)[b];
    uint32_t base_lo = 0u, num_splits_b = 1u;
    if (args.override_num_splits > 0u) {
        num_splits_b = args.override_num_splits;
    } else {
        (void)compute_attn_split(pos, args.window, &base_lo, &num_splits_b);
    }

    const uint64_t head_slot = static_cast<uint64_t>(b) * args.num_heads + q_h;
    const float* split_m = reinterpret_cast<const float*>(args.split_m_va);
    const float* split_l = reinterpret_cast<const float*>(args.split_l_va);
    const float* split_o = reinterpret_cast<const float*>(args.split_o_va);
    const float* sinks = reinterpret_cast<const float*>(args.sinks_va);
    const uint16_t* gate_raw = reinterpret_cast<const uint16_t*>(args.gate_raw_va);
    uint16_t* out = reinterpret_cast<uint16_t*>(args.out_va);

    float m_tot = sinks[head_slot];
    float l_tot = 1.0f;
    float o_tot = 0.0f;

    for (uint32_t s = 0u; s < num_splits_b; ++s) {
        const uint64_t ss = head_slot * args.max_splits + s;
        const float l_s = split_l[ss];
        if (l_s <= 0.0f) continue;
        const float m_s = split_m[ss];
        const float new_m = fmaxf(m_tot, m_s);
        const float a_tot = expf(m_tot - new_m);
        const float a_s = expf(m_s - new_m);
        l_tot = l_tot * a_tot + l_s * a_s;
        o_tot = o_tot * a_tot + split_o[ss * args.head_dim + d] * a_s;
        m_tot = new_m;
    }

    const uint64_t out_idx = head_slot * args.head_dim + d;
    const float g = 1.0f / (1.0f + expf(-h_bits2f(gate_raw[out_idx])));
    out[out_idx] = f2h_bits((o_tot / l_tot) * g);
#endif
}

// ---------------------------------------------------------------------------
// 5. Batched post_attn SConv + state commit + residual: grid=((H+255)/256, m_batch)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_batched_sconv_res(Hix2BatchedSconvResArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t H = args.hidden_size;
    if (c >= H || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<const uint32_t*>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<const uint32_t*>(args.seq_ids_va)[b];
    const uint16_t* o_out = reinterpret_cast<const uint16_t*>(args.o_out_va);
    float* ast = reinterpret_cast<float*>(args.attn_state_va) + static_cast<uint64_t>(sid) * 3u * H;
    const float* cw = reinterpret_cast<const float*>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    const float x0 = h_bits2f(o_out[static_cast<uint64_t>(b) * H + c]);
    const float h1 = (pos >= 1u) ? ast[0u * H + c] : 0.0f;
    const float h2 = (pos >= 2u) ? ast[1u * H + c] : 0.0f;
    const float h3 = (pos >= 3u) ? ast[2u * H + c] : 0.0f;

    const float pa = (x0 * cw[3] + h1 * cw[2] + h2 * cw[1] + h3 * cw[0] + x0) * rsqrtf(5.0f);
    ast[0u * H + c] = x0;
    ast[1u * H + c] = h1;
    ast[2u * H + c] = h2;

    const uint64_t idx = static_cast<uint64_t>(b) * H + c;
    const float hv = reinterpret_cast<const float*>(args.hidden_va)[idx];
    float* res = reinterpret_cast<float*>(args.residual_va);
    if (args.is_boundary != 0u) {
        float* bs = reinterpret_cast<float*>(args.block_states_va) + static_cast<uint64_t>(args.n_blocks) * args.block_stride_elems;
        bs[idx] = hv;
        res[idx] = pa;
    } else {
        res[idx] = hv + pa;
    }
}

// ---------------------------------------------------------------------------
// 5a-f32. Batched post_attn SConv + state commit + boundary block save + residual
//         FP32 o_out input (reduced across TP ranks, rounded to FP16 before SConv)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_batched_sconv_res_attn_f32(Hix2BatchedSconvResArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t H = args.hidden_size;
    if (c >= H || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<const uint32_t*>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<const uint32_t*>(args.seq_ids_va)[b];
    const float x0 = round_f16_f(reinterpret_cast<const float*>(args.o_out_va)[static_cast<uint64_t>(b) * H + c]);
    float* ast = reinterpret_cast<float*>(args.attn_state_va) + static_cast<uint64_t>(sid) * 3u * H;
    const float* cw = reinterpret_cast<const float*>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    const float h1 = (pos >= 1u) ? ast[0u * H + c] : 0.0f;
    const float h2 = (pos >= 2u) ? ast[1u * H + c] : 0.0f;
    const float h3 = (pos >= 3u) ? ast[2u * H + c] : 0.0f;

    const float pa = (x0 * cw[3] + h1 * cw[2] + h2 * cw[1] + h3 * cw[0] + x0) * rsqrtf(5.0f);
    ast[0u * H + c] = x0;
    ast[1u * H + c] = h1;
    ast[2u * H + c] = h2;

    const uint64_t idx = static_cast<uint64_t>(b) * H + c;
    const float hv = reinterpret_cast<const float*>(args.hidden_va)[idx];
    float* res = reinterpret_cast<float*>(args.residual_va);
    if (args.is_boundary != 0u) {
        float* bs = reinterpret_cast<float*>(args.block_states_va) + static_cast<uint64_t>(args.n_blocks) * args.block_stride_elems;
        bs[idx] = hv;
        res[idx] = pa;
    } else {
        res[idx] = hv + pa;
    }
}

// ---------------------------------------------------------------------------
// 5b. Batched post_mlp SConv + state commit + residual (FP32 input after TP AR): grid=((H+255)/256, m_batch)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_batched_sconv_res_f32(Hix2BatchedSconvResArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t H = args.hidden_size;
    if (c >= H || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<const uint32_t*>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<const uint32_t*>(args.seq_ids_va)[b];
    const float x0 = reinterpret_cast<const float*>(args.o_out_va)[static_cast<uint64_t>(b) * H + c];
    float* mst = reinterpret_cast<float*>(args.attn_state_va) + static_cast<uint64_t>(sid) * 3u * H;
    const float* cw = reinterpret_cast<const float*>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    const float h1 = (pos >= 1u) ? mst[0u * H + c] : 0.0f;
    const float h2 = (pos >= 2u) ? mst[1u * H + c] : 0.0f;
    const float h3 = (pos >= 3u) ? mst[2u * H + c] : 0.0f;
    const float pm = (x0 * cw[3] + h1 * cw[2] + h2 * cw[1] + h3 * cw[0] + x0) * rsqrtf(5.0f);
    mst[0u * H + c] = x0;
    mst[1u * H + c] = h1;
    mst[2u * H + c] = h2;

    const uint64_t idx = static_cast<uint64_t>(b) * H + c;
    const float hv = reinterpret_cast<const float*>(args.residual_va)[idx];
    reinterpret_cast<float*>(args.hidden_va)[idx] = hv + pm;
}

// ---------------------------------------------------------------------------
// 6. Batched MoE Bucket Sort (zero host sync): grid=(1), block=(256)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_batched_moe_group(Hix2BatchedMoeGroupArgs args) {
    __shared__ uint32_t counts[128];
    __shared__ uint32_t cursors[128];
    if (threadIdx.x != 0u) return;
    const uint32_t pairs = args.m_batch * args.top_k;
    const uint32_t emod = args.expert_mod;
    const uint32_t* rids = reinterpret_cast<const uint32_t*>(args.router_ids_va);
    uint32_t* act_exps = reinterpret_cast<uint32_t*>(args.active_experts_va);
    uint32_t* offsets = reinterpret_cast<uint32_t*>(args.expert_offsets_va);
    uint32_t* exp_pairs = reinterpret_cast<uint32_t*>(args.expert_pairs_va);
    uint32_t* num_active = reinterpret_cast<uint32_t*>(args.num_active_va);

    for (uint32_t e = 0u; e < emod; ++e) {
        counts[e] = 0u;
        cursors[e] = 0u;
    }
    for (uint32_t p = 0u; p < pairs; ++p) {
        counts[rids[p] % emod] += 1u;
    }
    uint32_t na = 0u;
    uint32_t cur = 0u;
    for (uint32_t e = 0u; e < emod; ++e) {
        if (counts[e] > 0u) {
            act_exps[na] = e;
            offsets[na] = cur;
            cursors[e] = cur;
            cur += counts[e];
            na += 1u;
        }
    }
    offsets[na] = cur;
    *num_active = na;
    for (uint32_t p = 0u; p < pairs; ++p) {
        const uint32_t e = rids[p] % emod;
        exp_pairs[cursors[e]++] = p;
    }
}

// ---------------------------------------------------------------------------
// 7. Batched MoE FWHT-128 DPP + Optional Softcapped SwiGLU: grid=(pairs), block=(256)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fwht128_wave32(
    float v0, float v1, float v2, float v3, int lane,
    float& r0, float& r1, float& r2, float& r3) {
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    float b0 = a0 + a2;
    float b1 = a1 + a3;
    float b2 = a0 - a2;
    float b3 = a1 - a3;

    #pragma unroll
    for (int bit = 1; bit < kWave; bit <<= 1) {
        const float sgn = (lane & bit) ? -1.0f : 1.0f;
        b0 = sgn * b0 + __shfl_xor(b0, bit, kWave);
        b1 = sgn * b1 + __shfl_xor(b1, bit, kWave);
        b2 = sgn * b2 + __shfl_xor(b2, bit, kWave);
        b3 = sgn * b3 + __shfl_xor(b3, bit, kWave);
    }

    constexpr float inv_sqrt128 = 0.08838834764831844f;
    r0 = b0 * inv_sqrt128;
    r1 = b1 * inv_sqrt128;
    r2 = b2 * inv_sqrt128;
    r3 = b3 * inv_sqrt128;
}

extern "C" __global__ __launch_bounds__(256)
void hix2_batched_moe_fwht_scale(Hix2BatchedMoeFwhtArgs args) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    const uint32_t p = static_cast<uint32_t>(blockIdx.x);
    if (p >= args.pairs) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const int lane = static_cast<int>(tid & 31u);

    const uint32_t rids_p = reinterpret_cast<const uint32_t*>(args.router_ids_va)[p];
    const uint32_t eid = rids_p % args.expert_mod;
    const Hix2Hi2ExpertDesc* descs = reinterpret_cast<const Hix2Hi2ExpertDesc*>(args.experts_desc_va);
    const uint16_t* inv_cs = reinterpret_cast<const uint16_t*>(descs[eid].inv_col_scale_va);
    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(args.x_va);
    uint16_t* y_ptr = reinterpret_cast<uint16_t*>(args.y_rot_va) + static_cast<uint64_t>(p) * args.k_pad;

    const uint32_t src_tok = p / args.x_src_div;
    const uint32_t n_tiles = args.k_pad / HIX2_TILE;

    for (uint32_t t = wave; t < n_tiles; t += 8u) {
        const uint32_t tile_col = t * HIX2_TILE + static_cast<uint32_t>(lane * 4);
        float v[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t c = tile_col + j;
            if (args.use_swiglu != 0u) {
                if (c >= args.act_off && c < args.act_off + args.k_len) {
                    const uint32_t c_loc = c - args.act_off;
                    const uint64_t base = static_cast<uint64_t>(p) * (2u * args.k_len);
                    const float g = h_bits2f(x_ptr[base + c_loc]);
                    const float u = h_bits2f(x_ptr[base + args.k_len + c_loc]);
                    const float gc = tanhf(g / args.gate_cap) * args.gate_cap;
                    const float uc = tanhf(u / args.up_cap) * args.up_cap;
                    float fv = round_f16_f(gc * (1.0f / (1.0f + expf(-g))) * uc);
                    if (inv_cs != nullptr) fv *= h_bits2f(inv_cs[c]);
                    const uint32_t sbit = ((kSeedCol ^ (args.col_off + c)) * kHashMul) & 0x80000000u;
                    v[j] = __uint_as_float(__float_as_uint(fv) ^ sbit);
                } else {
                    v[j] = 0.0f;
                }
            } else if (c < args.k_len) {
                float fv = h_bits2f(x_ptr[static_cast<uint64_t>(src_tok) * args.k_len + c]);
                if (inv_cs != nullptr) fv *= h_bits2f(inv_cs[c]);
                const uint32_t sbit = ((kSeedCol ^ c) * kHashMul) & 0x80000000u;
                v[j] = __uint_as_float(__float_as_uint(fv) ^ sbit);
            } else {
                v[j] = 0.0f;
            }
        }

        float r0, r1, r2, r3;
        fwht128_wave32(v[0], v[1], v[2], v[3], lane, r0, r1, r2, r3);
        const __half2 o01 = __halves2half2(__float2half_rn(r0), __float2half_rn(r1));
        const __half2 o23 = __halves2half2(__float2half_rn(r2), __float2half_rn(r3));
        uint2 out;
        out.x = __builtin_bit_cast(uint32_t, o01);
        out.y = __builtin_bit_cast(uint32_t, o23);
        *reinterpret_cast<uint2*>(y_ptr + tile_col) = out;
    }
#endif
}

// ---------------------------------------------------------------------------
// 8. Grouped HI2 v4.1 Batched GEMV (shared weights, unified decode8 path -> bit-exact)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t hi2_decode_i3_pair(
    uint32_t m2, uint32_t s2,
    uint32_t pos_lo, uint32_t pos_hi, uint32_t neg_lo, uint32_t neg_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = v_perm_u32(pos_hi, pos_lo, m_sel);
    const uint32_t n = v_perm_u32(neg_hi, neg_lo, m_sel);
    const uint32_t s_sel = 0x03020100u | ((s2 & 1u) * 0x0404u) | ((s2 & 2u) << 17) | ((s2 & 2u) << 25);
    return v_perm_u32(n, p, s_sel);
}

__device__ __forceinline__ uint32_t hi2_decode_i3_pair_sym(
    uint32_t m2, uint32_t s2, uint32_t pos_lo, uint32_t pos_hi) {
    const uint32_t m0 = m2 & 3u;
    const uint32_t m1 = (m2 >> 2) & 3u;
    const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
    const uint32_t p = v_perm_u32(pos_hi, pos_lo, m_sel);
    const uint32_t sign_xor = ((s2 & 1u) << 15) | ((s2 & 2u) << 30);
    return p ^ sign_xor;
}

__device__ __forceinline__ void hi2_decode8_i3(
    uint32_t w, uint32_t s16, bool sym,
    uint32_t pos_lo, uint32_t pos_hi, uint32_t neg_lo, uint32_t neg_hi,
    uint32_t (&d)[8]) {
    if (sym) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d[i] = hi2_decode_i3_pair_sym(w >> (4 * i), s16 >> (2 * i), pos_lo, pos_hi);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            d[i] = hi2_decode_i3_pair(w >> (4 * i), s16 >> (2 * i), pos_lo, pos_hi, neg_lo, neg_hi);
        }
    }
}

__device__ __forceinline__ float hi2_dot8_decoded(
    const uint32_t (&d)[8], const uint4 xa, const uint4 xb, float acc) {
    acc = dot2_u32(d[0], xa.x, acc);
    acc = dot2_u32(d[1], xa.y, acc);
    acc = dot2_u32(d[2], xa.z, acc);
    acc = dot2_u32(d[3], xa.w, acc);
    acc = dot2_u32(d[4], xb.x, acc);
    acc = dot2_u32(d[5], xb.y, acc);
    acc = dot2_u32(d[6], xb.z, acc);
    acc = dot2_u32(d[7], xb.w, acc);
    return acc;
}

extern "C" __global__ __launch_bounds__(64)
void hix2_batched_hi2_moe(Hix2BatchedHi2MoeArgs args) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    __shared__ union {
        uint32_t i4[256];
        uint2 i2[256];
    } lds;

    const uint32_t act_slot = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_act = *reinterpret_cast<const uint32_t*>(args.num_active_va);
    if (act_slot >= num_act) return;

    const uint32_t eid = reinterpret_cast<const uint32_t*>(args.active_experts_va)[act_slot];
    const uint32_t p_lo = reinterpret_cast<const uint32_t*>(args.expert_offsets_va)[act_slot];
    const uint32_t p_hi = reinterpret_cast<const uint32_t*>(args.expert_offsets_va)[act_slot + 1u];
    const uint32_t cnt = p_hi - p_lo;
    if (cnt == 0u) return;

    const Hix2Hi2ExpertDesc desc = reinterpret_cast<const Hix2Hi2ExpertDesc*>(args.experts_desc_va)[eid];
    const uint32_t c3 = desc.c3;
    const uint32_t c4 = desc.c4;
    const uint32_t c2 = desc.c2;
    const uint32_t k_pad = desc.k_pad;
    const uint32_t tiles3 = (c3 + 63u) / 64u;
    const uint32_t tiles4 = (c4 + 63u) / 64u;
    const uint32_t tiles2 = (c2 + 63u) / 64u;
    const uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    if (bx >= tiles3 + tiles4 + tiles2) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t c3_p = (c3 + 3u) & ~3u;
    const uint32_t c4_p = (c4 + 3u) & ~3u;
    const uint32_t c2_p = (c2 + 3u) & ~3u;
    const uint32_t* exp_pairs = reinterpret_cast<const uint32_t*>(args.expert_pairs_va);
    const uint16_t* x_rot = reinterpret_cast<const uint16_t*>(args.x_rot_va);
    uint16_t* out_f16 = reinterpret_cast<uint16_t*>(args.out_f16_va);
    const uint16_t* row_scale = reinterpret_cast<const uint16_t*>(desc.row_scale_va);
    const uint16_t* row_id = reinterpret_cast<const uint16_t*>(desc.row_id_va);

    const uint32_t cb3_pos_lo = desc.cb3_pack[0];
    const uint32_t cb3_pos_hi = desc.cb3_pack[1];
    const uint32_t cb3_neg_lo = desc.cb3_pack[2];
    const uint32_t cb3_neg_hi = desc.cb3_pack[3];
    const bool sym = (cb3_neg_lo == cb3_pos_lo) && (cb3_neg_hi == (cb3_pos_hi ^ 0x80808080u));

    uint32_t global_bucket_r = 0u;
    if (bx < tiles3) {
        const uint32_t r = bx * 64u + tid;
        if (r >= c3) return;
        global_bucket_r = r;
    } else if (bx < tiles3 + tiles4) {
        const uint16_t* cb4 = reinterpret_cast<const uint16_t*>(desc.cb4_va);
        #pragma unroll
        for (uint32_t t = tid; t < 256u; t += 64u) {
            lds.i4[t] = static_cast<uint32_t>(cb4[t & 0xFu]) | (static_cast<uint32_t>(cb4[t >> 4]) << 16);
        }
        __syncthreads();
        const uint32_t r = (bx - tiles3) * 64u + tid;
        if (r >= c4) return;
        global_bucket_r = c3 + r;
    } else {
        const uint16_t* cb2 = reinterpret_cast<const uint16_t*>(desc.cb2_va);
        #pragma unroll
        for (uint32_t t = tid; t < 256u; t += 64u) {
            const uint32_t e0 = cb2[t & 3u];
            const uint32_t e1 = cb2[(t >> 2) & 3u];
            const uint32_t e2 = cb2[(t >> 4) & 3u];
            const uint32_t e3 = cb2[(t >> 6) & 3u];
            lds.i2[t] = make_uint2(e0 | (e1 << 16), e2 | (e3 << 16));
        }
        __syncthreads();
        const uint32_t r = (bx - tiles3 - tiles4) * 64u + tid;
        if (r >= c2) return;
        global_bucket_r = c3 + c4 + r;
    }

    for (uint32_t m_base = 0u; m_base < cnt; m_base += 4u) {
        const uint32_t rem_m = cnt - m_base;
        const uint32_t n_m = (rem_m < 4u) ? rem_m : 4u;
        const uint32_t p0 = exp_pairs[p_lo + m_base + 0u];
        const uint32_t p1 = (n_m > 1u) ? exp_pairs[p_lo + m_base + 1u] : p0;
        const uint32_t p2 = (n_m > 2u) ? exp_pairs[p_lo + m_base + 2u] : p0;
        const uint32_t p3 = (n_m > 3u) ? exp_pairs[p_lo + m_base + 3u] : p0;

        auto x_row = [x_rot, k_pad](uint32_t p) -> const uint4* {
            return reinterpret_cast<const uint4*>(x_rot + static_cast<uint64_t>(p) * k_pad);
        };

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (bx < tiles3) {
            const uint32_t r = global_bucket_r;
            const uint32_t* w_i3 = reinterpret_cast<const uint32_t*>(desc.w_i3_va);
            const uint32_t ng = k_pad / 32u;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t w0 = load_u32_slc(w_i3 + static_cast<uint64_t>(g * 3u + 0u) * c3_p + r);
                const uint32_t w1 = load_u32_slc(w_i3 + static_cast<uint64_t>(g * 3u + 1u) * c3_p + r);
                const uint32_t s32 = load_u32_slc(w_i3 + static_cast<uint64_t>(g * 3u + 2u) * c3_p + r);
                uint32_t d[8];
                hi2_decode8_i3(w0, s32, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, d);
                acc0 = hi2_dot8_decoded(d, x_row(p0)[g * 4u + 0u], x_row(p0)[g * 4u + 1u], acc0);
                if (n_m > 1u) acc1 = hi2_dot8_decoded(d, x_row(p1)[g * 4u + 0u], x_row(p1)[g * 4u + 1u], acc1);
                if (n_m > 2u) acc2 = hi2_dot8_decoded(d, x_row(p2)[g * 4u + 0u], x_row(p2)[g * 4u + 1u], acc2);
                if (n_m > 3u) acc3 = hi2_dot8_decoded(d, x_row(p3)[g * 4u + 0u], x_row(p3)[g * 4u + 1u], acc3);
                hi2_decode8_i3(w1, s32 >> 16, sym, cb3_pos_lo, cb3_pos_hi, cb3_neg_lo, cb3_neg_hi, d);
                acc0 = hi2_dot8_decoded(d, x_row(p0)[g * 4u + 2u], x_row(p0)[g * 4u + 3u], acc0);
                if (n_m > 1u) acc1 = hi2_dot8_decoded(d, x_row(p1)[g * 4u + 2u], x_row(p1)[g * 4u + 3u], acc1);
                if (n_m > 2u) acc2 = hi2_dot8_decoded(d, x_row(p2)[g * 4u + 2u], x_row(p2)[g * 4u + 3u], acc2);
                if (n_m > 3u) acc3 = hi2_dot8_decoded(d, x_row(p3)[g * 4u + 2u], x_row(p3)[g * 4u + 3u], acc3);
            }
        } else if (bx < tiles3 + tiles4) {
            const uint32_t r = global_bucket_r - c3;
            const uint32_t* w_i4 = reinterpret_cast<const uint32_t*>(desc.w_i4_va);
            const uint32_t nw = k_pad / 8u;
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t w = load_u32_slc(w_i4 + static_cast<uint64_t>(wi) * c4_p + r);
                const uint32_t d0 = lds.i4[w & 0xFFu];
                const uint32_t d1 = lds.i4[(w >> 8) & 0xFFu];
                const uint32_t d2 = lds.i4[(w >> 16) & 0xFFu];
                const uint32_t d3 = lds.i4[w >> 24];
                const uint4 x0 = x_row(p0)[wi];
                acc0 = dot2_u32(d0, x0.x, acc0); acc0 = dot2_u32(d1, x0.y, acc0);
                acc0 = dot2_u32(d2, x0.z, acc0); acc0 = dot2_u32(d3, x0.w, acc0);
                if (n_m > 1u) {
                    const uint4 x1 = x_row(p1)[wi];
                    acc1 = dot2_u32(d0, x1.x, acc1); acc1 = dot2_u32(d1, x1.y, acc1);
                    acc1 = dot2_u32(d2, x1.z, acc1); acc1 = dot2_u32(d3, x1.w, acc1);
                }
                if (n_m > 2u) {
                    const uint4 x2 = x_row(p2)[wi];
                    acc2 = dot2_u32(d0, x2.x, acc2); acc2 = dot2_u32(d1, x2.y, acc2);
                    acc2 = dot2_u32(d2, x2.z, acc2); acc2 = dot2_u32(d3, x2.w, acc2);
                }
                if (n_m > 3u) {
                    const uint4 x3 = x_row(p3)[wi];
                    acc3 = dot2_u32(d0, x3.x, acc3); acc3 = dot2_u32(d1, x3.y, acc3);
                    acc3 = dot2_u32(d2, x3.z, acc3); acc3 = dot2_u32(d3, x3.w, acc3);
                }
            }
        } else {
            const uint32_t r = global_bucket_r - (c3 + c4);
            const uint32_t* w_i2 = reinterpret_cast<const uint32_t*>(desc.w_i2_va);
            const uint32_t nw = k_pad / 16u;
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t w = load_u32_slc(w_i2 + static_cast<uint64_t>(wi) * c2_p + r);
                const uint2 d0 = lds.i2[w & 0xFFu];
                const uint2 d1 = lds.i2[(w >> 8) & 0xFFu];
                const uint2 d2 = lds.i2[(w >> 16) & 0xFFu];
                const uint2 d3 = lds.i2[w >> 24];

                auto dot_i2_row = [&](const uint4* xv, float a) -> float {
                    const uint4 lo = xv[wi * 2u + 0u];
                    const uint4 hi = xv[wi * 2u + 1u];
                    a = dot2_u32(d0.x, lo.x, a); a = dot2_u32(d0.y, lo.y, a);
                    a = dot2_u32(d1.x, lo.z, a); a = dot2_u32(d1.y, lo.w, a);
                    a = dot2_u32(d2.x, hi.x, a); a = dot2_u32(d2.y, hi.y, a);
                    a = dot2_u32(d3.x, hi.z, a); a = dot2_u32(d3.y, hi.w, a);
                    return a;
                };
                acc0 = dot_i2_row(x_row(p0), acc0);
                if (n_m > 1u) acc1 = dot_i2_row(x_row(p1), acc1);
                if (n_m > 2u) acc2 = dot_i2_row(x_row(p2), acc2);
                if (n_m > 3u) acc3 = dot_i2_row(x_row(p3), acc3);
            }
        }

        const float sc = h_bits2f(row_scale[global_bucket_r]);
        const uint32_t dst_row = static_cast<uint32_t>(row_id[global_bucket_r]);
        out_f16[static_cast<uint64_t>(p0) * args.out_stride + dst_row] = f2h_bits(acc0 * sc);
        if (n_m > 1u) out_f16[static_cast<uint64_t>(p1) * args.out_stride + dst_row] = f2h_bits(acc1 * sc);
        if (n_m > 2u) out_f16[static_cast<uint64_t>(p2) * args.out_stride + dst_row] = f2h_bits(acc2 * sc);
        if (n_m > 3u) out_f16[static_cast<uint64_t>(p3) * args.out_stride + dst_row] = f2h_bits(acc3 * sc);
    }
#endif
}

// ---------------------------------------------------------------------------
// 9. Batched MoE Weighted Sum + post_mlp SConv + state commit + residual
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_batched_moe_accum_sconv_res(Hix2BatchedMoeAccumSconvResArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.y);
    const uint32_t H = args.hidden_size;
    if (c >= H || b >= args.m_batch) return;

    const uint32_t pos = reinterpret_cast<const uint32_t*>(args.seq_pos_va)[b];
    const uint32_t sid = reinterpret_cast<const uint32_t*>(args.seq_ids_va)[b];
    const uint16_t* eo = reinterpret_cast<const uint16_t*>(args.expert_outs_va);
    const float* wts = reinterpret_cast<const float*>(args.router_wts_va);
    float* mst = reinterpret_cast<float*>(args.mlp_state_va) + static_cast<uint64_t>(sid) * 3u * H;
    const float* cw = reinterpret_cast<const float*>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;

    const uint64_t p_base = static_cast<uint64_t>(b) * args.top_k;
    float x0 = 0.0f;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        x0 += wts[p_base + k] * h_bits2f(eo[(p_base + k) * H + c]);
    }
    const float h1 = (pos >= 1u) ? mst[0u * H + c] : 0.0f;
    const float h2 = (pos >= 2u) ? mst[1u * H + c] : 0.0f;
    const float h3 = (pos >= 3u) ? mst[2u * H + c] : 0.0f;
    const float pm = (x0 * cw[3] + h1 * cw[2] + h2 * cw[1] + h3 * cw[0] + x0) * rsqrtf(5.0f);
    mst[0u * H + c] = x0;
    mst[1u * H + c] = h1;
    mst[2u * H + c] = h2;

    const uint64_t idx = static_cast<uint64_t>(b) * H + c;
    reinterpret_cast<float*>(args.hidden_va)[idx] = reinterpret_cast<const float*>(args.residual_va)[idx] + pm;
}

// ---------------------------------------------------------------------------
// 10. Batched Softcap + Deterministic Argmax: grid=(m_batch), block=(256)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_batched_softcap_argmax(Hix2BatchedSoftcapArgmaxArgs args) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    if (b >= args.m_batch) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n = args.vocab_size;
    const float sc = args.softcap;
    float* logits = reinterpret_cast<float*>(args.logits_va) + static_cast<uint64_t>(b) * n;

    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = logits[i];
        if (sc > 0.0f) {
            v = tanhf(v / sc) * sc;
            logits[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();

    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const uint32_t oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        reinterpret_cast<uint32_t*>(args.out_tok_va)[b] = s_idx[0];
    }
}

// ---------------------------------------------------------------------------
// 11. Infinity Cache L3 Multi-Query Decode Split-KV (Shared-Prefix c=4..8 & DSpark K=2..4)
//     grid=(num_kv_heads=8, num_splits, 1), block=(96=3*32, 1, 1)
// ---------------------------------------------------------------------------
template <bool IsFp16, int MaxQ>
__device__ __forceinline__ void decode_l3_mq_split_impl(const Hix2DecodeL3MqSplitArgs& args) {
#if defined(HIX2_RDNA2) || !defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t kKvWords = IsFp16 ? 64u : 36u;
    __shared__ __attribute__((aligned(16))) uint32_t sK[16u * kKvWords];
    __shared__ __attribute__((aligned(16))) uint32_t sV[16u * kKvWords];
    __shared__ uint32_t sRel[3][MaxQ][8];
    __shared__ uint32_t s_pos[MaxQ];
    __shared__ uint32_t s_sid[MaxQ];

    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (kv_h >= args.num_kv_heads || s_idx >= args.num_splits) return;

    const uint32_t mq = (args.m_queries < static_cast<uint32_t>(MaxQ)) ? args.m_queries : static_cast<uint32_t>(MaxQ);
    G_CPTR(uint32_t) seq_pos_ptr = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_pos_va);
    G_CPTR(uint32_t) seq_ids_ptr = reinterpret_cast<G_CPTR(uint32_t)>(args.seq_ids_va);
    if (tid < mq) {
        s_pos[tid] = seq_pos_ptr[tid];
        s_sid[tid] = seq_ids_ptr[tid];
    }
    __syncthreads();

    const uint32_t g = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = args.num_heads / args.num_kv_heads;
    const uint32_t q_h = kv_h * groups + g;
    const uint32_t nkv = args.num_kv_heads;
    const uint32_t win = args.window;
    const uint32_t blk_sz = args.block_size; // 16

    G_CPTR(uint16_t) q_raw = reinterpret_cast<G_CPTR(uint16_t)>(args.q_raw_va);
    G_CPTR(float) q_scale = reinterpret_cast<G_CPTR(float)>(args.q_scale_va);
    G_CPTR(uint16_t) rel_raw = reinterpret_cast<G_CPTR(uint16_t)>(args.rel_raw_va);
    G_CPTR(float) rel_scale = reinterpret_cast<G_CPTR(float)>(args.rel_scale_va);
    G_CPTR(uint32_t) rel_proj_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.rel_proj_t_va);
    G_CPTR(uint32_t) blk_tbl_base = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    const uint64_t kv_pool_va = args.kv_pool_va;

    uint32_t q_p0[MaxQ], q_p1[MaxQ];
    int32_t q_i8x4[MaxQ];
    float q_sc_g[MaxQ], q_fsum_g[MaxQ];
    float m_max[MaxQ], l_sum[MaxQ], o0[MaxQ], o1[MaxQ], o2[MaxQ], o3[MaxQ];

    uint32_t max_pos = 0u;
    #pragma unroll
    for (int b = 0; b < MaxQ; ++b) {
        q_p0[b] = 0u;
        q_p1[b] = 0u;
        q_i8x4[b] = 0;
        q_sc_g[b] = 0.0f;
        q_fsum_g[b] = 0.0f;
        m_max[b] = -1.0e30f;
        l_sum[b] = 0.0f;
        o0[b] = 0.0f;
        o1[b] = 0.0f;
        o2[b] = 0.0f;
        o3[b] = 0.0f;
        if (static_cast<uint32_t>(b) < mq && q_h < args.num_heads) {
            const uint32_t pos_b = s_pos[b];
            if (pos_b > max_pos) max_pos = pos_b;
            const float tau = (win == 0u)
                ? (1.0f + args.log_alpha * logf(fmaxf(static_cast<float>(pos_b + 1u) / args.log_n_floor, 1.0f)))
                : 1.0f;
            const uint64_t q_off = (static_cast<uint64_t>(b) * args.num_heads + q_h) * args.head_dim + lane * 4u;
            const uint64_t qs_off = static_cast<uint64_t>(q_h) * args.head_dim + lane * 4u;
            float qf[4];
            float q_sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                qf[i] = h_bits2f(q_raw[q_off + i]) * q_scale[qs_off + i];
                q_sq += qf[i] * qf[i];
            }
            const float q_clip_mul = fminf(1.0f, args.qk_clip / (sqrtf(wave_sum(q_sq)) + 1.0e-6f));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float y = round_f16_f(qf[i] * q_clip_mul);
                if (win == 0u) y = round_f16_f(y * tau);
                qf[i] = y;
            }
            if constexpr (IsFp16) {
                q_p0[b] = pack_h2_bits(qf[0], qf[1]);
                q_p1[b] = pack_h2_bits(qf[2], qf[3]);
            } else {
                const float amax = __builtin_bit_cast(float, group8_absmax_and_sum(qf[0], qf[1], qf[2], qf[3], q_fsum_g[b]));
                q_sc_g[b] = amax * (1.0f / 127.0f);
                const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                q_i8x4[b] = quant_pack_q4(qf[0], qf[1], qf[2], qf[3], q_inv);
            }

            const uint64_t r_off = (static_cast<uint64_t>(b) * args.num_heads + q_h) * args.d_rel;
            const uint64_t rs_off = static_cast<uint64_t>(q_h) * args.d_rel;
            const float rv = (lane < args.d_rel) ? (h_bits2f(rel_raw[r_off + lane]) * rel_scale[rs_off + lane]) : 0.0f;
            const float r_clip_mul = fminf(1.0f, args.rel_clip / (sqrtf(wave_sum(rv * rv)) + 1.0e-6f));
            float rv_norm = (lane < args.d_rel) ? round_f16_f(rv * r_clip_mul) : 0.0f;
            if (win == 0u && lane < args.d_rel) rv_norm = round_f16_f(rv_norm * tau);
            const float rv_hi = shfl_xor_f32<1>(rv_norm);
            if ((lane & 1u) == 0u && (lane >> 1) < 8u) {
                sRel[g][b][lane >> 1] = pack_h2_bits(rv_norm, rv_hi);
            }
        }
    }
    __syncthreads();

    const uint32_t chunk_lo = args.base_lo + s_idx * args.split_kv;
    const uint32_t chunk_hi = chunk_lo + args.split_kv;
    const uint32_t rec_bytes = IsFp16 ? (kHeadDim * 2u) : kRecBytesI8;
    const uint32_t slot_stride = nkv * 2u * rec_bytes;
    const uint64_t head_off_b = static_cast<uint64_t>(kv_h) * 2u * rec_bytes;
    const uint64_t blk_stride = static_cast<uint64_t>(blk_sz) * slot_stride;
    const uint32_t g_idx = lane >> 3;
    const uint32_t sub_lane = lane & 7u;
    const float attn_scale = rsqrtf(static_cast<float>(args.head_dim));

    const uint32_t shared_end_raw = (args.shared_prefix_tokens < (max_pos + 1u)) ? args.shared_prefix_tokens : (max_pos + 1u);
    const uint32_t shared_end = (shared_end_raw < chunk_hi) ? shared_end_raw : chunk_hi;
    G_CPTR(uint32_t) blk_tbl_0 = blk_tbl_base + static_cast<uint64_t>(s_sid[0]) * args.max_l_blocks;

    // Phase A: Cooperative 16-token block loads into LDS reused across all m_queries in L3/LDS
    for (uint32_t blk_start = chunk_lo; blk_start < shared_end; blk_start += 16u) {
        const uint32_t eff_p = (win > 0u) ? (blk_start & (win - 1u)) : blk_start;
        const uint32_t phys_blk = readfirst_u32(blk_tbl_0[eff_p >> 4]);
        const uint64_t blk_va = kv_pool_va + head_off_b + static_cast<uint64_t>(phys_blk) * blk_stride;
        G_CPTR(uint8_t) bk_ptr = reinterpret_cast<G_CPTR(uint8_t)>(blk_va);
        G_CPTR(uint8_t) bv_ptr = reinterpret_cast<G_CPTR(uint8_t)>(blk_va + rec_bytes);

        if constexpr (IsFp16) {
            for (uint32_t i = tid; i < 256u; i += 96u) {
                const uint32_t sl = i >> 4;
                const uint32_t c4 = i & 15u;
                const uint32_t boff = sl * slot_stride + c4 * 16u;
                *reinterpret_cast<uint4*>(&sK[sl * 64u + c4 * 4u]) = *reinterpret_cast<G_CPTR(uint4)>(bk_ptr + boff);
                *reinterpret_cast<uint4*>(&sV[sl * 64u + c4 * 4u]) = *reinterpret_cast<G_CPTR(uint4)>(bv_ptr + boff);
            }
        } else {
            for (uint32_t i = tid; i < 576u; i += 96u) {
                const uint32_t sl = i / 36u;
                const uint32_t col = i - sl * 36u;
                const uint32_t boff = sl * slot_stride + col * 4u;
                sK[sl * 36u + col] = *reinterpret_cast<G_CPTR(uint32_t)>(bk_ptr + boff);
                sV[sl * 36u + col] = *reinterpret_cast<G_CPTR(uint32_t)>(bv_ptr + boff);
            }
        }
        __syncthreads();

        const uint32_t t_lim = ((shared_end - blk_start) < 16u) ? (shared_end - blk_start) : 16u;
        #pragma unroll 1
        for (uint32_t t = 0u; t < t_lim; ++t) {
            const uint32_t p = blk_start + t;
            uint32_t kp0 = 0u, kp1 = 0u;
            int32_t k_i8x4 = 0;
            float k_sc = 0.0f, k_zp = 0.0f;
            float vf0, vf1, vf2, vf3;

            if constexpr (IsFp16) {
                const uint2 ku = *reinterpret_cast<const uint2*>(&sK[t * 64u + lane * 2u]);
                const uint2 vu = *reinterpret_cast<const uint2*>(&sV[t * 64u + lane * 2u]);
                kp0 = ku.x;
                kp1 = ku.y;
                vf0 = h_bits2f(static_cast<uint16_t>(vu.x & 0xFFFFu));
                vf1 = h_bits2f(static_cast<uint16_t>(vu.x >> 16));
                vf2 = h_bits2f(static_cast<uint16_t>(vu.y & 0xFFFFu));
                vf3 = h_bits2f(static_cast<uint16_t>(vu.y >> 16));
            } else {
                k_i8x4 = static_cast<int32_t>(sK[t * 36u + lane]);
                unpack_h2_word(sK[t * 36u + 32u + g_idx], k_sc, k_zp);
                const uint32_t v_i8x4 = sV[t * 36u + lane];
                float v_sc, v_zp;
                unpack_h2_word(sV[t * 36u + 32u + g_idx], v_sc, v_zp);
                vf0 = static_cast<float>(static_cast<int8_t>(v_i8x4 & 0xFFu)) * v_sc + v_zp;
                vf1 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 8) & 0xFFu)) * v_sc + v_zp;
                vf2 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 16) & 0xFFu)) * v_sc + v_zp;
                vf3 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 24) & 0xFFu)) * v_sc + v_zp;
            }

            #pragma unroll
            for (int b = 0; b < MaxQ; ++b) {
                if (static_cast<uint32_t>(b) < mq) {
                    const uint32_t pos_b = s_pos[b];
                    const uint32_t lo_b = (win > 0u && pos_b >= win) ? (pos_b - win + 1u) : 0u;
                    if (p >= lo_b && p <= pos_b) {
                        float dot_qk;
                        if constexpr (IsFp16) {
                            float d_part = 0.0f;
                            d_part = dot2_u32(q_p0[b], kp0, d_part);
                            d_part = dot2_u32(q_p1[b], kp1, d_part);
                            dot_qk = wave_sum(d_part);
                        } else {
                            int g_dot = sdot4_i8(q_i8x4[b], k_i8x4, 0);
                            g_dot += __shfl_xor(g_dot, 4, kWave);
                            g_dot += __shfl_xor(g_dot, 2, kWave);
                            g_dot += __shfl_xor(g_dot, 1, kWave);
                            const float g_prod = (q_sc_g[b] * k_sc) * static_cast<float>(g_dot);
                            const float g_val = (sub_lane == 0u) ? fmaf(k_zp, q_fsum_g[b], g_prod) : 0.0f;
                            dot_qk = wave_sum(g_val);
                        }
                        float score = dot_qk * attn_scale;
                        const uint32_t dist = pos_b - p;
                        if (dist < args.rel_extent) {
                            float rb_part = 0.0f;
                            if (lane < (args.d_rel / 2u)) {
                                const uint32_t r_w = sRel[g][b][lane];
                                const uint32_t p_w = rel_proj_u32[static_cast<uint64_t>(dist) * (args.d_rel / 2u) + lane];
                                rb_part = dot2_u32(r_w, p_w, 0.0f);
                            }
                            rb_part += shfl_xor_f32<1>(rb_part);
                            rb_part += shfl_xor_f32<2>(rb_part);
                            rb_part += shfl_xor_f32<4>(rb_part);
                            score += __shfl(rb_part, 0, kWave);
                        }
                        const float new_m = fmaxf(m_max[b], score);
                        const float alpha = (l_sum[b] > 0.0f) ? expf(m_max[b] - new_m) : 0.0f;
                        const float pv = expf(score - new_m);
                        l_sum[b] = l_sum[b] * alpha + pv;
                        o0[b] = fmaf(o0[b], alpha, pv * vf0);
                        o1[b] = fmaf(o1[b], alpha, pv * vf1);
                        o2[b] = fmaf(o2[b], alpha, pv * vf2);
                        o3[b] = fmaf(o3[b], alpha, pv * vf3);
                        m_max[b] = new_m;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Phase B: Private unshared tail tokens [max(chunk_lo, shared_prefix_tokens) .. min(chunk_hi, pos_b + 1))
    const uint32_t priv_lo_split = (chunk_lo > args.shared_prefix_tokens) ? chunk_lo : args.shared_prefix_tokens;
    if (priv_lo_split < chunk_hi && max_pos >= args.shared_prefix_tokens) {
        #pragma unroll
        for (int b = 0; b < MaxQ; ++b) {
            if (static_cast<uint32_t>(b) >= mq) break;
            const uint32_t pos_b = s_pos[b];
            const uint32_t lo_b = (win > 0u && pos_b >= win) ? (pos_b - win + 1u) : 0u;
            const uint32_t p_lo = (priv_lo_split > lo_b) ? priv_lo_split : lo_b;
            const uint32_t p_hi = ((pos_b + 1u) < chunk_hi) ? (pos_b + 1u) : chunk_hi;
            if (p_lo >= p_hi) continue;

            G_CPTR(uint32_t) blk_tbl_b = blk_tbl_base + static_cast<uint64_t>(s_sid[b]) * args.max_l_blocks;
            for (uint32_t p = p_lo; p < p_hi; ++p) {
                const uint32_t eff_p = (win > 0u) ? (p & (win - 1u)) : p;
                const uint32_t phys_blk = readfirst_u32(blk_tbl_b[eff_p >> 4]);
                const uint32_t slot = eff_p & 15u;
                const uint64_t k_off = head_off_b + (static_cast<uint64_t>(phys_blk) * blk_sz + slot) * slot_stride;
                G_CPTR(uint8_t) kp_ptr = reinterpret_cast<G_CPTR(uint8_t)>(kv_pool_va + k_off);
                G_CPTR(uint8_t) vp_ptr = reinterpret_cast<G_CPTR(uint8_t)>(kv_pool_va + k_off + rec_bytes);

                float dot_qk;
                float vf0, vf1, vf2, vf3;
                if constexpr (IsFp16) {
                    const uint2 ku = *reinterpret_cast<G_CPTR(uint2)>(kp_ptr + lane * 8u);
                    const uint2 vu = *reinterpret_cast<G_CPTR(uint2)>(vp_ptr + lane * 8u);
                    float d_part = 0.0f;
                    d_part = dot2_u32(q_p0[b], ku.x, d_part);
                    d_part = dot2_u32(q_p1[b], ku.y, d_part);
                    dot_qk = wave_sum(d_part);
                    vf0 = h_bits2f(static_cast<uint16_t>(vu.x & 0xFFFFu));
                    vf1 = h_bits2f(static_cast<uint16_t>(vu.x >> 16));
                    vf2 = h_bits2f(static_cast<uint16_t>(vu.y & 0xFFFFu));
                    vf3 = h_bits2f(static_cast<uint16_t>(vu.y >> 16));
                } else {
                    const int32_t k_i8x4 = static_cast<int32_t>(*reinterpret_cast<G_CPTR(uint32_t)>(kp_ptr + lane * 4u));
                    float k_sc, k_zp;
                    unpack_h2_word(*reinterpret_cast<G_CPTR(uint32_t)>(kp_ptr + kHeadDim + g_idx * 4u), k_sc, k_zp);
                    int g_dot = sdot4_i8(q_i8x4[b], k_i8x4, 0);
                    g_dot += __shfl_xor(g_dot, 4, kWave);
                    g_dot += __shfl_xor(g_dot, 2, kWave);
                    g_dot += __shfl_xor(g_dot, 1, kWave);
                    const float g_prod = (q_sc_g[b] * k_sc) * static_cast<float>(g_dot);
                    const float g_val = (sub_lane == 0u) ? fmaf(k_zp, q_fsum_g[b], g_prod) : 0.0f;
                    dot_qk = wave_sum(g_val);
                    const uint32_t v_i8x4 = *reinterpret_cast<G_CPTR(uint32_t)>(vp_ptr + lane * 4u);
                    float v_sc, v_zp;
                    unpack_h2_word(*reinterpret_cast<G_CPTR(uint32_t)>(vp_ptr + kHeadDim + g_idx * 4u), v_sc, v_zp);
                    vf0 = static_cast<float>(static_cast<int8_t>(v_i8x4 & 0xFFu)) * v_sc + v_zp;
                    vf1 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 8) & 0xFFu)) * v_sc + v_zp;
                    vf2 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 16) & 0xFFu)) * v_sc + v_zp;
                    vf3 = static_cast<float>(static_cast<int8_t>((v_i8x4 >> 24) & 0xFFu)) * v_sc + v_zp;
                }

                float score = dot_qk * attn_scale;
                const uint32_t dist = pos_b - p;
                if (dist < args.rel_extent) {
                    float rb_part = 0.0f;
                    if (lane < (args.d_rel / 2u)) {
                        const uint32_t r_w = sRel[g][b][lane];
                        const uint32_t p_w = rel_proj_u32[static_cast<uint64_t>(dist) * (args.d_rel / 2u) + lane];
                        rb_part = dot2_u32(r_w, p_w, 0.0f);
                    }
                    rb_part += shfl_xor_f32<1>(rb_part);
                    rb_part += shfl_xor_f32<2>(rb_part);
                    rb_part += shfl_xor_f32<4>(rb_part);
                    score += __shfl(rb_part, 0, kWave);
                }
                const float new_m = fmaxf(m_max[b], score);
                const float alpha = (l_sum[b] > 0.0f) ? expf(m_max[b] - new_m) : 0.0f;
                const float pv = expf(score - new_m);
                l_sum[b] = l_sum[b] * alpha + pv;
                o0[b] = fmaf(o0[b], alpha, pv * vf0);
                o1[b] = fmaf(o1[b], alpha, pv * vf1);
                o2[b] = fmaf(o2[b], alpha, pv * vf2);
                o3[b] = fmaf(o3[b], alpha, pv * vf3);
                m_max[b] = new_m;
            }
        }
    }

    // Write per-query split accumulators cleanly using nontemporal SLC-bypassing stores
    if (q_h < args.num_heads) {
        float* split_m = reinterpret_cast<float*>(args.split_m_va);
        float* split_l = reinterpret_cast<float*>(args.split_l_va);
        float* split_o = reinterpret_cast<float*>(args.split_o_va);
        #pragma unroll
        for (int b = 0; b < MaxQ; ++b) {
            if (static_cast<uint32_t>(b) >= mq) break;
            const uint64_t split_slot = (static_cast<uint64_t>(b) * args.num_heads + q_h) * args.max_splits + s_idx;
            if (lane == 0u) {
                store_nt_f32(split_m + split_slot, (l_sum[b] > 0.0f) ? m_max[b] : -1.0e30f);
                store_nt_f32(split_l + split_slot, l_sum[b]);
            }
            store_nt_f4(split_o + split_slot * kHeadDim + lane * 4u, o0[b], o1[b], o2[b], o3[b]);
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(96, 4)
void hix2_decode_l3_mq4_fp16(Hix2DecodeL3MqSplitArgs args) {
    decode_l3_mq_split_impl<true, 4>(args);
}

extern "C" __global__ __launch_bounds__(96, 4)
void hix2_decode_l3_mq4_i8(Hix2DecodeL3MqSplitArgs args) {
    decode_l3_mq_split_impl<false, 4>(args);
}

extern "C" __global__ __launch_bounds__(96, 2)
void hix2_decode_l3_mq8_fp16(Hix2DecodeL3MqSplitArgs args) {
    decode_l3_mq_split_impl<true, 8>(args);
}

extern "C" __global__ __launch_bounds__(96, 2)
void hix2_decode_l3_mq8_i8(Hix2DecodeL3MqSplitArgs args) {
    decode_l3_mq_split_impl<false, 8>(args);
}
