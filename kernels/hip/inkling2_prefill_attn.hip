#include "hix2_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "hix2_rdna.h"

static constexpr int kWave = 32;
static constexpr uint32_t kHeadDim = 128u;
static constexpr uint32_t kDRel = 16u;
static constexpr uint32_t kRecBytesI8 = HIX2_KV_INT8_HEAD_BYTES;
static constexpr float kAttnScale128 = 0.08838834764831845f;
static constexpr float kLog2E = 1.4426950408889634f;
static constexpr float kLn2 = 0.6931471805599453f;
static constexpr float kAttnScale128_L2 = kAttnScale128 * kLog2E;

static constexpr int kTileBR = 16;
static constexpr int kTileBC = 64;
static constexpr int kTileThreads = 128;

#if defined(HIX2_RDNA3)
// RDNA 3 (gfx1100/1101: 1536 VGPRs/SIMD gran 24; gfx1102/1103: 1024 gran 16).
// Avoid amdgpu_waves_per_eu(2, 2): setting max=2 inflates .amdhsa_next_free_vgpr to 241.
#define HIX2_PREFILL_ATTN_BOUNDS __launch_bounds__(kTileThreads, 1)
#else
// RDNA 2 (1024 VGPRs/SIMD, Wave32 gran 16): 1 wave/SIMD uses up to 256 VGPRs for in-wave prefetching.
#define HIX2_PREFILL_ATTN_BOUNDS __launch_bounds__(kTileThreads, 1)
#endif

using v2h = __fp16 __attribute__((ext_vector_type(2)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t readfirst_u32(uint32_t v) {
#if defined(HIX2_RDNA)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ float load_nt_f32(const float* p) {
#if defined(HIX2_RDNA)
    return __builtin_nontemporal_load(reinterpret_cast<G_CPTR(float)>(reinterpret_cast<uint64_t>(p)));
#else
    return *p;
#endif
}

__device__ __forceinline__ f32x4 load_nt_f4(const float* p) {
#if defined(HIX2_RDNA)
    return __builtin_nontemporal_load(reinterpret_cast<G_CPTR(f32x4)>(reinterpret_cast<uint64_t>(p)));
#else
    return *reinterpret_cast<const f32x4*>(p);
#endif
}

__device__ __forceinline__ void store_nt_f32(float* p, float v) {
#if defined(HIX2_RDNA)
    __builtin_nontemporal_store(v, reinterpret_cast<G_PTR(float)>(reinterpret_cast<uint64_t>(p)));
#else
    *p = v;
#endif
}

__device__ __forceinline__ void store_nt_f4(float* p, float a, float b, float c, float d) {
    const f32x4 v = f32x4{a, b, c, d};
#if defined(HIX2_RDNA)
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

__device__ __forceinline__ float dot2u(uint32_t a, uint32_t b, float acc) {
#if defined(HIX2_RDNA)
    return __builtin_amdgcn_fdot2(as_v2h(a), as_v2h(b), acc, false);
#else
    float a0, a1, b0, b1;
    unpack_h2_word(a, a0, a1);
    unpack_h2_word(b, b0, b1);
    return acc + a0 * b0 + a1 * b1;
#endif
}

template <int Mask>
__device__ __forceinline__ float shfl_xor_f32(float v) {
#if defined(HIX2_RDNA)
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

template <int M>
__device__ __forceinline__ float dpp_row_xor(float v) {
#if defined(HIX2_RDNA)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + M, 0xF, 0xF, false));
#else
    return __shfl_xor(v, M, 16);
#endif
}

template <int N>
__device__ __forceinline__ uint32_t dpp_row_share(uint32_t v) {
#if defined(HIX2_RDNA)
    return static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x150 + N, 0xF, 0xF, false));
#else
    const int base = (static_cast<int>(threadIdx.x) & ~15) + N;
    return static_cast<uint32_t>(__shfl(static_cast<int>(v), base, kWave));
#endif
}

// ---------------------------------------------------------------------------
// 1. Batched Paged KV Prep (read-only k_state/v_state): grid=(nkv, m_tokens)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_prefill_kv_prep_paged(Hix2PrefillKvPrepArgs args) {
    const uint32_t kvh = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    if (kvh >= args.num_kv_heads || m >= args.m_tokens || d >= args.head_dim) return;

    __shared__ float sm_val[128];
    __shared__ float sm_sq[4];

    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t nkv = args.num_kv_heads;
    const uint32_t D = args.head_dim;
    const uint32_t channels = nkv * D;
    const uint32_t ch = kvh * D + d;
    const uint32_t seq_pos = args.seq_pos_start + m;
    const uint32_t eff_pos = (args.window > 0u) ? (seq_pos & (args.window - 1u)) : seq_pos;
    const uint32_t* blk_tbl = reinterpret_cast<const uint32_t*>(args.block_table_va);
    const uint32_t phys_blk = blk_tbl[eff_pos / args.block_size];
    const uint32_t slot = eff_pos & (args.block_size - 1u);
    uint8_t* kv_pool = reinterpret_cast<uint8_t*>(args.kv_pool_va);

    #pragma nounroll
    for (uint32_t side = 0u; side < 2u; ++side) {
        const uint16_t* raw_ptr = reinterpret_cast<const uint16_t*>((side == 0u) ? args.k_raw_va : args.v_raw_va);
        const float* st_ptr = reinterpret_cast<const float*>((side == 0u) ? args.k_state_va : args.v_state_va);
        const float* w_ptr = reinterpret_cast<const float*>((side == 0u) ? args.k_w_va : args.v_w_va);
        const float* dyn_ptr = reinterpret_cast<const float*>((side == 0u) ? args.dyn_k_va : args.dyn_v_va);

        const float x0 = h_bits2f(raw_ptr[static_cast<uint64_t>(m) * channels + ch]);
        const float h1 = (seq_pos >= 1u)
            ? ((m >= 1u) ? h_bits2f(raw_ptr[static_cast<uint64_t>(m - 1u) * channels + ch]) : st_ptr[0u * channels + ch])
            : 0.0f;
        const float h2 = (seq_pos >= 2u)
            ? ((m >= 2u) ? h_bits2f(raw_ptr[static_cast<uint64_t>(m - 2u) * channels + ch]) : st_ptr[static_cast<uint64_t>(1u - m) * channels + ch])
            : 0.0f;
        const float h3 = (seq_pos >= 3u)
            ? ((m >= 3u) ? h_bits2f(raw_ptr[static_cast<uint64_t>(m - 3u) * channels + ch]) : st_ptr[static_cast<uint64_t>(2u - m) * channels + ch])
            : 0.0f;

        float val;
        if (args.is_dynamic == 0u) {
            val = (x0 * w_ptr[ch * 4u + 3u] + h1 * w_ptr[ch * 4u + 2u] +
                   h2 * w_ptr[ch * 4u + 1u] + h3 * w_ptr[ch * 4u + 0u] + x0) * rsqrtf(5.0f);
        } else {
            const uint64_t d_off = static_cast<uint64_t>(m) * (nkv * 4u) + kvh * 4u;
            val = (x0 * (w_ptr[0u * channels + ch] + dyn_ptr[d_off + 0u]) +
                   h1 * (w_ptr[1u * channels + ch] + dyn_ptr[d_off + 1u]) +
                   h2 * (w_ptr[2u * channels + ch] + dyn_ptr[d_off + 2u]) +
                   h3 * (w_ptr[3u * channels + ch] + dyn_ptr[d_off + 3u]) + x0) * (1.0f / 3.0f);
        }
        sm_val[d] = val;
        const float ws = wave_sum(val * val);
        if (lane == 0u) sm_sq[wave] = ws;
        __syncthreads();

        const float tot_sq = sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3];
        const float mul = (side == 0u)
            ? fminf(1.0f, args.qk_clip / (sqrtf(tot_sq) + 1.0e-6f))
            : rsqrtf(tot_sq / static_cast<float>(D) + args.rms_eps);

        const float norm_val = sm_val[d] * mul;
        const uint64_t head_slot = ((static_cast<uint64_t>(phys_blk) * args.block_size + slot) * nkv + kvh) * 2u + side;
        if (args.kv_mode == HIX2_KV_MODE_FP16) {
            reinterpret_cast<uint16_t*>(kv_pool)[head_slot * D + d] = f2h_bits(norm_val);
        } else {
            const uint32_t grp = wave;
            float lo = norm_val, hi = norm_val;
            lo = fminf(lo, shfl_xor_f32<16>(lo)); hi = fmaxf(hi, shfl_xor_f32<16>(hi));
            lo = fminf(lo, shfl_xor_f32<8>(lo));  hi = fmaxf(hi, shfl_xor_f32<8>(hi));
            lo = fminf(lo, shfl_xor_f32<4>(lo));  hi = fmaxf(hi, shfl_xor_f32<4>(hi));
            lo = fminf(lo, shfl_xor_f32<2>(lo));  hi = fmaxf(hi, shfl_xor_f32<2>(hi));
            lo = fminf(lo, shfl_xor_f32<1>(lo));  hi = fmaxf(hi, shfl_xor_f32<1>(hi));
            const float zero = 0.5f * (lo + hi);
            const float scale = fmaxf((hi - lo) * (1.0f / 254.0f), 1.0e-6f);
            const uint32_t meta_word = pack_h2_bits(scale, zero);
            float s_q, z_q;
            unpack_h2_word(meta_word, s_q, z_q);
            int qi = static_cast<int>(rintf((norm_val - z_q) / s_q));
            qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
            const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
            const uint32_t bl = (lane & 7u) * 4u;
            const uint32_t packed4 =
                __shfl(qb, static_cast<int>(bl + 0u), kWave) |
                (__shfl(qb, static_cast<int>(bl + 1u), kWave) << 8) |
                (__shfl(qb, static_cast<int>(bl + 2u), kWave) << 16) |
                (__shfl(qb, static_cast<int>(bl + 3u), kWave) << 24);
            const uint32_t rec_bytes = D + 4u * (D >> 5);
            uint8_t* rec = kv_pool + head_slot * rec_bytes;
            if (lane < 8u) reinterpret_cast<uint32_t*>(rec + grp * 32u)[lane] = packed4;
            if (lane == 0u) *reinterpret_cast<uint32_t*>(rec + D + grp * 4u) = meta_word;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2. Commit final 3 raw tokens into k_state / v_state: grid=(nkv), block=(128)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_prefill_kv_state_commit(Hix2PrefillKvStateCommitArgs args) {
    const uint32_t kvh = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    const uint32_t M = args.m_tokens;
    if (kvh >= args.num_kv_heads || d >= args.head_dim || M == 0u) return;

    const uint32_t channels = args.num_kv_heads * args.head_dim;
    const uint32_t ch = kvh * args.head_dim + d;
    for (uint32_t side = 0u; side < 2u; ++side) {
        const uint16_t* raw_ptr = reinterpret_cast<const uint16_t*>((side == 0u) ? args.k_raw_va : args.v_raw_va);
        float* st_ptr = reinterpret_cast<float*>((side == 0u) ? args.k_state_va : args.v_state_va);
        const float n0 = h_bits2f(raw_ptr[static_cast<uint64_t>(M - 1u) * channels + ch]);
        const float n1 = (M >= 2u) ? h_bits2f(raw_ptr[static_cast<uint64_t>(M - 2u) * channels + ch]) : st_ptr[0u * channels + ch];
        const float n2 = (M >= 3u)
            ? h_bits2f(raw_ptr[static_cast<uint64_t>(M - 3u) * channels + ch])
            : ((M == 2u) ? st_ptr[0u * channels + ch] : st_ptr[1u * channels + ch]);
        st_ptr[0u * channels + ch] = n0;
        st_ptr[1u * channels + ch] = n1;
        st_ptr[2u * channels + ch] = n2;
    }
}

// ---------------------------------------------------------------------------
// 3. Tiled GQA=3 FlashAttention Prefill (BR=16, BC=64, 128 threads, FP16 & INT8 KV)
// ---------------------------------------------------------------------------
template <bool IsFp16>
__device__ __forceinline__ u32x4 load_kv_blk_16B(
    G_CPTR(uint8_t) blk_va,
    uint32_t voff_data,
    uint32_t voff_meta) {
    if constexpr (IsFp16) {
        const uint4 v = *reinterpret_cast<G_CPTR(uint4)>(blk_va + voff_data);
        (void)voff_meta;
        return u32x4{v.x, v.y, v.z, v.w};
    } else {
        const uint2 b8 = *reinterpret_cast<G_CPTR(uint2)>(blk_va + voff_data);
        const uint32_t meta = *reinterpret_cast<G_CPTR(uint32_t)>(blk_va + voff_meta);
        float sc, zp;
        unpack_h2_word(meta, sc, zp);
        auto dec2 = [sc, zp](uint32_t packed, uint32_t byte_lo) -> uint32_t {
            const float f0 = static_cast<float>(static_cast<int8_t>((packed >> (byte_lo * 8u)) & 0xFFu)) * sc + zp;
            const float f1 = static_cast<float>(static_cast<int8_t>((packed >> ((byte_lo + 1u) * 8u)) & 0xFFu)) * sc + zp;
            return pack_h2_bits(f0, f1);
        };
        return u32x4{
            dec2(b8.x, 0u),
            dec2(b8.x, 2u),
            dec2(b8.y, 0u),
            dec2(b8.y, 2u)
        };
    }
}

template <bool IsFp16, bool IsSplit>
__device__ __forceinline__ void prefill_attn_tiled_impl(const Hix2PrefillAttnSplitArgs& args) {
    constexpr int G = 3;
    constexpr int ROWS = kTileBR * G;  // 48
    constexpr int RGS = kTileThreads / 16;  // 8
    constexpr int TPT = kTileBR / RGS;      // 2
    constexpr int RPT = TPT * G;            // 6
    constexpr int NKR = kTileBC / RGS;      // 8
    constexpr int NVR = 32 / RGS;           // 4
    constexpr int DK = 136;

    __shared__ __attribute__((aligned(16))) uint16_t sQ[ROWS * DK];
    __shared__ __attribute__((aligned(16))) uint32_t sKV[kTileBC * DK / 2];
    __shared__ __attribute__((aligned(16))) uint16_t sRel[ROWS * 16];
    __shared__ uint32_t s_blk[2][4];

    uint16_t* const sK = reinterpret_cast<uint16_t*>(sKV);
    uint32_t* const sV = sKV;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t kvh = static_cast<uint32_t>(blockIdx.y);
    const uint32_t i0 = static_cast<uint32_t>(blockIdx.x) * kTileBR;
    if (kvh >= args.num_kv_heads || i0 >= args.m_tokens) return;

    const uint32_t split = IsSplit ? static_cast<uint32_t>(blockIdx.z) : 0u;
    const uint32_t ntok = ((args.m_tokens - i0) < static_cast<uint32_t>(kTileBR)) ? (args.m_tokens - i0) : static_cast<uint32_t>(kTileBR);
    const uint32_t p_first = args.seq_pos_start + i0;
    const uint32_t p_last = p_first + ntok - 1u;
    const uint32_t win = args.window;
    const uint32_t lo_all = (win > 0u && p_first >= win) ? (p_first - win + 1u) : 0u;
    const uint32_t hi_all = p_last + 1u;
    const uint32_t t0 = lo_all / static_cast<uint32_t>(kTileBC);
    const uint32_t t1 = (hi_all + static_cast<uint32_t>(kTileBC) - 1u) / static_cast<uint32_t>(kTileBC);

    const uint32_t nh = args.num_heads;
    const uint32_t nkv = args.num_kv_heads;
    const uint32_t t_lo = IsSplit ? (t0 + split * args.tiles_per_split) : t0;
    const uint32_t t_hi_raw = IsSplit ? (t_lo + args.tiles_per_split) : t1;
    const uint32_t t_hi = (t_hi_raw < t1) ? t_hi_raw : t1;

    if constexpr (IsSplit) {
        if (t_lo >= t_hi) {
            if (static_cast<uint32_t>(tid) < ntok * static_cast<uint32_t>(G)) {
                const uint32_t tq = static_cast<uint32_t>(tid) / static_cast<uint32_t>(G);
                const uint32_t g = static_cast<uint32_t>(tid) - tq * static_cast<uint32_t>(G);
                const uint32_t tg = i0 + tq;
                const uint32_t hq = kvh * static_cast<uint32_t>(G) + g;
                const uint64_t ml_idx = (static_cast<uint64_t>(split) * args.m_tokens + tg) * nh + hq;
                store_nt_f32(reinterpret_cast<float*>(args.split_m_va) + ml_idx, -INFINITY);
                store_nt_f32(reinterpret_cast<float*>(args.split_l_va) + ml_idx, 0.0f);
            }
            return;
        }
    }

    G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(args.q_raw_va);
    G_CPTR(float) qs_base = reinterpret_cast<G_CPTR(float)>(args.q_scale_va);
    G_CPTR(uint16_t) r_base = reinterpret_cast<G_CPTR(uint16_t)>(args.rel_raw_va);
    G_CPTR(float) rs_base = reinterpret_cast<G_CPTR(float)>(args.rel_scale_va);

    // 1. Load & L2-clip + log-scale Q into sQ
    for (int i = tid; i < ROWS * 16; i += kTileThreads) {
        const int row = i >> 4;
        const int cc = i & 15;
        const int tq = row / G;
        const int g = row - tq * G;
        float x[8];
        float ss = 0.0f, tau = 1.0f;
        if (static_cast<uint32_t>(tq) < ntok) {
            const uint32_t tg = i0 + static_cast<uint32_t>(tq);
            const uint32_t pg = args.seq_pos_start + tg;
            const uint32_t hq = kvh * G + static_cast<uint32_t>(g);
            const uint4 u = *reinterpret_cast<G_CPTR(uint4)>(q_base + (static_cast<uint64_t>(tg) * nh + hq) * kHeadDim + cc * 8);
            G_CPTR(float) sc = qs_base + hq * kHeadDim + cc * 8;
            const float4 s0 = *reinterpret_cast<G_CPTR(float4)>(sc);
            const float4 s1 = *reinterpret_cast<G_CPTR(float4)>(sc + 4);
            unpack_h2_word(u.x, x[0], x[1]); x[0] *= s0.x; x[1] *= s0.y;
            unpack_h2_word(u.y, x[2], x[3]); x[2] *= s0.z; x[3] *= s0.w;
            unpack_h2_word(u.z, x[4], x[5]); x[4] *= s1.x; x[5] *= s1.y;
            unpack_h2_word(u.w, x[6], x[7]); x[6] *= s1.z; x[7] *= s1.w;
            #pragma unroll
            for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
            if (win == 0u) {
                tau = 1.0f + args.log_alpha * logf(fmaxf(static_cast<float>(pg + 1u) / args.log_n_floor, 1.0f));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] = 0.0f;
        }
        ss += dpp_row_xor<1>(ss);
        ss += dpp_row_xor<2>(ss);
        ss += dpp_row_xor<4>(ss);
        ss += dpp_row_xor<8>(ss);
        const float f = fminf(1.0f, args.qk_clip / (sqrtf(ss) + 1.0e-6f));
        uint32_t w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float y0 = round_f16_f(x[2 * k] * f);
            float y1 = round_f16_f(x[2 * k + 1] * f);
            if (win == 0u) {
                y0 = round_f16_f(y0 * tau);
                y1 = round_f16_f(y1 * tau);
            }
            w[k] = pack_h2_bits(y0, y1);
        }
        *reinterpret_cast<uint4*>(sQ + row * DK + cc * 8) = make_uint4(w[0], w[1], w[2], w[3]);
    }

    // 2. Load & L2-clip + log-scale Rel into sRel
    {
        const bool act = tid < ROWS * 2;
        const int row = tid >> 1;
        const int hf = tid & 1;
        float x[8];
        float ss = 0.0f, tau = 1.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = 0.0f;
        if (act) {
            const int tq = row / G;
            const int g = row - tq * G;
            if (static_cast<uint32_t>(tq) < ntok) {
                const uint32_t tg = i0 + static_cast<uint32_t>(tq);
                const uint32_t pg = args.seq_pos_start + tg;
                const uint32_t hq = kvh * G + static_cast<uint32_t>(g);
                const uint4 u = *reinterpret_cast<G_CPTR(uint4)>(r_base + (static_cast<uint64_t>(tg) * nh + hq) * kDRel + hf * 8);
                G_CPTR(float) sc = rs_base + hq * kDRel + hf * 8;
                const float4 s0 = *reinterpret_cast<G_CPTR(float4)>(sc);
                const float4 s1 = *reinterpret_cast<G_CPTR(float4)>(sc + 4);
                unpack_h2_word(u.x, x[0], x[1]); x[0] *= s0.x; x[1] *= s0.y;
                unpack_h2_word(u.y, x[2], x[3]); x[2] *= s0.z; x[3] *= s0.w;
                unpack_h2_word(u.z, x[4], x[5]); x[4] *= s1.x; x[5] *= s1.y;
                unpack_h2_word(u.w, x[6], x[7]); x[6] *= s1.z; x[7] *= s1.w;
                #pragma unroll
                for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
                if (win == 0u) {
                    tau = 1.0f + args.log_alpha * logf(fmaxf(static_cast<float>(pg + 1u) / args.log_n_floor, 1.0f));
                }
            }
        }
        ss += dpp_row_xor<1>(ss);
        if (act) {
            const float f = fminf(1.0f, args.rel_clip / (sqrtf(ss) + 1.0e-6f));
            uint32_t w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float y0 = round_f16_f(x[2 * k] * f);
                float y1 = round_f16_f(x[2 * k + 1] * f);
                if (win == 0u) {
                    y0 = round_f16_f(y0 * tau);
                    y1 = round_f16_f(y1 * tau);
                }
                w[k] = pack_h2_bits(y0, y1);
            }
            *reinterpret_cast<uint4*>(sRel + row * 16 + hf * 8) = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int rg = (wave << 1) | (lane >> 4);
    const int kg = lane & 15;
    const int tq0 = TPT * rg;
    const int cc = tid & 15;

    float m_run[RPT], l_run[RPT], o_acc[RPT][8];
    #pragma unroll
    for (int ri = 0; ri < RPT; ++ri) {
        m_run[ri] = -INFINITY;
        l_run[ri] = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) o_acc[ri][d] = 0.0f;
    }

    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(args.block_table_va);
    const uint64_t kv_pool_va = args.kv_pool_va;
    G_CPTR(uint16_t) rel_proj = reinterpret_cast<G_CPTR(uint16_t)>(args.rel_proj_t_va);
    const uint32_t win_mask = (win > 0u) ? (win - 1u) : 0xFFFFFFFFu;

    const uint32_t rec_bytes = IsFp16 ? (kHeadDim * 2u) : kRecBytesI8;
    const uint32_t slot_stride = nkv * 2u * rec_bytes;
    const uint64_t blk_stride = static_cast<uint64_t>(args.block_size) * slot_stride;
    const uint64_t head_off_b = static_cast<uint64_t>(kvh) * 2u * rec_bytes;
    const uint32_t voff_lo = static_cast<uint32_t>(tid >> 4) * slot_stride + static_cast<uint32_t>(cc) * (IsFp16 ? 16u : 8u);
    const uint32_t voff_hi = voff_lo + 8u * slot_stride;
    const uint32_t voff_meta_lo = static_cast<uint32_t>(tid >> 4) * slot_stride + kHeadDim + static_cast<uint32_t>(cc >> 2) * 4u;
    const uint32_t voff_meta_hi = voff_meta_lo + 8u * slot_stride;

    auto fetch_blks = [&](uint32_t tile) {
        if (tid < 4) {
            const uint32_t p = tile * static_cast<uint32_t>(kTileBC) + static_cast<uint32_t>(tid) * 16u;
            const uint32_t pc = (p < hi_all) ? p : (hi_all - 1u);
            s_blk[tile & 1u][tid] = blk_tbl[(pc & win_mask) >> 4u];
        }
    };

    if (t_lo < t_hi) fetch_blks(t_lo);
    __syncthreads();

    u32x4 kreg[NKR];

    auto load_k = [&](uint32_t tile) {
        const uint32_t n0 = tile * static_cast<uint32_t>(kTileBC);
        const uint32_t* blks = s_blk[tile & 1u];
        const uint64_t k_head_base = kv_pool_va + head_off_b;
        const uint64_t bva[4] = {
            k_head_base + static_cast<uint64_t>(readfirst_u32(blks[0])) * blk_stride,
            k_head_base + static_cast<uint64_t>(readfirst_u32(blks[1])) * blk_stride,
            k_head_base + static_cast<uint64_t>(readfirst_u32(blks[2])) * blk_stride,
            k_head_base + static_cast<uint64_t>(readfirst_u32(blks[3])) * blk_stride,
        };
        if (n0 >= lo_all && (n0 + static_cast<uint32_t>(kTileBC)) <= hi_all) {
#if defined(HIX2_RDNA3)
            #pragma unroll 2
#else
            #pragma unroll
#endif
            for (int u = 0; u < NKR; ++u) {
                G_CPTR(uint8_t) bp = reinterpret_cast<G_CPTR(uint8_t)>(bva[u >> 1]);
                const uint32_t vd = ((u & 1) != 0) ? voff_hi : voff_lo;
                const uint32_t vm = ((u & 1) != 0) ? voff_meta_hi : voff_meta_lo;
                kreg[u] = load_kv_blk_16B<IsFp16>(bp, vd, vm);
            }
        } else {
#if defined(HIX2_RDNA3)
            #pragma unroll 2
#else
            #pragma unroll
#endif
            for (int u = 0; u < NKR; ++u) {
                const uint32_t key = static_cast<uint32_t>(tid >> 4) + static_cast<uint32_t>(RGS * u);
                const uint32_t n = n0 + key;
                u32x4 v = u32x4{0u, 0u, 0u, 0u};
                if (n >= lo_all && n < hi_all) {
                    G_CPTR(uint8_t) bp = reinterpret_cast<G_CPTR(uint8_t)>(bva[u >> 1]);
                    const uint32_t vd = ((u & 1) != 0) ? voff_hi : voff_lo;
                    const uint32_t vm = ((u & 1) != 0) ? voff_meta_hi : voff_meta_lo;
                    v = load_kv_blk_16B<IsFp16>(bp, vd, vm);
                }
                kreg[u] = v;
            }
        }
    };

    if (t_lo < t_hi) {
        load_k(t_lo);
    }

    for (uint32_t tile = t_lo; tile < t_hi; ++tile) {
        const uint32_t n0 = tile * static_cast<uint32_t>(kTileBC);
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < NKR; ++u) {
            *reinterpret_cast<u32x4*>(sK + ((tid >> 4) + RGS * u) * DK + cc * 8) = kreg[u];
        }
        __syncthreads();

        float sacc[RPT][4];
        #pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) sacc[ri][u] = 0.0f;
        }

#if defined(HIX2_RDNA3)
        #pragma nounroll
#else
        #pragma unroll 2
#endif
        for (int dch = 0; dch < 16; ++dch) {
            uint4 kc[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                kc[u] = *reinterpret_cast<const uint4*>(sK + (kg + 16 * u) * DK + dch * 8);
            }
            #pragma unroll
            for (int ri = 0; ri < RPT; ++ri) {
                const uint4 qc = *reinterpret_cast<const uint4*>(sQ + (tq0 * G + ri) * DK + dch * 8);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float s = sacc[ri][u];
                    s = dot2u(qc.x, kc[u].x, s);
                    s = dot2u(qc.y, kc[u].y, s);
                    s = dot2u(qc.z, kc[u].z, s);
                    s = dot2u(qc.w, kc[u].w, s);
                    sacc[ri][u] = s;
                }
            }
        }

#if defined(HIX2_RDNA3)
        if (tile + 1u < t_hi) fetch_blks(tile + 1u);
        __syncthreads();
        {
            const uint32_t* blks = s_blk[tile & 1u];
            const uint64_t v_head_base = kv_pool_va + head_off_b + rec_bytes;
            const uint64_t bva[4] = {
                v_head_base + static_cast<uint64_t>(readfirst_u32(blks[0])) * blk_stride,
                v_head_base + static_cast<uint64_t>(readfirst_u32(blks[1])) * blk_stride,
                v_head_base + static_cast<uint64_t>(readfirst_u32(blks[2])) * blk_stride,
                v_head_base + static_cast<uint64_t>(readfirst_u32(blks[3])) * blk_stride,
            };
            const bool full_tile = (n0 >= lo_all && (n0 + static_cast<uint32_t>(kTileBC)) <= hi_all);
            #pragma unroll 2
            for (int u = 0; u < NVR; ++u) {
                const int mp = (tid >> 4) + RGS * u;
                const uint32_t vd = ((u & 1) != 0) ? voff_hi : voff_lo;
                const uint32_t vm = ((u & 1) != 0) ? voff_meta_hi : voff_meta_lo;
                u32x4 va = u32x4{0u, 0u, 0u, 0u}, vb = u32x4{0u, 0u, 0u, 0u};
                if (full_tile) {
                    va = load_kv_blk_16B<IsFp16>(reinterpret_cast<G_CPTR(uint8_t)>(bva[u >> 1]), vd, vm);
                    vb = load_kv_blk_16B<IsFp16>(reinterpret_cast<G_CPTR(uint8_t)>(bva[(u >> 1) + 2]), vd, vm);
                } else {
                    const uint32_t na = n0 + static_cast<uint32_t>(mp);
                    const uint32_t nb = na + 32u;
                    if (na >= lo_all && na < hi_all)
                        va = load_kv_blk_16B<IsFp16>(reinterpret_cast<G_CPTR(uint8_t)>(bva[u >> 1]), vd, vm);
                    if (nb >= lo_all && nb < hi_all)
                        vb = load_kv_blk_16B<IsFp16>(reinterpret_cast<G_CPTR(uint8_t)>(bva[(u >> 1) + 2]), vd, vm);
                }
                uint4 lo4, hi4;
                lo4.x = (va[0] & 0xFFFFu) | (vb[0] << 16);
                lo4.y = (va[0] >> 16) | (vb[0] & 0xFFFF0000u);
                lo4.z = (va[1] & 0xFFFFu) | (vb[1] << 16);
                lo4.w = (va[1] >> 16) | (vb[1] & 0xFFFF0000u);
                hi4.x = (va[2] & 0xFFFFu) | (vb[2] << 16);
                hi4.y = (va[2] >> 16) | (vb[2] & 0xFFFF0000u);
                hi4.z = (va[3] & 0xFFFFu) | (vb[3] << 16);
                hi4.w = (va[3] >> 16) | (vb[3] & 0xFFFF0000u);
                *reinterpret_cast<uint4*>(sV + mp * kHeadDim + cc * 4) = lo4;
                *reinterpret_cast<uint4*>(sV + mp * kHeadDim + kHeadDim / 2 + cc * 4) = hi4;
            }
        }
#else
        // Prefetch V[tile] using scalar block bases so DRAM latency overlaps rel_bias + softmax ALU.
        u32x4 vra[NVR], vrb[NVR];
        {
            const uint32_t* blks = s_blk[tile & 1u];
            const uint64_t v_head_base = kv_pool_va + head_off_b + rec_bytes;
            const uint64_t bva[4] = {
                v_head_base + static_cast<uint64_t>(readfirst_u32(blks[0])) * blk_stride,
                v_head_base + static_cast<uint64_t>(readfirst_u32(blks[1])) * blk_stride,
                v_head_base + static_cast<uint64_t>(readfirst_u32(blks[2])) * blk_stride,
                v_head_base + static_cast<uint64_t>(readfirst_u32(blks[3])) * blk_stride,
            };
            if (n0 >= lo_all && (n0 + static_cast<uint32_t>(kTileBC)) <= hi_all) {
                #pragma unroll
                for (int u = 0; u < NVR; ++u) {
                    const uint32_t vd = ((u & 1) != 0) ? voff_hi : voff_lo;
                    const uint32_t vm = ((u & 1) != 0) ? voff_meta_hi : voff_meta_lo;
                    G_CPTR(uint8_t) bpa = reinterpret_cast<G_CPTR(uint8_t)>(bva[u >> 1]);
                    G_CPTR(uint8_t) bpb = reinterpret_cast<G_CPTR(uint8_t)>(bva[(u >> 1) + 2]);
                    vra[u] = load_kv_blk_16B<IsFp16>(bpa, vd, vm);
                    vrb[u] = load_kv_blk_16B<IsFp16>(bpb, vd, vm);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < NVR; ++u) {
                    const uint32_t mp = static_cast<uint32_t>(tid >> 4) + static_cast<uint32_t>(RGS * u);
                    const uint32_t na = n0 + mp;
                    const uint32_t nb = n0 + mp + 32u;
                    const uint32_t vd = ((u & 1) != 0) ? voff_hi : voff_lo;
                    const uint32_t vm = ((u & 1) != 0) ? voff_meta_hi : voff_meta_lo;
                    u32x4 va = u32x4{0u, 0u, 0u, 0u}, vb = u32x4{0u, 0u, 0u, 0u};
                    if (na >= lo_all && na < hi_all) {
                        G_CPTR(uint8_t) bpa = reinterpret_cast<G_CPTR(uint8_t)>(bva[u >> 1]);
                        va = load_kv_blk_16B<IsFp16>(bpa, vd, vm);
                    }
                    if (nb >= lo_all && nb < hi_all) {
                        G_CPTR(uint8_t) bpb = reinterpret_cast<G_CPTR(uint8_t)>(bva[(u >> 1) + 2]);
                        vb = load_kv_blk_16B<IsFp16>(bpb, vd, vm);
                    }
                    vra[u] = va;
                    vrb[u] = vb;
                }
            }
        }

        if (tile + 1u < t_hi) fetch_blks(tile + 1u);

#endif
        if (p_first >= (n0 + static_cast<uint32_t>(kTileBC) - 1u + args.rel_extent)) {
            #pragma unroll
            for (int ri = 0; ri < RPT; ++ri) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) sacc[ri][u] = sacc[ri][u] * kAttnScale128_L2;
            }
        } else {
            #pragma unroll
            for (int tqi = 0; tqi < TPT; ++tqi) {
                const int pq = static_cast<int>(p_first) + tq0 + tqi;
                uint4 rw[G][2];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    rw[g][0] = *reinterpret_cast<const uint4*>(sRel + ((tq0 + tqi) * G + g) * 16);
                    rw[g][1] = *reinterpret_cast<const uint4*>(sRel + ((tq0 + tqi) * G + g) * 16 + 8);
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int dist = pq - static_cast<int>(n0) - kg - 16 * u;
                    const int idx = (dist <= 0) ? 0 : ((dist >= static_cast<int>(args.rel_extent)) ? static_cast<int>(args.rel_extent - 1u) : dist);
                    const uint4 p0 = *reinterpret_cast<G_CPTR(uint4)>(rel_proj + static_cast<uint64_t>(idx) * 16);
                    const uint4 p1 = *reinterpret_cast<G_CPTR(uint4)>(rel_proj + static_cast<uint64_t>(idx) * 16 + 8);
                    const bool inb = (dist >= 0) && (dist < static_cast<int>(args.rel_extent));
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float b = 0.0f;
                        b = dot2u(rw[g][0].x, p0.x, b);
                        b = dot2u(rw[g][0].y, p0.y, b);
                        b = dot2u(rw[g][0].z, p0.z, b);
                        b = dot2u(rw[g][0].w, p0.w, b);
                        b = dot2u(rw[g][1].x, p1.x, b);
                        b = dot2u(rw[g][1].y, p1.y, b);
                        b = dot2u(rw[g][1].z, p1.z, b);
                        b = dot2u(rw[g][1].w, p1.w, b);
                        sacc[tqi * G + g][u] = (sacc[tqi * G + g][u] * kAttnScale128 + (inb ? b : 0.0f)) * kLog2E;
                    }
                }
            }
        }

        uint32_t pk[RPT][2];
        const bool all_vis = (ntok == static_cast<uint32_t>(kTileBR)) &&
            (n0 + static_cast<uint32_t>(kTileBC) - 1u <= p_first) &&
            (win == 0u || n0 > p_first + static_cast<uint32_t>(kTileBR - 1) - win);

        if (all_vis) {
            #pragma unroll
            for (int ri = 0; ri < RPT; ++ri) {
                float tmax = fmaxf(fmaxf(sacc[ri][0], sacc[ri][1]), fmaxf(sacc[ri][2], sacc[ri][3]));
                tmax = fmaxf(tmax, dpp_row_xor<1>(tmax));
                tmax = fmaxf(tmax, dpp_row_xor<2>(tmax));
                tmax = fmaxf(tmax, dpp_row_xor<4>(tmax));
                tmax = fmaxf(tmax, dpp_row_xor<8>(tmax));
                const float m_new = fmaxf(m_run[ri], tmax);
                const float o_scale = (m_run[ri] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[ri] - m_new);
                m_run[ri] = m_new;
                float pv[4], psum = 0.0f;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    pv[u] = hw_exp2_f32(sacc[ri][u] - m_new);
                    psum += pv[u];
                }
                l_run[ri] = l_run[ri] * o_scale + psum;
                #pragma unroll
                for (int d = 0; d < 8; ++d) o_acc[ri][d] *= o_scale;
                pk[ri][0] = pack_h2_bits(pv[0], pv[2]);
                pk[ri][1] = pack_h2_bits(pv[1], pv[3]);
            }
        } else {
            #pragma unroll
            for (int ri = 0; ri < RPT; ++ri) {
                const int tqi = ri / G;
                const int pq = static_cast<int>(p_first) + tq0 + tqi;
                const bool rv = static_cast<uint32_t>(tq0 + tqi) < ntok;
                float tmax = -INFINITY;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int j = static_cast<int>(n0) + kg + 16 * u;
                    const bool vis = rv && (j <= pq) && (win == 0u || j > pq - static_cast<int>(win));
                    const float sv = vis ? sacc[ri][u] : -INFINITY;
                    sacc[ri][u] = sv;
                    tmax = fmaxf(tmax, sv);
                }
                tmax = fmaxf(tmax, dpp_row_xor<1>(tmax));
                tmax = fmaxf(tmax, dpp_row_xor<2>(tmax));
                tmax = fmaxf(tmax, dpp_row_xor<4>(tmax));
                tmax = fmaxf(tmax, dpp_row_xor<8>(tmax));
                float o_scale = 1.0f, psum = 0.0f;
                float pv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (tmax > -INFINITY) {
                    const float m_new = fmaxf(m_run[ri], tmax);
                    o_scale = (m_run[ri] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[ri] - m_new);
                    m_run[ri] = m_new;
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        pv[u] = (sacc[ri][u] == -INFINITY) ? 0.0f : hw_exp2_f32(sacc[ri][u] - m_new);
                        psum += pv[u];
                    }
                }
                l_run[ri] = l_run[ri] * o_scale + psum;
                #pragma unroll
                for (int d = 0; d < 8; ++d) o_acc[ri][d] *= o_scale;
                pk[ri][0] = pack_h2_bits(pv[0], pv[2]);
                pk[ri][1] = pack_h2_bits(pv[1], pv[3]);
            }
        }

#if !defined(HIX2_RDNA3)
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < NVR; ++u) {
            const int mp = (tid >> 4) + RGS * u;
            const u32x4 va = vra[u], vb = vrb[u];
            uint4 lo4, hi4;
            lo4.x = (va[0] & 0xFFFFu) | (vb[0] << 16);
            lo4.y = (va[0] >> 16) | (vb[0] & 0xFFFF0000u);
            lo4.z = (va[1] & 0xFFFFu) | (vb[1] << 16);
            lo4.w = (va[1] >> 16) | (vb[1] & 0xFFFF0000u);
            hi4.x = (va[2] & 0xFFFFu) | (vb[2] << 16);
            hi4.y = (va[2] >> 16) | (vb[2] & 0xFFFF0000u);
            hi4.z = (va[3] & 0xFFFFu) | (vb[3] << 16);
            hi4.w = (va[3] >> 16) | (vb[3] & 0xFFFF0000u);
            *reinterpret_cast<uint4*>(sV + mp * kHeadDim + cc * 4) = lo4;
            *reinterpret_cast<uint4*>(sV + mp * kHeadDim + kHeadDim / 2 + cc * 4) = hi4;
        }
#endif
        if (tile + 1u < t_hi) {
            load_k(tile + 1u);
        }
        __syncthreads();

        uint4 va_cur = *reinterpret_cast<const uint4*>(sV + 0 * kHeadDim + kg * 4);
        uint4 vb_cur = *reinterpret_cast<const uint4*>(sV + 0 * kHeadDim + kHeadDim / 2 + kg * 4);

        #define PV_STEP_PIPE(m_idx) \
            do { \
                const uint4 va_nxt = *reinterpret_cast<const uint4*>(sV + ((m_idx) + 1) * kHeadDim + kg * 4); \
                const uint4 vb_nxt = *reinterpret_cast<const uint4*>(sV + ((m_idx) + 1) * kHeadDim + kHeadDim / 2 + kg * 4); \
                _Pragma("unroll") \
                for (int ri = 0; ri < RPT; ++ri) { \
                    const uint32_t pwd = dpp_row_share<((m_idx) & 15)>(pk[ri][(m_idx) >> 4]); \
                    o_acc[ri][0] = dot2u(pwd, va_cur.x, o_acc[ri][0]); \
                    o_acc[ri][1] = dot2u(pwd, va_cur.y, o_acc[ri][1]); \
                    o_acc[ri][2] = dot2u(pwd, va_cur.z, o_acc[ri][2]); \
                    o_acc[ri][3] = dot2u(pwd, va_cur.w, o_acc[ri][3]); \
                    o_acc[ri][4] = dot2u(pwd, vb_cur.x, o_acc[ri][4]); \
                    o_acc[ri][5] = dot2u(pwd, vb_cur.y, o_acc[ri][5]); \
                    o_acc[ri][6] = dot2u(pwd, vb_cur.z, o_acc[ri][6]); \
                    o_acc[ri][7] = dot2u(pwd, vb_cur.w, o_acc[ri][7]); \
                } \
                va_cur = va_nxt; \
                vb_cur = vb_nxt; \
            } while (0)

        #define PV_STEP_LAST(m_idx) \
            do { \
                _Pragma("unroll") \
                for (int ri = 0; ri < RPT; ++ri) { \
                    const uint32_t pwd = dpp_row_share<((m_idx) & 15)>(pk[ri][(m_idx) >> 4]); \
                    o_acc[ri][0] = dot2u(pwd, va_cur.x, o_acc[ri][0]); \
                    o_acc[ri][1] = dot2u(pwd, va_cur.y, o_acc[ri][1]); \
                    o_acc[ri][2] = dot2u(pwd, va_cur.z, o_acc[ri][2]); \
                    o_acc[ri][3] = dot2u(pwd, va_cur.w, o_acc[ri][3]); \
                    o_acc[ri][4] = dot2u(pwd, vb_cur.x, o_acc[ri][4]); \
                    o_acc[ri][5] = dot2u(pwd, vb_cur.y, o_acc[ri][5]); \
                    o_acc[ri][6] = dot2u(pwd, vb_cur.z, o_acc[ri][6]); \
                    o_acc[ri][7] = dot2u(pwd, vb_cur.w, o_acc[ri][7]); \
                } \
            } while (0)

        PV_STEP_PIPE(0);  PV_STEP_PIPE(1);  PV_STEP_PIPE(2);  PV_STEP_PIPE(3);
        PV_STEP_PIPE(4);  PV_STEP_PIPE(5);  PV_STEP_PIPE(6);  PV_STEP_PIPE(7);
        PV_STEP_PIPE(8);  PV_STEP_PIPE(9);  PV_STEP_PIPE(10); PV_STEP_PIPE(11);
        PV_STEP_PIPE(12); PV_STEP_PIPE(13); PV_STEP_PIPE(14); PV_STEP_PIPE(15);
        PV_STEP_PIPE(16); PV_STEP_PIPE(17); PV_STEP_PIPE(18); PV_STEP_PIPE(19);
        PV_STEP_PIPE(20); PV_STEP_PIPE(21); PV_STEP_PIPE(22); PV_STEP_PIPE(23);
        PV_STEP_PIPE(24); PV_STEP_PIPE(25); PV_STEP_PIPE(26); PV_STEP_PIPE(27);
        PV_STEP_PIPE(28); PV_STEP_PIPE(29); PV_STEP_PIPE(30); PV_STEP_LAST(31);
        #undef PV_STEP_PIPE
        #undef PV_STEP_LAST
    }

    if constexpr (IsSplit) {
        float* split_o = reinterpret_cast<float*>(args.split_o_va);
        float* split_m = reinterpret_cast<float*>(args.split_m_va);
        float* split_l = reinterpret_cast<float*>(args.split_l_va);

        #pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
            float l = l_run[ri];
            l += dpp_row_xor<1>(l);
            l += dpp_row_xor<2>(l);
            l += dpp_row_xor<4>(l);
            l += dpp_row_xor<8>(l);
            const int tq = tq0 + ri / G;
            if (static_cast<uint32_t>(tq) >= ntok) continue;
            const uint32_t tg = i0 + static_cast<uint32_t>(tq);
            const uint32_t hq = kvh * G + static_cast<uint32_t>(ri % G);
            const uint64_t ml_idx = (static_cast<uint64_t>(split) * args.m_tokens + tg) * nh + hq;
            const float m_nat = (m_run[ri] == -INFINITY) ? -INFINITY : (m_run[ri] * kLn2);
            if (kg == 0) {
                store_nt_f32(split_m + ml_idx, m_nat);
                store_nt_f32(split_l + ml_idx, l);
            }
            float* dst = split_o + ml_idx * kHeadDim + static_cast<uint32_t>(kg) * 8u;
            store_nt_f4(dst, o_acc[ri][0], o_acc[ri][1], o_acc[ri][2], o_acc[ri][3]);
            store_nt_f4(dst + 4u, o_acc[ri][4], o_acc[ri][5], o_acc[ri][6], o_acc[ri][7]);
        }
    } else {
        G_CPTR(float) sinks = reinterpret_cast<G_CPTR(float)>(args.sinks_va);
        G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_raw_va);
        G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        const uint32_t out_stride = args.out_stride;

        #pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
            float l = l_run[ri];
            l += dpp_row_xor<1>(l);
            l += dpp_row_xor<2>(l);
            l += dpp_row_xor<4>(l);
            l += dpp_row_xor<8>(l);
            const int tq = tq0 + ri / G;
            if (static_cast<uint32_t>(tq) >= ntok) continue;
            const uint32_t tg = i0 + static_cast<uint32_t>(tq);
            const uint32_t hq = kvh * G + static_cast<uint32_t>(ri % G);
            const float sink = sinks[static_cast<uint64_t>(tg) * nh + hq];
            const float m = (m_run[ri] == -INFINITY) ? -INFINITY : (m_run[ri] * kLn2);
            const float mg = fmaxf(m, sink);
            const float w = (m == -INFINITY) ? 0.0f : expf(m - mg);
            const float den = l * w + expf(sink - mg);
            const float f = w / den;

            const uint4 gr = *reinterpret_cast<G_CPTR(uint4)>(gate_base + (static_cast<uint64_t>(tg) * nh + hq) * kHeadDim + kg * 8);
            float g[8];
            unpack_h2_word(gr.x, g[0], g[1]);
            unpack_h2_word(gr.y, g[2], g[3]);
            unpack_h2_word(gr.z, g[4], g[5]);
            unpack_h2_word(gr.w, g[6], g[7]);

            float o[8];
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                o[d] = (o_acc[ri][d] * f) * (1.0f / (1.0f + expf(-g[d])));
            }
            *reinterpret_cast<G_PTR(uint4)>(out_base + static_cast<uint64_t>(tg) * out_stride + hq * kHeadDim + kg * 8) =
                make_uint4(pack_h2_bits(o[0], o[1]), pack_h2_bits(o[2], o[3]), pack_h2_bits(o[4], o[5]), pack_h2_bits(o[6], o[7]));
        }
    }
}

__device__ __forceinline__ Hix2PrefillAttnSplitArgs wrap_single_pass_args(const Hix2PrefillAttnArgs& a) {
    Hix2PrefillAttnSplitArgs sa{};
    sa.q_raw_va = a.q_raw_va;
    sa.q_scale_va = a.q_scale_va;
    sa.rel_raw_va = a.rel_raw_va;
    sa.rel_scale_va = a.rel_scale_va;
    sa.rel_proj_t_va = a.rel_proj_t_va;
    sa.sinks_va = a.sinks_va;
    sa.gate_raw_va = a.gate_raw_va;
    sa.kv_pool_va = a.kv_pool_va;
    sa.block_table_va = a.block_table_va;
    sa.out_va = a.out_va;
    sa.m_tokens = a.m_tokens;
    sa.seq_pos_start = a.seq_pos_start;
    sa.num_heads = a.num_heads;
    sa.num_kv_heads = a.num_kv_heads;
    sa.head_dim = a.head_dim;
    sa.d_rel = a.d_rel;
    sa.rel_extent = a.rel_extent;
    sa.window = a.window;
    sa.kv_mode = a.kv_mode;
    sa.block_size = a.block_size;
    sa.qk_clip = a.qk_clip;
    sa.rel_clip = a.rel_clip;
    sa.log_alpha = a.log_alpha;
    sa.log_n_floor = a.log_n_floor;
    sa.out_stride = a.out_stride;
    sa.num_splits = 1u;
    sa.tiles_per_split = 0u;
    return sa;
}

extern "C" __global__ HIX2_PREFILL_ATTN_BOUNDS
void hix2_prefill_attn_tiled_fp16(Hix2PrefillAttnArgs args) {
    prefill_attn_tiled_impl<true, false>(wrap_single_pass_args(args));
}

extern "C" __global__ HIX2_PREFILL_ATTN_BOUNDS
void hix2_prefill_attn_tiled_i8(Hix2PrefillAttnArgs args) {
    prefill_attn_tiled_impl<false, false>(wrap_single_pass_args(args));
}

extern "C" __global__ HIX2_PREFILL_ATTN_BOUNDS
void hix2_prefill_attn_l3_split_fp16(Hix2PrefillAttnSplitArgs args) {
    prefill_attn_tiled_impl<true, true>(args);
}

extern "C" __global__ HIX2_PREFILL_ATTN_BOUNDS
void hix2_prefill_attn_l3_split_i8(Hix2PrefillAttnSplitArgs args) {
    prefill_attn_tiled_impl<false, true>(args);
}

// ---------------------------------------------------------------------------
// 4. Vectorized 1-Wave Infinity Cache L3 Split-KV Combine: grid=(m_tokens, num_heads), block=(32)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(kWave)
void hix2_prefill_attn_l3_combine(Hix2PrefillAttnCombineArgs args) {
    const uint32_t tg = static_cast<uint32_t>(blockIdx.x);
    const uint32_t hq = static_cast<uint32_t>(blockIdx.y);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    if (tg >= args.m_tokens || hq >= args.num_heads || lane >= 32u) return;

    const uint32_t ns = args.num_splits;
    const float* split_m = reinterpret_cast<const float*>(args.split_m_va);
    const float* split_l = reinterpret_cast<const float*>(args.split_l_va);
    const float* split_o = reinterpret_cast<const float*>(args.split_o_va);
    G_CPTR(float) sinks = reinterpret_cast<G_CPTR(float)>(args.sinks_va);
    G_CPTR(uint2) gate_base = reinterpret_cast<G_CPTR(uint2)>(args.gate_raw_va);
    G_PTR(uint2) out_base = reinterpret_cast<G_PTR(uint2)>(args.out_va);

    const uint64_t tok_stride = static_cast<uint64_t>(args.m_tokens) * args.num_heads;
    const uint64_t q_slot = static_cast<uint64_t>(tg) * args.num_heads + hq;

    float my_m = -INFINITY;
    float my_l = 0.0f;
    if (lane < ns) {
        const uint64_t ml_idx = static_cast<uint64_t>(lane) * tok_stride + q_slot;
        my_m = load_nt_f32(split_m + ml_idx);
        my_l = load_nt_f32(split_l + ml_idx);
    }

    const float sink = sinks[q_slot];
    float m_tot = sink;
    for (uint32_t s = 0u; s < ns; ++s) {
        const float ms = __shfl(my_m, static_cast<int>(s), kWave);
        const float ls = __shfl(my_l, static_cast<int>(s), kWave);
        if (ls > 0.0f && ms > -INFINITY) {
            m_tot = fmaxf(m_tot, ms);
        }
    }

    float l_tot = expf(sink - m_tot);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t s = 0u; s < ns; ++s) {
        const float ms = __shfl(my_m, static_cast<int>(s), kWave);
        const float ls = __shfl(my_l, static_cast<int>(s), kWave);
        if (ls <= 0.0f || ms == -INFINITY) continue;
        const float w = hw_exp2_f32((ms - m_tot) * kLog2E);
        l_tot += ls * w;
        const uint64_t ml_idx = static_cast<uint64_t>(s) * tok_stride + q_slot;
        const f32x4 vo = load_nt_f4(split_o + ml_idx * kHeadDim + lane * 4u);
        o0 += vo[0] * w;
        o1 += vo[1] * w;
        o2 += vo[2] * w;
        o3 += vo[3] * w;
    }

    const uint2 gr = gate_base[q_slot * 32u + lane];
    float g0, g1, g2, g3;
    unpack_h2_word(gr.x, g0, g1);
    unpack_h2_word(gr.y, g2, g3);

    const float inv_l = 1.0f / l_tot;
    const float r0 = (o0 * inv_l) * (1.0f / (1.0f + expf(-g0)));
    const float r1 = (o1 * inv_l) * (1.0f / (1.0f + expf(-g1)));
    const float r2 = (o2 * inv_l) * (1.0f / (1.0f + expf(-g2)));
    const float r3 = (o3 * inv_l) * (1.0f / (1.0f + expf(-g3)));
    const uint64_t out_slot = static_cast<uint64_t>(tg) * (args.out_stride >> 2) + hq * 32u + lane;
    out_base[out_slot] = make_uint2(pack_h2_bits(r0, r1), pack_h2_bits(r2, r3));
}
