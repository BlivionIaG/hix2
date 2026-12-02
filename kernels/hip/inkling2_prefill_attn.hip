#include "hix2_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__gfx1030__)
#define HIX2_RDNA2 1
#endif

static constexpr int kWave = 32;
static constexpr uint32_t kHeadDim = 128u;
static constexpr uint32_t kDRel = 16u;
static constexpr uint32_t kRecBytesI8 = HIX2_KV_INT8_HEAD_BYTES;
static constexpr float kAttnScale128 = 0.08838834764831845f;

static constexpr int kTileBR = 16;
static constexpr int kTileBC = 64;
static constexpr int kTileThreads = 128;

using v2h = __fp16 __attribute__((ext_vector_type(2)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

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
#if defined(HIX2_RDNA2)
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

template <int M>
__device__ __forceinline__ float dpp_row_xor(float v) {
#if defined(HIX2_RDNA2)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + M, 0xF, 0xF, false));
#else
    return __shfl_xor(v, M, 16);
#endif
}

template <int N>
__device__ __forceinline__ uint32_t dpp_row_share(uint32_t v) {
#if defined(HIX2_RDNA2)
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
__device__ __forceinline__ u32x4 load_kv_16B(
    const uint8_t* __restrict__ kv_pool,
    uint64_t head_slot,
    uint32_t cc) {
    if constexpr (IsFp16) {
        const uint4 v = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(kv_pool) + head_slot * kHeadDim + cc * 8u);
        return u32x4{v.x, v.y, v.z, v.w};
    } else {
        const uint8_t* rec = kv_pool + head_slot * kRecBytesI8;
        const uint2 b8 = *reinterpret_cast<const uint2*>(rec + cc * 8u);
        const uint32_t meta = *reinterpret_cast<const uint32_t*>(rec + kHeadDim + (cc >> 2) * 4u);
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

template <bool IsFp16>
__device__ __forceinline__ void prefill_attn_tiled_impl(const Hix2PrefillAttnArgs& args) {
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
    const uint16_t* q_base = reinterpret_cast<const uint16_t*>(args.q_raw_va);
    const float* qs_base = reinterpret_cast<const float*>(args.q_scale_va);
    const uint16_t* r_base = reinterpret_cast<const uint16_t*>(args.rel_raw_va);
    const float* rs_base = reinterpret_cast<const float*>(args.rel_scale_va);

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
            const uint4 u = *reinterpret_cast<const uint4*>(q_base + (static_cast<uint64_t>(tg) * nh + hq) * kHeadDim + cc * 8);
            const float* sc = qs_base + hq * kHeadDim + cc * 8;
            const float4 s0 = *reinterpret_cast<const float4*>(sc);
            const float4 s1 = *reinterpret_cast<const float4*>(sc + 4);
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
                const uint4 u = *reinterpret_cast<const uint4*>(r_base + (static_cast<uint64_t>(tg) * nh + hq) * kDRel + hf * 8);
                const float* sc = rs_base + hq * kDRel + hf * 8;
                const float4 s0 = *reinterpret_cast<const float4*>(sc);
                const float4 s1 = *reinterpret_cast<const float4*>(sc + 4);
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

    const uint32_t* blk_tbl = reinterpret_cast<const uint32_t*>(args.block_table_va);
    const uint8_t* kv_pool = reinterpret_cast<const uint8_t*>(args.kv_pool_va);
    const uint16_t* rel_proj = reinterpret_cast<const uint16_t*>(args.rel_proj_t_va);
    const uint32_t win_mask = (win > 0u) ? (win - 1u) : 0xFFFFFFFFu;

    auto fetch_blks = [&](uint32_t tile) {
        if (tid < 4) {
            const uint32_t p = tile * static_cast<uint32_t>(kTileBC) + static_cast<uint32_t>(tid) * 16u;
            const uint32_t pc = (p < hi_all) ? p : (hi_all - 1u);
            s_blk[tile & 1u][tid] = blk_tbl[(pc & win_mask) >> 4u];
        }
    };

    if (t0 < t1) fetch_blks(t0);
    __syncthreads();

    u32x4 kreg[NKR];

    auto load_k = [&](uint32_t tile) {
        const uint32_t n0 = tile * static_cast<uint32_t>(kTileBC);
        const uint32_t* blks = s_blk[tile & 1u];
        #pragma unroll
        for (int u = 0; u < NKR; ++u) {
            const uint32_t key = static_cast<uint32_t>(tid >> 4) + static_cast<uint32_t>(RGS * u);
            const uint32_t n = n0 + key;
            u32x4 v = u32x4{0u, 0u, 0u, 0u};
            if (n >= lo_all && n < hi_all) {
                const uint32_t pb = blks[key >> 4u];
                const uint64_t ks = ((static_cast<uint64_t>(pb) * args.block_size + (key & 15u)) * nkv + kvh) * 2u;
                v = load_kv_16B<IsFp16>(kv_pool, ks, static_cast<uint32_t>(cc));
            }
            kreg[u] = v;
        }
    };

    if (t0 < t1) {
        load_k(t0);
    }

    for (uint32_t tile = t0; tile < t1; ++tile) {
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

        #pragma unroll 1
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

        if (p_first >= (n0 + static_cast<uint32_t>(kTileBC) - 1u + args.rel_extent)) {
            #pragma unroll
            for (int ri = 0; ri < RPT; ++ri) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) sacc[ri][u] = sacc[ri][u] * kAttnScale128;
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
                    const uint4 p0 = *reinterpret_cast<const uint4*>(rel_proj + static_cast<uint64_t>(idx) * 16);
                    const uint4 p1 = *reinterpret_cast<const uint4*>(rel_proj + static_cast<uint64_t>(idx) * 16 + 8);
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
                        sacc[tqi * G + g][u] = sacc[tqi * G + g][u] * kAttnScale128 + (inb ? b : 0.0f);
                    }
                }
            }
        }

        if (tile + 1u < t1) fetch_blks(tile + 1u);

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
                const float o_scale = (m_run[ri] == -INFINITY) ? 0.0f : expf(m_run[ri] - m_new);
                m_run[ri] = m_new;
                float pv[4], psum = 0.0f;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    pv[u] = expf(sacc[ri][u] - m_new);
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
                    o_scale = (m_run[ri] == -INFINITY) ? 0.0f : expf(m_run[ri] - m_new);
                    m_run[ri] = m_new;
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        pv[u] = (sacc[ri][u] == -INFINITY) ? 0.0f : expf(sacc[ri][u] - m_new);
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

        // Load V pairs right before storing to sV (no overlap with sacc, rw, or kreg!)
        u32x4 vra[NVR], vrb[NVR];
        {
            const uint32_t* blks = s_blk[tile & 1u];
            #pragma unroll
            for (int u = 0; u < NVR; ++u) {
                const uint32_t mp = static_cast<uint32_t>(tid >> 4) + static_cast<uint32_t>(RGS * u);
                const uint32_t na = n0 + mp;
                const uint32_t nb = n0 + mp + 32u;
                u32x4 va = u32x4{0u, 0u, 0u, 0u}, vb = u32x4{0u, 0u, 0u, 0u};
                if (na >= lo_all && na < hi_all) {
                    const uint32_t pb = blks[mp >> 4u];
                    const uint64_t vs = ((static_cast<uint64_t>(pb) * args.block_size + (mp & 15u)) * nkv + kvh) * 2u + 1u;
                    va = load_kv_16B<IsFp16>(kv_pool, vs, static_cast<uint32_t>(cc));
                }
                if (nb >= lo_all && nb < hi_all) {
                    const uint32_t pb = blks[(mp + 32u) >> 4u];
                    const uint64_t vs = ((static_cast<uint64_t>(pb) * args.block_size + ((mp + 32u) & 15u)) * nkv + kvh) * 2u + 1u;
                    vb = load_kv_16B<IsFp16>(kv_pool, vs, static_cast<uint32_t>(cc));
                }
                vra[u] = va;
                vrb[u] = vb;
            }
        }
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
        if (tile + 1u < t1) {
            load_k(tile + 1u);
        }
        __syncthreads();

        #define PV_STEP(m_idx) \
            do { \
                const uint4 va = *reinterpret_cast<const uint4*>(sV + (m_idx) * kHeadDim + kg * 4); \
                const uint4 vb = *reinterpret_cast<const uint4*>(sV + (m_idx) * kHeadDim + kHeadDim / 2 + kg * 4); \
                _Pragma("unroll") \
                for (int ri = 0; ri < RPT; ++ri) { \
                    const uint32_t pwd = dpp_row_share<((m_idx) & 15)>(pk[ri][(m_idx) >> 4]); \
                    o_acc[ri][0] = dot2u(pwd, va.x, o_acc[ri][0]); \
                    o_acc[ri][1] = dot2u(pwd, va.y, o_acc[ri][1]); \
                    o_acc[ri][2] = dot2u(pwd, va.z, o_acc[ri][2]); \
                    o_acc[ri][3] = dot2u(pwd, va.w, o_acc[ri][3]); \
                    o_acc[ri][4] = dot2u(pwd, vb.x, o_acc[ri][4]); \
                    o_acc[ri][5] = dot2u(pwd, vb.y, o_acc[ri][5]); \
                    o_acc[ri][6] = dot2u(pwd, vb.z, o_acc[ri][6]); \
                    o_acc[ri][7] = dot2u(pwd, vb.w, o_acc[ri][7]); \
                } \
            } while (0)

        PV_STEP(0);  PV_STEP(1);  PV_STEP(2);  PV_STEP(3);
        PV_STEP(4);  PV_STEP(5);  PV_STEP(6);  PV_STEP(7);
        PV_STEP(8);  PV_STEP(9);  PV_STEP(10); PV_STEP(11);
        PV_STEP(12); PV_STEP(13); PV_STEP(14); PV_STEP(15);
        PV_STEP(16); PV_STEP(17); PV_STEP(18); PV_STEP(19);
        PV_STEP(20); PV_STEP(21); PV_STEP(22); PV_STEP(23);
        PV_STEP(24); PV_STEP(25); PV_STEP(26); PV_STEP(27);
        PV_STEP(28); PV_STEP(29); PV_STEP(30); PV_STEP(31);
        #undef PV_STEP
    }

    const float* sinks = reinterpret_cast<const float*>(args.sinks_va);
    const uint16_t* gate_base = reinterpret_cast<const uint16_t*>(args.gate_raw_va);
    uint16_t* out_base = reinterpret_cast<uint16_t*>(args.out_va);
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
        const float m = m_run[ri];
        const float mg = fmaxf(m, sink);
        const float w = (m == -INFINITY) ? 0.0f : expf(m - mg);
        const float den = l * w + expf(sink - mg);
        const float f = w / den;

        const uint4 gr = *reinterpret_cast<const uint4*>(gate_base + (static_cast<uint64_t>(tg) * nh + hq) * kHeadDim + kg * 8);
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
        *reinterpret_cast<uint4*>(out_base + static_cast<uint64_t>(tg) * out_stride + hq * kHeadDim + kg * 8) =
            make_uint4(pack_h2_bits(o[0], o[1]), pack_h2_bits(o[2], o[3]), pack_h2_bits(o[4], o[5]), pack_h2_bits(o[6], o[7]));
    }
}

extern "C" __global__ __launch_bounds__(kTileThreads, 1)
void hix2_prefill_attn_tiled_fp16(Hix2PrefillAttnArgs args) {
    prefill_attn_tiled_impl<true>(args);
}

extern "C" __global__ __launch_bounds__(kTileThreads, 1)
void hix2_prefill_attn_tiled_i8(Hix2PrefillAttnArgs args) {
    prefill_attn_tiled_impl<false>(args);
}
