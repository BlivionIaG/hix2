#include "hix2_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) && defined(__gfx1030__)
#define HIX2_RDNA2 1
#endif

static constexpr int kWave = 32;
static constexpr int kPrefillA8BM = 32;
static constexpr int kPrefillA8BN = 512;
static constexpr int kPrefillA8BK = 128;
static constexpr int kPrefillA8NT = 128;

using v2h = __fp16 __attribute__((ext_vector_type(2)));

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

template <int Mask>
__device__ __forceinline__ float shfl_xor_f32(float v) {
#if defined(HIX2_RDNA2)
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), (Mask << 10) | 0x1F));
#else
    return __shfl_xor(v, Mask, kWave);
#endif
}

template <int Mask>
__device__ __forceinline__ uint32_t shfl_xor_u32(uint32_t v) {
#if defined(HIX2_RDNA2)
    return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(v), (Mask << 10) | 0x1F));
#else
    return static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), Mask, kWave));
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

__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, shfl_xor_f32<16>(v));
    v = fmaxf(v, shfl_xor_f32<8>(v));
    v = fmaxf(v, shfl_xor_f32<4>(v));
    v = fmaxf(v, shfl_xor_f32<2>(v));
    v = fmaxf(v, shfl_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ int32_t sdot4_i8(int32_t a, int32_t b, int32_t c) {
#if defined(HIX2_RDNA2)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    int32_t acc = c;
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

__device__ __forceinline__ float rademacher_sign(uint32_t col_idx) {
    const uint32_t h = (HIX2_SEED_COL ^ col_idx) * HIX2_HASH_MUL;
    return __builtin_bit_cast(float, 0x3F800000u | (h & 0x80000000u));
}

template <int Mask>
__device__ __forceinline__ void fwht_bfly_step(float (&a)[4], uint32_t lane) {
    const bool hi = (lane & static_cast<uint32_t>(Mask)) != 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float peer = shfl_xor_f32<Mask>(a[i]);
        a[i] = hi ? (peer - a[i]) : (a[i] + peer);
    }
}

__device__ __forceinline__ void fwht128_wave32_regs(float (&a)[4], uint32_t lane) {
    const float x0 = a[0] + a[1];
    const float x1 = a[0] - a[1];
    const float x2 = a[2] + a[3];
    const float x3 = a[2] - a[3];
    a[0] = x0 + x2;
    a[1] = x1 + x3;
    a[2] = x0 - x2;
    a[3] = x1 - x3;

    fwht_bfly_step<1>(a, lane);
    fwht_bfly_step<2>(a, lane);
    fwht_bfly_step<4>(a, lane);
    fwht_bfly_step<8>(a, lane);
    fwht_bfly_step<16>(a, lane);

    const float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] *= inv_sqrt128;
    }
}

__device__ __forceinline__ uint32_t pack_i8x4_from_f(float v0, float v1, float v2, float v3, float inv) {
    auto clamp_b = [inv](float x) -> uint32_t {
        int q = static_cast<int>(rintf(x * inv));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    };
    return clamp_b(v0) | (clamp_b(v1) << 8) | (clamp_b(v2) << 16) | (clamp_b(v3) << 24);
}

// ---------------------------------------------------------------------------
// 1. Batched Router TopK-8 Prefill: grid=(m_tokens, 1, 1), block=(128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void hix2_moe_router_topk8_prefill(Hix2RouterPrefillArgs args) {
    const uint32_t tok = static_cast<uint32_t>(blockIdx.x);
    if (tok >= args.m_tokens) return;

    __shared__ uint16_t sx[4096];
    __shared__ float s_sc[128];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t H = args.hidden_size;
    const uint32_t ne = args.num_experts;

    const uint16_t* x_tok = reinterpret_cast<const uint16_t*>(args.x_va) + static_cast<uint64_t>(tok) * H;
    for (uint32_t h = tid; h < H; h += 128u) {
        sx[h] = x_tok[h];
    }
    __syncthreads();

    for (uint32_t e = wave; e < ne; e += 4u) {
        const float4* w_row = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(args.w_router_va) + static_cast<uint64_t>(e) * H);
        float dot = 0.0f;
        for (uint32_t h4 = lane; h4 < (H >> 2); h4 += kWave) {
            const float4 w4 = w_row[h4];
            const uint32_t h = h4 * 4u;
            dot += h_bits2f(sx[h + 0u]) * w4.x;
            dot += h_bits2f(sx[h + 1u]) * w4.y;
            dot += h_bits2f(sx[h + 2u]) * w4.z;
            dot += h_bits2f(sx[h + 3u]) * w4.w;
        }
        dot = wave_sum(dot);
        if (lane == 0u) s_sc[e] = 1.0f / (1.0f + expf(-dot));
    }
    __syncthreads();

    if (wave == 0u) {
        const float* bias = reinterpret_cast<const float*>(args.bias_va);
        uint32_t* out_ids = reinterpret_cast<uint32_t*>(args.out_ids_va) + static_cast<uint64_t>(tok) * args.top_k;
        float* out_wts = reinterpret_cast<float*>(args.out_weights_va) + static_cast<uint64_t>(tok) * args.top_k;

        float sc[4], sb[4];
        bool used[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t e = static_cast<uint32_t>(j) * 32u + lane;
            if (e < ne) {
                sc[j] = s_sc[e];
                sb[j] = sc[j] + bias[e];
                used[j] = false;
            } else {
                sc[j] = 0.0f;
                sb[j] = -1.0e30f;
                used[j] = true;
            }
        }
        float sum_w = 0.0f;
        const uint32_t tk = args.top_k;
        for (uint32_t k = 0u; k < tk; ++k) {
            float bv = -1.0e30f;
            uint32_t be = 0xFFFFFFFFu;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t e = static_cast<uint32_t>(j) * 32u + lane;
                if (!used[j] && (sb[j] > bv || (sb[j] == bv && e < be))) {
                    bv = sb[j];
                    be = e;
                }
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                const float ob = (mask == 16) ? shfl_xor_f32<16>(bv) : ((mask == 8) ? shfl_xor_f32<8>(bv) : ((mask == 4) ? shfl_xor_f32<4>(bv) : ((mask == 2) ? shfl_xor_f32<2>(bv) : shfl_xor_f32<1>(bv))));
                const uint32_t oe = (mask == 16) ? shfl_xor_u32<16>(be) : ((mask == 8) ? shfl_xor_u32<8>(be) : ((mask == 4) ? shfl_xor_u32<4>(be) : ((mask == 2) ? shfl_xor_u32<2>(be) : shfl_xor_u32<1>(be))));
                if (ob > bv || (ob == bv && oe < be)) {
                    bv = ob;
                    be = oe;
                }
            }
            if (lane == 0u) out_ids[k] = be;
            float chosen_sc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (static_cast<uint32_t>(j) * 32u + lane == be) {
                    used[j] = true;
                    chosen_sc = sc[j];
                }
            }
            chosen_sc = wave_sum(chosen_sc);
            if (lane == 0u) {
                out_wts[k] = chosen_sc;
                sum_w += chosen_sc;
            }
        }
        if (lane == 0u) {
            const float inv_s = args.route_scale / (sum_w + 1.0e-20f);
            for (uint32_t k = 0u; k < tk; ++k) out_wts[k] *= inv_s;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Deterministic Ballot Counting Sort + CTA Tile Schedule: grid=(1), block=(256)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_moe_sort_tiles_prefill(Hix2MoeSortTilesArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pairs = args.m_tokens * args.top_k;
    const uint32_t emod = args.expert_mod;
    const uint32_t bm = args.tile_bm;
    const uint32_t* rids = reinterpret_cast<const uint32_t*>(args.router_ids_va);
    int32_t* sorted_ids = reinterpret_cast<int32_t*>(args.sorted_ids_va);
    Hix2MoeCtaInfo* cta_info = reinterpret_cast<Hix2MoeCtaInfo*>(args.cta_info_va);

    __shared__ uint32_t w_cnt[8][128];
    __shared__ uint32_t w_off[8][128];
    __shared__ uint32_t s_cnt[128];
    __shared__ uint32_t s_off[128];
    __shared__ uint32_t s_cta_off[128];

    for (uint32_t i = tid; i < 8u * emod; i += 256u) {
        const uint32_t w = i / emod;
        const uint32_t e = i - w * emod;
        w_cnt[w][e] = 0u;
    }
    __syncthreads();

    const uint32_t per_wave = (((pairs + 7u) >> 3) + 31u) & ~31u;
    const uint32_t p_lo = wave * per_wave;
    const uint32_t p_hi = ((p_lo + per_wave) < pairs) ? (p_lo + per_wave) : pairs;

    for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 32u) {
        const uint32_t p = p_base + lane;
        const uint32_t eid = (p < p_hi) ? (rids[p] % emod) : 0xFFFFFFFFu;
        for (uint32_t e = 0u; e < emod; ++e) {
            const uint32_t mask = static_cast<uint32_t>(__ballot(eid == e));
            if (lane == 0u && mask != 0u) {
                w_cnt[wave][e] += static_cast<uint32_t>(__popc(mask));
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t tot_ctas = 0u;
        for (uint32_t e = 0u; e < emod; ++e) {
            s_off[e] = acc;
            s_cta_off[e] = tot_ctas;
            uint32_t ecnt = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                w_off[w][e] = acc + ecnt;
                ecnt += w_cnt[w][e];
            }
            s_cnt[e] = ecnt;
            acc += ecnt;
            tot_ctas += (ecnt + bm - 1u) / bm;
        }
        *reinterpret_cast<uint32_t*>(args.num_ctas_va) = tot_ctas;
    }
    __syncthreads();

    if (tid < emod) {
        const uint32_t e = tid;
        const uint32_t cnt = s_cnt[e];
        const uint32_t base_off = s_off[e];
        const uint32_t base_cta = s_cta_off[e];
        const uint32_t n_tiles = (cnt + bm - 1u) / bm;
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            const uint32_t rem = cnt - t * bm;
            cta_info[base_cta + t].eid = static_cast<int32_t>(e);
            cta_info[base_cta + t].start = static_cast<int32_t>(base_off + t * bm);
            cta_info[base_cta + t].count = static_cast<int32_t>((rem < bm) ? rem : bm);
            cta_info[base_cta + t].pad = 0;
        }
    }

    for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 32u) {
        const uint32_t p = p_base + lane;
        const uint32_t eid = (p < p_hi) ? (rids[p] % emod) : 0xFFFFFFFFu;
        for (uint32_t e = 0u; e < emod; ++e) {
            const uint32_t mask = static_cast<uint32_t>(__ballot(eid == e));
            if (mask != 0u) {
                const uint32_t base_w = w_off[wave][e];
                if (eid == e) {
                    const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                    sorted_ids[base_w + rank] = static_cast<int32_t>(p);
                }
                if (lane == 0u) w_off[wave][e] = base_w + static_cast<uint32_t>(__popc(mask));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fused (Optional Softcapped SwiGLU) + inv_col_scale + FWHT128 + INT8 Quant
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_moe_fwht_i8_prefill(Hix2MoeFwhtI8Args args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    if (pid >= args.pairs) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = pid / args.x_src_div;
    const uint32_t eid = reinterpret_cast<const uint32_t*>(args.router_ids_va)[pid] % args.expert_mod;
    const Hix2Hi2ExpertDesc* desc = &reinterpret_cast<const Hix2Hi2ExpertDesc*>(args.experts_desc_va)[eid];
    const uint16_t* ics = reinterpret_cast<const uint16_t*>(desc->inv_col_scale_va);
    const uint32_t k_pad = args.k_pad;
    const uint32_t k_len = args.k_len;
    const uint32_t tiles = k_pad >> 7;
    int8_t* row_out = reinterpret_cast<int8_t*>(args.out_i8_va) + static_cast<uint64_t>(pid) * k_pad;
    float* sc_out = reinterpret_cast<float*>(args.out_sc_va);

    auto load_tile = [&](uint32_t t, float (&a)[4]) {
        const uint32_t base_c = t * 128u + lane * 4u;
        if (args.use_swiglu == 0u) {
            const uint16_t* xp = reinterpret_cast<const uint16_t*>(args.x_va) + static_cast<uint64_t>(xrow) * k_len;
            const uint2 xv = *reinterpret_cast<const uint2*>(xp + base_c);
            const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = (base_c + static_cast<uint32_t>(i) < k_len) ? h_bits2f(xh[i]) : 0.0f;
                if (ics != nullptr) v *= h_bits2f(ics[base_c + static_cast<uint32_t>(i)]);
                a[i] = v * rademacher_sign(base_c + static_cast<uint32_t>(i));
            }
        } else {
            const uint16_t* gp = reinterpret_cast<const uint16_t*>(args.x_va) + static_cast<uint64_t>(xrow) * (2u * k_len);
            const uint16_t* up = gp + k_len;
            const uint32_t act_off = args.act_off;
            const uint32_t col_off = args.col_off;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t c_pad = base_c + static_cast<uint32_t>(i);
                float v = 0.0f;
                if (c_pad >= act_off && c_pad < act_off + k_len) {
                    const uint32_t c_loc = c_pad - act_off;
                    const float g = h_bits2f(gp[c_loc]);
                    const float u = h_bits2f(up[c_loc]);
                    v = round_f16_f((tanhf(g / args.gate_cap) * args.gate_cap) *
                                    (1.0f / (1.0f + expf(-g))) *
                                    (tanhf(u / args.up_cap) * args.up_cap));
                    if (ics != nullptr) v *= h_bits2f(ics[c_pad]);
                    v *= rademacher_sign(col_off + c_pad);
                }
                a[i] = v;
            }
        }
        fwht128_wave32_regs(a, lane);
    };

    __shared__ float s_am[8];
    float am = 0.0f;
    float regs[4][4];
    uint32_t n_owned = 0u;
    for (uint32_t t = wave; t < tiles && n_owned < 4u; t += 8u) {
        load_tile(t, regs[n_owned]);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(regs[n_owned][0]), fabsf(regs[n_owned][1])),
                             fmaxf(fabsf(regs[n_owned][2]), fabsf(regs[n_owned][3]))));
        ++n_owned;
    }
    am = wave_max(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    uint32_t idx = 0u;
    for (uint32_t t = wave; t < tiles && idx < 4u; t += 8u) {
        const uint32_t base_c = t * 128u + lane * 4u;
        *reinterpret_cast<uint32_t*>(row_out + base_c) =
            pack_i8x4_from_f(regs[idx][0], regs[idx][1], regs[idx][2], regs[idx][3], inv);
        ++idx;
    }
    if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
}

// ---------------------------------------------------------------------------
// 4. HI2 A8 Single-Copy Prefill GEMM: BM=32, BN=512, BK=128, NT=128 (sdot4)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t unpack_i3_v4_quad(
    uint32_t m8, uint32_t s4, uint32_t cb_pos, uint32_t cb_neg, const uint32_t* lds_m8) {
    const uint32_t sel = lds_m8[m8 & 0xFFu] | (((s4 & 0xFu) * 0x00810204u) & 0x04040404u);
    return v_perm_u32(cb_neg, cb_pos, sel);
}

extern "C" __global__ __launch_bounds__(kPrefillA8NT)
void hix2_moe_prefill_a8_v8(Hix2MoePrefillA8Args args) {
    const uint32_t num_ctas = *reinterpret_cast<const uint32_t*>(args.num_ctas_va);
    const uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    if (bx >= num_ctas) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<const Hix2MoeCtaInfo*>(args.cta_info_va)[bx];
    if (ci.count <= 0 || ci.eid < 0) return;

    const uint32_t eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
    const Hix2Hi2ExpertDesc* desc = &reinterpret_cast<const Hix2Hi2ExpertDesc*>(args.experts_desc_va)[eid];

    const uint32_t c3 = desc->c3;
    const uint32_t c4 = desc->c4;
    const uint32_t c2 = desc->c2;
    const uint32_t t3 = (c3 + 511u) >> 9;
    const uint32_t t4 = (c4 + 511u) >> 9;
    const uint32_t t2 = (c2 + 511u) >> 9;
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (by >= t3 + t4 + t2) return;

    constexpr int kCPR = kPrefillA8BK / 16;  // 8 uint4s/row
    constexpr int kNS = (kPrefillA8BM * kCPR) / kPrefillA8NT;  // 2/thread
    __shared__ __attribute__((aligned(16))) int8_t lds_a[kPrefillA8BM * kPrefillA8BK];
    __shared__ int32_t sh_id[kPrefillA8BM];
    __shared__ int32_t sh_xrow[kPrefillA8BM];
    __shared__ float sh_xsc[kPrefillA8BM];
    __shared__ union {
        uint32_t i3_m8[256];
        uint16_t i4_pair[256];
        uint32_t i2_quad[256];
    } lds_lut;

    int mode, local_tile, b_start, b_count;
    const uint32_t* w_base_va;
    if (by < t3) {
        mode = 0;
        local_tile = static_cast<int>(by);
        b_start = 0;
        b_count = static_cast<int>(c3);
        w_base_va = reinterpret_cast<const uint32_t*>(desc->w_i3_va);
    } else if (by < t3 + t4) {
        mode = 1;
        local_tile = static_cast<int>(by - t3);
        b_start = static_cast<int>(c3);
        b_count = static_cast<int>(c4);
        w_base_va = reinterpret_cast<const uint32_t*>(desc->w_i4_va);
    } else {
        mode = 2;
        local_tile = static_cast<int>(by - t3 - t4);
        b_start = static_cast<int>(c3 + c4);
        b_count = static_cast<int>(c2);
        w_base_va = reinterpret_cast<const uint32_t*>(desc->w_i2_va);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int32_t* sorted_ids = reinterpret_cast<const int32_t*>(args.sorted_ids_va);
    const float* x_sc = reinterpret_cast<const float*>(args.x_sc_va);
    if (tid < kPrefillA8BM) {
        const int32_t pid = (tid < ci.count) ? sorted_ids[ci.start + tid] : -1;
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = pid;
        sh_xsc[tid] = ok ? x_sc[pid] : 0.0f;
    }

    uint32_t cb0 = 0u, cb1 = 0u;
    if (mode == 0) {
        cb0 = desc->cb3_i8[1];
        cb1 = v_perm_u32(desc->cb3_i8[0], desc->cb3_i8[0], 0x00010203u);
        for (int t = tid; t < 256; t += kPrefillA8NT) {
            const uint32_t u = static_cast<uint32_t>(t);
            lds_lut.i3_m8[t] = (u & 3u) | (((u >> 2) & 3u) << 8) | (((u >> 4) & 3u) << 16) | ((u >> 6) << 24);
        }
    } else if (mode == 1) {
        const uint32_t cb4_w[4] = {desc->cb4_i8[0], desc->cb4_i8[1], desc->cb4_i8[2], desc->cb4_i8[3]};
        for (int t = tid; t < 256; t += kPrefillA8NT) {
            const uint32_t u = static_cast<uint32_t>(t);
            const uint32_t c0 = u & 0xFu;
            const uint32_t c1 = u >> 4;
            const uint32_t b0 = (cb4_w[c0 >> 2] >> ((c0 & 3u) * 8u)) & 0xFFu;
            const uint32_t b1 = (cb4_w[c1 >> 2] >> ((c1 & 3u) * 8u)) & 0xFFu;
            lds_lut.i4_pair[t] = static_cast<uint16_t>(b0 | (b1 << 8));
        }
    } else {
        const uint32_t cb2 = desc->cb2_i8;
        for (int t = tid; t < 256; t += kPrefillA8NT) {
            const uint32_t u = static_cast<uint32_t>(t);
            const uint32_t sel = (u & 3u) | (((u >> 2) & 3u) << 8) | (((u >> 4) & 3u) << 16) | ((u >> 6) << 24);
            lds_lut.i2_quad[t] = v_perm_u32(cb2, cb2, sel);
        }
    }
    __syncthreads();

    const int nrg = __builtin_amdgcn_readfirstlane((ci.count + 7) >> 3);
    const int nrows = (kPrefillA8BM < (nrg * 8)) ? kPrefillA8BM : (nrg * 8);
    const int n = local_tile * kPrefillA8BN + tid * 4;
    const bool active = n < b_count;
    const int b_pad = (b_count + 3) & ~3;
    const int k = static_cast<int>(desc->k_pad);
    const int nchunks = k / kPrefillA8BK;
    const uint32_t* bp = w_base_va + n;

    int32_t acc[kPrefillA8BM][4];
    #pragma unroll
    for (int m = 0; m < kPrefillA8BM; ++m) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[m][j] = 0;
    }

    const int8_t* x_i8 = reinterpret_cast<const int8_t*>(args.x_i8_va);
    for (int ck = 0; ck < nchunks; ++ck) {
        const int64_t k0 = static_cast<int64_t>(ck) * kPrefillA8BK;
        #pragma unroll
        for (int i = 0; i < kNS; ++i) {
            const int idx = tid + i * kPrefillA8NT;
            const int r = idx / kCPR;
            const int ch = idx - r * kCPR;
            const int xrow = sh_xrow[r];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (xrow >= 0 && r < nrows) {
                v = *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(xrow) * k + k0 + ch * 16);
            }
            *reinterpret_cast<uint4*>(lds_a + r * kPrefillA8BK + ch * 16) = v;
        }
        __syncthreads();

        if (active) {
            uint4 w1_save = make_uint4(0u, 0u, 0u, 0u);
            uint4 w2_save = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                uint32_t q[4][4];
                if (mode == 0) {
                    if ((step & 1) == 0) {
                        const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
                        w1_save = *reinterpret_cast<const uint4*>(bp + b_pad);
                        w2_save = *reinterpret_cast<const uint4*>(bp + 2 * b_pad);
                        bp += 3 * b_pad;
                        const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
                        const uint32_t w2a[4] = {w2_save.x, w2_save.y, w2_save.z, w2_save.w};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            q[j][0] = unpack_i3_v4_quad(w0a[j], w2a[j], cb0, cb1, lds_lut.i3_m8);
                            q[j][1] = unpack_i3_v4_quad(w0a[j] >> 8, w2a[j] >> 4, cb0, cb1, lds_lut.i3_m8);
                            q[j][2] = unpack_i3_v4_quad(w0a[j] >> 16, w2a[j] >> 8, cb0, cb1, lds_lut.i3_m8);
                            q[j][3] = unpack_i3_v4_quad(w0a[j] >> 24, w2a[j] >> 12, cb0, cb1, lds_lut.i3_m8);
                        }
                    } else {
                        const uint32_t w1a[4] = {w1_save.x, w1_save.y, w1_save.z, w1_save.w};
                        const uint32_t w2a[4] = {w2_save.x, w2_save.y, w2_save.z, w2_save.w};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            q[j][0] = unpack_i3_v4_quad(w1a[j], w2a[j] >> 16, cb0, cb1, lds_lut.i3_m8);
                            q[j][1] = unpack_i3_v4_quad(w1a[j] >> 8, w2a[j] >> 20, cb0, cb1, lds_lut.i3_m8);
                            q[j][2] = unpack_i3_v4_quad(w1a[j] >> 16, w2a[j] >> 24, cb0, cb1, lds_lut.i3_m8);
                            q[j][3] = unpack_i3_v4_quad(w1a[j] >> 24, w2a[j] >> 28, cb0, cb1, lds_lut.i3_m8);
                        }
                    }
                } else if (mode == 1) {
                    const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
                    const uint4 w1 = *reinterpret_cast<const uint4*>(bp + b_pad);
                    bp += 2 * b_pad;
                    const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
                    const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        q[j][0] = static_cast<uint32_t>(lds_lut.i4_pair[w0a[j] & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[(w0a[j] >> 8) & 0xFFu]) << 16);
                        q[j][1] = static_cast<uint32_t>(lds_lut.i4_pair[(w0a[j] >> 16) & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[w0a[j] >> 24]) << 16);
                        q[j][2] = static_cast<uint32_t>(lds_lut.i4_pair[w1a[j] & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[(w1a[j] >> 8) & 0xFFu]) << 16);
                        q[j][3] = static_cast<uint32_t>(lds_lut.i4_pair[(w1a[j] >> 16) & 0xFFu]) | (static_cast<uint32_t>(lds_lut.i4_pair[w1a[j] >> 24]) << 16);
                    }
                } else {
                    const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
                    bp += b_pad;
                    const uint32_t wa[4] = {w0.x, w0.y, w0.z, w0.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        q[j][0] = lds_lut.i2_quad[wa[j] & 0xFFu];
                        q[j][1] = lds_lut.i2_quad[(wa[j] >> 8) & 0xFFu];
                        q[j][2] = lds_lut.i2_quad[(wa[j] >> 16) & 0xFFu];
                        q[j][3] = lds_lut.i2_quad[wa[j] >> 24];
                    }
                }

                const int8_t* a_step = lds_a + step * 16;
                #pragma unroll
                for (int rg = 0; rg < 4; ++rg) {
                    if (rg < nrg) {
                        #pragma unroll
                        for (int mi = 0; mi < 8; ++mi) {
                            const int m = rg * 8 + mi;
                            const uint4 av = *reinterpret_cast<const uint4*>(a_step + m * kPrefillA8BK);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int32_t c = acc[m][j];
                                c = sdot4_i8(static_cast<int32_t>(q[j][0]), static_cast<int32_t>(av.x), c);
                                c = sdot4_i8(static_cast<int32_t>(q[j][1]), static_cast<int32_t>(av.y), c);
                                c = sdot4_i8(static_cast<int32_t>(q[j][2]), static_cast<int32_t>(av.z), c);
                                c = sdot4_i8(static_cast<int32_t>(q[j][3]), static_cast<int32_t>(av.w), c);
                                acc[m][j] = c;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;
    const float* rsc_i8 = reinterpret_cast<const float*>(desc->row_scale_i8_va);
    const uint16_t* row_id = reinterpret_cast<const uint16_t*>(desc->row_id_va);
    uint16_t* out = reinterpret_cast<uint16_t*>(args.out_f16_va);
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);

    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int64_t dst_col[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (n + j < b_count) {
            const int grow = b_start + n + j;
            sc[j] = rsc_i8[grow];
            dst_col[j] = static_cast<int64_t>(row_id[grow]);
        }
    }
    const bool contig4 = (n + 3 < b_count) && ((out_stride & 3) == 0) && ((dst_col[0] & 3) == 0) &&
        (dst_col[1] == dst_col[0] + 1) && (dst_col[2] == dst_col[0] + 2) && (dst_col[3] == dst_col[0] + 3);

    #pragma unroll
    for (int rg = 0; rg < 4; ++rg) {
        if (rg < nrg) {
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m = rg * 8 + mi;
                const int32_t pid = sh_id[m];
                if (pid >= 0) {
                    const float xm = sh_xsc[m];
                    const int64_t row_off = static_cast<int64_t>(pid) * out_stride;
                    if (contig4) {
                        const uint32_t p01 = static_cast<uint32_t>(f2h_bits(static_cast<float>(acc[m][0]) * (sc[0] * xm))) |
                                             (static_cast<uint32_t>(f2h_bits(static_cast<float>(acc[m][1]) * (sc[1] * xm))) << 16);
                        const uint32_t p23 = static_cast<uint32_t>(f2h_bits(static_cast<float>(acc[m][2]) * (sc[2] * xm))) |
                                             (static_cast<uint32_t>(f2h_bits(static_cast<float>(acc[m][3]) * (sc[3] * xm))) << 16);
                        *reinterpret_cast<uint2*>(out + row_off + dst_col[0]) = make_uint2(p01, p23);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (n + j < b_count) {
                                out[row_off + dst_col[j]] = f2h_bits(static_cast<float>(acc[m][j]) * (sc[j] * xm));
                            }
                        }
                    }
                }
            }
        }
    }
}
