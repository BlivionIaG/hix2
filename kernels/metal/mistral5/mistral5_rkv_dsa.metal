// Mistral-5 DSA with HI2-KV Rotated Compressed KV Cache (Apple Silicon Metal 3.2 & 4.0)
// (hi2-8b, hi2-6b, asymmetric hi2-5b K=6b/V=4b/idx=u5, hi2-4b, and hi4-kv Q8xK4).
//
// Mirror of kernels/hip/mistral5/mistral5_rkv_dsa.hip reusing hix2_metal_rkv_gqa.h.
// Double-buffered 8-key threadgroup tile (<= 8.5 KiB TG, 1 barrier/tile), zero scratch,
// 1 SIMD32/query-head (8 query heads/TG cooperating on MQA K/V loads -> 8x lower memory traffic).

#include "hix2_metal_rkv_gqa.h"
#include "mistral5/hix2_mistral5_abi.h"

namespace hix2_m5_rkv {

using namespace hix2_metal;

constant constexpr uint32_t kTileK = 8u;
constant constexpr uint32_t kMaxSink = 4u;
constant constexpr uint32_t kMaxWin = 32u;
constant constexpr uint32_t kMaxSide = kMaxSink + kMaxWin;

template <uint32_t Bits>
static inline constexpr uint32_t rec_u32_d256() {
    return (Bits == 8u) ? 68u : (Bits == 6u) ? 52u : (Bits == 5u) ? 44u : 36u;
}

template <uint32_t KBits, uint32_t VBits>
struct MqaLds {
    enum : uint32_t {
        kKRowU32 = rec_u32_d256<KBits>(),
        kVRowU32 = rec_u32_d256<VBits>(),
    };
    uint32_t s_k[2][kTileK][kKRowU32];
    uint32_t s_v[2][kTileK][kVRowU32];
    uint8_t s_valid[2][kTileK];
    uint32_t s_prot_kp[kMaxSide];
};

struct IdxLds {
    uint2 s_q[64][32];
    float s_w[64];
};

static inline float exp2_f32_safe(float x) {
    return metal::exp2(x);
}

template <uint32_t KBits, uint32_t VBits, bool UseHi4, bool IsSplit>
static inline void mqa_impl(
    uint32_t h_base,
    uint32_t sp,
    uint32_t num_splits,
    uint32_t m,
    uint32_t cur_pos,
    uint64_t q_va,
    uint64_t k_cache_va,
    uint64_t v_cache_va,
    uint64_t topk_ids_va,
    uint64_t block_table_va,
    uint64_t partial_va,
    uint64_t lse_va,
    uint64_t out_va,
    uint32_t n_q_heads,
    uint32_t topk,
    float scale,
    uint64_t side_slot_va,
    uint32_t side_sink_rows,
    uint32_t side_win_cap,
    uint32_t tid,
    threadgroup MqaLds<KBits, VBits>& lds) {
    constexpr uint32_t kKRowU32 = rec_u32_d256<KBits>();
    constexpr uint32_t kVRowU32 = rec_u32_d256<VBits>();
    constexpr uint32_t kKRowU4 = kKRowU32 >> 2;
    constexpr uint32_t kVRowU4 = kVRowU32 >> 2;
    constexpr uint32_t kKBytes = kKRowU32 << 2;
    constexpr uint32_t kVBytes = kVRowU32 << 2;
    constexpr uint32_t kKBlkBytes = 16u * kKBytes;
    constexpr uint32_t kVBlkBytes = 16u * kVBytes;
    constexpr float kMidBiasK = (KBits == 8u) ? 0.0f : 0.5f;
    constexpr float kMidBiasV = (VBits == 8u) ? 0.0f : 0.5f;
    constexpr float kPVBias = kMidBiasV - 128.0f;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_in_b = lane >> 3;
    const uint32_t tl = lane & 7u;
    const uint32_t h = h_base + wave;
    const bool active = (h < n_q_heads);

    const uint32_t n_valid = cur_pos + 1u;
    const bool use_topk = (topk_ids_va != 0ull && n_valid > topk);
    const uint32_t eff_len = use_topk ? topk : n_valid;
    const uint32_t eff_splits = (num_splits > 0u) ? num_splits : 1u;
    const uint32_t chunk = (eff_len + eff_splits - 1u) / eff_splits;
    const uint32_t k0 = sp * chunk;
    const uint32_t k1 = metal::min(eff_len, k0 + chunk);

    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(block_table_va);
    device const int32_t* tk_ids = use_topk
        ? (reinterpret_cast<device const int32_t*>(topk_ids_va) + uint64_t(m) * topk)
        : nullptr;
    device const uint8_t* kc = reinterpret_cast<device const uint8_t*>(k_cache_va);
    device const uint8_t* vc = reinterpret_cast<device const uint8_t*>(v_cache_va);

    const bool has_side = (side_slot_va != 0ull) &&
                          (side_sink_rows <= kMaxSink) &&
                          (side_win_cap <= kMaxWin) &&
                          ((side_sink_rows + side_win_cap) > 0u);
    const uint32_t n_slots = has_side ? (side_sink_rows + side_win_cap) : 0u;
    device const uint16_t* side_k = has_side ? reinterpret_cast<device const uint16_t*>(side_slot_va) : nullptr;
    device const uint16_t* side_v = has_side ? (side_k + uint64_t(n_slots) * 256u) : nullptr;
    device const uint32_t* tags = has_side
        ? reinterpret_cast<device const uint32_t*>(side_slot_va + uint64_t(n_slots) * 1024u)
        : nullptr;

    if (k0 >= k1) {
        if (!active) return;
        if constexpr (IsSplit) {
            const uint64_t lse_idx = (uint64_t(m) * n_q_heads + h) * eff_splits + sp;
            if (lane == 0u) reinterpret_cast<device float*>(lse_va)[lse_idx] = -1.0e30f;
            device float* po = reinterpret_cast<device float*>(partial_va) + lse_idx * 256u;
            for (int b = 0; b < 2; ++b) {
                *reinterpret_cast<device float4*>(po + uint32_t(b) * 128u + lane * 4u) = float4(0.0f);
            }
        } else {
            device uint16_t* o_row = reinterpret_cast<device uint16_t*>(out_va) +
                (uint64_t(m) * n_q_heads + h) * 256u;
            for (int b = 0; b < 2; ++b) {
                *reinterpret_cast<device uint2*>(o_row + uint32_t(b) * 128u + lane * 4u) = uint2(0u, 0u);
            }
        }
        return;
    }

    uint2 qp[2] = { uint2(0u, 0u), uint2(0u, 0u) };
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (active) {
        device const uint16_t* q_ptr = reinterpret_cast<device const uint16_t*>(q_va) +
            (uint64_t(m) * n_q_heads + h) * 256u;
        for (int b = 0; b < 2; ++b) {
            qp[b] = *reinterpret_cast<device const uint2*>(q_ptr + uint32_t(b) * 128u + lane * 4u);
        }
    }

    const float scale_l2 = scale * HIX2_LOG2E;
    float m_l2 = -1.0e30f;
    float l_sum = 0.0f;

    auto resolve_kp = [&](uint32_t idx, thread uint32_t& out_kp) -> bool {
        if (idx >= k1) return false;
        if (!use_topk) {
            out_kp = idx;
            return true;
        }
        const int32_t kp = tk_ids[idx];
        if (kp < 0 || uint32_t(kp) >= n_valid) return false;
        out_kp = uint32_t(kp);
        return true;
    };

    // Phase 1: Hoist self-verifying S4+W32 exact-FP16 tokens BEFORE single FWHT-32.
    if (has_side) {
        if (tid < n_slots) lds.s_prot_kp[tid] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!use_topk) {
            if (tid < n_slots) {
                const uint32_t tag = tags[tid];
                if (tag != 0u) {
                    const uint32_t kp = tag - 1u;
                    if (kp >= k0 && kp < k1) lds.s_prot_kp[tid] = tag;
                }
            }
        } else {
            for (uint32_t idx = k0 + tid; idx < k1; idx += 256u) {
                uint32_t kp = 0u, slot = 0u;
                if (resolve_kp(idx, kp) && rkv_prot_slot(kp, tags, side_sink_rows, side_win_cap, slot)) {
                    lds.s_prot_kp[slot] = kp + 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint32_t slot = 0u; slot < n_slots; ++slot) {
                if (lds.s_prot_kp[slot] == 0u) continue;
                device const uint16_t* ks = side_k + uint64_t(slot) * 256u;
                device const uint16_t* vs = side_v + uint64_t(slot) * 256u;
                float dot = 0.0f;
                for (int b = 0; b < 2; ++b) {
                    const uint2 kv = *reinterpret_cast<device const uint2*>(ks + uint32_t(b) * 128u + lane * 4u);
                    dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                    dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                }
                const float sc_l2 = rkv_wave_sum_asc_f32(dot) * scale_l2;
                float w;
                if (sc_l2 > m_l2) {
                    const float a = (m_l2 > -1.0e29f) ? exp2_f32_safe(m_l2 - sc_l2) : 0.0f;
                    l_sum *= a;
                    for (int i = 0; i < 8; ++i) acc[i] *= a;
                    m_l2 = sc_l2;
                    w = 1.0f;
                } else {
                    w = exp2_f32_safe(sc_l2 - m_l2);
                }
                l_sum += w;
                for (int b = 0; b < 2; ++b) {
                    const uint2 vv = *reinterpret_cast<device const uint2*>(vs + uint32_t(b) * 128u + lane * 4u);
                    float v0, v1, v2, v3;
                    hix2_unpack_h2_word(vv.x, v0, v1);
                    hix2_unpack_h2_word(vv.y, v2, v3);
                    acc[b * 4 + 0] = metal::fma(w, v0, acc[b * 4 + 0]);
                    acc[b * 4 + 1] = metal::fma(w, v1, acc[b * 4 + 1]);
                    acc[b * 4 + 2] = metal::fma(w, v2, acc[b * 4 + 2]);
                    acc[b * 4 + 3] = metal::fma(w, v3, acc[b * 4 + 3]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: Double-buffered compressed HI2-KV/HI4-KV in rotated FWHT-32 basis.
    if (active) {
        for (int b = 0; b < 2; ++b) {
            const uint32_t g = uint32_t(b) * 4u + g_in_b;
            float q0, q1, q2, q3;
            hix2_unpack_h2_word(qp[b].x, q0, q1);
            hix2_unpack_h2_word(qp[b].y, q2, q3);
            rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
            qp[b] = uint2(rkv_gqa_pack_h2(q0, q1), rkv_gqa_pack_h2(q2, q3));
            rkv_fwht32_fwd_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
        }
    }

    uint32_t q_i8[2] = { 0u, 0u };
    float q_sc[2] = { 0.0f, 0.0f };
    float q_bias[2] = { 0.0f, 0.0f };
    float zp_acc[2] = { 0.0f, 0.0f };
    if constexpr (UseHi4) {
        if (active) {
            for (int b = 0; b < 2; ++b) {
                float q0, q1, q2, q3;
                hix2_unpack_h2_word(qp[b].x, q0, q1);
                hix2_unpack_h2_word(qp[b].y, q2, q3);
                const float amax = rkv_gqa_group8_absmax_f32(q0, q1, q2, q3);
                q_sc[b] = amax * (1.0f / 127.0f) * scale_l2;
                q_bias[b] = kMidBiasK * ((q0 + q1) + (q2 + q3)) * scale_l2;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                q_i8[b] = rkv_gqa_pack_i8x4_from_f(q0, q1, q2, q3, inv);
            }
        }
    }

    auto prefetch_kv = [&](uint32_t buf, uint32_t idx, thread uint4& pf0, thread uint32_t& pv) {
        pf0 = uint4(0u);
        pv = 0u;
        uint32_t kp = 0u;
        if (!resolve_kp(idx, kp)) return;
        if (has_side) {
            uint32_t dummy = 0u;
            if (rkv_prot_slot(kp, tags, side_sink_rows, side_win_cap, dummy)) return;
        }
        pv = 1u;
        const uint32_t pb = (block_table_va != 0ull) ? blk_tbl[kp >> 4] : (kp >> 4);
        const uint32_t ps = kp & 15u;
        device const uint4* k_src = reinterpret_cast<device const uint4*>(
            kc + uint64_t(pb) * kKBlkBytes + uint64_t(ps) * kKBytes);
        device const uint4* v_src = reinterpret_cast<device const uint4*>(
            vc + uint64_t(pb) * kVBlkBytes + uint64_t(ps) * kVBytes);
        if (lane < kKRowU4) {
            pf0 = k_src[lane];
        } else if (lane < kKRowU4 + kVRowU4) {
            pf0 = v_src[lane - kKRowU4];
        }
        if constexpr (kKRowU4 + kVRowU4 > 32u) {
            const uint32_t v_tail = lane + 32u - kKRowU4;
            if (v_tail < kVRowU4) {
                *reinterpret_cast<threadgroup uint4*>(&lds.s_v[buf][wave][v_tail * 4u]) = v_src[v_tail];
            }
        }
    };

    auto store_kv_lds = [&](uint32_t buf, const uint4 pf0, uint32_t pv) {
        if (lane == 0u) lds.s_valid[buf][wave] = uint8_t(pv);
        if (pv == 0u) return;
        if (lane < kKRowU4) {
            *reinterpret_cast<threadgroup uint4*>(&lds.s_k[buf][wave][lane * 4u]) = pf0;
        } else if (lane < kKRowU4 + kVRowU4) {
            *reinterpret_cast<threadgroup uint4*>(&lds.s_v[buf][wave][(lane - kKRowU4) * 4u]) = pf0;
        }
    };

    uint4 pf0;
    uint32_t pv = 0u;
    prefetch_kv(0u, k0 + wave, pf0, pv);
    store_kv_lds(0u, pf0, pv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t cur_buf = 0u;
    for (uint32_t base = k0; base < k1; base += kTileK) {
        const uint32_t nxt_buf = cur_buf ^ 1u;
        const bool has_next = (base + kTileK < k1);
        if (has_next) prefetch_kv(nxt_buf, base + kTileK + wave, pf0, pv);
        if (active) {
            const uint32_t rem = k1 - base;
            const uint32_t tile_n = (rem < kTileK) ? rem : kTileK;
            for (uint32_t kt = 0u; kt < tile_n; ++kt) {
                if (lds.s_valid[cur_buf][kt] == 0u) continue;
                threadgroup const uint8_t* k_rec = reinterpret_cast<threadgroup const uint8_t*>(&lds.s_k[cur_buf][kt][0]);
                threadgroup const uint8_t* v_rec = reinterpret_cast<threadgroup const uint8_t*>(&lds.s_v[cur_buf][kt][0]);
                float sc_l2;
                if constexpr (UseHi4) {
                    float d_acc = 0.0f;
                    for (int b = 0; b < 2; ++b) {
                        const uint32_t g = uint32_t(b) * 4u + g_in_b;
                        uint32_t kw = 0u;
                        float ksc = 0.0f;
                        rkv_decode_x4_i8_tg<KBits, 256u>(k_rec, g, tl, kw, ksc);
                        const int32_t gd = hix2_dot_i8x4_s16(q_i8[b], kw, 0);
                        d_acc = metal::fma(ksc, metal::fma(q_sc[b], float(gd), q_bias[b]), d_acc);
                    }
                    sc_l2 = rkv_wave_sum_asc_f32(d_acc);
                } else {
                    float dot = 0.0f;
                    for (int b = 0; b < 2; ++b) {
                        const uint32_t g = uint32_t(b) * 4u + g_in_b;
                        uint32_t kw = 0u;
                        float ksc = 0.0f;
                        rkv_decode_x4_i8_tg<KBits, 256u>(k_rec, g, tl, kw, ksc);
                        const uint2 kh2 = rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
                        dot = hix2_dot2_u32(qp[b].x, kh2.x, dot);
                        dot = hix2_dot2_u32(qp[b].y, kh2.y, dot);
                    }
                    sc_l2 = rkv_wave_sum_asc_f32(dot) * scale_l2;
                }

                float w;
                if (sc_l2 > m_l2) {
                    const float a = (m_l2 > -1.0e29f) ? exp2_f32_safe(m_l2 - sc_l2) : 0.0f;
                    l_sum *= a;
                    for (int i = 0; i < 8; ++i) acc[i] *= a;
                    if constexpr (UseHi4) {
                        for (int b = 0; b < 2; ++b) zp_acc[b] *= a;
                    }
                    m_l2 = sc_l2;
                    w = 1.0f;
                } else {
                    w = exp2_f32_safe(sc_l2 - m_l2);
                }
                l_sum += w;

                for (int b = 0; b < 2; ++b) {
                    const uint32_t g = uint32_t(b) * 4u + g_in_b;
                    uint32_t vw = 0u;
                    float vsc = 0.0f;
                    rkv_decode_x4_i8_tg<VBits, 256u>(v_rec, g, tl, vw, vsc);
                    if constexpr (UseHi4) {
                        const float w_sc = w * vsc;
                        zp_acc[b] = metal::fma(w_sc, kPVBias, zp_acc[b]);
                        const uint32_t vwu = vw ^ 0x80808080u;
                        acc[b * 4 + 0] = metal::fma(w_sc, float(vwu & 0xFFu), acc[b * 4 + 0]);
                        acc[b * 4 + 1] = metal::fma(w_sc, float((vwu >> 8) & 0xFFu), acc[b * 4 + 1]);
                        acc[b * 4 + 2] = metal::fma(w_sc, float((vwu >> 16) & 0xFFu), acc[b * 4 + 2]);
                        acc[b * 4 + 3] = metal::fma(w_sc, float(vwu >> 24), acc[b * 4 + 3]);
                    } else {
                        const uint2 vh2 = rkv_i8x4_to_h2_pair<VBits>(vw, vsc);
                        float v0, v1, v2, v3;
                        hix2_unpack_h2_word(vh2.x, v0, v1);
                        hix2_unpack_h2_word(vh2.y, v2, v3);
                        acc[b * 4 + 0] = metal::fma(w, v0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = metal::fma(w, v1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = metal::fma(w, v2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = metal::fma(w, v3, acc[b * 4 + 3]);
                    }
                }
            }
        }
        if (has_next) {
            store_kv_lds(nxt_buf, pf0, pv);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cur_buf = nxt_buf;
    }

    if (!active) return;

    if constexpr (UseHi4) {
        for (int b = 0; b < 2; ++b) {
            const float zb = zp_acc[b];
            acc[b * 4 + 0] += zb;
            acc[b * 4 + 1] += zb;
            acc[b * 4 + 2] += zb;
            acc[b * 4 + 3] += zb;
        }
    }
    for (int b = 0; b < 2; ++b) {
        const uint32_t g = uint32_t(b) * 4u + g_in_b;
        rkv_fwht32_inv_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
    }

    const float inv_s = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if constexpr (IsSplit) {
        // Matches hix2_mistral5_dsa_mqa_reduce_f16: normalized partial + natural-log lse.
        const uint64_t lse_idx = (uint64_t(m) * n_q_heads + h) * eff_splits + sp;
        device float* po = reinterpret_cast<device float*>(partial_va) + lse_idx * 256u;
        for (int b = 0; b < 2; ++b) {
            *reinterpret_cast<device float4*>(po + uint32_t(b) * 128u + lane * 4u) = float4(
                acc[b * 4 + 0] * inv_s, acc[b * 4 + 1] * inv_s,
                acc[b * 4 + 2] * inv_s, acc[b * 4 + 3] * inv_s);
        }
        if (lane == 0u) {
            reinterpret_cast<device float*>(lse_va)[lse_idx] =
                (l_sum > 0.0f) ? (m_l2 * kRkvGqaLn2 + metal::log(l_sum)) : -1.0e30f;
        }
    } else {
        device uint16_t* o_row = reinterpret_cast<device uint16_t*>(out_va) +
            (uint64_t(m) * n_q_heads + h) * 256u;
        for (int b = 0; b < 2; ++b) {
            *reinterpret_cast<device uint2*>(o_row + uint32_t(b) * 128u + lane * 4u) = uint2(
                rkv_gqa_pack_h2(acc[b * 4 + 0] * inv_s, acc[b * 4 + 1] * inv_s),
                rkv_gqa_pack_h2(acc[b * 4 + 2] * inv_s, acc[b * 4 + 3] * inv_s));
        }
    }
}

// DSA indexer scoring reading FWHT-32 rotated HI2-KV idx_k (idx_dim=128, 4 groups of 32).
// Grid: (ceil(scores_stride / 64), m_tokens, 1), Block: (256, 1, 1) -> 8 SIMD32s, 8 keys/wave.
template <uint32_t IdxBits>
static inline void idx_scores_impl(
    constant Hix2Mistral5DsaIdxScoresArgs& args,
    uint3 bg,
    uint tid,
    threadgroup IdxLds& lds) {
    if (args.head_dim != 128u || args.n_heads == 0u || args.n_heads > 64u) return;
    const uint32_t k0 = bg.x * 64u;
    const uint32_t m = bg.y;
    if (m >= args.m_tokens) return;

    const uint32_t q_start = (args.q_start_ptr_va != 0ull)
        ? *reinterpret_cast<device const uint32_t*>(args.q_start_ptr_va)
        : args.q_start_imm;
    const uint32_t q_abs = q_start + m;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tl = lane & 7u;
    const uint32_t g = lane >> 3;

    constexpr uint32_t kIdxRowBytes =
        (IdxBits == 8u) ? 136u : (IdxBits == 6u) ? 104u : (IdxBits == 5u) ? 88u : 72u;
    constexpr uint32_t kIdxBlkBytes = 16u * kIdxRowBytes;

    device const uint16_t* q_base = reinterpret_cast<device const uint16_t*>(args.q_idx_va) +
        uint64_t(m) * args.n_heads * 128u;
    device const uint16_t* w_base = reinterpret_cast<device const uint16_t*>(args.w_proj_va) +
        uint64_t(m) * args.n_heads;

    for (uint32_t h = wave; h < args.n_heads; h += 8u) {
        const uint2 qv = *reinterpret_cast<device const uint2*>(q_base + uint64_t(h) * 128u + lane * 4u);
        float q0, q1, q2, q3;
        hix2_unpack_h2_word(qv.x, q0, q1);
        hix2_unpack_h2_word(qv.y, q2, q3);
        rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
        lds.s_q[h][lane] = uint2(rkv_gqa_pack_h2(q0, q1), rkv_gqa_pack_h2(q2, q3));
        if (lane == 0u) lds.s_w[h] = hix2_h_bits2f(w_base[h]) * args.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint8_t* ikc = reinterpret_cast<device const uint8_t*>(args.k_idx_cache_va);
    device const uint32_t* blk_tbl = reinterpret_cast<device const uint32_t*>(args.block_table_va);
    device float* sc_row = reinterpret_cast<device float*>(args.scores_out_va) +
        uint64_t(m) * args.scores_stride;

    for (uint32_t kb = wave; kb < 64u; kb += 8u) {
        const uint32_t kp = k0 + kb;
        if (kp >= args.scores_stride) continue;
        if (kp > q_abs) {
            if (lane == 0u) sc_row[kp] = -1.0e30f;
            continue;
        }
        const uint32_t pb = (args.block_table_va != 0ull) ? blk_tbl[kp >> 4] : (kp >> 4);
        const uint32_t ps = kp & 15u;
        device const uint8_t* k_rec = ikc + uint64_t(pb) * kIdxBlkBytes + uint64_t(ps) * kIdxRowBytes;
        uint32_t kw = 0u;
        float ksc = 0.0f;
        rkv_decode_x4_i8_dev<IdxBits, 128u>(k_rec, g, tl, kw, ksc);
        const uint2 kh2 = rkv_i8x4_to_h2_pair<IdxBits>(kw, ksc);
        float tot = 0.0f;
        for (uint32_t h = 0u; h < args.n_heads; ++h) {
            const uint2 qh2 = lds.s_q[h][lane];
            float d = hix2_dot2_u32(qh2.x, kh2.x, 0.0f);
            d = hix2_dot2_u32(qh2.y, kh2.y, d);
            d = rkv_wave_sum_asc_f32(d);
            if (d > 0.0f) tot += d * lds.s_w[h];
        }
        if (lane == 0u) sc_row[kp] = tot;
    }
}

} // namespace hix2_m5_rkv

// Commit K/V (D=256) and idx_k (idx_dim=128) into HI2-KV paged pools + optional S4+W32 side-slot.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1) -> 8 SIMD32s covering all 8 g32 groups of D=256.
kernel void hix2_mistral5_dsa_kv_commit_rkv(
    constant Hix2Mistral5DsaKvCommitRkvArgs& rargs [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constant Hix2Mistral5DsaKvCommitArgs& args = rargs.base;
    const uint32_t t = bg.x;
    if (t >= args.m_tokens || args.head_dim != 256u || args.idx_dim != 128u ||
        !hix2_metal::rkv_gqa_valid_mode(args.kv_mode)) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos0 = (args.pos_ptr_va != 0ull)
        ? *reinterpret_cast<device const uint32_t*>(args.pos_ptr_va)
        : args.pos_imm;
    const uint32_t pos = pos0 + t;
    if (pos >= args.max_seq_len) return;

    const uint32_t blk = (args.block_table_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(args.block_table_va)[pos >> 4]
        : (pos >> 4);
    const uint32_t ps = pos & 15u;

    const uint32_t k_mode = hix2_metal::rkv_gqa_k_mode(args.kv_mode);
    const uint32_t v_mode = hix2_metal::rkv_gqa_v_mode(args.kv_mode);
    const uint64_t k_rec_b = hix2_metal::rkv_record_bytes(k_mode, 256u);
    const uint64_t v_rec_b = hix2_metal::rkv_record_bytes(v_mode, 256u);
    const uint64_t ik_rec_b = hix2_metal::rkv_record_bytes(args.kv_mode, 128u);

    device const uint16_t* k_src = reinterpret_cast<device const uint16_t*>(args.k_in_va) + uint64_t(t) * 256u;
    device const uint16_t* v_src = reinterpret_cast<device const uint16_t*>(args.v_in_va) + uint64_t(t) * 256u;
    const uint16_t kb = k_src[tid];
    const uint16_t vb = v_src[tid];

    // Optional race-free S4+W32 exact-FP16 side-slot write.
    if (rargs.side_slot_va != 0ull && rargs.side_sink_rows <= hix2_m5_rkv::kMaxSink && rargs.side_win_cap <= hix2_m5_rkv::kMaxWin) {
        const uint32_t n_slots = rargs.side_sink_rows + rargs.side_win_cap;
        uint32_t slot = n_slots;
        if (pos < rargs.side_sink_rows) {
            slot = pos;
        } else if (rargs.side_win_cap > 0u && (t + rargs.side_win_cap) >= args.m_tokens) {
            slot = rargs.side_sink_rows + (pos % rargs.side_win_cap);
        }
        if (slot < n_slots) {
            device uint16_t* sk = reinterpret_cast<device uint16_t*>(rargs.side_slot_va) + uint64_t(slot) * 256u;
            device uint16_t* sv = reinterpret_cast<device uint16_t*>(rargs.side_slot_va) + uint64_t(n_slots + slot) * 256u;
            sk[tid] = kb;
            sv[tid] = vb;
            if (tid == 0u) {
                reinterpret_cast<device uint32_t*>(rargs.side_slot_va + uint64_t(n_slots) * 1024u)[slot] = pos + 1u;
            }
        }
    }

    if (args.k_cache_va != 0ull) {
        device uint8_t* k_dst = reinterpret_cast<device uint8_t*>(args.k_cache_va) +
            (uint64_t(blk) * 16u + ps) * k_rec_b;
        const float ky = hix2_metal::rkv_fwht32_fwd(hix2_h_bits2f(kb), lane, wave);
        hix2_metal::rkv_encode_group32(ky, lane, wave, 256u, k_mode, k_dst);
    }
    if (args.v_cache_va != 0ull) {
        device uint8_t* v_dst = reinterpret_cast<device uint8_t*>(args.v_cache_va) +
            (uint64_t(blk) * 16u + ps) * v_rec_b;
        const float vy = hix2_metal::rkv_fwht32_fwd(hix2_h_bits2f(vb), lane, wave);
        hix2_metal::rkv_encode_group32(vy, lane, wave, 256u, v_mode, v_dst);
    }
    if (args.idx_k_cache_va != 0ull && wave < 4u) {
        device const uint16_t* ik_src = reinterpret_cast<device const uint16_t*>(args.idx_k_in_va) + uint64_t(t) * 128u;
        device uint8_t* ik_dst = reinterpret_cast<device uint8_t*>(args.idx_k_cache_va) +
            (uint64_t(blk) * 16u + ps) * ik_rec_b;
        const float iy = hix2_metal::rkv_fwht32_fwd(hix2_h_bits2f(ik_src[wave * 32u + lane]), lane, wave);
        hix2_metal::rkv_encode_group32(iy, lane, wave, 128u, args.kv_mode, ik_dst);
    }
}

#define DEFINE_M5_RKV_IDX(SUFFIX, BITS)                                                               \
    kernel void hix2_mistral5_dsa_idx_scores_rkv_##SUFFIX(                                            \
        constant Hix2Mistral5DsaIdxScoresArgs& args [[buffer(0)]],                                    \
        uint3 bg [[threadgroup_position_in_grid]],                                                    \
        uint tid [[thread_index_in_threadgroup]]) {                                                   \
        threadgroup hix2_m5_rkv::IdxLds lds;                                                          \
        hix2_m5_rkv::idx_scores_impl<BITS>(args, bg, tid, lds);                                       \
    }

DEFINE_M5_RKV_IDX(8b, 8u)
DEFINE_M5_RKV_IDX(6b, 6u)
DEFINE_M5_RKV_IDX(5b, 5u)
DEFINE_M5_RKV_IDX(4b, 4u)
#undef DEFINE_M5_RKV_IDX

#define DEFINE_M5_RKV_PAIR(SUFFIX, KBITS, VBITS, USE_HI4)                                             \
    kernel void hix2_mistral5_dsa_mqa_decode_rkv_##SUFFIX(                                            \
        constant Hix2Mistral5DsaMqaDecodeRkvArgs& args [[buffer(0)]],                                 \
        uint3 bg [[threadgroup_position_in_grid]],                                                    \
        uint tid [[thread_index_in_threadgroup]]) {                                                   \
        constant Hix2Mistral5DsaMqaDecodeArgs& a = args.base;                                         \
        const uint32_t h_base = bg.x * 8u;                                                            \
        const uint32_t sp = bg.y;                                                                     \
        const uint32_t m = bg.z;                                                                      \
        if (h_base >= a.n_q_heads || sp >= a.num_splits || m >= a.m_tokens || a.head_dim != 256u) return; \
        const uint32_t cur_pos = ((a.pos_ptr_va != 0ull) ? *reinterpret_cast<device const uint32_t*>(a.pos_ptr_va) : a.pos_imm) + m; \
        threadgroup hix2_m5_rkv::MqaLds<KBITS, VBITS> lds;                                            \
        hix2_m5_rkv::mqa_impl<KBITS, VBITS, USE_HI4, true>(                                           \
            h_base, sp, a.num_splits, m, cur_pos, a.q_va, a.k_cache_va, a.v_cache_va,                 \
            a.topk_ids_va, a.block_table_va, a.partial_va, a.lse_va, 0ull,                            \
            a.n_q_heads, a.topk, a.scale, args.side_slot_va, args.side_sink_rows, args.side_win_cap,  \
            tid, lds);                                                                                \
    }                                                                                                 \
    kernel void hix2_mistral5_dsa_mqa_prefill_rkv_##SUFFIX(                                           \
        constant Hix2Mistral5DsaMqaPrefillRkvArgs& args [[buffer(0)]],                                \
        uint3 bg [[threadgroup_position_in_grid]],                                                    \
        uint tid [[thread_index_in_threadgroup]]) {                                                   \
        constant Hix2Mistral5DsaMqaPrefillArgs& a = args.base;                                        \
        const uint32_t h_base = bg.x * 8u;                                                            \
        const uint32_t m = bg.y;                                                                      \
        if (h_base >= a.n_q_heads || m >= a.m_tokens || a.head_dim != 256u) return;                   \
        const uint32_t cur_pos = a.q_start_pos + m;                                                   \
        threadgroup hix2_m5_rkv::MqaLds<KBITS, VBITS> lds;                                            \
        hix2_m5_rkv::mqa_impl<KBITS, VBITS, USE_HI4, false>(                                          \
            h_base, 0u, 1u, m, cur_pos, a.q_va, a.k_cache_va, a.v_cache_va,                           \
            a.topk_ids_va, a.block_table_va, 0ull, 0ull, a.out_va,                                    \
            a.n_q_heads, a.topk, a.scale, args.side_slot_va, args.side_sink_rows, args.side_win_cap,  \
            tid, lds);                                                                                \
    }

DEFINE_M5_RKV_PAIR(8b, 8u, 8u, false)
DEFINE_M5_RKV_PAIR(6b, 6u, 6u, false)
DEFINE_M5_RKV_PAIR(5b, 6u, 4u, false)
DEFINE_M5_RKV_PAIR(4b, 4u, 4u, false)
DEFINE_M5_RKV_PAIR(hi4, 4u, 4u, true)
#undef DEFINE_M5_RKV_PAIR
