#include "hix2_hi2_v6.h"
#include "hix2_wmma.h"

namespace {

template <bool HAS_BLK_SCALE>
struct V6RowAccum;

template <>
struct V6RowAccum<false> {
    int32_t acc[16];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = 0;
    }

    __device__ __forceinline__ void add_row(int r, int32_t r_acc, G_CPTR(uint16_t), int, int, int) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (r == k) acc[k] += r_acc;
        }
    }

    __device__ __forceinline__ float reduce(uint32_t lane) const {
        int32_t my_row = 0;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int32_t v = acc[r];
            v += hix2_shfl_xor_i32<16>(v);
            v += hix2_shfl_xor_i32<8>(v);
            v += hix2_shfl_xor_i32<4>(v);
            v += hix2_shfl_xor_i32<2>(v);
            v += hix2_shfl_xor_i32<1>(v);
            if (lane == static_cast<uint32_t>(r)) my_row = v;
        }
        return static_cast<float>(my_row);
    }
};

template <>
struct V6RowAccum<true> {
    float acc[16];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    }

    __device__ __forceinline__ void add_row(int r, int32_t r_acc, G_CPTR(uint16_t) blk_scale, int rt, int n_blk_k, int b) {
        const float bs = hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + b]);
        const float fr = static_cast<float>(r_acc) * bs;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (r == k) acc[k] += fr;
        }
    }

    __device__ __forceinline__ float reduce(uint32_t lane) const {
        float my_row = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float v = hix2_wave_sum_f32(acc[r]);
            if (lane == static_cast<uint32_t>(r)) my_row = v;
        }
        return my_row;
    }
};

struct V6HalfAccum {
    float4 a0;
    float4 a1;

    __device__ __forceinline__ void zero() {
        a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __device__ __forceinline__ void add_row(
        int r,
        int32_t r_acc,
        G_CPTR(uint16_t) blk_scale,
        int rt,
        int half,
        int n_blk_k,
        int b,
        bool blk_per_kt) {
        const float bs = blk_per_kt
            ? hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + half * 8 + r) * n_blk_k + b])
            : 1.0f;
        const float fr = static_cast<float>(r_acc) * bs;
        a0.x += (r == 0) ? fr : 0.0f;
        a0.y += (r == 1) ? fr : 0.0f;
        a0.z += (r == 2) ? fr : 0.0f;
        a0.w += (r == 3) ? fr : 0.0f;
        a1.x += (r == 4) ? fr : 0.0f;
        a1.y += (r == 5) ? fr : 0.0f;
        a1.z += (r == 6) ? fr : 0.0f;
        a1.w += (r == 7) ? fr : 0.0f;
    }

    __device__ __forceinline__ float reduce(uint32_t lane) const {
        float my_row = 0.0f;
        const float v0 = hix2_wave_sum_f32(a0.x); if (lane == 0u) my_row = v0;
        const float v1 = hix2_wave_sum_f32(a0.y); if (lane == 1u) my_row = v1;
        const float v2 = hix2_wave_sum_f32(a0.z); if (lane == 2u) my_row = v2;
        const float v3 = hix2_wave_sum_f32(a0.w); if (lane == 3u) my_row = v3;
        const float v4 = hix2_wave_sum_f32(a1.x); if (lane == 4u) my_row = v4;
        const float v5 = hix2_wave_sum_f32(a1.y); if (lane == 5u) my_row = v5;
        const float v6 = hix2_wave_sum_f32(a1.z); if (lane == 6u) my_row = v6;
        const float v7 = hix2_wave_sum_f32(a1.w); if (lane == 7u) my_row = v7;
        return my_row;
    }
};

template <int ROWS>
__device__ __forceinline__ void decode_slice_to_lds_soa(
    G_CPTR(Hix2Hi2V6Desc) desc,
    int rt,
    int kt,
    int n_kt,
    int slice_idx,
    uint32_t* lds_t_ptr,
    int lds_stride) {
    hix2_v6_visit_slice_soa<ROWS, false>(desc, rt, kt, n_kt, slice_idx,
        [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
            uint32_t* dst = lds_t_ptr + r_sub * lds_stride;
            dst[0] = q0;
            dst[1] = q1;
            dst[2] = q2;
            dst[3] = q3;
        });
}

#if defined(HIX2_RDNA3)
template <int BM, bool HAS_BLK_SCALE>
__device__ __forceinline__ void v6_gemm_a8_loop_rdna3(
    Hix2V5GemmA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    int32_t ci_count,
    int rt_base,
    int n_rt,
    int n_kt,
    int k,
    uint32_t (&lds_a)[2][BM][36],
    uint32_t (&lds_w)[2][64][36],
    const int32_t (&sh_id)[BM],
    const int32_t (&sh_xrow)[BM],
    const float (&sh_xsc)[BM]) {
    constexpr int kBK_KT = 8;
    constexpr int kLdsWStride = 36;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const uint32_t l16 = lane & 15u;
    constexpr int kMTiles = BM / 16;
    const int n_m_tiles = (kMTiles > 1 && ci_count > 16) ? 2 : 1;
    const int total_rows = static_cast<int>(desc->r_total);
    const int col16 = hix2_wmma_col(static_cast<int>(lane));
    const int row0 = rt_base * 16 + wave * 16 + col16;
    const bool valid0 = (row0 < total_rows);

    G_CPTR(uint16_t) blk_scale = HAS_BLK_SCALE ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const int tiles_per_blk = HAS_BLK_SCALE ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = HAS_BLK_SCALE ? (n_kt / tiles_per_blk) : 0;

    hix2_i32x8 acc[kMTiles];
    float facc[kMTiles][8];
    if constexpr (HAS_BLK_SCALE) {
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            acc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][i] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) acc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int a_iters = (ci_count * kBK_KT + 127) >> 7;
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);

    auto load_buf = [&](int kt_base, int buf_idx) __attribute__((always_inline)) {
        for (int i = 0; i < a_iters; ++i) {
            const int idx = tid + i * 128;
            const int mr = idx >> 3;
            const int ch = idx & 7;
            if (mr < BM) {
                const int xrow = sh_xrow[mr];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (xrow >= 0 && (kt_base + ch) < n_kt) {
                    v = *reinterpret_cast<G_CPTR(uint4)>(
                        x_i8 + static_cast<int64_t>(xrow) * k + (kt_base + ch) * 16);
                }
                *reinterpret_cast<uint4*>(&lds_a[buf_idx][mr][ch * 4]) = v;
            }
        }
        if (tid < 32) {
            const int r_loc = tid >> 3;
            const int kt_loc = tid & 7;
            const int rt_t = rt_base + r_loc;
            const int kt_t = kt_base + kt_loc;
            uint32_t* lds_t_ptr = &lds_w[buf_idx][r_loc * 16][kt_loc * 4];
            if (rt_t < n_rt && kt_t < n_kt) {
                decode_slice_to_lds_soa<16>(desc, rt_t, kt_t, n_kt, 0, lds_t_ptr, kLdsWStride);
            } else {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    uint32_t* d = lds_t_ptr + r * kLdsWStride;
                    d[0] = 0u;
                    d[1] = 0u;
                    d[2] = 0u;
                    d[3] = 0u;
                }
            }
        }
    };

    if (n_kt > 0) {
        load_buf(0, 0);
        __syncthreads();
    }

    for (int kt_base = 0; kt_base < n_kt; kt_base += kBK_KT) {
        const int buf = (kt_base >> 3) & 1;
        const int rem_kt = n_kt - kt_base;
        const int n_steps = (rem_kt < kBK_KT) ? rem_kt : kBK_KT;
        #pragma nounroll
        for (int step = 0; step < n_steps; ++step) {
            const uint4 wv0 = *reinterpret_cast<const uint4*>(&lds_w[buf][wave * 16 + l16][step * 4]);
            const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
            const uint4 av0 = *reinterpret_cast<const uint4*>(&lds_a[buf][l16][step * 4]);
            const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
            acc[0] = hix2_wmma_i32_s8(a0, b0, acc[0]);
            if constexpr (kMTiles > 1) {
                if (n_m_tiles > 1) {
                    const uint4 av1 = *reinterpret_cast<const uint4*>(&lds_a[buf][16u + l16][step * 4]);
                    const hix2_i32x4 a1 = {static_cast<int>(av1.x), static_cast<int>(av1.y), static_cast<int>(av1.z), static_cast<int>(av1.w)};
                    acc[1] = hix2_wmma_i32_s8(a1, b0, acc[1]);
                }
            }
        }
        if constexpr (HAS_BLK_SCALE) {
            const int blk_idx = hix2_v6_div_blk(kt_base, tiles_per_blk);
            const float bs0 = valid0 ? hix2_h_bits2f(blk_scale[static_cast<size_t>(row0) * n_blk_k + blk_idx]) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                if (kMTiles == 1 || mi < n_m_tiles) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) facc[mi][i] += static_cast<float>(acc[mi][i]) * bs0;
                }
                acc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        if (kt_base + kBK_KT < n_kt) {
            load_buf(kt_base + kBK_KT, buf ^ 1);
            __syncthreads();
        }
    }

    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    const float sc0 = (apply_rs && valid0) ? row_scale[row0] : 1.0f;
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
    if (args.out_f32 != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0 && valid0) {
                        const float v0 = HAS_BLK_SCALE ? facc[mi][i] : static_cast<float>(acc[mi][i]);
                        out_f32[static_cast<int64_t>(pid) * out_stride + row0] = v0 * (sc0 * sh_xsc[m]);
                    }
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0 && valid0) {
                        const float v0 = HAS_BLK_SCALE ? facc[mi][i] : static_cast<float>(acc[mi][i]);
                        out_f16[static_cast<int64_t>(pid) * out_stride + row0] = hix2_f2h_bits(v0 * (sc0 * sh_xsc[m]));
                    }
                }
            }
        }
    }
}
#endif

template <int BM, bool HAS_BLK_SCALE>
__device__ __forceinline__ void v6_gemm_a8_loop(
    Hix2V5GemmA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    int32_t ci_count,
    int rt_base,
    int n_rt,
    int n_kt,
    int k,
    uint32_t (&lds_a)[BM][36],
    uint32_t (&lds_w)[64][36],
    const int32_t (&sh_id)[BM],
    const int32_t (&sh_xrow)[BM],
    const float (&sh_xsc)[BM]) {
    constexpr int kBK_KT = 8;
    constexpr int kLdsWStride = 36;
    const int tid = static_cast<int>(threadIdx.x);
    const int r_loc = tid >> 4;
    const int kt_loc = (tid >> 1) & 7;
    const int w_half = tid & 1;

    G_CPTR(uint16_t) blk_scale = HAS_BLK_SCALE ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const int tiles_per_blk = HAS_BLK_SCALE ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = HAS_BLK_SCALE ? (n_kt / tiles_per_blk) : 0;

#if defined(HIX2_RDNA3)
    const int wave = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const uint32_t l16 = lane & 15u;
    constexpr int kMTiles = BM / 16;
    const int n_m_tiles = (kMTiles > 1 && ci_count > 16) ? 2 : 1;
    const int total_rows = static_cast<int>(desc->r_total);
    const int col16 = hix2_wmma_col(static_cast<int>(lane));
    const int row0 = rt_base * 16 + wave * 32 + col16;
    const int row1 = row0 + 16;
    const bool valid0 = (row0 < total_rows);
    const bool valid1 = (row1 < total_rows);

    hix2_i32x8 acc[kMTiles][2];
    float facc[kMTiles][2][8];
    if constexpr (HAS_BLK_SCALE) {
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                facc[mi][0][i] = 0.0f;
                facc[mi][1][i] = 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            acc[mi][0] = {0, 0, 0, 0, 0, 0, 0, 0};
            acc[mi][1] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    const int a_iters = (ci_count * 16 + 63) >> 6;
#else
    const int tw = tid >> 4;
    const int tc = tid & 15;
    constexpr int kRowsPerTw = BM / 4;
    const int row0 = rt_base * 16 + tc * 4;
    const int total_rows = static_cast<int>(desc->r_total);

    int32_t acc[kRowsPerTw][4];
    float facc[kRowsPerTw][4];
    if constexpr (HAS_BLK_SCALE) {
        #pragma unroll
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) facc[mi][j] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[mi][j] = 0;
        }
    }

    const int nrg = (ci_count + kRowsPerTw - 1) / kRowsPerTw;
    const int a_iters = (nrg * kRowsPerTw * 8 + 63) >> 6;
#endif
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);

    for (int kt_base = 0; kt_base < n_kt; kt_base += kBK_KT) {
        for (int i = 0; i < a_iters; ++i) {
            const int idx = tid + i * 64;
            const int mr = idx >> 3;
            const int ch = idx & 7;
            if (mr < BM) {
                const int xrow = sh_xrow[mr];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (xrow >= 0 && (kt_base + ch) < n_kt) {
                    v = *reinterpret_cast<G_CPTR(uint4)>(
                        x_i8 + static_cast<int64_t>(xrow) * k + (kt_base + ch) * 16);
                }
                *reinterpret_cast<uint4*>(&lds_a[mr][ch * 4]) = v;
            }
        }

        const int rt_t = rt_base + r_loc;
        const int kt_t = kt_base + kt_loc;
        uint32_t* lds_t_ptr = &lds_w[r_loc * 16 + w_half * 8][kt_loc * 4];
        if (rt_t < n_rt && kt_t < n_kt) {
            decode_slice_to_lds_soa<8>(desc, rt_t, kt_t, n_kt, w_half, lds_t_ptr, kLdsWStride);
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint32_t* d = lds_t_ptr + r * kLdsWStride;
                d[0] = 0u;
                d[1] = 0u;
                d[2] = 0u;
                d[3] = 0u;
            }
        }
        __syncthreads();

#if defined(HIX2_RDNA3)
        {
            const int rem_kt = n_kt - kt_base;
            const int n_steps = (rem_kt < kBK_KT) ? rem_kt : kBK_KT;
            auto run_wmma_range = [&](int s_lo, int s_hi) {
                #pragma nounroll
                for (int step = s_lo; step < s_hi; ++step) {
                    const uint4 av0 = *reinterpret_cast<const uint4*>(&lds_a[l16][step * 4]);
                    const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
                    const uint4 wv0 = *reinterpret_cast<const uint4*>(&lds_w[wave * 32 + l16][step * 4]);
                    const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
                    const uint4 wv1 = *reinterpret_cast<const uint4*>(&lds_w[wave * 32 + 16u + l16][step * 4]);
                    const hix2_i32x4 b1 = {static_cast<int>(wv1.x), static_cast<int>(wv1.y), static_cast<int>(wv1.z), static_cast<int>(wv1.w)};
                    acc[0][0] = hix2_wmma_i32_s8(a0, b0, acc[0][0]);
                    acc[0][1] = hix2_wmma_i32_s8(a0, b1, acc[0][1]);
                    if constexpr (kMTiles > 1) {
                        if (n_m_tiles > 1) {
                            const uint4 av1 = *reinterpret_cast<const uint4*>(&lds_a[16u + l16][step * 4]);
                            const hix2_i32x4 a1 = {static_cast<int>(av1.x), static_cast<int>(av1.y), static_cast<int>(av1.z), static_cast<int>(av1.w)};
                            acc[1][0] = hix2_wmma_i32_s8(a1, b0, acc[1][0]);
                            acc[1][1] = hix2_wmma_i32_s8(a1, b1, acc[1][1]);
                        }
                    }
                }
            };
            if constexpr (HAS_BLK_SCALE) {
                #pragma unroll
                for (int mi = 0; mi < kMTiles; ++mi) {
                    acc[mi][0] = {0, 0, 0, 0, 0, 0, 0, 0};
                    acc[mi][1] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
                run_wmma_range(0, n_steps);
                const int blk_idx = hix2_v6_div_blk(kt_base, tiles_per_blk);
                const float bs0 = valid0 ? hix2_h_bits2f(blk_scale[static_cast<size_t>(row0) * n_blk_k + blk_idx]) : 0.0f;
                const float bs1 = valid1 ? hix2_h_bits2f(blk_scale[static_cast<size_t>(row1) * n_blk_k + blk_idx]) : 0.0f;
                #pragma unroll
                for (int mi = 0; mi < kMTiles; ++mi) {
                    if (kMTiles == 1 || mi < n_m_tiles) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            facc[mi][0][i] += static_cast<float>(acc[mi][0][i]) * bs0;
                            facc[mi][1][i] += static_cast<float>(acc[mi][1][i]) * bs1;
                        }
                    }
                }
            } else {
                run_wmma_range(0, n_steps);
            }
        }
#else
        if (tw < nrg) {
            const int rem_kt = n_kt - kt_base;
            const int k_words = (rem_kt < kBK_KT) ? (rem_kt * 4) : 32;
            const int r_off = tc * 4;
            const int m_off = tw * kRowsPerTw;
            auto run_sdot_range = [&](int kw_lo, int kw_hi) {
                #pragma nounroll
                for (int kw = kw_lo; kw < kw_hi; ++kw) {
                    const uint32_t w0 = lds_w[r_off + 0][kw];
                    const uint32_t w1 = lds_w[r_off + 1][kw];
                    const uint32_t w2 = lds_w[r_off + 2][kw];
                    const uint32_t w3 = lds_w[r_off + 3][kw];
                    #pragma unroll
                    for (int mi = 0; mi < kRowsPerTw; ++mi) {
                        const uint32_t av = lds_a[m_off + mi][kw];
                        acc[mi][0] = hix2_v6_sdot4(w0, av, acc[mi][0]);
                        acc[mi][1] = hix2_v6_sdot4(w1, av, acc[mi][1]);
                        acc[mi][2] = hix2_v6_sdot4(w2, av, acc[mi][2]);
                        acc[mi][3] = hix2_v6_sdot4(w3, av, acc[mi][3]);
                    }
                }
            };
            if constexpr (HAS_BLK_SCALE) {
                #pragma unroll
                for (int mi = 0; mi < kRowsPerTw; ++mi) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[mi][j] = 0;
                }
                run_sdot_range(0, k_words);
                const int blk_idx = hix2_v6_div_blk(kt_base, tiles_per_blk);
                float bs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row0 + j < total_rows) {
                        bs[j] = hix2_h_bits2f(blk_scale[static_cast<size_t>(row0 + j) * n_blk_k + blk_idx]);
                    }
                }
                #pragma unroll
                for (int mi = 0; mi < kRowsPerTw; ++mi) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        facc[mi][j] += static_cast<float>(acc[mi][j]) * bs[j];
                    }
                }
            } else {
                run_sdot_range(0, k_words);
            }
        }
#endif
        __syncthreads();
    }

#if defined(HIX2_RDNA3)
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    const float sc0 = (apply_rs && valid0) ? row_scale[row0] : 1.0f;
    const float sc1 = (apply_rs && valid1) ? row_scale[row1] : 1.0f;
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
    if (args.out_f32 != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0) {
                        const float xm = sh_xsc[m];
                        const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                        const float v0 = HAS_BLK_SCALE ? facc[mi][0][i] : static_cast<float>(acc[mi][0][i]);
                        const float v1 = HAS_BLK_SCALE ? facc[mi][1][i] : static_cast<float>(acc[mi][1][i]);
                        if (valid0) out_f32[dst_row + row0] = v0 * (sc0 * xm);
                        if (valid1) out_f32[dst_row + row1] = v1 * (sc1 * xm);
                    }
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi < n_m_tiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0) {
                        const float xm = sh_xsc[m];
                        const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                        const float v0 = HAS_BLK_SCALE ? facc[mi][0][i] : static_cast<float>(acc[mi][0][i]);
                        const float v1 = HAS_BLK_SCALE ? facc[mi][1][i] : static_cast<float>(acc[mi][1][i]);
                        if (valid0) out_f16[dst_row + row0] = hix2_f2h_bits(v0 * (sc0 * xm));
                        if (valid1) out_f16[dst_row + row1] = hix2_f2h_bits(v1 * (sc1 * xm));
                    }
                }
            }
        }
    }
#else
    if (tw >= nrg || row0 >= total_rows) return;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (apply_rs) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (row0 + j < total_rows) sc[j] = row_scale[row0 + j];
        }
    }
    const int m_off = tw * kRowsPerTw;
    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
    if (args.out_f32 != 0u) {
        G_PTR(float) out_f32 = reinterpret_cast<G_PTR(float)>(args.out_va);
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            const int pid = sh_id[m_off + mi];
            if (pid >= 0) {
                const float xm = sh_xsc[m_off + mi];
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride + row0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row0 + j < total_rows) {
                        const float vj = HAS_BLK_SCALE ? facc[mi][j] : static_cast<float>(acc[mi][j]);
                        out_f32[dst_row + j] = vj * (sc[j] * xm);
                    }
                }
            }
        }
    } else {
        G_PTR(uint16_t) out_f16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        for (int mi = 0; mi < kRowsPerTw; ++mi) {
            const int pid = sh_id[m_off + mi];
            if (pid >= 0) {
                const float xm = sh_xsc[m_off + mi];
                const int64_t dst_row = static_cast<int64_t>(pid) * out_stride + row0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (row0 + j < total_rows) {
                        const float vj = HAS_BLK_SCALE ? facc[mi][j] : static_cast<float>(acc[mi][j]);
                        out_f16[dst_row + j] = hix2_f2h_bits(vj * (sc[j] * xm));
                    }
                }
            }
        }
    }
#endif
}

template <int BM>
__device__ __forceinline__ void v6_gemm_a8_impl(Hix2V5GemmA8Args args) {
    constexpr int kBN_RT = 4;
    constexpr int kLdsAStride = 36;
    constexpr int kLdsWStride = 36;

    const bool is_routed = (args.cta_info_va != 0ull);
    uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (!is_routed) {
        constexpr uint32_t kRastM = 4u;
        const uint32_t gx = static_cast<uint32_t>(gridDim.x);
        const uint32_t gy = static_cast<uint32_t>(gridDim.y);
        if (gx > kRastM && gy > 1u) {
            const uint32_t lin = by * gx + bx;
            const uint32_t per_grp = kRastM * gy;
            const uint32_t grp = lin / per_grp;
            const uint32_t in_grp = lin - grp * per_grp;
            const uint32_t m_grp = grp * kRastM;
            const uint32_t m_rem = gx - m_grp;
            const uint32_t m_width = (m_rem < kRastM) ? m_rem : kRastM;
            const uint32_t n_idx = in_grp / m_width;
            const uint32_t m_off = in_grp - n_idx * m_width;
            bx = m_grp + m_off;
            by = (grp & 1u) ? (gy - 1u - n_idx) : n_idx;
        }
    }

    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va);

    if (is_routed) {
        const uint32_t num_ctas = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va);
        if (bx >= num_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[bx];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = ci.start;
        ci_count = ci.count;
        desc = &desc[static_cast<uint32_t>(ci.eid) % args.expert_mod];
    } else {
        const uint32_t m_start = bx * static_cast<uint32_t>(BM);
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(m_start);
        ci_count = static_cast<int32_t>((rem < static_cast<uint32_t>(BM)) ? rem : static_cast<uint32_t>(BM));
    }

    const int n_rt = static_cast<int>(desc->r_total / HIX2_HI2V6_TILE_H);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    const int k = static_cast<int>(desc->k_cols);
    const int rt_base = static_cast<int>(by) * kBN_RT;
    if (rt_base >= n_rt) return;

#if defined(HIX2_RDNA3)
    __shared__ uint32_t lds_a[2][BM][kLdsAStride];
    __shared__ uint32_t lds_w[2][kBN_RT * 16][kLdsWStride];
#else
    __shared__ uint32_t lds_a[BM][kLdsAStride];
    __shared__ uint32_t lds_w[kBN_RT * 16][kLdsWStride];
#endif
    __shared__ int32_t sh_id[BM];
    __shared__ int32_t sh_xrow[BM];
    __shared__ float sh_xsc[BM];

    const int tid = static_cast<int>(threadIdx.x);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid < BM) {
        int32_t pid = -1;
        if (tid < ci_count) {
            pid = is_routed ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + tid] : (ci_start + tid);
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
    }
    __syncthreads();

#if defined(HIX2_RDNA3)
    if (desc->blk_scale_va != 0ull) {
        v6_gemm_a8_loop_rdna3<BM, true>(args, desc, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
    } else {
        v6_gemm_a8_loop_rdna3<BM, false>(args, desc, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
    }
#else
    if (desc->blk_scale_va != 0ull) {
        v6_gemm_a8_loop<BM, true>(args, desc, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
    } else {
        v6_gemm_a8_loop<BM, false>(args, desc, ci_count, rt_base, n_rt, n_kt, k, lds_a, lds_w, sh_id, sh_xrow, sh_xsc);
    }
#endif
}

__device__ __forceinline__ void v6_gemv_a8_store_half(
    Hix2V5GemvA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t pid,
    uint32_t xrow,
    uint32_t half,
    uint32_t lane,
    float my_row_acc,
    bool epilogue_blk_scale) {
    if (lane < 8u) {
        const uint32_t row = rt * 16u + half * 8u + lane;
        const float xs = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[xrow];
        const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
        const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
        const float bs = epilogue_blk_scale
            ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)[row])
            : 1.0f;
        const float val = my_row_acc * (xs * rs * bs);
        const uint64_t dst_idx = static_cast<uint64_t>(pid) * args.out_stride + row;
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[dst_idx] = val;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[dst_idx] = hix2_f2h_bits(val);
        }
    }
}

template <bool USE_SLC = false>
__device__ __forceinline__ void v6_gemv_a8_half_accum(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t xrow,
    int half,
    int kt_start,
    int kt_stride,
    int n_kt,
    uint64_t x_i8_va,
    bool blk_per_kt,
    V6HalfAccum& acc) {
    G_CPTR(uint32_t) x_i8x4 = reinterpret_cast<G_CPTR(uint32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(xrow) * desc->k_cols);
    G_CPTR(uint16_t) blk_scale = blk_per_kt ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const int tiles_per_blk = blk_per_kt ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = blk_per_kt ? (n_kt / tiles_per_blk) : 0;
    acc.zero();

    hix2_v6_run_kt_loop<8, USE_SLC>(
        desc, static_cast<int>(rt), half, kt_start, kt_stride, n_kt,
        [&](int kt, int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
            G_CPTR(uint32_t) xp = x_i8x4 + kt * 4;
            int32_t r_acc = 0;
            r_acc = hix2_v6_sdot4(q0, xp[0], r_acc);
            r_acc = hix2_v6_sdot4(q1, xp[1], r_acc);
            r_acc = hix2_v6_sdot4(q2, xp[2], r_acc);
            r_acc = hix2_v6_sdot4(q3, xp[3], r_acc);
            const int b = blk_per_kt ? hix2_v6_div_blk(kt, tiles_per_blk) : 0;
            acc.add_row(r_sub, r_acc, blk_scale, static_cast<int>(rt), half, n_blk_k, b, blk_per_kt);
        });
}

template <bool USE_SLC = false>
__device__ __forceinline__ void v6_gemv_a8_smallk_body(
    Hix2V5GemvA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t pid,
    uint32_t xrow,
    uint32_t lane,
    int n_rt,
    int n_kt) {
    const bool is_8 = (n_kt <= 8);
    const uint32_t sub_rt = is_8 ? (lane >> 3) : (lane >> 4);
    const uint32_t sub_lane = is_8 ? (lane & 7u) : (lane & 15u);
    const int kt = static_cast<int>(sub_lane);
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x) * (is_8 ? 4u : 2u) + sub_rt;
    const bool tile_valid = (static_cast<int>(rt) < n_rt) && (kt < n_kt);

    G_CPTR(uint16_t) blk_scale = (desc->blk_scale_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const bool has_bs = (blk_scale != nullptr);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const int tiles_per_blk = has_bs ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = has_bs ? (n_kt / tiles_per_blk) : 0;
    const int b = (has_bs && !single_blk && tile_valid) ? hix2_v6_div_blk(kt, tiles_per_blk) : 0;

    V6RowAccum<false> acc;
    acc.zero();

    if (tile_valid) {
        G_CPTR(uint32_t) xp = reinterpret_cast<G_CPTR(uint32_t)>(
            reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<uint64_t>(xrow) * desc->k_cols) + kt * 4;
        const uint32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        hix2_v6_visit_slice_soa<16, USE_SLC>(desc, static_cast<int>(rt), kt, n_kt, 0,
            [&](int r, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
                int32_t r_acc = 0;
                r_acc = hix2_v6_sdot4(q0, x0, r_acc);
                r_acc = hix2_v6_sdot4(q1, x1, r_acc);
                r_acc = hix2_v6_sdot4(q2, x2, r_acc);
                r_acc = hix2_v6_sdot4(q3, x3, r_acc);
                acc.add_row(r, r_acc, nullptr, 0, 0, 0);
            });
    }

    float row0_acc = 0.0f;
    float row1_acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float bs = (has_bs && !single_blk && tile_valid)
            ? hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + b])
            : 1.0f;
        float v = tile_valid ? (static_cast<float>(acc.acc[r]) * bs) : 0.0f;
        if (!is_8) v += hix2_shfl_xor_f32<8>(v);
        v += hix2_shfl_xor_f32<4>(v);
        v += hix2_shfl_xor_f32<2>(v);
        v += hix2_shfl_xor_f32<1>(v);
        if (is_8) {
            if (r < 8 && sub_lane == static_cast<uint32_t>(r)) row0_acc = v;
            if (r >= 8 && sub_lane == static_cast<uint32_t>(r - 8)) row1_acc = v;
        } else {
            if (sub_lane == static_cast<uint32_t>(r)) row0_acc = v;
        }
    }

    if (static_cast<int>(rt) < n_rt) {
        const float xs = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[xrow];
        const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
        G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        const uint32_t r0 = rt * 16u + sub_lane;
        const float rs0 = apply_rs ? row_scale[r0] : 1.0f;
        const float bs0 = single_blk ? hix2_h_bits2f(blk_scale[r0]) : 1.0f;
        const float val0 = row0_acc * (xs * rs0 * bs0);
        const uint64_t dst0 = static_cast<uint64_t>(pid) * args.out_stride + r0;
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[dst0] = val0;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[dst0] = hix2_f2h_bits(val0);
        }
        if (is_8) {
            const uint32_t r1 = r0 + 8u;
            const float rs1 = apply_rs ? row_scale[r1] : 1.0f;
            const float bs1 = single_blk ? hix2_h_bits2f(blk_scale[r1]) : 1.0f;
            const float val1 = row1_acc * (xs * rs1 * bs1);
            const uint64_t dst1 = dst0 + 8u;
            if (args.out_f32 != 0u) {
                reinterpret_cast<G_PTR(float)>(args.out_va)[dst1] = val1;
            } else {
                reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[dst1] = hix2_f2h_bits(val1);
            }
        }
    }
}

__device__ __forceinline__ void v6_gemv_a8_m4_dot(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint32_t lane,
    uint32_t m_cnt,
    uint32_t xr0,
    uint32_t xr1,
    uint32_t xr2,
    uint32_t xr3,
    uint64_t x_i8_va,
    float& mv0,
    float& mv1,
    float& mv2,
    float& mv3) {
    const int q = static_cast<int>(wave);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    G_CPTR(uint16_t) blk_scale = (desc->blk_scale_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const bool has_bs = (blk_scale != nullptr);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const int tiles_per_blk = has_bs ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = has_bs ? (n_kt / tiles_per_blk) : 0;
    G_CPTR(int8_t) x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(x_i8_va);

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    hix2_v6_run_kt_loop<4, false>(
        desc, static_cast<int>(rt), q, static_cast<int>(lane), 32, n_kt,
        [&](int kt, int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
            float bs_val = 1.0f;
            if (has_bs && !single_blk) {
                const int b = hix2_v6_div_blk(kt, tiles_per_blk);
                bs_val = hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + q * 4 + r_sub) * n_blk_k + b]);
            }
            auto do_tok = [&](uint32_t xrow, float4& acc_m) __attribute__((always_inline)) {
                G_CPTR(uint32_t) xp = reinterpret_cast<G_CPTR(uint32_t)>(
                    x_i8_base + static_cast<uint64_t>(xrow) * desc->k_cols) + kt * 4;
                int32_t d = hix2_v6_sdot4(q0, xp[0], 0);
                d = hix2_v6_sdot4(q1, xp[1], d);
                d = hix2_v6_sdot4(q2, xp[2], d);
                d = hix2_v6_sdot4(q3, xp[3], d);
                const float f = static_cast<float>(d) * bs_val;
                acc_m.x += (r_sub == 0) ? f : 0.0f;
                acc_m.y += (r_sub == 1) ? f : 0.0f;
                acc_m.z += (r_sub == 2) ? f : 0.0f;
                acc_m.w += (r_sub == 3) ? f : 0.0f;
            };
            do_tok(xr0, acc0);
            if (m_cnt > 1u) do_tok(xr1, acc1);
            if (m_cnt > 2u) do_tok(xr2, acc2);
            if (m_cnt > 3u) do_tok(xr3, acc3);
        });

    auto red_row = [&](int r, float a0, float a1, float a2, float a3) __attribute__((always_inline)) {
        hix2_wave_sum4_f32(a0, a1, a2, a3);
        if (lane == static_cast<uint32_t>(r)) {
            mv0 = a0;
            mv1 = a1;
            mv2 = a2;
            mv3 = a3;
        }
    };
    red_row(0, acc0.x, acc1.x, acc2.x, acc3.x);
    red_row(1, acc0.y, acc1.y, acc2.y, acc3.y);
    red_row(2, acc0.z, acc1.z, acc2.z, acc3.z);
    red_row(3, acc0.w, acc1.w, acc2.w, acc3.w);
}

__device__ __forceinline__ void v6_gemv_a8_m4_store(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t wave,
    uint32_t lane,
    uint32_t m_cnt,
    uint32_t xr0,
    uint32_t xr1,
    uint32_t xr2,
    uint32_t xr3,
    uint32_t op0,
    uint32_t op1,
    uint32_t op2,
    uint32_t op3,
    uint64_t x_sc_va,
    uint64_t out_va,
    uint32_t out_stride,
    uint32_t out_f32,
    float mv0,
    float mv1,
    float mv2,
    float mv3) {
    if (lane >= 4u) return;
    const uint32_t row = rt * 16u + wave * 4u + lane;
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
    const bool single_blk = (desc->blk_scale_va != 0ull) && (desc->blk_k == desc->k_cols);
    const float bs = single_blk ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)[row]) : 1.0f;
    const float sc_rb = rs * bs;
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(x_sc_va);
    auto store_tok = [&](uint32_t xr, uint32_t op, float mv) __attribute__((always_inline)) {
        const float val = mv * (x_sc[xr] * sc_rb);
        const uint64_t dst_idx = static_cast<uint64_t>(op) * out_stride + row;
        if (out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(out_va)[dst_idx] = val;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(out_va)[dst_idx] = hix2_f2h_bits(val);
        }
    };
    store_tok(xr0, op0, mv0);
    if (m_cnt > 1u) store_tok(xr1, op1, mv1);
    if (m_cnt > 2u) store_tok(xr2, op2, mv2);
    if (m_cnt > 3u) store_tok(xr3, op3, mv3);
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Decode GEMV Kernels (gfx1030 10w/simd <= 96 VGPRs)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64, 8)
void hix2_v6_gemv_a8(Hix2V5GemvA8Args args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t half = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (pid >= args.m_tokens) return;

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod;
        desc = &desc[eid];
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }

    const int n_rt = static_cast<int>(desc->r_total / HIX2_HI2V6_TILE_H);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    if (static_cast<int>(rt) >= n_rt) return;

    const bool has_bs = (desc->blk_scale_va != 0ull);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const bool blk_per_kt = has_bs && !single_blk;
    V6HalfAccum acc;
#if defined(HIX2_RDNA3)
    if (args.use_slc != 0u) {
        v6_gemv_a8_half_accum<true>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(lane), 32, n_kt, args.x_i8_va, blk_per_kt, acc);
    } else {
        v6_gemv_a8_half_accum<false>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(lane), 32, n_kt, args.x_i8_va, blk_per_kt, acc);
    }
#else
    v6_gemv_a8_half_accum<false>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(lane), 32, n_kt, args.x_i8_va, blk_per_kt, acc);
#endif
    v6_gemv_a8_store_half(args, desc, rt, pid, xrow, half, lane, acc.reduce(lane), single_blk);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_v6_gemv_a8_cta_sk4(Hix2V5GemvA8Args args) {
    __shared__ float lds_red[2][2][8];
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t half = wave & 1u;
    const uint32_t sk_part = wave >> 1;
    const uint32_t lane = tid & 31u;
    if (pid >= args.m_tokens) return;

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod;
        desc = &desc[eid];
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }

    const int n_rt = static_cast<int>(desc->r_total / HIX2_HI2V6_TILE_H);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    if (static_cast<int>(rt) >= n_rt) return;

    const bool has_bs = (desc->blk_scale_va != 0ull);
    const bool single_blk = has_bs && (desc->blk_k == desc->k_cols);
    const bool blk_per_kt = has_bs && !single_blk;
    V6HalfAccum acc;
#if defined(HIX2_RDNA3)
    if (args.use_slc != 0u) {
        v6_gemv_a8_half_accum<true>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(sk_part * 32u + lane), 64, n_kt, args.x_i8_va, blk_per_kt, acc);
    } else {
        v6_gemv_a8_half_accum<false>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(sk_part * 32u + lane), 64, n_kt, args.x_i8_va, blk_per_kt, acc);
    }
#else
    v6_gemv_a8_half_accum<false>(desc, rt, xrow, static_cast<int>(half), static_cast<int>(sk_part * 32u + lane), 64, n_kt, args.x_i8_va, blk_per_kt, acc);
#endif
    const float w_acc = acc.reduce(lane);
    if (lane < 8u) {
        lds_red[sk_part][half][lane] = w_acc;
    }
    __syncthreads();
    if (sk_part == 0u && lane < 8u) {
        const float sum = lds_red[0][half][lane] + lds_red[1][half][lane];
        v6_gemv_a8_store_half(args, desc, rt, pid, xrow, half, lane, sum, single_blk);
    }
}

extern "C" __global__ __launch_bounds__(32, 8)
void hix2_v6_gemv_a8_smallk(Hix2V5GemvA8Args args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    if (pid >= args.m_tokens) return;

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod;
        desc = &desc[eid];
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }

    const int n_rt = static_cast<int>(desc->r_total / HIX2_HI2V6_TILE_H);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    if (n_kt <= 0 || n_kt > 16) return;

#if defined(HIX2_RDNA3)
    if (args.use_slc != 0u) {
        v6_gemv_a8_smallk_body<true>(args, desc, pid, xrow, lane, n_rt, n_kt);
    } else {
        v6_gemv_a8_smallk_body<false>(args, desc, pid, xrow, lane, n_rt, n_kt);
    }
#else
    v6_gemv_a8_smallk_body<false>(args, desc, pid, xrow, lane, n_rt, n_kt);
#endif
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_v6_gemv_a8_m4(Hix2V5GemvA8Args args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
    if (m_base >= args.m_tokens) return;
    const uint32_t rem = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem < 4u) ? rem : 4u;

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    const uint32_t n_rt = desc->r_total / HIX2_HI2V6_TILE_H;
    if (rt >= n_rt) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xr0 = m_base;
    const uint32_t xr1 = m_base + ((1u < m_cnt) ? 1u : 0u);
    const uint32_t xr2 = m_base + ((2u < m_cnt) ? 2u : 0u);
    const uint32_t xr3 = m_base + ((3u < m_cnt) ? 3u : 0u);
    float mv0 = 0.0f, mv1 = 0.0f, mv2 = 0.0f, mv3 = 0.0f;
    v6_gemv_a8_m4_dot(desc, rt, wave, lane, m_cnt, xr0, xr1, xr2, xr3, args.x_i8_va, mv0, mv1, mv2, mv3);
    v6_gemv_a8_m4_store(desc, rt, wave, lane, m_cnt, xr0, xr1, xr2, xr3, xr0, xr1, xr2, xr3, args.x_sc_va, args.out_va, args.out_stride, args.out_f32, mv0, mv1, mv2, mv3);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_v6_gemv_a8_grouped(Hix2V5GemvA8GroupedArgs args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_uniq = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va);
    if (g_idx >= n_uniq) return;

    const Hix2MoeUniqueGroup grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va)[g_idx];
    const uint32_t m_cnt = (grp.count <= 4u) ? grp.count : 4u;
    if (m_cnt == 0u) return;

    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va) + grp.eid;
    const uint32_t n_rt = desc->r_total / HIX2_HI2V6_TILE_H;
    if (rt >= n_rt) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t op0 = grp.out_pid[0];
    const uint32_t op1 = grp.out_pid[(1u < m_cnt) ? 1u : 0u];
    const uint32_t op2 = grp.out_pid[(2u < m_cnt) ? 2u : 0u];
    const uint32_t op3 = grp.out_pid[(3u < m_cnt) ? 3u : 0u];
    const bool xip = (args.x_is_pid != 0u);
    const uint32_t xr0 = xip ? op0 : static_cast<uint32_t>(grp.xrow[0]);
    const uint32_t xr1 = xip ? op1 : static_cast<uint32_t>(grp.xrow[(1u < m_cnt) ? 1u : 0u]);
    const uint32_t xr2 = xip ? op2 : static_cast<uint32_t>(grp.xrow[(2u < m_cnt) ? 2u : 0u]);
    const uint32_t xr3 = xip ? op3 : static_cast<uint32_t>(grp.xrow[(3u < m_cnt) ? 3u : 0u]);
    float mv0 = 0.0f, mv1 = 0.0f, mv2 = 0.0f, mv3 = 0.0f;
    v6_gemv_a8_m4_dot(desc, rt, wave, lane, m_cnt, xr0, xr1, xr2, xr3, args.x_i8_va, mv0, mv1, mv2, mv3);
    v6_gemv_a8_m4_store(desc, rt, wave, lane, m_cnt, xr0, xr1, xr2, xr3, op0, op1, op2, op3, args.x_sc_va, args.out_va, args.out_stride, args.out_f32, mv0, mv1, mv2, mv3);
}

// ---------------------------------------------------------------------------
// 2. Prefill & MoE Aligned GEMM (BM=32 / BM=16, BN=64)
// ---------------------------------------------------------------------------
#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128, 2)
#else
extern "C" __global__ __launch_bounds__(64, 4)
#endif
void hix2_v6_gemm_a8(Hix2V5GemmA8Args args) {
    v6_gemm_a8_impl<32>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128, 2)
#else
extern "C" __global__ __launch_bounds__(64, 8)
#endif
void hix2_v6_gemm_a8_bm16(Hix2V5GemmA8Args args) {
    v6_gemm_a8_impl<16>(args);
}

// ---------------------------------------------------------------------------
// 3. Post-unrotation outer_svh row_scale epilogue (when rot_out > 1 && outer_svh)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_v6_mul_row_scale(Hix2V6MulRowScaleArgs args) {
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t total = args.m_tokens * args.n_cols;
    if (idx >= total) return;
    const uint32_t m = idx / args.n_cols;
    const uint32_t c = idx - m * args.n_cols;
    const float rs = reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[c];
    const uint64_t off = static_cast<uint64_t>(m) * args.out_stride + c;
    if (args.is_f32 != 0u) {
        G_PTR(float) p = reinterpret_cast<G_PTR(float)>(args.inout_va);
        p[off] = p[off] * rs;
    } else {
        G_PTR(uint16_t) p = reinterpret_cast<G_PTR(uint16_t)>(args.inout_va);
        p[off] = hix2_f2h_bits(hix2_h_bits2f(p[off]) * rs);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v6_mul_row_scale_moe(Hix2V6MulRowScaleMoeArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t p = static_cast<uint32_t>(blockIdx.y);
    if (p >= args.pairs || c >= args.n_cols) return;
    const uint32_t eid = static_cast<uint32_t>(reinterpret_cast<G_CPTR(int32_t)>(args.router_ids_va)[p]) % args.expert_mod;
    const Hix2Hi2V6Desc& d = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va)[eid];
    const float rs = reinterpret_cast<G_CPTR(float)>(d.row_scale_va)[c];
    const uint64_t off = static_cast<uint64_t>(p) * args.n_cols + c;
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.inout_va);
    out[off] = hix2_f2h_bits(hix2_h_bits2f(out[off]) * rs);
}
