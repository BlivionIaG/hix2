#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_wmma.h"

namespace hix2_gemm_detail {

using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

template <int BM_, int BN_, int BK_, int TM_, int TN_, int NBUF_, int PAD_, int RAST_, bool SWZ_, int BROT_, int SRP_OVERRIDE_ = 0>
struct GemmDesign {
    static constexpr int BM = BM_;
    static constexpr int BN = BN_;
    static constexpr int BK = BK_;
    static constexpr int TM = TM_;
    static constexpr int TN = TN_;
    static constexpr int NBUF = NBUF_;
    static constexpr int PAD = PAD_;
    static constexpr int RAST = RAST_;
    static constexpr bool SWZ = SWZ_;
    static constexpr int BROT = BROT_;

    static constexpr int TX = BN / TN;
    static constexpr int TY = BM / TM;
    static constexpr int T = TX * TY;
    static constexpr int WAVES = T / 32;
    static constexpr int MWAVES = (WAVES == 8 && BM >= BN) ? 4 : 2;
    static constexpr int NWAVES = WAVES / MWAVES;
    static constexpr int WM = (BM / MWAVES) / 16;
    static constexpr int WN = (BN / NWAVES) / 16;

    static constexpr int LD = BK + PAD;
    static constexpr int CH = 8;
    static constexpr int CPR = BK / CH;
    static constexpr int A_CHUNKS = BM * CPR;
    static constexpr int B_CHUNKS = BN * CPR;
    static constexpr int A_PER_T = (A_CHUNKS + T - 1) / T;
    static constexpr int B_PER_T = (B_CHUNKS + T - 1) / T;
    static constexpr int A_LDS = BM * LD;
    static constexpr int B_LDS = BN * LD;
    static constexpr int STAGE = A_LDS + B_LDS;
    static constexpr int KSTEP = (SRP_OVERRIDE_ > 0) ? 8 : 4;
    static constexpr int ND = KSTEP / 2;
    static constexpr int SRP = (SRP_OVERRIDE_ > 0) ? SRP_OVERRIDE_ : ((CPR <= 8) ? (8 / CPR) : 1);
    static constexpr int LDS_BYTES = NBUF * STAGE * 2;

    static_assert(!SWZ || (PAD == 0 && (CPR == 2 || CPR == 4 || CPR == 8) && (TX % 8 == 0) && (TY % 8 == 0)), "SWZ constraints");
    static_assert((BK % KSTEP == 0) && (BK % CH == 0) && (LD % 8 == 0), "BK/LD alignment");
    static_assert((BM % TM == 0) && (BN % TN == 0), "tile divisibility");
    static_assert(T >= 32 && T <= 1024 && (T % 32 == 0), "block size");
    static_assert(WAVES == 4 || WAVES == 8, "Wave32 count must be 4 or 8");
    static_assert(NBUF == 1 || NBUF == 2, "NBUF");
    static_assert(LDS_BYTES <= 65536, "LDS <= 64 KiB");
};

struct DenseGemmStoreEpilogue {
    G_PTR(float) c_f32;
    G_PTR(uint16_t) c_f16;
    int ldo;
    bool out_f32;

    struct ColData {};

    __device__ __forceinline__ ColData load_col(int, int) const { return {}; }

    __device__ __forceinline__ void store(int row, int col, float v, const ColData&) const {
        const size_t at = static_cast<size_t>(row) * ldo + col;
        if (out_f32) {
            c_f32[at] = v;
        } else {
            c_f16[at] = hix2_f2h_bits(v);
        }
    }
};

struct VitGemmEpilogue {
    G_PTR(_Float16) cout16;
    G_PTR(float) cout32;
    G_CPTR(float) bias;
    G_CPTR(float) gamma;
    G_PTR(float) res;
    int ldc;
    uint32_t epi;
    bool has_bias;
    bool has_gamma;

    struct ColData {
        float b;
        float g;
    };

    __device__ __forceinline__ ColData load_col(int col, int N) const {
        return ColData{
            (has_bias && col < N) ? bias[col] : 0.0f,
            (has_gamma && col < N) ? gamma[col] : 0.0f,
        };
    }

    __device__ __forceinline__ void store(int row, int col, float v, const ColData& cd) const {
        const size_t at = static_cast<size_t>(row) * ldc + col;
        if (epi == HIX2_VIT_EPI_F16) {
            cout16[at] = static_cast<_Float16>(v);
        } else if (epi == HIX2_VIT_EPI_F16_BIAS) {
            cout16[at] = static_cast<_Float16>(v + cd.b);
        } else if (epi == HIX2_VIT_EPI_F16_BIAS_GELU) {
            cout16[at] = static_cast<_Float16>(gelu_erf(v + cd.b));
        } else if (epi == HIX2_VIT_EPI_F16_GELU) {
            cout16[at] = static_cast<_Float16>(gelu_erf(v));
        } else if (epi == HIX2_VIT_EPI_F32) {
            cout32[at] = v;
        } else {
            res[at] += cd.g * (v + cd.b);
        }
    }
};

struct Hix2DenseGemmSkReduceArgs {
    uint64_t partial_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t ldo;
    uint32_t split_k;
    uint32_t out_f32;
    uint32_t apply_silu_scale;
    float inv_scale;
    uint32_t pad;
};

template <class P, bool KTailed, class Epilogue>
__device__ __forceinline__ void hix2_dense_gemm_run(
    int M, int N, int K,
    int lda, int ldw,
    int tm, int tn,
    uint64_t a_va, uint64_t w_va,
    const Epilogue& ep,
    int kt_begin = 0,
    int kt_end = -1) {
    constexpr int BM = P::BM;
    constexpr int BN = P::BN;
    constexpr int BK = P::BK;
    constexpr int TM = P::TM;
    constexpr int TN = P::TN;
    constexpr int TX = P::TX;
    constexpr int TY = P::TY;
    constexpr int T = P::T;
    constexpr int LD = P::LD;
    constexpr int CH = P::CH;
    constexpr int CPR = P::CPR;
    constexpr int NBUF = P::NBUF;
    constexpr int A_PER_T = P::A_PER_T;
    constexpr int B_PER_T = P::B_PER_T;

    __shared__ __attribute__((aligned(16))) char lds[P::LDS_BYTES];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % TX;
    const int ty = tid / TX;
    const int swa = P::SWZ ? ((ty / P::SRP) & (CPR - 1)) : 0;
    const int swb = P::SWZ ? ((tx / P::SRP) & (CPR - 1)) : 0;

    auto store_off = [](int r, int kcc) -> int {
        if constexpr (P::SWZ) {
            return r * LD * 2 + ((kcc ^ ((r / P::SRP) & (CPR - 1))) << 4);
        } else {
            return (r * LD + kcc * CH) * 2;
        }
    };
    auto frag_off = [](int kk, int sw) -> int {
        if constexpr (P::SWZ) {
            return (((kk >> 3) ^ sw) << 4) + ((kk & 7) << 1);
        } else {
            return kk * 2;
        }
    };

    const int m0 = tm * BM;
    const int n0 = tn * BN;
    const int nk_total = KTailed ? ((K + BK - 1) / BK) : (K / BK);
    const int kt0 = (kt_end >= 0) ? kt_begin : 0;
    const int kt1 = (kt_end >= 0) ? kt_end : nk_total;
    const bool k_tail = KTailed ? ((K & (BK - 1)) != 0) : false;

    const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
#if defined(HIX2_RDNA3)
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave / P::NWAVES;
    const int wn = wave % P::NWAVES;
    constexpr int WM = P::WM;
    constexpr int WN = P::WN;
    const bool wave_live = (m0 + wm * (BM / P::MWAVES) < M) && (n0 + wn * (BN / P::NWAVES) < N);
    (void)w0;
    (void)swa;
    (void)swb;
    (void)frag_off;
#else
    const bool wave_live = (m0 + w0 / TX < M) && (n0 + ((TX >= 32) ? (w0 % TX) : 0) < N);
#endif

    uint32_t aoff[A_PER_T], boff[B_PER_T];
    #pragma unroll
    for (int v = 0; v < A_PER_T; ++v) {
        const int c = tid + v * T;
        const int row = ((c / CPR) < (BM - 1)) ? (c / CPR) : (BM - 1);
        const int kc = (c % CPR) * CH;
        const int grow = ((m0 + row) < (M - 1)) ? (m0 + row) : (M - 1);
        aoff[v] = static_cast<uint32_t>((grow * lda + kc) * 2);
    }
    #pragma unroll
    for (int v = 0; v < B_PER_T; ++v) {
        const int c = tid + v * T;
        const int row = ((c / CPR) < (BN - 1)) ? (c / CPR) : (BN - 1);
        const int kc = (c % CPR) * CH;
        const int grow = ((n0 + row) < (N - 1)) ? (n0 + row) : (N - 1);
        boff[v] = static_cast<uint32_t>((grow * ldw + kc) * 2);
    }

    u32x4 ra[A_PER_T], rb[B_PER_T];
    const __amdgpu_buffer_rsrc_t rsa = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(reinterpret_cast<const void*>(a_va)),
        static_cast<short>(0),
        static_cast<int>(static_cast<uint32_t>(M) * static_cast<uint32_t>(lda) * 2u),
        0x31014000);
    const __amdgpu_buffer_rsrc_t rsw = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(reinterpret_cast<const void*>(w_va)),
        static_cast<short>(0),
        static_cast<int>(static_cast<uint32_t>(N) * static_cast<uint32_t>(ldw) * 2u),
        0x31014000);

    auto gload = [&](int kt) {
        const uint32_t kb = static_cast<uint32_t>(kt * BK * 2);
        #pragma unroll
        for (int v = 0; v < A_PER_T; ++v) {
            if (A_PER_T * T == P::A_CHUNKS || tid + v * T < P::A_CHUNKS) {
                const u32x4 q = __builtin_amdgcn_raw_buffer_load_b128(rsa, aoff[v], kb, 0);
                if (k_tail) {
                    const int kc = ((tid + v * T) % CPR) * CH;
                    ra[v] = (kt * BK + kc < K) ? q : u32x4{0u, 0u, 0u, 0u};
                } else {
                    ra[v] = q;
                }
            }
        }
        #pragma unroll
        for (int v = 0; v < B_PER_T; ++v) {
            if (B_PER_T * T == P::B_CHUNKS || tid + v * T < P::B_CHUNKS) {
                const u32x4 q = __builtin_amdgcn_raw_buffer_load_b128(rsw, boff[v], kb, 0);
                if (k_tail) {
                    const int kc = ((tid + v * T) % CPR) * CH;
                    rb[v] = (kt * BK + kc < K) ? q : u32x4{0u, 0u, 0u, 0u};
                } else {
                    rb[v] = q;
                }
            }
        }
    };

    auto lstore = [&](int buf) {
        char* as = lds + buf * P::STAGE * 2;
        char* bs = as + P::A_LDS * 2;
        #pragma unroll
        for (int v = 0; v < A_PER_T; ++v) {
            const int c = tid + v * T;
            if (A_PER_T * T == P::A_CHUNKS || c < P::A_CHUNKS) {
                *reinterpret_cast<u32x4*>(as + store_off(c / CPR, c % CPR)) = ra[v];
            }
        }
        #pragma unroll
        for (int v = 0; v < B_PER_T; ++v) {
            const int c = tid + v * T;
            if (B_PER_T * T == P::B_CHUNKS || c < P::B_CHUNKS) {
                char* dst = bs + store_off(c / CPR, c % CPR);
#if defined(HIX2_RDNA3)
                *reinterpret_cast<u32x4*>(dst) = rb[v];
#else
                if constexpr (P::BROT == 0) {
                    *reinterpret_cast<u32x4*>(dst) = rb[v];
                } else {
                    const u32x4 q = rb[v];
                    *reinterpret_cast<u32x4*>(dst) = u32x4{q[1], q[0], q[3], q[2]};
                }
#endif
            }
        }
    };

#if defined(HIX2_RDNA3)
    hix2_f32x8 acc[WM][WN];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) acc[mi][ni] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    auto compute = [&](int buf) {
        const char* as = lds + buf * P::STAGE * 2;
        const char* bs = as + P::A_LDS * 2;
        const int m_base = wm * (BM / P::MWAVES) + l16;
        const int n_base = wn * (BN / P::NWAVES) + l16;
        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += 16) {
            const int kcc = kk >> 3;
            hix2_f16x16 af[WM];
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                const int r = m_base + mi * 16;
                const v4u32 lo = *reinterpret_cast<const v4u32*>(as + store_off(r, kcc));
                const v4u32 hi = *reinterpret_cast<const v4u32*>(as + store_off(r, kcc + 1));
                af[mi] = hix2_wmma_pack_f16x16(lo, hi);
            }
            #pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                const int r = n_base + ni * 16;
                const v4u32 lo = *reinterpret_cast<const v4u32*>(bs + store_off(r, kcc));
                const v4u32 hi = *reinterpret_cast<const v4u32*>(bs + store_off(r, kcc + 1));
                const hix2_f16x16 bf = hix2_wmma_pack_f16x16(lo, hi);
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    acc[mi][ni] = hix2_wmma_f32_f16(af[mi], bf, acc[mi][ni]);
                }
            }
        }
    };
#else
    using Frag = uint32_t __attribute__((ext_vector_type(P::ND)));
    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    }

    auto compute = [&](int buf) {
        const char* as = lds + buf * P::STAGE * 2;
        const char* bs = as + P::A_LDS * 2;
        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += P::KSTEP) {
            Frag af[TM], bf[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                af[i] = *reinterpret_cast<const Frag*>(as + (ty + TY * i) * LD * 2 + frag_off(kk, swa));
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + TX * j) * LD * 2 + frag_off(kk, swb));
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    #pragma unroll
                    for (int t = 0; t < P::ND; ++t) {
                        acc[i][j] = hix2_dot2_u32(
                            af[i][t],
                            bf[j][P::BROT ? ((P::ND == 2) ? (1 - t) : (t ^ 1)) : t],
                            acc[i][j]);
                    }
                }
            }
        }
    };
#endif

    auto run = [&](int buf) {
        if (!wave_live) return;
        compute(buf);
    };

    if constexpr (NBUF == 2) {
        if (kt0 < kt1) {
            gload(kt0);
            lstore(0);
            __syncthreads();
            int kt = kt0;
            if constexpr (BM >= 128) {
                for (; kt + 1 < kt1; kt += 2) {
                    gload(kt + 1);
                    run(0);
                    lstore(1);
                    __syncthreads();
                    if (kt + 2 < kt1) gload(kt + 2);
                    run(1);
                    if (kt + 2 < kt1) lstore(0);
                    __syncthreads();
                }
                if (kt < kt1) run(0);
            } else {
                for (; kt + 2 < kt1; kt += 2) {
                    gload(kt + 1);
                    run(0);
                    lstore(1);
                    __syncthreads();
                    gload(kt + 2);
                    run(1);
                    lstore(0);
                    __syncthreads();
                }
                if (kt + 1 < kt1) {
                    gload(kt + 1);
                    run(0);
                    lstore(1);
                    __syncthreads();
                    run(1);
                } else {
                    run(0);
                }
            }
        }
    }

#if defined(HIX2_RDNA3)
    const int c_row_base = m0 + wm * (BM / P::MWAVES);
    const int c_col_base = n0 + wn * (BN / P::NWAVES) + hix2_wmma_col(lane);
    typename Epilogue::ColData cd[WN];
    #pragma unroll
    for (int ni = 0; ni < WN; ++ni) cd[ni] = ep.load_col(c_col_base + ni * 16, N);

    #pragma unroll
    for (int ni = 0; ni < WN; ++ni) {
        const int col = c_col_base + ni * 16;
        if (col < N) {
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                    if (row < M) ep.store(row, col, acc[mi][ni][i], cd[ni]);
                }
            }
        }
    }
#else
    typename Epilogue::ColData cd[TN];
    #pragma unroll
    for (int j = 0; j < TN; ++j) cd[j] = ep.load_col(n0 + tx + TX * j, N);

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = m0 + ty + TY * i;
        if (row < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = n0 + tx + TX * j;
                if (col < N) ep.store(row, col, acc[i][j], cd[j]);
            }
        }
    }
#endif
}

template <class P, int = 4>
__device__ __forceinline__ void hix2_hc_up_gate_mix_tiled_run(
    const Hix2Qwen4HcUpGateMixArgs& args) {
    constexpr int BM = P::BM;
    constexpr int BN = P::BN;
    constexpr int BK = P::BK;
    constexpr int TM = P::TM;
    constexpr int TN = P::TN;
    constexpr int TX = P::TX;
    constexpr int TY = P::TY;
    constexpr int T = P::T;
    constexpr int LD = P::LD;
    constexpr int CH = P::CH;
    constexpr int CPR = P::CPR;
    constexpr int A_PER_T = P::A_PER_T;
    constexpr int B_PER_T = P::B_PER_T;

    const int M = static_cast<int>(args.m_tokens);
    const int H = static_cast<int>(args.hidden_size);
    const int HC = static_cast<int>(args.hc_count);
    const int K = static_cast<int>(args.r_hc);
    if (M <= 0 || H <= 0 || HC <= 0 || K <= 0) return;

    const int tm = static_cast<int>(blockIdx.x);
    const int tn = static_cast<int>(blockIdx.y);
    const int m0 = tm * BM;
    const int n0 = tn * BN;
    if (m0 >= M || n0 >= H) return;

    const int nk = (K + BK - 1) / BK;
    const bool k_tail = (K & (BK - 1)) != 0;

    // Double-buffered A + B in LDS keeps footprint <= 16 KiB for higher CU occupancy.
    __shared__ __attribute__((aligned(16))) char lds[P::LDS_BYTES];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % TX;
    const int ty = tid / TX;
    const int swa = P::SWZ ? ((ty / P::SRP) & (CPR - 1)) : 0;
    const int swb = P::SWZ ? ((tx / P::SRP) & (CPR - 1)) : 0;

    auto store_off = [](int r, int kcc) -> int {
        if constexpr (P::SWZ) {
            return r * LD * 2 + ((kcc ^ ((r / P::SRP) & (CPR - 1))) << 4);
        } else {
            return (r * LD + kcc * CH) * 2;
        }
    };
    auto frag_off = [](int kk, int sw) -> int {
        if constexpr (P::SWZ) {
            return (((kk >> 3) ^ sw) << 4) + ((kk & 7) << 1);
        } else {
            return kk * 2;
        }
    };

    const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
#if defined(HIX2_RDNA3)
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave / P::MWAVES;
    const int wn = wave % P::NWAVES;
    constexpr int WM = P::WM;
    constexpr int WN = P::WN;
    const bool wave_live = (m0 + wm * (BM / P::MWAVES) < M) && (n0 + wn * (BN / P::NWAVES) < H);
    (void)w0;
    (void)swa;
    (void)swb;
    (void)frag_off;
#else
    const bool wave_live = (m0 + w0 / TX < M) && (n0 + ((TX >= 32) ? (w0 % TX) : 0) < H);
#endif

    uint32_t aoff[A_PER_T], boff[B_PER_T];
    #pragma unroll
    for (int v = 0; v < A_PER_T; ++v) {
        const int c = tid + v * T;
        const int row = ((c / CPR) < (BM - 1)) ? (c / CPR) : (BM - 1);
        const int kc = (c % CPR) * CH;
        const int grow = ((m0 + row) < (M - 1)) ? (m0 + row) : (M - 1);
        aoff[v] = static_cast<uint32_t>((grow * K + kc) * 2);
    }
    #pragma unroll
    for (int v = 0; v < B_PER_T; ++v) {
        const int c = tid + v * T;
        const int row = ((c / CPR) < (BN - 1)) ? (c / CPR) : (BN - 1);
        const int kc = (c % CPR) * CH;
        const int grow = ((n0 + row) < (H - 1)) ? (n0 + row) : (H - 1);
        boff[v] = static_cast<uint32_t>((grow * K + kc) * 2);
    }

    const __amdgpu_buffer_rsrc_t rsa = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(reinterpret_cast<const void*>(args.hc_u_va)),
        static_cast<short>(0),
        static_cast<int>(static_cast<uint32_t>(M) * static_cast<uint32_t>(K) * 2u),
        0x31014000);

    u32x4 ra[A_PER_T], rb[B_PER_T];
    auto gload = [&](const __amdgpu_buffer_rsrc_t& rsw, int kt) {
        const uint32_t kb = static_cast<uint32_t>(kt * BK * 2);
        #pragma unroll
        for (int v = 0; v < A_PER_T; ++v) {
            if (A_PER_T * T == P::A_CHUNKS || tid + v * T < P::A_CHUNKS) {
                const u32x4 q = __builtin_amdgcn_raw_buffer_load_b128(rsa, aoff[v], kb, 0);
                if (k_tail) {
                    const int kc = ((tid + v * T) % CPR) * CH;
                    ra[v] = (kt * BK + kc < K) ? q : u32x4{0u, 0u, 0u, 0u};
                } else {
                    ra[v] = q;
                }
            }
        }
        #pragma unroll
        for (int v = 0; v < B_PER_T; ++v) {
            if (B_PER_T * T == P::B_CHUNKS || tid + v * T < P::B_CHUNKS) {
                const u32x4 q = __builtin_amdgcn_raw_buffer_load_b128(rsw, boff[v], kb, 0);
                if (k_tail) {
                    const int kc = ((tid + v * T) % CPR) * CH;
                    rb[v] = (kt * BK + kc < K) ? q : u32x4{0u, 0u, 0u, 0u};
                } else {
                    rb[v] = q;
                }
            }
        }
    };
    auto lstore = [&](int buf) {
        char* as = lds + buf * P::STAGE * 2;
        char* bs = as + P::A_LDS * 2;
        #pragma unroll
        for (int v = 0; v < A_PER_T; ++v) {
            const int c = tid + v * T;
            if (A_PER_T * T == P::A_CHUNKS || c < P::A_CHUNKS) {
                *reinterpret_cast<u32x4*>(as + store_off(c / CPR, c % CPR)) = ra[v];
            }
        }
        #pragma unroll
        for (int v = 0; v < B_PER_T; ++v) {
            const int c = tid + v * T;
            if (B_PER_T * T == P::B_CHUNKS || c < P::B_CHUNKS) {
                char* dst = bs + store_off(c / CPR, c % CPR);
#if defined(HIX2_RDNA3)
                *reinterpret_cast<u32x4*>(dst) = rb[v];
#else
                if constexpr (P::BROT == 0) {
                    *reinterpret_cast<u32x4*>(dst) = rb[v];
                } else {
                    const u32x4 q = rb[v];
                    *reinterpret_cast<u32x4*>(dst) = u32x4{q[1], q[0], q[3], q[2]};
                }
#endif
            }
        }
    };

#if defined(HIX2_RDNA3)
    hix2_f32x8 acc[WM][WN];
    hix2_f32x8 mix_acc[WM][WN];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) mix_acc[mi][ni] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    auto compute = [&](int buf) {
        if (!wave_live) return;
        const char* as = lds + buf * P::STAGE * 2;
        const char* bs = as + P::A_LDS * 2;
        const int m_base = wm * (BM / P::MWAVES) + l16;
        const int n_base = wn * (BN / P::NWAVES) + l16;
        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += 16) {
            const int kcc = kk >> 3;
            hix2_f16x16 af[WM];
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                const int r = m_base + mi * 16;
                const v4u32 lo = *reinterpret_cast<const v4u32*>(as + store_off(r, kcc));
                const v4u32 hi = *reinterpret_cast<const v4u32*>(as + store_off(r, kcc + 1));
                af[mi] = hix2_wmma_pack_f16x16(lo, hi);
            }
            #pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                const int r = n_base + ni * 16;
                const v4u32 lo = *reinterpret_cast<const v4u32*>(bs + store_off(r, kcc));
                const v4u32 hi = *reinterpret_cast<const v4u32*>(bs + store_off(r, kcc + 1));
                const hix2_f16x16 bf = hix2_wmma_pack_f16x16(lo, hi);
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    acc[mi][ni] = hix2_wmma_f32_f16(af[mi], bf, acc[mi][ni]);
                }
            }
        }
    };
#else
    using Frag = uint32_t __attribute__((ext_vector_type(P::ND)));
    float acc[TM][TN];
    float mix_acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) mix_acc[i][j] = 0.0f;
    }

    auto compute = [&](int buf) {
        if (!wave_live) return;
        const char* as = lds + buf * P::STAGE * 2;
        const char* bs = as + P::A_LDS * 2;
        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += P::KSTEP) {
            if constexpr (BM <= 32) {
                Frag bf[TN];
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + TX * j) * LD * 2 + frag_off(kk, swb));
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const Frag af = *reinterpret_cast<const Frag*>(as + (ty + TY * i) * LD * 2 + frag_off(kk, swa));
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        #pragma unroll
                        for (int t = 0; t < P::ND; ++t) {
                            acc[i][j] = hix2_dot2_u32(
                                af[t],
                                bf[j][P::BROT ? ((P::ND == 2) ? (1 - t) : (t ^ 1)) : t],
                                acc[i][j]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                Frag af[TM], bf[TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    af[i] = *reinterpret_cast<const Frag*>(as + (ty + TY * i) * LD * 2 + frag_off(kk, swa));
                }
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + TX * j) * LD * 2 + frag_off(kk, swb));
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        #pragma unroll
                        for (int t = 0; t < P::ND; ++t) {
                            acc[i][j] = hix2_dot2_u32(
                                af[i][t],
                                bf[j][P::BROT ? ((P::ND == 2) ? (1 - t) : (t ^ 1)) : t],
                                acc[i][j]);
                        }
                    }
                }
            }
        }
    };
#endif

    G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(args.s_hat_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    for (int hc = 0; hc < HC; ++hc) {
#if defined(HIX2_RDNA3)
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < WN; ++ni) acc[mi][ni] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }
#else
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
        }
#endif
        const uint64_t up_c_va = args.up_w_va + static_cast<uint64_t>(hc) * static_cast<uint64_t>(H) * static_cast<uint64_t>(K) * 2ull;
        const __amdgpu_buffer_rsrc_t rsw = __builtin_amdgcn_make_buffer_rsrc(
            const_cast<void*>(reinterpret_cast<const void*>(up_c_va)),
            static_cast<short>(0),
            static_cast<int>(static_cast<uint32_t>(H) * static_cast<uint32_t>(K) * 2u),
            0x31014000);

        gload(rsw, 0);
        lstore(0);
        __syncthreads();
        int kt = 0;
        for (; kt + 2 < nk; kt += 2) {
            gload(rsw, kt + 1);
            compute(0);
            lstore(1);
            __syncthreads();
            gload(rsw, kt + 2);
            compute(1);
            lstore(0);
            __syncthreads();
        }
        if (kt + 1 < nk) {
            gload(rsw, kt + 1);
            compute(0);
            lstore(1);
            __syncthreads();
            compute(1);
        } else {
            compute(0);
        }

#if defined(HIX2_RDNA3)
        const int c_row_base = m0 + wm * (BM / P::MWAVES);
        const int c_col_base = n0 + wn * (BN / P::NWAVES) + hix2_wmma_col(lane);
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < H) {
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) {
                            const float gl = hix2_round_f16_f(acc[mi][ni][i]);
                            const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                            const uint64_t sh_off = (static_cast<uint64_t>(row) * HC + hc) * H + col;
                            mix_acc[mi][ni][i] += sig * hix2_h_bits2f(s_hat_base[sh_off]);
                        }
                    }
                }
            }
        }
#else
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int row = m0 + ty + TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = n0 + tx + TX * j;
                    if (col < H) {
                        const float gl = hix2_round_f16_f(acc[i][j]);
                        const float sig = 1.0f / (1.0f + hw_exp2_f32(-gl * HIX2_LOG2E));
                        const uint64_t sh_off = (static_cast<uint64_t>(row) * HC + hc) * H + col;
                        mix_acc[i][j] += sig * hix2_h_bits2f(s_hat_base[sh_off]);
                    }
                }
            }
        }
#endif
        if (hc + 1 < HC) __syncthreads();
    }

#if defined(HIX2_RDNA3)
    const int c_row_base = m0 + wm * (BM / P::MWAVES);
    const int c_col_base = n0 + wn * (BN / P::NWAVES) + hix2_wmma_col(lane);
    #pragma unroll
    for (int ni = 0; ni < WN; ++ni) {
        const int col = c_col_base + ni * 16;
        if (col < H) {
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                    if (row < M) {
                        out_base[static_cast<uint64_t>(row) * H + col] =
                            hix2_f2h_bits(mix_acc[mi][ni][i] * args.inv_hc);
                    }
                }
            }
        }
    }
#else
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = m0 + ty + TY * i;
        if (row < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = n0 + tx + TX * j;
                if (col < H) {
                    out_base[static_cast<uint64_t>(row) * H + col] =
                        hix2_f2h_bits(mix_acc[i][j] * args.inv_hc);
                }
            }
        }
    }
#endif
}

} // namespace hix2_gemm_detail
