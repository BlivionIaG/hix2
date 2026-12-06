#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_wmma.h"

using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

template <int BM_, int BN_, int BK_, int TM_, int TN_, int NBUF_, int PAD_, int RAST_, bool SWZ_, int BROT_>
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
    static constexpr int KSTEP = 4;
    static constexpr int ND = 2;
    static constexpr int SRP = (CPR <= 8) ? (8 / CPR) : 1;
    static constexpr int LDS_BYTES = NBUF * STAGE * 2;

    static_assert(!SWZ || (PAD == 0 && (CPR == 2 || CPR == 4 || CPR == 8) && (TX % 8 == 0) && (TY % 8 == 0)), "SWZ constraints");
    static_assert((BK % KSTEP == 0) && (BK % CH == 0) && (LD % 8 == 0), "BK/LD alignment");
    static_assert((BM % TM == 0) && (BN % TN == 0), "tile divisibility");
    static_assert(T >= 32 && T <= 1024 && (T % 32 == 0), "block size");
    static_assert(NBUF == 1 || NBUF == 2, "NBUF");
    static_assert(LDS_BYTES <= 65536, "LDS <= 64 KiB");
};

using D128x128 = GemmDesign<128, 128, 32, 8, 16, 2, 0, 8, true, 1>;
using D64x128  = GemmDesign<64, 128, 64, 8, 8, 2, 0, 0, true, 0>;

template <class P>
__device__ __forceinline__ void dense_gemm_impl(const Hix2DenseGemmArgs& p) {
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

    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    uint32_t s = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < HIX2_PREFILL_MAX_GEMM_SEG; ++i) {
        if (i < p.n_seg && bid >= p.seg[i].g_begin && bid < p.seg[i].g_end) {
            s = i;
        }
    }
    const Hix2DenseGemmSeg& sg = p.seg[s];
    if (s >= p.n_seg || bid < sg.g_begin || bid >= sg.g_end) return;

    const int M = static_cast<int>(p.m_tokens);
    const int K = static_cast<int>(p.k_cols);
    const int N = static_cast<int>(sg.n_rows);
    const int lda = static_cast<int>(sg.ldx);
    const int ldw = K;
    const int ldo = static_cast<int>(sg.ldo);
    if (M <= 0 || K <= 0 || N <= 0) return;

    const char* A = reinterpret_cast<const char*>(sg.x_va);
    const char* W = reinterpret_cast<const char*>(sg.w_va);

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

    const int ntm = (M + BM - 1) / BM;
    const int ntn = (N + BN - 1) / BN;
    const int lb = static_cast<int>(bid - sg.g_begin);
    int tm, tn;
    if constexpr (P::RAST == 0) {
        tn = lb % ntn;
        tm = lb / ntn;
    } else {
        constexpr int GM = P::RAST;
        const int per_group = GM * ntn;
        const int group = lb / per_group;
        const int first_m = group * GM;
        const int gsz = (ntm - first_m < GM) ? (ntm - first_m) : GM;
        tm = first_m + (lb % per_group) % gsz;
        tn = (lb % per_group) / gsz;
    }

    const int m0 = tm * BM;
    const int n0 = tn * BN;
    const int nk = (K + BK - 1) / BK;
    const bool k_tail = (K & (BK - 1)) != 0;

    const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
#if defined(HIX2_RDNA3)
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    constexpr int WM = (BM / 2) / 16;
    constexpr int WN = (BN / 2) / 16;
    const bool wave_live = (m0 + wm * (BM / 2) < M) && (n0 + wn * (BN / 2) < N);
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
        const_cast<char*>(A),
        static_cast<short>(0),
        static_cast<int>(static_cast<uint32_t>(M) * static_cast<uint32_t>(lda) * 2u),
        0x31014000);
    const __amdgpu_buffer_rsrc_t rsw = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<char*>(W),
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
        const int m_base = wm * (BM / 2) + l16;
        const int n_base = wn * (BN / 2) + l16;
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
            u32x2 af[TM], bf[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                af[i] = *reinterpret_cast<const u32x2*>(as + (ty + TY * i) * LD * 2 + frag_off(kk, swa));
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                bf[j] = *reinterpret_cast<const u32x2*>(bs + (tx + TX * j) * LD * 2 + frag_off(kk, swb));
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    #pragma unroll
                    for (int t = 0; t < P::ND; ++t) {
                        acc[i][j] = hix2_dot2_u32(af[i][t], bf[j][P::BROT ? ((t + 1) % P::ND) : t], acc[i][j]);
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
        gload(0);
        lstore(0);
        __syncthreads();
        int kt = 0;
        for (; kt + 1 < nk; kt += 2) {
            gload(kt + 1);
            run(0);
            lstore(1);
            __syncthreads();
            if (kt + 2 < nk) gload(kt + 2);
            run(1);
            if (kt + 2 < nk) lstore(0);
            __syncthreads();
        }
        if (kt < nk) run(0);
    }

#if defined(HIX2_RDNA3)
    const int c_row_base = m0 + wm * (BM / 2);
    const int c_col_base = n0 + wn * (BN / 2) + hix2_wmma_col(lane);
    if (sg.out_f32 != 0u) {
        float* C = reinterpret_cast<float*>(sg.out_va);
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) {
                            C[static_cast<size_t>(row) * ldo + col] = acc[mi][ni][i];
                        }
                    }
                }
            }
        }
    } else {
        uint16_t* C = reinterpret_cast<uint16_t*>(sg.out_va);
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) {
                            C[static_cast<size_t>(row) * ldo + col] = hix2_f2h_bits(acc[mi][ni][i]);
                        }
                    }
                }
            }
        }
    }
#else
    if (sg.out_f32 != 0u) {
        float* C = reinterpret_cast<float*>(sg.out_va);
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int row = m0 + ty + TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = n0 + tx + TX * j;
                    if (col < N) {
                        C[static_cast<size_t>(row) * ldo + col] = acc[i][j];
                    }
                }
            }
        }
    } else {
        uint16_t* C = reinterpret_cast<uint16_t*>(sg.out_va);
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int row = m0 + ty + TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = n0 + tx + TX * j;
                    if (col < N) {
                        C[static_cast<size_t>(row) * ldo + col] = hix2_f2h_bits(acc[i][j]);
                    }
                }
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(D128x128::T)
void hix2_dense_gemm_128x128(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D128x128>(p);
}

extern "C" __global__ __launch_bounds__(D64x128::T)
void hix2_dense_gemm_64x128(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D64x128>(p);
}
