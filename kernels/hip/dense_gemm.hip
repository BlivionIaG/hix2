#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_wmma.h"
#include "hix2_dense_gemm.h"

using D128x128 = hix2_gemm_detail::GemmDesign<128, 128, 32, 8, 16, 2, 0, 8, true, 1>;
using D64x128  = hix2_gemm_detail::GemmDesign<64, 128, 64, 8, 8, 2, 0, 0, true, 0>;

template <class P>
__device__ __forceinline__ void dense_gemm_impl(const Hix2DenseGemmArgs& p) {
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

    const int ntm = (M + P::BM - 1) / P::BM;
    const int ntn = (N + P::BN - 1) / P::BN;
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

    const hix2_gemm_detail::DenseGemmStoreEpilogue ep{
        reinterpret_cast<G_PTR(float)>(sg.out_va),
        reinterpret_cast<G_PTR(uint16_t)>(sg.out_va),
        ldo,
        sg.out_f32 != 0u,
    };
    hix2_gemm_detail::hix2_dense_gemm_run<P, true>(M, N, K, lda, ldw, tm, tn, sg.x_va, sg.w_va, ep);
}

extern "C" __global__ __launch_bounds__(D128x128::T)
void hix2_dense_gemm_128x128(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D128x128>(p);
}

extern "C" __global__ __launch_bounds__(D64x128::T)
void hix2_dense_gemm_64x128(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D64x128>(p);
}
