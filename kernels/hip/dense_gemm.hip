#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_wmma.h"
#include "hix2_dense_gemm.h"

#if defined(HIX2_RDNA3)
using D128x128  = hix2_gemm_detail::GemmDesign<128, 128, 32, 8, 16, 2, 0, 8, true, 1>;
using D64x128   = hix2_gemm_detail::GemmDesign<64, 128, 64, 8, 8, 2, 0, 8, true, 0>;
using D64x128Sk = hix2_gemm_detail::GemmDesign<64, 128, 32, 8, 8, 2, 0, 8, true, 1, 2>;
using D64x64    = hix2_gemm_detail::GemmDesign<64, 64, 64, 8, 4, 2, 0, 8, true, 0, 1>;
using D32x64    = hix2_gemm_detail::GemmDesign<32, 64, 64, 4, 4, 2, 0, 4, true, 0, 1>;
#else
using D128x128  = hix2_gemm_detail::GemmDesign<128, 128, 32, 8, 16, 2, 0, 8, true, 1>;
using D64x128   = hix2_gemm_detail::GemmDesign<64, 128, 64, 8, 8, 2, 0, 0, true, 0>;
using D64x128Sk = hix2_gemm_detail::GemmDesign<64, 128, 32, 8, 8, 2, 0, 0, true, 1, 2>;
using D64x64    = hix2_gemm_detail::GemmDesign<64, 64, 64, 8, 4, 2, 0, 0, true, 0, 1>;
using D32x64    = hix2_gemm_detail::GemmDesign<32, 64, 64, 4, 4, 2, 0, 0, true, 0, 1>;
#endif

template <class P, bool SplitK = false>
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

    int kt0 = 0;
    int kt1 = -1;
    uint64_t out_va = sg.out_va;
    bool out_f32 = (sg.out_f32 != 0u);
    if constexpr (SplitK) {
        const int split_k = static_cast<int>(gridDim.y);
        const int z = static_cast<int>(blockIdx.y);
        const int nk_total = (K + P::BK - 1) / P::BK;
        kt0 = (z * nk_total) / split_k;
        kt1 = ((z + 1) * nk_total) / split_k;
        out_va = sg.out_va + static_cast<uint64_t>(z) * static_cast<uint64_t>(M) * static_cast<uint64_t>(ldo) * sizeof(float);
        out_f32 = true;
    }

    const hix2_gemm_detail::DenseGemmStoreEpilogue ep{
        reinterpret_cast<G_PTR(float)>(out_va),
        reinterpret_cast<G_PTR(uint16_t)>(out_va),
        ldo,
        out_f32,
    };
    hix2_gemm_detail::hix2_dense_gemm_run<P, true>(M, N, K, lda, ldw, tm, tn, sg.x_va, sg.w_va, ep, kt0, kt1);
}

extern "C" __global__ __launch_bounds__(D128x128::T)
void hix2_dense_gemm_128x128(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D128x128>(p);
}

extern "C" __global__ __launch_bounds__(D64x128::T)
void hix2_dense_gemm_64x128(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D64x128>(p);
}

extern "C" __global__ __launch_bounds__(D64x64::T)
void hix2_dense_gemm_64x64(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D64x64>(p);
}

extern "C" __global__ __launch_bounds__(D32x64::T)
void hix2_dense_gemm_32x64(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D32x64>(p);
}

extern "C" __global__ __launch_bounds__(D64x128Sk::T)
void hix2_dense_gemm_64x128_sk(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D64x128Sk, true>(p);
}

extern "C" __global__ __launch_bounds__(D64x64::T)
void hix2_dense_gemm_64x64_sk(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D64x64, true>(p);
}

extern "C" __global__ __launch_bounds__(D32x64::T)
void hix2_dense_gemm_32x64_sk(Hix2DenseGemmArgs p) {
    dense_gemm_impl<D32x64, true>(p);
}

__device__ __forceinline__ float dense_sk_silu_scale(float x, float inv_scale) {
    const float v = hix2_round_f16_f(x) * inv_scale;
    return v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E));
}

extern "C" __global__ __launch_bounds__(256)
void hix2_dense_gemm_sk_reduce(hix2_gemm_detail::Hix2DenseGemmSkReduceArgs args) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= args.m_tokens) return;

    G_CPTR(float) part = reinterpret_cast<G_CPTR(float)>(args.partial_va);
    const uint64_t plane_stride = static_cast<uint64_t>(args.m_tokens) * args.n_rows;

    if (args.pad == 1u && (args.n_rows & 3u) == 0u && (args.ldo & 3u) == 0u &&
        ((args.partial_va | args.out_va) & 15ull) == 0ull) {
        const uint32_t col = (static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x)) * 4u;
        if (col >= args.n_rows) return;
        const uint64_t elem_off = static_cast<uint64_t>(m) * args.n_rows + col;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t z = 0u; z < args.split_k; ++z) {
            const float4 pv = *reinterpret_cast<G_CPTR(float4)>(part + static_cast<uint64_t>(z) * plane_stride + elem_off);
            acc.x += pv.x;
            acc.y += pv.y;
            acc.z += pv.z;
            acc.w += pv.w;
        }
        if (args.apply_silu_scale != 0u) {
            acc.x = dense_sk_silu_scale(acc.x, args.inv_scale);
            acc.y = dense_sk_silu_scale(acc.y, args.inv_scale);
            acc.z = dense_sk_silu_scale(acc.z, args.inv_scale);
            acc.w = dense_sk_silu_scale(acc.w, args.inv_scale);
        }
        const uint64_t out_off = static_cast<uint64_t>(m) * args.ldo + col;
        if (args.out_f32 != 0u) {
            *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.out_va) + out_off) = acc;
        } else {
            const uint32_t p0 = hix2_pack_h2_bits(acc.x, acc.y);
            const uint32_t p1 = hix2_pack_h2_bits(acc.z, acc.w);
            *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + out_off) = make_uint2(p0, p1);
        }
        return;
    }

    const uint32_t col = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (col >= args.n_rows) return;

    const uint64_t elem_off = static_cast<uint64_t>(m) * args.n_rows + col;
    float acc = 0.0f;
    for (uint32_t z = 0u; z < args.split_k; ++z) {
        acc += part[static_cast<uint64_t>(z) * plane_stride + elem_off];
    }

    if (args.apply_silu_scale != 0u) {
        acc = dense_sk_silu_scale(acc, args.inv_scale);
    }

    const uint64_t out_off = static_cast<uint64_t>(m) * args.ldo + col;
    if (args.out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(args.out_va)[out_off] = acc;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_off] = hix2_f2h_bits(acc);
    }
}
