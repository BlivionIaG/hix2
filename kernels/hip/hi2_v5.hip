#include "hix2_abi.h"
#include "hix2_hi2_v5.h"
#include "hix2_wmma.h"

static constexpr int kV5GemvThreads = 64;
static constexpr int kV5GemmBM = 32;
static constexpr int kV5GemmBN = 256;
static constexpr int kV5GemmBK = 128;
static constexpr int kV5GemmNT = 128;

// ---------------------------------------------------------------------------
// 1. Fused (Optional SwiGLU) + inv_col_scale + FWHT-{128,256,512} + INT8 Quant
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_v5_fwht_quant_i8(Hix2FwhtQuantI8Args args) {
    const uint32_t pid = static_cast<uint32_t>(blockIdx.x);
    if (pid >= args.n_rows) return;

    __shared__ float lds_fwht[8][128];
    __shared__ float s_am[8];
    hix2_v5_fwht_quant_row(
        args.x_va, args.inv_col_scale_va, args.experts_desc_va, args.router_ids_va,
        args.out_i8_va, args.out_sc_va, pid, args.x_src_div, args.expert_mod,
        args.k_cols, args.rot_in, args.swiglu_mode, args.col_off, args.seed,
        args.gate_cap, args.up_cap, &lds_fwht[0][0], s_am);
}

// Multi-row small-K prefill FWHT+quant (K <= 512, tiles <= 4): packs rows_per_cta = 8 / tiles rows/CTA.
extern "C" __global__ __launch_bounds__(256)
void hix2_v5_fwht_quant_i8_multirow(Hix2FwhtQuantI8Args args) {
    const uint32_t tiles = args.k_cols >> 7;
    if (tiles == 0u || tiles > 4u) return;
    const uint32_t rows_per_cta = (tiles == 4u) ? 2u : ((tiles == 2u) ? 4u : ((tiles == 1u) ? 8u : 2u));
    const uint32_t row_base = static_cast<uint32_t>(blockIdx.x) * rows_per_cta;
    if (row_base >= args.n_rows) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t local_row, t;
    if (tiles == 4u) {
        local_row = wave >> 2;
        t = wave & 3u;
    } else if (tiles == 2u) {
        local_row = wave >> 1;
        t = wave & 1u;
    } else if (tiles == 1u) {
        local_row = wave;
        t = 0u;
    } else {
        local_row = wave / 3u;
        t = wave - local_row * 3u;
    }
    const uint32_t pid = row_base + local_row;
    const bool active = (local_row < rows_per_cta) && (pid < args.n_rows);

    __shared__ float lds_fwht[8][128];
    __shared__ float s_am[8];

    const uint32_t xrow = active ? ((args.x_src_div > 1u) ? (pid / args.x_src_div) : pid) : 0u;
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(args.inv_col_scale_va);
    uint32_t col_off = args.col_off;
    if (active && args.experts_desc_va != 0ull) {
        const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod;
        G_CPTR(Hix2Hi2V5Desc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.experts_desc_va)[eid];
        ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
        col_off = desc->col_off;
    }

    float a[4];
    hix2_v5_fwht_load_and_rot_tile(
        args.x_va, ics, xrow, active ? t : tiles, tiles, wave, lane,
        args.k_cols, args.rot_in, args.swiglu_mode, col_off, args.seed,
        args.gate_cap, args.up_cap, &lds_fwht[0][0], a);

    float am = 0.0f;
    if (active) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            am = fmaxf(am, fabsf(a[i]));
        }
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    if (active) {
        const uint32_t base_w = local_row * tiles;
        float tok_am = s_am[base_w];
        for (uint32_t j = 1u; j < tiles; ++j) {
            tok_am = fmaxf(tok_am, s_am[base_w + j]);
        }
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        const uint32_t base_c = t * 128u + lane * 4u;
        G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<uint64_t>(pid) * args.k_cols;
        *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
            hix2_v5_pack_i8x4(a[0], a[1], a[2], a[3], inv);
        if (t == 0u && lane == 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_sc_va)[pid] = tok_am * (1.0f / 127.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Shared Output Unrotation (D_out * H_128): 0 LDS, supports in-place
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64)
void hix2_v5_unrot_out_128(Hix2UnrotOut128Args args) {
    const uint32_t wave_idx = static_cast<uint32_t>(blockIdx.x) * 2u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    const uint32_t tiles_per_tok = args.n_cols >> 7;
    if (wave_idx >= args.m_tokens * tiles_per_tok) return;

    const uint32_t m = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx >> (static_cast<uint32_t>(__ffs(static_cast<int>(tiles_per_tok))) - 1u))
        : (wave_idx / tiles_per_tok);
    const uint32_t t = ((tiles_per_tok & (tiles_per_tok - 1u)) == 0u)
        ? (wave_idx & (tiles_per_tok - 1u))
        : (wave_idx % tiles_per_tok);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t tile_col = t * 128u + lane * 4u;
    const uint32_t stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    const uint64_t off = static_cast<uint64_t>(m) * stride + tile_col;

    float a[4];
    if (args.is_f32 != 0u) {
        const float4 iv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(args.in_va) + off);
        a[0] = iv.x;
        a[1] = iv.y;
        a[2] = iv.z;
        a[3] = iv.w;
    } else {
        const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(args.in_va) + off);
        const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
    }

    hix2_fwht128_wave32_regs(a, lane);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] *= hix2_rademacher_sign(args.seed, args.row_off + tile_col + static_cast<uint32_t>(i));
    }

    if (args.is_f32 != 0u) {
        *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.out_va) + off) =
            make_float4(a[0], a[1], a[2], a[3]);
    } else {
        const uint32_t lo = hix2_pack_h2_bits(a[0], a[1]);
        const uint32_t hi = hix2_pack_h2_bits(a[2], a[3]);
        *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + off) = make_uint2(lo, hi);
    }
}

#define v5_scale_to_f16 hix2_v5_scale_to_f16

// ---------------------------------------------------------------------------
// 3. Zero-LDS Decode GEMV A8 (R_GROUP=64 uniform blocks, sdot4, plain8 + 2/3/4b)
// ---------------------------------------------------------------------------
template <uint32_t CtaSk>
__device__ __forceinline__ void hix2_v5_cta_sk_reduce(
    uint32_t tid,
    uint32_t sub_tid,
    uint32_t sk_idx,
    uint32_t n_m,
    int32_t& acc0,
    int32_t& acc1,
    int32_t& acc2,
    int32_t& acc3) {
    __shared__ int32_t s_red[4][CtaSk * 64u];
    s_red[0][tid] = acc0;
    if (n_m > 1u) s_red[1][tid] = acc1;
    if (n_m > 2u) s_red[2][tid] = acc2;
    if (n_m > 3u) s_red[3][tid] = acc3;
    __syncthreads();
    if (sk_idx == 0u) {
        if constexpr (CtaSk == 4u) {
            acc0 += s_red[0][64u + sub_tid] + s_red[0][128u + sub_tid] + s_red[0][192u + sub_tid];
            if (n_m > 1u) acc1 += s_red[1][64u + sub_tid] + s_red[1][128u + sub_tid] + s_red[1][192u + sub_tid];
            if (n_m > 2u) acc2 += s_red[2][64u + sub_tid] + s_red[2][128u + sub_tid] + s_red[2][192u + sub_tid];
            if (n_m > 3u) acc3 += s_red[3][64u + sub_tid] + s_red[3][128u + sub_tid] + s_red[3][192u + sub_tid];
        } else {
            acc0 += s_red[0][64u + sub_tid];
            if (n_m > 1u) acc1 += s_red[1][64u + sub_tid];
            if (n_m > 2u) acc2 += s_red[2][64u + sub_tid];
            if (n_m > 3u) acc3 += s_red[3][64u + sub_tid];
        }
    }
}

template <uint32_t V>
struct Hix2NmTag {
    static constexpr uint32_t value = V;
};

template <bool UseSlc, bool SplitK = false, uint32_t CtaSk = 1u, bool ConvSilu = false, typename ArgsT = Hix2V5GemvA8Args>
__device__ __forceinline__ void hix2_v5_gemv_a8_impl(const ArgsT& args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t sub_tid = (CtaSk > 1u) ? (tid & 63u) : tid;
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    bool is_routed = false;
    if constexpr (!ConvSilu) {
        is_routed = (args.router_ids_va != 0ull);
    }
    if constexpr (SplitK) {
        if (is_routed) return;
    }
    constexpr bool HasSplitK = SplitK || (CtaSk > 1u);
    const uint32_t split_k = (CtaSk > 1u) ? CtaSk : (SplitK ? static_cast<uint32_t>(gridDim.z) : 1u);
    const uint32_t sk_idx = (CtaSk > 1u) ? (tid >> 6) : (SplitK ? static_cast<uint32_t>(blockIdx.z) : 0u);

    uint32_t m_base = 0u;
    uint32_t n_m = 1u;
    uint32_t pid = 0u;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.desc_va);

    if constexpr (!ConvSilu) {
        if (is_routed) {
            pid = static_cast<uint32_t>(blockIdx.y);
            if (pid >= args.m_tokens) return;
            const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid] % args.expert_mod;
            desc = &desc[eid];
            m_base = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
            n_m = 1u;
        } else {
            m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
            if (m_base >= args.m_tokens) return;
            const uint32_t rem_m = args.m_tokens - m_base;
            n_m = (rem_m < 4u) ? rem_m : 4u;
        }
    } else {
        m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
        if (m_base >= args.m_tokens) return;
        const uint32_t rem_m = args.m_tokens - m_base;
        n_m = (rem_m < 4u) ? rem_m : 4u;
    }

    const uint32_t r_total = desc->r_total;
    const uint32_t row = g * 64u + sub_tid;
    if constexpr (CtaSk == 1u) {
        if (row >= r_total) return;
    }

    const uint32_t k_cols = desc->k_cols;
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
    G_CPTR(uint32_t) __restrict__ w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;

    G_CPTR(int32_t) __restrict__ x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<uint64_t>(m_base) * k_cols);
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);

    int32_t acc0 = 0;
    int32_t acc1 = 0;
    int32_t acc2 = 0;
    int32_t acc3 = 0;

    if (nb == 8u) {
        const uint32_t n_it = k_cols >> 4;
        const uint32_t lo = HasSplitK ? (n_it * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (n_it * (sk_idx + 1u)) / split_k : n_it;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        if (n_m == 1u) {
            uint32_t wi = lo;
            for (; wi + 2u <= hi; wi += 2u) {
                const uint32_t bw0 = wi * 4u;
                const uint32_t bw1 = bw0 + 4u;
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 0u) * 64u + sub_tid));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 1u) * 64u + sub_tid));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 2u) * 64u + sub_tid));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw0 + 3u) * 64u + sub_tid));
                const int32_t w4 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 0u) * 64u + sub_tid));
                const int32_t w5 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 1u) * 64u + sub_tid));
                const int32_t w6 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 2u) * 64u + sub_tid));
                const int32_t w7 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(bw1 + 3u) * 64u + sub_tid));
                const uint4 x0 = x_v4[wi];
                const uint4 x1 = x_v4[wi + 1u];
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
                acc0 = sdot4_i8(w4, static_cast<int32_t>(x1.x), acc0);
                acc0 = sdot4_i8(w5, static_cast<int32_t>(x1.y), acc0);
                acc0 = sdot4_i8(w6, static_cast<int32_t>(x1.z), acc0);
                acc0 = sdot4_i8(w7, static_cast<int32_t>(x1.w), acc0);
            }
            if (wi < hi) {
                const uint32_t base_w = wi * 4u;
                const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 0u) * 64u + sub_tid));
                const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 1u) * 64u + sub_tid));
                const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 2u) * 64u + sub_tid));
                const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 3u) * 64u + sub_tid));
                const uint4 x0 = x_v4[wi];
                acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
            }
        } else {
            auto run_nb8 = [&](auto nm_tag) {
                constexpr uint32_t kNm = decltype(nm_tag)::value;
                int32_t accs[kNm] = { 0 };
                if constexpr (kNm > 0u) accs[0] = acc0;
                if constexpr (kNm > 1u) accs[1] = acc1;
                if constexpr (kNm > 2u) accs[2] = acc2;
                if constexpr (kNm > 3u) accs[3] = acc3;
                for (uint32_t wi = lo; wi < hi; ++wi) {
                    const uint32_t base_w = wi * 4u;
                    const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 0u) * 64u + sub_tid));
                    const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 1u) * 64u + sub_tid));
                    const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 2u) * 64u + sub_tid));
                    const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 3u) * 64u + sub_tid));
                    uint4 xs[kNm];
                    #pragma unroll
                    for (uint32_t m = 0u; m < kNm; ++m) {
                        xs[m] = x_v4[m * n_it + wi];
                    }
                    #pragma unroll
                    for (uint32_t m = 0u; m < kNm; ++m) {
                        accs[m] = sdot4_i8(w0, static_cast<int32_t>(xs[m].x), accs[m]);
                        accs[m] = sdot4_i8(w1, static_cast<int32_t>(xs[m].y), accs[m]);
                        accs[m] = sdot4_i8(w2, static_cast<int32_t>(xs[m].z), accs[m]);
                        accs[m] = sdot4_i8(w3, static_cast<int32_t>(xs[m].w), accs[m]);
                    }
                }
                if constexpr (kNm > 0u) acc0 = accs[0];
                if constexpr (kNm > 1u) acc1 = accs[1];
                if constexpr (kNm > 2u) acc2 = accs[2];
                if constexpr (kNm > 3u) acc3 = accs[3];
            };
            if (n_m == 4u) {
                run_nb8(Hix2NmTag<4u>{});
            } else if (n_m == 2u) {
                run_nb8(Hix2NmTag<2u>{});
            } else {
                run_nb8(Hix2NmTag<3u>{});
            }
        }
    } else if (nb == 4u) {
        const uint32_t nw = k_cols >> 3;
        const uint32_t lo = HasSplitK ? (nw * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (nw * (sk_idx + 1u)) / split_k : nw;
        const uint32_t cb0 = desc->cb4_i8[0];
        const uint32_t cb1 = desc->cb4_i8[1];
        const uint32_t cb2 = desc->cb4_i8[2];
        const uint32_t cb3 = desc->cb4_i8[3];
        G_CPTR(uint2) __restrict__ x_v2 = reinterpret_cast<G_CPTR(uint2)>(x_i8);
        auto run_nb4 = [&](auto nm_tag) {
            constexpr uint32_t kNm = decltype(nm_tag)::value;
            int32_t accs[kNm] = { 0 };
            if constexpr (kNm > 0u) accs[0] = acc0;
            if constexpr (kNm > 1u) accs[1] = acc1;
            if constexpr (kNm > 2u) accs[2] = acc2;
            if constexpr (kNm > 3u) accs[3] = acc3;
            uint32_t wi = lo;
            for (; wi + 4u <= hi; wi += 4u) {
                const uint32_t w0 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid);
                const uint32_t w1 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid);
                const uint32_t w2 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid);
                const uint32_t w3 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid);
                uint2 xs[kNm][4];
                #pragma unroll
                for (uint32_t m = 0u; m < kNm; ++m) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        xs[m][j] = x_v2[m * nw + wi + j];
                    }
                }
                const uint32_t ws[4] = { w0, w1, w2, w3 };
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t q0, q1;
                    hix2_v5_unpack_i4_2(ws[j], cb0, cb1, cb2, cb3, q0, q1);
                    #pragma unroll
                    for (uint32_t m = 0u; m < kNm; ++m) {
                        accs[m] = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xs[m][j].x), accs[m]);
                        accs[m] = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xs[m][j].y), accs[m]);
                    }
                }
            }
            for (; wi < hi; ++wi) {
                const uint32_t w = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
                uint32_t q0, q1;
                hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
                #pragma unroll
                for (uint32_t m = 0u; m < kNm; ++m) {
                    const uint2 xm = x_v2[m * nw + wi];
                    accs[m] = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xm.x), accs[m]);
                    accs[m] = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xm.y), accs[m]);
                }
            }
            if constexpr (kNm > 0u) acc0 = accs[0];
            if constexpr (kNm > 1u) acc1 = accs[1];
            if constexpr (kNm > 2u) acc2 = accs[2];
            if constexpr (kNm > 3u) acc3 = accs[3];
        };
        if (n_m == 1u) {
            run_nb4(Hix2NmTag<1u>{});
        } else if (n_m == 4u) {
            run_nb4(Hix2NmTag<4u>{});
        } else if (n_m == 2u) {
            run_nb4(Hix2NmTag<2u>{});
        } else {
            run_nb4(Hix2NmTag<3u>{});
        }
    } else if (nb == 3u) {
        const uint32_t ng = k_cols >> 5;
        const uint32_t lo = HasSplitK ? (ng * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (ng * (sk_idx + 1u)) / split_k : ng;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        const uint32_t x4_stride = k_cols >> 4;
        for (uint32_t gi = lo; gi < hi; ++gi) {
            const uint32_t w0 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + sub_tid);
            uint32_t q[8];
            hix2_v5_unpack_i3_8(w0, w1, w2, cb3_pos, cb3_neg, q);
            const uint4 xa0 = x_v4[gi * 2u + 0u];
            const uint4 xb0 = x_v4[gi * 2u + 1u];
            acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa0.w), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb0.w), acc0);
            if (n_m > 1u) {
                const uint4 xa1 = x_v4[1u * x4_stride + gi * 2u + 0u];
                const uint4 xb1 = x_v4[1u * x4_stride + gi * 2u + 1u];
                acc1 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa1.x), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa1.y), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa1.z), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa1.w), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb1.x), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb1.y), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb1.z), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb1.w), acc1);
            }
            if (n_m > 2u) {
                const uint4 xa2 = x_v4[2u * x4_stride + gi * 2u + 0u];
                const uint4 xb2 = x_v4[2u * x4_stride + gi * 2u + 1u];
                acc2 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa2.x), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa2.y), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa2.z), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa2.w), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb2.x), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb2.y), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb2.z), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb2.w), acc2);
            }
            if (n_m > 3u) {
                const uint4 xa3 = x_v4[3u * x4_stride + gi * 2u + 0u];
                const uint4 xb3 = x_v4[3u * x4_stride + gi * 2u + 1u];
                acc3 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa3.x), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa3.y), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa3.z), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa3.w), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb3.x), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb3.y), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb3.z), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb3.w), acc3);
            }
        }
    } else {
        const uint32_t nw = k_cols >> 4;
        const uint32_t lo = HasSplitK ? (nw * sk_idx) / split_k : 0u;
        const uint32_t hi = HasSplitK ? (nw * (sk_idx + 1u)) / split_k : nw;
        const uint32_t cb2_i8 = desc->cb2_i8;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        uint32_t wi = lo;
        for (; wi + 4u <= hi; wi += 4u) {
            const uint32_t w0 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 2u) * 64u + sub_tid);
            const uint32_t w3 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi + 3u) * 64u + sub_tid);
            const uint32_t ws[4] = { w0, w1, w2, w3 };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t q[4];
                hix2_v5_unpack_i2_4(ws[j], cb2_i8, q);
                const uint4 x0 = x_v4[wi + j];
                acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), acc0);
                acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), acc0);
                if (n_m > 1u) {
                    const uint4 x1 = x_v4[1u * nw + wi + j];
                    acc1 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x1.x), acc1);
                    acc1 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x1.y), acc1);
                    acc1 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x1.z), acc1);
                    acc1 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x1.w), acc1);
                }
                if (n_m > 2u) {
                    const uint4 x2 = x_v4[2u * nw + wi + j];
                    acc2 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x2.x), acc2);
                    acc2 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x2.y), acc2);
                    acc2 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x2.z), acc2);
                    acc2 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x2.w), acc2);
                }
                if (n_m > 3u) {
                    const uint4 x3 = x_v4[3u * nw + wi + j];
                    acc3 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x3.x), acc3);
                    acc3 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x3.y), acc3);
                    acc3 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x3.z), acc3);
                    acc3 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x3.w), acc3);
                }
            }
        }
        for (; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q[4];
            hix2_v5_unpack_i2_4(w, cb2_i8, q);
            const uint4 x0 = x_v4[wi];
            acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), acc0);
            if (n_m > 1u) {
                const uint4 x1 = x_v4[1u * nw + wi];
                acc1 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x1.x), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x1.y), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x1.z), acc1);
                acc1 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x1.w), acc1);
            }
            if (n_m > 2u) {
                const uint4 x2 = x_v4[2u * nw + wi];
                acc2 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x2.x), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x2.y), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x2.z), acc2);
                acc2 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x2.w), acc2);
            }
            if (n_m > 3u) {
                const uint4 x3 = x_v4[3u * nw + wi];
                acc3 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x3.x), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x3.y), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x3.z), acc3);
                acc3 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x3.w), acc3);
            }
        }
    }

    const uint64_t out_stride = static_cast<uint64_t>(args.out_stride);
    if constexpr (SplitK) {
        G_PTR(int32_t) __restrict__ part = reinterpret_cast<G_PTR(int32_t)>(args.out_va) +
                                           static_cast<uint64_t>(sk_idx) * args.m_tokens * out_stride;
        part[static_cast<uint64_t>(m_base + 0u) * out_stride + row] = acc0;
        if (n_m > 1u) part[static_cast<uint64_t>(m_base + 1u) * out_stride + row] = acc1;
        if (n_m > 2u) part[static_cast<uint64_t>(m_base + 2u) * out_stride + row] = acc2;
        if (n_m > 3u) part[static_cast<uint64_t>(m_base + 3u) * out_stride + row] = acc3;
        return;
    }
    if constexpr (CtaSk > 1u) {
        hix2_v5_cta_sk_reduce<CtaSk>(tid, sub_tid, sk_idx, n_m, acc0, acc1, acc2, acc3);
        if (sk_idx != 0u || row >= r_total) return;
    }

    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
    if constexpr (ConvSilu) {
        if (args.kernel_size != 4u) return;
        G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(row) * 4u;
        const float w0 = hix2_h_bits2f(cw[0]);
        const float w1 = hix2_h_bits2f(cw[1]);
        const float w2 = hix2_h_bits2f(cw[2]);
        const float w3 = hix2_h_bits2f(cw[3]);
        G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        const int32_t accs[4] = { acc0, acc1, acc2, acc3 };
        if (args.batched_slots == 1u) {
            #pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                if (ti < n_m) {
                    const uint16_t x_b = v5_scale_to_f16(accs[ti], rs, x_sc[m_base + ti]);
                    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[ti]) + static_cast<uint64_t>(row) * 3u;
                    const uint16_t h0 = st[0];
                    const uint16_t h1 = st[1];
                    const uint16_t h2 = st[2];
                    const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                    w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                    const float act = y / (1.0f + expf(-y));
                    out16[(static_cast<uint64_t>(m_base) + ti) * out_stride + row] = hix2_f2h_bits(act);
                    if (args.update_state != 0u) {
                        st[0] = h1;
                        st[1] = h2;
                        st[2] = x_b;
                    }
                }
            }
        } else if (args.batched_slots == 2u) {
            G_CPTR(uint16_t) st_init = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_state_vas[0]) + static_cast<uint64_t>(row) * 3u;
            uint16_t h0 = st_init[0];
            uint16_t h1 = st_init[1];
            uint16_t h2 = st_init[2];
            #pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                if (ti < n_m) {
                    const uint16_t x_b = v5_scale_to_f16(accs[ti], rs, x_sc[m_base + ti]);
                    const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                    w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                    h0 = h1;
                    h1 = h2;
                    h2 = x_b;
                    const float act = y / (1.0f + expf(-y));
                    out16[(static_cast<uint64_t>(m_base) + ti) * out_stride + row] = hix2_f2h_bits(act);
                    if (args.update_state != 0u) {
                        G_PTR(uint16_t) st_w = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[ti]) + static_cast<uint64_t>(row) * 3u;
                        st_w[0] = h0;
                        st_w[1] = h1;
                        st_w[2] = h2;
                    }
                }
            }
        } else {
            G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[0]) + static_cast<uint64_t>(row) * 3u;
            uint16_t h0 = st[0];
            uint16_t h1 = st[1];
            uint16_t h2 = st[2];
            #pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                if (ti < n_m) {
                    const uint16_t x_b = v5_scale_to_f16(accs[ti], rs, x_sc[m_base + ti]);
                    const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                    w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                    h0 = h1;
                    h1 = h2;
                    h2 = x_b;
                    const float act = y / (1.0f + expf(-y));
                    out16[(static_cast<uint64_t>(m_base) + ti) * out_stride + row] = hix2_f2h_bits(act);
                }
            }
            if (args.update_state != 0u) {
                st[0] = h0;
                st[1] = h1;
                st[2] = h2;
            }
        }
        return;
    } else {
        const uint64_t out_row_base = is_routed ? static_cast<uint64_t>(pid) : static_cast<uint64_t>(m_base);

        if (args.out_f32 != 0u) {
            G_PTR(float) __restrict__ out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            out32[(out_row_base + 0ull) * out_stride + row] = static_cast<float>(acc0) * (rs * x_sc[m_base + 0u]);
            if (n_m > 1u) out32[(out_row_base + 1ull) * out_stride + row] = static_cast<float>(acc1) * (rs * x_sc[m_base + 1u]);
            if (n_m > 2u) out32[(out_row_base + 2ull) * out_stride + row] = static_cast<float>(acc2) * (rs * x_sc[m_base + 2u]);
            if (n_m > 3u) out32[(out_row_base + 3ull) * out_stride + row] = static_cast<float>(acc3) * (rs * x_sc[m_base + 3u]);
        } else {
            G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            const float xs0 = x_sc[m_base + 0u];
            out16[(out_row_base + 0ull) * out_stride + row] = v5_scale_to_f16(acc0, rs, xs0);
            if (n_m > 1u) out16[(out_row_base + 1ull) * out_stride + row] = v5_scale_to_f16(acc1, rs, x_sc[m_base + 1u]);
            if (n_m > 2u) out16[(out_row_base + 2ull) * out_stride + row] = v5_scale_to_f16(acc2, rs, x_sc[m_base + 2u]);
            if (n_m > 3u) out16[(out_row_base + 3ull) * out_stride + row] = v5_scale_to_f16(acc3, rs, x_sc[m_base + 3u]);
        }
    }
}

extern "C" __global__ __launch_bounds__(kV5GemvThreads)
void hix2_v5_gemv_a8(Hix2V5GemvA8Args args) {
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        hix2_v5_gemv_a8_impl<true, false, 1u>(args);
    } else {
        hix2_v5_gemv_a8_impl<false, false, 1u>(args);
    }
}

extern "C" __global__ __launch_bounds__(kV5GemvThreads)
void hix2_v5_gemv_a8_splitk(Hix2V5GemvA8Args args) {
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        hix2_v5_gemv_a8_impl<true, true, 1u>(args);
    } else {
        hix2_v5_gemv_a8_impl<false, true, 1u>(args);
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_v5_gemv_a8_cta_sk2(Hix2V5GemvA8Args args) {
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        hix2_v5_gemv_a8_impl<true, false, 2u>(args);
    } else {
        hix2_v5_gemv_a8_impl<false, false, 2u>(args);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v5_gemv_a8_cta_sk4(Hix2V5GemvA8Args args) {
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        hix2_v5_gemv_a8_impl<true, false, 4u>(args);
    } else {
        hix2_v5_gemv_a8_impl<false, false, 4u>(args);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v5_gemv_a8_cta_sk4_conv_silu(Hix2V5GemvA8ConvSiluArgs args) {
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        hix2_v5_gemv_a8_impl<true, false, 4u, true, Hix2V5GemvA8ConvSiluArgs>(args);
    } else {
        hix2_v5_gemv_a8_impl<false, false, 4u, true, Hix2V5GemvA8ConvSiluArgs>(args);
    }
}

template <uint32_t CtaSk>
__device__ __forceinline__ void hix2_v5_cta_sk_reduce8(
    uint32_t tid,
    uint32_t sub_tid,
    uint32_t sk_idx,
    uint32_t count,
    int32_t acc[8]) {
    __shared__ int32_t s_red[8][CtaSk * 64u];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < count) s_red[m][tid] = acc[m];
    }
    __syncthreads();
    if (sk_idx == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < count) {
                if constexpr (CtaSk == 4u) {
                    acc[m] += s_red[m][64u + sub_tid] + s_red[m][128u + sub_tid] + s_red[m][192u + sub_tid];
                } else {
                    acc[m] += s_red[m][64u + sub_tid];
                }
            }
        }
    }
}

template <bool UseSlc, uint32_t CtaSk, bool ConvSilu, typename ArgsT>
__device__ __forceinline__ void hix2_v5_gemv_a8_multi8_impl(
    const ArgsT& args,
    G_CPTR(Hix2Hi2V5Desc) desc,
    uint32_t count,
    uint32_t x_lo,
    uint32_t x_hi,
    uint32_t op_lo,
    uint32_t op_hi) {
    if (count == 0u || count > 8u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t sub_tid = (CtaSk > 1u) ? (tid & 63u) : tid;
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    const uint32_t sk_idx = (CtaSk > 1u) ? (tid >> 6) : 0u;

    const uint32_t r_total = desc->r_total;
    const uint32_t row = g * 64u + sub_tid;
    if constexpr (CtaSk == 1u) {
        if (row >= r_total) return;
    }

    const uint32_t k_cols = desc->k_cols;
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
    G_CPTR(uint32_t) __restrict__ w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
    G_CPTR(int8_t) __restrict__ x_i8_base = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);

    auto get_xrow = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        return (((m < 4u) ? x_lo : x_hi) >> ((m & 3u) * 8u)) & 0xffu;
    };
    auto get_op = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        return (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xffu;
    };

    int32_t acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    auto run_nb8 = [&]() {
        const uint32_t n_it = k_cols >> 4;
        const uint32_t lo = (CtaSk > 1u) ? (n_it * sk_idx) / CtaSk : 0u;
        const uint32_t hi = (CtaSk > 1u) ? (n_it * (sk_idx + 1u)) / CtaSk : n_it;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_base);
        for (uint32_t wi = lo; wi < hi; ++wi) {
            const uint32_t base_w = wi * 4u;
            const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 0u) * 64u + sub_tid));
            const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 1u) * 64u + sub_tid));
            const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 2u) * 64u + sub_tid));
            const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(base_w + 3u) * 64u + sub_tid));
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint4 xm = x_v4[get_xrow(m) * n_it + wi];
                    acc[m] = sdot4_i8(w0, static_cast<int32_t>(xm.x), acc[m]);
                    acc[m] = sdot4_i8(w1, static_cast<int32_t>(xm.y), acc[m]);
                    acc[m] = sdot4_i8(w2, static_cast<int32_t>(xm.z), acc[m]);
                    acc[m] = sdot4_i8(w3, static_cast<int32_t>(xm.w), acc[m]);
                }
            }
        }
    };

    auto run_nb4 = [&]() {
        const uint32_t nw = k_cols >> 3;
        const uint32_t lo = (CtaSk > 1u) ? (nw * sk_idx) / CtaSk : 0u;
        const uint32_t hi = (CtaSk > 1u) ? (nw * (sk_idx + 1u)) / CtaSk : nw;
        const uint32_t cb0 = desc->cb4_i8[0];
        const uint32_t cb1 = desc->cb4_i8[1];
        const uint32_t cb2 = desc->cb4_i8[2];
        const uint32_t cb3 = desc->cb4_i8[3];
        G_CPTR(uint2) __restrict__ x_v2 = reinterpret_cast<G_CPTR(uint2)>(x_i8_base);
        for (uint32_t wi = lo; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q0, q1;
            hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint2 xm = x_v2[get_xrow(m) * nw + wi];
                    acc[m] = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xm.x), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xm.y), acc[m]);
                }
            }
        }
    };

    auto run_nb3 = [&]() {
        const uint32_t ng = k_cols >> 5;
        const uint32_t lo = (CtaSk > 1u) ? (ng * sk_idx) / CtaSk : 0u;
        const uint32_t hi = (CtaSk > 1u) ? (ng * (sk_idx + 1u)) / CtaSk : ng;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_base);
        const uint32_t x4_stride = k_cols >> 4;
        for (uint32_t gi = lo; gi < hi; ++gi) {
            const uint32_t w0 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + sub_tid);
            const uint32_t w1 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + sub_tid);
            const uint32_t w2 = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + sub_tid);
            uint32_t q[8];
            hix2_v5_unpack_i3_8(w0, w1, w2, cb3_pos, cb3_neg, q);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint32_t base_m = get_xrow(m) * x4_stride + gi * 2u;
                    const uint4 xa = x_v4[base_m + 0u];
                    const uint4 xb = x_v4[base_m + 1u];
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xa.x), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xa.y), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xa.z), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xa.w), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[4]), static_cast<int32_t>(xb.x), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[5]), static_cast<int32_t>(xb.y), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[6]), static_cast<int32_t>(xb.z), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[7]), static_cast<int32_t>(xb.w), acc[m]);
                }
            }
        }
    };

    auto run_nb2 = [&]() {
        const uint32_t nw = k_cols >> 4;
        const uint32_t lo = (CtaSk > 1u) ? (nw * sk_idx) / CtaSk : 0u;
        const uint32_t hi = (CtaSk > 1u) ? (nw * (sk_idx + 1u)) / CtaSk : nw;
        const uint32_t cb2_i8 = desc->cb2_i8;
        G_CPTR(uint4) __restrict__ x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_base);
        for (uint32_t wi = lo; wi < hi; ++wi) {
            const uint32_t w = hix2_load_u32_slc<UseSlc>(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid);
            uint32_t q[4];
            hix2_v5_unpack_i2_4(w, cb2_i8, q);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint4 xm = x_v4[get_xrow(m) * nw + wi];
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xm.x), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xm.y), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xm.z), acc[m]);
                    acc[m] = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xm.w), acc[m]);
                }
            }
        }
    };

    if (nb == 8u) {
        run_nb8();
    } else if (nb == 4u) {
        run_nb4();
    } else if (nb == 3u) {
        run_nb3();
    } else {
        run_nb2();
    }

    if constexpr (CtaSk > 1u) {
        hix2_v5_cta_sk_reduce8<CtaSk>(tid, sub_tid, sk_idx, count, acc);
        if (sk_idx != 0u || row >= r_total) return;
    }

    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
    const uint32_t out_stride = args.out_stride;
    if constexpr (ConvSilu) {
        if (args.kernel_size != 4u) return;
        G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(row) * 4u;
        const float w0 = hix2_h_bits2f(cw[0]);
        const float w1 = hix2_h_bits2f(cw[1]);
        const float w2 = hix2_h_bits2f(cw[2]);
        const float w3 = hix2_h_bits2f(cw[3]);
        G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
        G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_vas[0]) + static_cast<uint64_t>(row) * 3u;
        uint16_t h0 = st[0];
        uint16_t h1 = st[1];
        uint16_t h2 = st[2];
        #pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            if (ti < count) {
                const uint32_t xi = get_xrow(ti);
                const uint32_t oi = get_op(ti);
                const uint16_t x_b = v5_scale_to_f16(acc[ti], rs, x_sc[xi]);
                const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                                w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
                h0 = h1;
                h1 = h2;
                h2 = x_b;
                const float act = y / (1.0f + expf(-y));
                out16[static_cast<uint64_t>(oi) * out_stride + row] = hix2_f2h_bits(act);
            }
        }
        if (args.update_state != 0u) {
            st[0] = h0;
            st[1] = h1;
            st[2] = h2;
        }
    } else {
        if (args.out_f32 != 0u) {
            G_PTR(float) __restrict__ out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint32_t xi = get_xrow(m);
                    const uint32_t oi = get_op(m);
                    out32[static_cast<uint64_t>(oi) * out_stride + row] =
                        static_cast<float>(acc[m]) * (rs * x_sc[xi]);
                }
            }
        } else {
            G_PTR(uint16_t) __restrict__ out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < count) {
                    const uint32_t xi = get_xrow(m);
                    const uint32_t oi = get_op(m);
                    out16[static_cast<uint64_t>(oi) * out_stride + row] =
                        v5_scale_to_f16(acc[m], rs, x_sc[xi]);
                }
            }
        }
    }
}

template <bool UseSlc, uint32_t CtaSk>
__device__ __forceinline__ void hix2_v5_gemv_a8_grouped_entry(const Hix2V5GemvA8GroupedArgs& args) {
    const uint32_t uid = static_cast<uint32_t>(blockIdx.y);
    const uint32_t num_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (uid >= num_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + uid;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    const uint32_t count = hix2_readfirst_u32(grp->count);
    const uint32_t xr_lo = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[0]));
    const uint32_t xr_hi = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[4]));
    const uint32_t op_lo = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[0]));
    const uint32_t op_hi = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[4]));
    const uint32_t x_lo = (args.x_is_pid != 0u) ? op_lo : xr_lo;
    const uint32_t x_hi = (args.x_is_pid != 0u) ? op_hi : xr_hi;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.desc_va) + eid;
    hix2_v5_gemv_a8_multi8_impl<UseSlc, CtaSk, false, Hix2V5GemvA8GroupedArgs>(
        args, desc, count, x_lo, x_hi, op_lo, op_hi);
}

extern "C" __global__ __launch_bounds__(kV5GemvThreads)
void hix2_v5_gemv_a8_grouped(Hix2V5GemvA8GroupedArgs args) {
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        hix2_v5_gemv_a8_grouped_entry<true, 1u>(args);
    } else {
        hix2_v5_gemv_a8_grouped_entry<false, 1u>(args);
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_v5_gemv_a8_cta_sk2_grouped(Hix2V5GemvA8GroupedArgs args) {
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        hix2_v5_gemv_a8_grouped_entry<true, 2u>(args);
    } else {
        hix2_v5_gemv_a8_grouped_entry<false, 2u>(args);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v5_gemv_a8_cta_sk4_grouped(Hix2V5GemvA8GroupedArgs args) {
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        hix2_v5_gemv_a8_grouped_entry<true, 4u>(args);
    } else {
        hix2_v5_gemv_a8_grouped_entry<false, 4u>(args);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v5_gemv_a8_cta_sk4_m8(Hix2V5GemvA8Args args) {
    if (args.router_ids_va != 0ull || args.m_tokens == 0u || args.m_tokens > 8u || blockIdx.y != 0u) return;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.desc_va);
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        hix2_v5_gemv_a8_multi8_impl<true, 4u, false, Hix2V5GemvA8Args>(
            args, desc, args.m_tokens, 0x03020100u, 0x07060504u, 0x03020100u, 0x07060504u);
    } else {
        hix2_v5_gemv_a8_multi8_impl<false, 4u, false, Hix2V5GemvA8Args>(
            args, desc, args.m_tokens, 0x03020100u, 0x07060504u, 0x03020100u, 0x07060504u);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v5_gemv_a8_cta_sk4_conv_silu_m8(Hix2V5GemvA8ConvSiluArgs args) {
    if (args.batched_slots != 0u || args.m_tokens == 0u || args.m_tokens > 8u || blockIdx.y != 0u) return;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.desc_va);
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        hix2_v5_gemv_a8_multi8_impl<true, 4u, true, Hix2V5GemvA8ConvSiluArgs>(
            args, desc, args.m_tokens, 0x03020100u, 0x07060504u, 0x03020100u, 0x07060504u);
    } else {
        hix2_v5_gemv_a8_multi8_impl<false, 4u, true, Hix2V5GemvA8ConvSiluArgs>(
            args, desc, args.m_tokens, 0x03020100u, 0x07060504u, 0x03020100u, 0x07060504u);
    }
}

// ---------------------------------------------------------------------------
// 4. Zero-LUT Prefill GEMM A8: BM={16,32,64}, BN=256 (4x64B), BK=128, NT=128 (sdot4 / wmma)
//    Dense (cta_info_va==0) and Routed MoE (cta_info_va!=0) unified!
// ---------------------------------------------------------------------------
template <int BM>
__device__ __forceinline__ void v5_gemm_step_mma(
    const int8_t* lds_buf,
    int step,
    int nrg,
    uint32_t lane,
    const uint32_t (&q)[2][4],
#if defined(HIX2_RDNA3)
    hix2_i32x8 (&acc)[BM / 16][4]
#else
    int32_t (&acc)[BM][2]
#endif
) {
    const uint32_t ustep = static_cast<uint32_t>(step);
#if defined(HIX2_RDNA3)
    constexpr int kMTiles = BM / 16;
    const uint32_t l16 = lane & 15u;
    const uint32_t sw_col = (ustep ^ (l16 & 7u)) * 16u;
    hix2_i32x4 b0, b1, b2, b3;
    hix2_wmma_split32_i8(q[0], lane, b0, b1);
    hix2_wmma_split32_i8(q[1], lane, b2, b3);
    #pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        if (kMTiles == 1 || mi * 2 < nrg) {
            const uint4 av = *reinterpret_cast<const uint4*>(
                lds_buf + (static_cast<uint32_t>(mi) * 16u + l16) * kV5GemmBK + sw_col);
            const hix2_i32x4 a_tile = {
                static_cast<int>(av.x), static_cast<int>(av.y),
                static_cast<int>(av.z), static_cast<int>(av.w)};
            acc[mi][0] = hix2_wmma_i32_s8(a_tile, b0, acc[mi][0]);
            acc[mi][1] = hix2_wmma_i32_s8(a_tile, b1, acc[mi][1]);
            acc[mi][2] = hix2_wmma_i32_s8(a_tile, b2, acc[mi][2]);
            acc[mi][3] = hix2_wmma_i32_s8(a_tile, b3, acc[mi][3]);
        }
    }
#else
    (void)lane;
    constexpr int kRGs = BM / 8;
    #pragma unroll
    for (int rg = 0; rg < kRGs; ++rg) {
        if (rg < nrg) {
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                const int m = rg * 8 + mi;
                const uint4 av = *reinterpret_cast<const uint4*>(
                    lds_buf + m * kV5GemmBK + ustep * 16u);
                int32_t c0 = acc[m][0];
                int32_t c1 = acc[m][1];
                c0 = sdot4_i8(static_cast<int32_t>(q[0][0]), static_cast<int32_t>(av.x), c0);
                c0 = sdot4_i8(static_cast<int32_t>(q[0][1]), static_cast<int32_t>(av.y), c0);
                c0 = sdot4_i8(static_cast<int32_t>(q[0][2]), static_cast<int32_t>(av.z), c0);
                c0 = sdot4_i8(static_cast<int32_t>(q[0][3]), static_cast<int32_t>(av.w), c0);
                c1 = sdot4_i8(static_cast<int32_t>(q[1][0]), static_cast<int32_t>(av.x), c1);
                c1 = sdot4_i8(static_cast<int32_t>(q[1][1]), static_cast<int32_t>(av.y), c1);
                c1 = sdot4_i8(static_cast<int32_t>(q[1][2]), static_cast<int32_t>(av.z), c1);
                c1 = sdot4_i8(static_cast<int32_t>(q[1][3]), static_cast<int32_t>(av.w), c1);
                acc[m][0] = c0;
                acc[m][1] = c1;
            }
        }
    }
#endif
}

template <bool SPLIT_K, int BM = 32, bool USE_SLC = false>
__device__ __forceinline__ void v5_gemm_a8_impl(Hix2V5GemmA8Args args) {
    static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64");
    const bool is_routed = (args.cta_info_va != 0ull);
    uint32_t bx = static_cast<uint32_t>(blockIdx.x);
    uint32_t by = static_cast<uint32_t>(blockIdx.y);
#if defined(HIX2_RDNA3)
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
#endif

    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(args.descs_va);

    if (is_routed) {
        const uint32_t num_ctas = *reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va);
        if (bx >= num_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[bx];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = ci.start;
        ci_count = ci.count;
        const uint32_t eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
        desc = &desc[eid];
    } else {
        const uint32_t m_start = bx * static_cast<uint32_t>(BM);
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(m_start);
        ci_count = static_cast<int32_t>((rem < static_cast<uint32_t>(BM)) ? rem : static_cast<uint32_t>(BM));
    }

    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t g_r = (r_total + 63u) >> 6;
    if (by * 4u >= g_r) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t wave = static_cast<uint32_t>(tid) >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid) & 31u;
    const uint32_t g = by * 4u + wave;
    const bool wave_active = (g < g_r);

    constexpr int kCPR = kV5GemmBK / 16;          // 8 uint4s/row
    constexpr int kNS = (BM * kCPR) / kV5GemmNT;  // 1 (BM=16), 2 (BM=32), or 4 (BM=64)
    __shared__ __attribute__((aligned(16))) int8_t lds_a[2][BM * kV5GemmBK];
    __shared__ int32_t sh_id[BM];
    __shared__ int32_t sh_xrow[BM];
    __shared__ float sh_xsc[BM];

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid < BM) {
        int32_t pid = -1;
        if (tid < ci_count) {
            pid = is_routed
                ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + tid]
                : (ci_start + tid);
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        if constexpr (!SPLIT_K) {
            sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
        }
    }
    __syncthreads();

    uint32_t nb = 8u;
    G_CPTR(uint32_t) w_blk = nullptr;
    if (wave_active) {
        nb = hix2_readfirst_u32(
            static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
        const uint32_t blk_off = hix2_readfirst_u32(
            reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
        w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
    }
    const uint32_t cb2_i8 = desc->cb2_i8;
    const uint32_t cb3_pos = desc->cb3_i8_pos;
    const uint32_t cb3_neg = desc->cb3_i8_neg;
    const uint32_t cb4_0 = desc->cb4_i8[0];
    const uint32_t cb4_1 = desc->cb4_i8[1];
    const uint32_t cb4_2 = desc->cb4_i8[2];
    const uint32_t cb4_3 = desc->cb4_i8[3];

    const int nrg = hix2_readfirst_u32(static_cast<uint32_t>((ci_count + 7) >> 3));
    const int nrows = (BM < (nrg * 8)) ? BM : (nrg * 8);
    const int nchunks = static_cast<int>(k_cols) / kV5GemmBK;
    int ck_start = 0;
    int ck_end = nchunks;
    if constexpr (SPLIT_K) {
        const uint32_t bz = static_cast<uint32_t>(blockIdx.z);
        const uint32_t sk = args.split_k;
        const int ck_per = (nchunks + static_cast<int>(sk) - 1) / static_cast<int>(sk);
        ck_start = static_cast<int>(bz) * ck_per;
        const int cand = ck_start + ck_per;
        ck_end = (cand < nchunks) ? cand : nchunks;
    }

#if defined(HIX2_RDNA3)
    constexpr int kMTiles = BM / 16;
    hix2_i32x8 acc[kMTiles][4];
    #pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = hix2_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }
#else
    constexpr int kRGs = BM / 8;
    int32_t acc[BM][2];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m][0] = 0;
        acc[m][1] = 0;
    }
#endif

    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    const uint32_t k_i64 = k_cols;

    auto load_x_elem = [&](int ck_idx, int i) -> uint4 {
        const int64_t k0 = static_cast<int64_t>(ck_idx) * kV5GemmBK;
        const int idx = tid + i * kV5GemmNT;
        const int r = idx / kCPR;
        const int ch = idx - r * kCPR;
        const int xrow = sh_xrow[r];
        if (xrow >= 0 && r < nrows) {
            return *reinterpret_cast<G_CPTR(uint4)>(
                x_i8 + static_cast<int64_t>(xrow) * static_cast<int64_t>(k_i64) + k0 + ch * 16);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x_elem = [&](uint4 v, int buf_idx, int i) {
        const int idx = tid + i * kV5GemmNT;
        const int r = idx / kCPR;
        const int ch = idx - r * kCPR;
#if defined(HIX2_RDNA3)
        const int sw_ch = ch ^ (r & 7);
#else
        const int sw_ch = ch;
#endif
        *reinterpret_cast<uint4*>(lds_a[buf_idx] + r * kV5GemmBK + sw_ch * 16) = v;
    };
    auto load_and_store_x_tile = [&](int ck_idx, int buf_idx) {
        if constexpr (kNS == 1) {
            store_x_elem(load_x_elem(ck_idx, 0), buf_idx, 0);
        } else if constexpr (kNS == 2) {
            const uint4 v0 = load_x_elem(ck_idx, 0);
            const uint4 v1 = load_x_elem(ck_idx, 1);
            store_x_elem(v0, buf_idx, 0);
            store_x_elem(v1, buf_idx, 1);
        } else {
            static_assert(kNS == 4, "Expected kNS == 1, 2, or 4");
            const uint4 v0 = load_x_elem(ck_idx, 0);
            const uint4 v1 = load_x_elem(ck_idx, 1);
            const uint4 v2 = load_x_elem(ck_idx, 2);
            const uint4 v3 = load_x_elem(ck_idx, 3);
            store_x_elem(v0, buf_idx, 0);
            store_x_elem(v1, buf_idx, 1);
            store_x_elem(v2, buf_idx, 2);
            store_x_elem(v3, buf_idx, 3);
        }
    };

    if (ck_start < ck_end) {
        load_and_store_x_tile(ck_start, 0);
        __syncthreads();
    }

    for (int ck = ck_start; ck < ck_end; ++ck) {
        const int buf = (ck - ck_start) & 1;
        const bool has_next_ck = (ck + 1 < ck_end);
        uint4 next_x0 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next_ck) {
            if constexpr (BM == 16) {
                next_x0 = load_x_elem(ck + 1, 0);
            } else {
                load_and_store_x_tile(ck + 1, buf ^ 1);
            }
        }

        if (wave_active) {
            uint32_t w1_r0_save = 0u, w2_r0_save = 0u;
            uint32_t w1_r1_save = 0u, w2_r1_save = 0u;
            uint32_t pf4_0 = 0u, pf4_1 = 0u, pf4_2 = 0u, pf4_3 = 0u;
            if (nb == 4u) {
                const uint64_t step0_off = static_cast<uint64_t>(ck * 8) * 2u * 64u;
                pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + 0u + lane);
                pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + 64u + lane);
                pf4_2 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + 32u + lane);
                pf4_3 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + 96u + lane);
#if defined(HIX2_RDNA3)
            } else if (nb == 3u) {
                const uint64_t goff = static_cast<uint64_t>(ck * 4) * 3u * 64u;
                pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 0u + lane);
                pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 64u + lane);
                pf4_2 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 128u + lane);
                pf4_3 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 32u + lane);
                w1_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 96u + lane);
                w2_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 160u + lane);
            } else if (nb == 2u) {
                const uint64_t step0_off = static_cast<uint64_t>(ck * 8) * 64u;
                pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + lane);
                pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + step0_off + 32u + lane);
#endif
            }
            #pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                uint32_t q[2][4];
                if (nb == 4u) {
                    const uint32_t w0_r0 = pf4_0;
                    const uint32_t w1_r0 = pf4_1;
                    const uint32_t w0_r1 = pf4_2;
                    const uint32_t w1_r1 = pf4_3;
                    hix2_v5_unpack_i4_2(w0_r0, cb4_0, cb4_1, cb4_2, cb4_3, q[0][0], q[0][1]);
                    hix2_v5_unpack_i4_2(w1_r0, cb4_0, cb4_1, cb4_2, cb4_3, q[0][2], q[0][3]);
                    hix2_v5_unpack_i4_2(w0_r1, cb4_0, cb4_1, cb4_2, cb4_3, q[1][0], q[1][1]);
                    hix2_v5_unpack_i4_2(w1_r1, cb4_0, cb4_1, cb4_2, cb4_3, q[1][2], q[1][3]);
                    if (step + 1 < 8) {
                        const uint64_t next_off = static_cast<uint64_t>(ck * 8 + step + 1) * 2u * 64u;
                        pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + 0u + lane);
                        pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + 64u + lane);
                        pf4_2 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + 32u + lane);
                        pf4_3 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + 96u + lane);
                    }
                } else if (nb == 8u) {
                    const uint64_t step_off = static_cast<uint64_t>(ck * 8 + step) * 4u * 64u;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        q[0][s] = hix2_load_u32_slc<USE_SLC>(w_blk + step_off + static_cast<uint64_t>(s) * 64u + lane);
                        q[1][s] = hix2_load_u32_slc<USE_SLC>(w_blk + step_off + static_cast<uint64_t>(s) * 64u + 32u + lane);
                    }
                } else if (nb == 3u) {
#if defined(HIX2_RDNA3)
                    if ((step & 1) == 0) {
                        const uint32_t w0_r0 = pf4_0;
                        w1_r0_save = pf4_1;
                        w2_r0_save = pf4_2;
                        const uint32_t w0_r1 = pf4_3;
                        hix2_v5_unpack_i3_4_lo(w0_r0, w1_r0_save, cb3_pos, cb3_neg, q[0]);
                        hix2_v5_unpack_i3_4_lo(w0_r1, w1_r1_save, cb3_pos, cb3_neg, q[1]);
                    } else {
                        hix2_v5_unpack_i3_4_hi(w1_r0_save, w2_r0_save, cb3_pos, cb3_neg, q[0]);
                        hix2_v5_unpack_i3_4_hi(w1_r1_save, w2_r1_save, cb3_pos, cb3_neg, q[1]);
                        if (step + 1 < 8) {
                            const uint32_t g3 = static_cast<uint32_t>(ck * 4 + ((step + 1) >> 1));
                            const uint64_t goff = static_cast<uint64_t>(g3 * 3u) * 64u;
                            pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 0u + lane);
                            pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 64u + lane);
                            pf4_2 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 128u + lane);
                            pf4_3 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 32u + lane);
                            w1_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 96u + lane);
                            w2_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 160u + lane);
                        }
                    }
#else
                    if ((step & 1) == 0) {
                        const uint32_t g3 = static_cast<uint32_t>(ck * 4 + (step >> 1));
                        const uint64_t goff = static_cast<uint64_t>(g3 * 3u) * 64u;
                        const uint32_t w0_r0 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 0u + lane);
                        w1_r0_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 64u + lane);
                        w2_r0_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 128u + lane);
                        const uint32_t w0_r1 = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 32u + lane);
                        w1_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 96u + lane);
                        w2_r1_save = hix2_load_u32_slc<USE_SLC>(w_blk + goff + 160u + lane);
                        hix2_v5_unpack_i3_4_lo(w0_r0, w1_r0_save, cb3_pos, cb3_neg, q[0]);
                        hix2_v5_unpack_i3_4_lo(w0_r1, w1_r1_save, cb3_pos, cb3_neg, q[1]);
                    } else {
                        hix2_v5_unpack_i3_4_hi(w1_r0_save, w2_r0_save, cb3_pos, cb3_neg, q[0]);
                        hix2_v5_unpack_i3_4_hi(w1_r1_save, w2_r1_save, cb3_pos, cb3_neg, q[1]);
                    }
#endif
                } else {
#if defined(HIX2_RDNA3)
                    const uint32_t w0_r0 = pf4_0;
                    const uint32_t w0_r1 = pf4_1;
                    hix2_v5_unpack_i2_4(w0_r0, cb2_i8, q[0]);
                    hix2_v5_unpack_i2_4(w0_r1, cb2_i8, q[1]);
                    if (step + 1 < 8) {
                        const uint64_t next_off = static_cast<uint64_t>(ck * 8 + step + 1) * 64u;
                        pf4_0 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + lane);
                        pf4_1 = hix2_load_u32_slc<USE_SLC>(w_blk + next_off + 32u + lane);
                    }
#else
                    const uint64_t step_off = static_cast<uint64_t>(ck * 8 + step) * 64u;
                    const uint32_t w0_r0 = hix2_load_u32_slc<USE_SLC>(w_blk + step_off + lane);
                    const uint32_t w0_r1 = hix2_load_u32_slc<USE_SLC>(w_blk + step_off + 32u + lane);
                    hix2_v5_unpack_i2_4(w0_r0, cb2_i8, q[0]);
                    hix2_v5_unpack_i2_4(w0_r1, cb2_i8, q[1]);
#endif
                }
                v5_gemm_step_mma<BM>(lds_a[buf], step, nrg, lane, q, acc);
            }
        }
        if (has_next_ck) {
            if constexpr (BM == 16) {
                store_x_elem(next_x0, buf ^ 1, 0);
            }
            __syncthreads();
        }
    }

    if (!wave_active) return;

    const int64_t out_stride = static_cast<int64_t>(args.out_stride);
#if defined(HIX2_RDNA3)
    const uint32_t col16 = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    uint32_t rows[4];
    bool valid[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        rows[ni] = g * 64u + static_cast<uint32_t>(ni) * 16u + col16;
        valid[ni] = (rows[ni] < r_total);
    }

    if constexpr (SPLIT_K) {
        G_PTR(int32_t) part = reinterpret_cast<G_PTR(int32_t)>(args.out_va)
            + static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(args.pairs) * out_stride;
        #pragma unroll
        for (int mi = 0; mi < kMTiles; ++mi) {
            if (kMTiles == 1 || mi * 2 < nrg) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                    const int32_t pid = sh_id[m];
                    if (pid >= 0) {
                        const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            if (valid[ni]) part[roff + rows[ni]] = acc[mi][ni][i];
                        }
                    }
                }
            }
        }
    } else {
        G_CPTR(float) rsc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        float sc[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            sc[ni] = valid[ni] ? rsc[rows[ni]] : 0.0f;
        }
        if (args.out_f32 != 0u) {
            G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            #pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                if (kMTiles == 1 || mi * 2 < nrg) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                        const int32_t pid = sh_id[m];
                        if (pid >= 0) {
                            const float xm = sh_xsc[m];
                            const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                if (valid[ni]) out32[roff + rows[ni]] = static_cast<float>(acc[mi][ni][i]) * (sc[ni] * xm);
                            }
                        }
                    }
                }
            }
        } else {
            G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            #pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                if (kMTiles == 1 || mi * 2 < nrg) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m = mi * 16 + hix2_wmma_row(static_cast<int>(lane), i);
                        const int32_t pid = sh_id[m];
                        if (pid >= 0) {
                            const float xm = sh_xsc[m];
                            const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                if (valid[ni]) out16[roff + rows[ni]] = v5_scale_to_f16(acc[mi][ni][i], sc[ni], xm);
                            }
                        }
                    }
                }
            }
        }
    }
#else
    const uint32_t row0 = g * 64u + lane;
    const uint32_t row1 = g * 64u + 32u + lane;
    const bool valid0 = (row0 < r_total);
    const bool valid1 = (row1 < r_total);

    if constexpr (SPLIT_K) {
        G_PTR(int32_t) part = reinterpret_cast<G_PTR(int32_t)>(args.out_va)
            + static_cast<int64_t>(blockIdx.z) * static_cast<int64_t>(args.pairs) * out_stride;
        #pragma unroll
        for (int rg = 0; rg < kRGs; ++rg) {
            if (rg < nrg) {
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    const int m = rg * 8 + mi;
                    const int32_t pid = sh_id[m];
                    if (pid >= 0) {
                        const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                        if (valid0) part[roff + row0] = acc[m][0];
                        if (valid1) part[roff + row1] = acc[m][1];
                    }
                }
            }
        }
    } else {
        G_CPTR(float) rsc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        const float sc0 = valid0 ? rsc[row0] : 0.0f;
        const float sc1 = valid1 ? rsc[row1] : 0.0f;
        if (args.out_f32 != 0u) {
            G_PTR(float) out32 = reinterpret_cast<G_PTR(float)>(args.out_va);
            #pragma unroll
            for (int rg = 0; rg < kRGs; ++rg) {
                if (rg < nrg) {
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const int m = rg * 8 + mi;
                        const int32_t pid = sh_id[m];
                        if (pid >= 0) {
                            const float xm = sh_xsc[m];
                            const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                            if (valid0) out32[roff + row0] = static_cast<float>(acc[m][0]) * (sc0 * xm);
                            if (valid1) out32[roff + row1] = static_cast<float>(acc[m][1]) * (sc1 * xm);
                        }
                    }
                }
            }
        } else {
            G_PTR(uint16_t) out16 = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
            #pragma unroll
            for (int rg = 0; rg < kRGs; ++rg) {
                if (rg < nrg) {
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const int m = rg * 8 + mi;
                        const int32_t pid = sh_id[m];
                        if (pid >= 0) {
                            const float xm = sh_xsc[m];
                            const int64_t roff = static_cast<int64_t>(pid) * out_stride;
                            if (valid0) out16[roff + row0] = v5_scale_to_f16(acc[m][0], sc0, xm);
                            if (valid1) out16[roff + row1] = v5_scale_to_f16(acc[m][1], sc1, xm);
                        }
                    }
                }
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(kV5GemmNT)
void hix2_v5_gemm_a8(Hix2V5GemmA8Args args) {
    v5_gemm_a8_impl<false, 32, false>(args);
}

extern "C" __global__ __launch_bounds__(kV5GemmNT)
void hix2_v5_gemm_a8_splitk(Hix2V5GemmA8Args args) {
    v5_gemm_a8_impl<true, 32, false>(args);
}

extern "C" __global__ __launch_bounds__(kV5GemmNT)
void hix2_v5_gemm_a8_bm16(Hix2V5GemmA8Args args) {
    v5_gemm_a8_impl<false, 16, false>(args);
}

extern "C" __global__ __launch_bounds__(kV5GemmNT)
void hix2_v5_gemm_a8_bm16_splitk(Hix2V5GemmA8Args args) {
    v5_gemm_a8_impl<true, 16, false>(args);
}

extern "C" __global__ __launch_bounds__(kV5GemmNT, 1)
void hix2_v5_gemm_a8_bm64(Hix2V5GemmA8Args args) {
    v5_gemm_a8_impl<false, 64, false>(args);
}

extern "C" __global__ __launch_bounds__(kV5GemmNT, 1)
void hix2_v5_gemm_a8_bm64_splitk(Hix2V5GemmA8Args args) {
    v5_gemm_a8_impl<true, 64, false>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v5_splitk_reduce(Hix2V5SplitKReduceArgs args) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (row >= args.r_total || m >= args.m_tokens) return;

    G_CPTR(int32_t) part = reinterpret_cast<G_CPTR(int32_t)>(args.partial_va);
    const uint64_t plane_stride = static_cast<uint64_t>(args.m_tokens) * args.r_total;
    const uint64_t elem_off = static_cast<uint64_t>(m) * args.r_total + row;

    int32_t acc = 0;
    for (uint32_t z = 0u; z < args.split_k; ++z) {
        acc += part[static_cast<uint64_t>(z) * plane_stride + elem_off];
    }

    const float rs = reinterpret_cast<G_CPTR(float)>(args.row_scale_va)[row];
    const float xm = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m];
    const uint64_t out_off = static_cast<uint64_t>(m) * args.out_stride + row;
    if (args.out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(args.out_va)[out_off] = static_cast<float>(acc) * (rs * xm);
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[out_off] = v5_scale_to_f16(acc, rs, xm);
    }
}
