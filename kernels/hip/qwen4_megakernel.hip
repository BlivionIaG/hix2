#include "hix2_abi.h"
#include "hix2_hi2_v5.h"

static constexpr int kMegaThreads = 256;
static constexpr int kMegaWaves = 8;

#define L_PTR(T) T*
#define L_CPTR(T) const T*

namespace {

__device__ __forceinline__ uint32_t uniform_u32(uint32_t v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ uint64_t uniform_u64(uint64_t v) {
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ uint32_t phase_u32(uint32_t x) {
    asm volatile("" : "+v"(x));
    return x;
}

__device__ __forceinline__ G_CPTR(Hix2Qwen4MegaState) uniform_st(uint64_t state_va) {
    return reinterpret_cast<G_CPTR(Hix2Qwen4MegaState)>(uniform_u64(state_va));
}

__device__ __forceinline__ float block_sum_256(float v, L_PTR(float) lds_red) {
    v = hix2_wave_sum_f32(v);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    __syncthreads();
    if (lane == 0u) lds_red[wave] = v;
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) acc += lds_red[w];
    return acc;
}

__device__ __forceinline__ float block_sum_128_half(
    float v,
    uint32_t half,
    uint32_t wave_in_half,
    uint32_t lane,
    L_PTR(float) lds_red_4) {
    (void)half;
    v = hix2_wave_sum_f32(v);
    if (lane == 0u) lds_red_4[wave_in_half] = v;
    __syncthreads();
    const float sum = lds_red_4[0] + lds_red_4[1] + lds_red_4[2] + lds_red_4[3];
    __syncthreads();
    return sum;
}

__device__ __forceinline__ void dense_gemv_f16_lds(
    L_CPTR(uint4) xs4,
    uint64_t w_va,
    uint64_t out_f16_va,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    L_CPTR(uint32_t) x32 = reinterpret_cast<L_CPTR(uint32_t)>(xs4);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_f16_va);
    const uint32_t n_pairs = uniform_u32(k_cols >> 1);
    #pragma nounroll
    for (uint32_t r = global_wave; r < n_rows; r = uniform_u32(r + total_waves)) {
        G_CPTR(uint32_t) w32 = reinterpret_cast<G_CPTR(uint32_t)>(w_va) + static_cast<uint64_t>(r) * n_pairs;
        float acc = 0.0f;
        for (uint32_t p = lane; p < n_pairs; p += 32u) {
            acc = hix2_dot2_u32(x32[p], w32[p], acc);
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) out_p[r] = hix2_f2h_bits(acc);
    }
}

template <bool InvCaches = true>
__device__ __forceinline__ void mega_grid_sync(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen) {
    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t next_gen = (*lds_step_gen) + 1u;

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        G_PTR(uint32_t) ctr = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va);
        G_PTR(uint32_t) gen = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va);
        const uint32_t ticket = __atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED);
        if (ticket + 1u == next_gen * mega_ctas) {
#if defined(HIX2_RDNA2)
            asm volatile(
                "global_store_dword %0, %1, off glc\n\t"
                "s_waitcnt_vscnt null, 0"
                :: "v"(gen), "v"(next_gen) : "memory");
#elif defined(HIX2_RDNA3)
            asm volatile(
                "global_store_b32 %0, %1, off glc\n\t"
                "s_waitcnt_vscnt null, 0"
                :: "v"(gen), "v"(next_gen) : "memory");
#endif
        } else {
            while (true) {
                uint32_t cur_g;
#if defined(HIX2_RDNA2)
                asm volatile(
                    "global_load_dword %0, %1, off glc dlc\n\t"
                    "s_waitcnt vmcnt(0)"
                    : "=v"(cur_g) : "v"(gen) : "memory");
#elif defined(HIX2_RDNA3)
                asm volatile(
                    "global_load_b32 %0, %1, off glc dlc\n\t"
                    "s_waitcnt vmcnt(0)"
                    : "=v"(cur_g) : "v"(gen) : "memory");
#endif
                if (static_cast<int32_t>(cur_g - next_gen) >= 0) break;
                __builtin_amdgcn_s_sleep(1);
            }
        }
        *lds_step_gen = next_gen;
        if constexpr (InvCaches) {
            asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
        }
    }
    __syncthreads();
    if constexpr (InvCaches) {
        asm volatile("buffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    }
}

__device__ __forceinline__ void qwen4_fwht_rot_lds(
    float (&a)[4],
    uint32_t wave,
    uint32_t lane,
    uint32_t rot_in,
    L_PTR(float) lds_fwht_flat) {
    hix2_fwht128_wave32_regs(a, lane);
    if (rot_in >= 256u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lds_fwht_flat[wave * 128u + lane * 4u + static_cast<uint32_t>(i)] = a[i];
        }
        __syncthreads();
        const uint32_t p1 = wave ^ 1u;
        const bool hi1 = (wave & 1u) != 0u;
        constexpr float inv_sqrt2 = 0.7071067811865475f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float pv = lds_fwht_flat[p1 * 128u + lane * 4u + static_cast<uint32_t>(i)];
            a[i] = (hi1 ? (pv - a[i]) : (a[i] + pv)) * inv_sqrt2;
        }
    }
    if (rot_in == 512u) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lds_fwht_flat[wave * 128u + lane * 4u + static_cast<uint32_t>(i)] = a[i];
        }
        __syncthreads();
        const uint32_t p2 = wave ^ 2u;
        const bool hi2 = (wave & 2u) != 0u;
        constexpr float inv_sqrt2 = 0.7071067811865475f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float pv = lds_fwht_flat[p2 * 128u + lane * 4u + static_cast<uint32_t>(i)];
            a[i] = (hi2 ? (pv - a[i]) : (a[i] + pv)) * inv_sqrt2;
        }
    }
    if (rot_in >= 256u) {
        __syncthreads();
    }
}

__device__ __forceinline__ void qwen4_v5_fwht_quant_row(
    uint64_t x_va,
    uint64_t inv_col_scale_va,
    uint64_t experts_desc_va,
    uint64_t router_ids_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t pid,
    uint32_t x_src_div,
    uint32_t expert_mod,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode,
    uint32_t col_off,
    L_PTR(float) lds_fwht_flat,
    L_PTR(float) s_am) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t xrow = (x_src_div > 1u) ? (pid / x_src_div) : pid;

    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(inv_col_scale_va);
    if (experts_desc_va != 0ull) {
        const uint32_t eid = reinterpret_cast<G_CPTR(uint32_t)>(router_ids_va)[pid] % expert_mod;
        G_CPTR(Hix2Hi2V5Desc) desc = &reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(experts_desc_va)[eid];
        ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
        col_off = desc->col_off;
        rot_in = static_cast<uint32_t>(desc->rot_in);
    }

    const uint32_t tiles = k_cols >> 7;
    auto load_and_rot_tile = [&](uint32_t t, float (&a)[4]) {
        if (t < tiles) {
            const uint32_t base_c = t * 128u + lane * 4u;
            if (sw_mode == HIX2_ACT_SWIGLU_NONE) {
                G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * k_cols;
                const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(xp + base_c);
                const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = base_c + static_cast<uint32_t>(i);
                    float v = hix2_h_bits2f(xh[i]);
                    if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
                    a[i] = v * hix2_rademacher_sign(HIX2_SEED_COL, col_off + c);
                }
            } else {
                G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(xrow) * (2u * k_cols);
                G_CPTR(uint16_t) up = gp + k_cols;
                const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gp + base_c);
                const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(up + base_c);
                const uint16_t* gh = reinterpret_cast<const uint16_t*>(&gv);
                const uint16_t* uh = reinterpret_cast<const uint16_t*>(&uv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = base_c + static_cast<uint32_t>(i);
                    const float g = hix2_h_bits2f(gh[i]);
                    const float u = hix2_h_bits2f(uh[i]);
                    const float sig = 1.0f / (1.0f + expf(-g));
                    float sw = (g * sig) * u;
                    // Match standalone hix2_v5_fwht_quant_i8 double-rounding (v_mul_f32 + v_cvt_f16_f32)
                    // rather than contracting into single-rounded v_fma_mixlo_f16.
                    asm volatile("" : "+v"(sw));
                    float v = hix2_round_f16_f(sw);
                    if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
                    a[i] = v * hix2_rademacher_sign(HIX2_SEED_COL, col_off + c);
                }
            }
        } else {
            a[0] = 0.0f; a[1] = 0.0f; a[2] = 0.0f; a[3] = 0.0f;
        }
        qwen4_fwht_rot_lds(a, wave, lane, rot_in, lds_fwht_flat);
    };

    G_PTR(int8_t) row_out = reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + static_cast<uint64_t>(pid) * k_cols;
    G_PTR(float) sc_out = reinterpret_cast<G_PTR(float)>(out_sc_va);

    float am = 0.0f;
    for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
        const uint32_t t = t_base + wave;
        float tmp[4];
        load_and_rot_tile(t, tmp);
        if (t < tiles) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
        }
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    for (uint32_t t_base = 0u; t_base < tiles; t_base += 8u) {
        const uint32_t t = t_base + wave;
        float tmp[4];
        load_and_rot_tile(t, tmp);
        if (t < tiles) {
            const uint32_t base_c = t * 128u + lane * 4u;
            *reinterpret_cast<G_PTR(uint32_t)>(row_out + base_c) =
                hix2_v5_pack_i8x4(tmp[0], tmp[1], tmp[2], tmp[3], inv);
        }
    }
    if (tid == 0u) sc_out[pid] = tok_am * (1.0f / 127.0f);
}

__device__ __forceinline__ void qwen4_v5_fwht_quant_desc(
    uint64_t x_va,
    uint64_t desc_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    L_PTR(float) lds_fwht_flat,
    L_PTR(float) s_am) {
    G_CPTR(Hix2Hi2V5Desc) d = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    qwen4_v5_fwht_quant_row(
        x_va, d->inv_col_scale_va, 0ull, 0ull, out_i8_va, out_sc_va,
        0u, 1u, 1u, d->k_cols, static_cast<uint32_t>(d->rot_in),
        HIX2_ACT_SWIGLU_NONE, d->col_off, lds_fwht_flat, s_am);
}

__device__ __forceinline__ uint16_t v5_scale_to_f16(int32_t acc, float rs, float xs) {
    float prod = static_cast<float>(acc) * (rs * xs);
    asm volatile("" : "+v"(prod));
    return hix2_f2h_bits(prod);
}

__device__ __forceinline__ float qwen4_v5_gemv_block64(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t desc_va,
    uint32_t g,
    uint32_t sub_tid,
    uint32_t m_base,
    uint32_t& out_row,
    bool& out_valid) {
    G_CPTR(Hix2Hi2V5Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t row = g * 64u + sub_tid;
    out_row = row;
    out_valid = (row < r_total);
    if (!out_valid) return 0.0f;

    const uint32_t k_cols = desc->k_cols;
    const uint32_t nb = hix2_readfirst_u32(
        static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint8_t)>(desc->block_nbits_va)[g]));
    const uint32_t blk_off = hix2_readfirst_u32(
        reinterpret_cast<G_CPTR(uint32_t)>(desc->block_off_va)[g]);
    G_CPTR(uint32_t) w_blk = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) + blk_off;
    G_CPTR(int32_t) x_i8 = reinterpret_cast<G_CPTR(int32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(x_i8_va) + static_cast<uint64_t>(m_base) * k_cols);

    int32_t acc0 = 0;
    if (nb == 8u) {
        const uint32_t n_it = k_cols >> 4;
        G_CPTR(uint4) x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        for (uint32_t wi = 0u; wi < n_it; ++wi) {
            const uint32_t base_w = wi * 4u;
            const int32_t w0 = static_cast<int32_t>(hix2_load_u32_slc(w_blk + static_cast<uint64_t>(base_w + 0u) * 64u + sub_tid, 1u));
            const int32_t w1 = static_cast<int32_t>(hix2_load_u32_slc(w_blk + static_cast<uint64_t>(base_w + 1u) * 64u + sub_tid, 1u));
            const int32_t w2 = static_cast<int32_t>(hix2_load_u32_slc(w_blk + static_cast<uint64_t>(base_w + 2u) * 64u + sub_tid, 1u));
            const int32_t w3 = static_cast<int32_t>(hix2_load_u32_slc(w_blk + static_cast<uint64_t>(base_w + 3u) * 64u + sub_tid, 1u));
            const uint4 x0 = x_v4[wi];
            acc0 = sdot4_i8(w0, static_cast<int32_t>(x0.x), acc0);
            acc0 = sdot4_i8(w1, static_cast<int32_t>(x0.y), acc0);
            acc0 = sdot4_i8(w2, static_cast<int32_t>(x0.z), acc0);
            acc0 = sdot4_i8(w3, static_cast<int32_t>(x0.w), acc0);
        }
    } else if (nb == 4u) {
        const uint32_t nw = k_cols >> 3;
        const uint32_t cb0 = desc->cb4_i8[0];
        const uint32_t cb1 = desc->cb4_i8[1];
        const uint32_t cb2 = desc->cb4_i8[2];
        const uint32_t cb3 = desc->cb4_i8[3];
        G_CPTR(uint2) x_v2 = reinterpret_cast<G_CPTR(uint2)>(x_i8);
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid, 1u);
            uint32_t q0, q1;
            hix2_v5_unpack_i4_2(w, cb0, cb1, cb2, cb3, q0, q1);
            const uint2 x0 = x_v2[wi];
            acc0 = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(x0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(x0.y), acc0);
        }
    } else if (nb == 3u) {
        const uint32_t ng = k_cols >> 5;
        const uint32_t cb3_pos = desc->cb3_i8_pos;
        const uint32_t cb3_neg = desc->cb3_i8_neg;
        G_CPTR(uint4) x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        for (uint32_t gi = 0u; gi < ng; ++gi) {
            const uint32_t w0 = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(gi * 3u + 0u) * 64u + sub_tid, 1u);
            const uint32_t w1 = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(gi * 3u + 1u) * 64u + sub_tid, 1u);
            const uint32_t w2 = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(gi * 3u + 2u) * 64u + sub_tid, 1u);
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
        }
    } else {
        const uint32_t nw = k_cols >> 4;
        const uint32_t cb2_i8 = desc->cb2_i8;
        G_CPTR(uint4) x_v4 = reinterpret_cast<G_CPTR(uint4)>(x_i8);
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            const uint32_t w = hix2_load_u32_slc(w_blk + static_cast<uint64_t>(wi) * 64u + sub_tid, 1u);
            uint32_t q[4];
            hix2_v5_unpack_i2_4(w, cb2_i8, q);
            const uint4 x0 = x_v4[wi];
            acc0 = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(x0.x), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(x0.y), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(x0.z), acc0);
            acc0 = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(x0.w), acc0);
        }
    }
    const float rs = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row];
    const float xs = reinterpret_cast<G_CPTR(float)>(x_sc_va)[m_base];
    float prod = static_cast<float>(acc0) * (rs * xs);
    asm volatile("" : "+v"(prod));
    return prod;
}

__device__ __forceinline__ void qwen4_v5_gemv_f16_store(
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t desc_va,
    uint64_t out_f16_va,
    uint32_t g,
    uint32_t sub_tid,
    uint32_t m_base,
    uint64_t out_row_off_elems) {
    uint32_t row = 0u;
    bool valid = false;
    const float prod = qwen4_v5_gemv_block64(x_i8_va, x_sc_va, desc_va, g, sub_tid, m_base, row, valid);
    if (valid) {
        reinterpret_cast<G_PTR(uint16_t)>(out_f16_va)[out_row_off_elems + row] = hix2_f2h_bits(prod);
    }
}

__device__ __forceinline__ void qwen4_v5_unrot128(
    uint64_t va,
    uint32_t n_cols,
    uint32_t row_off,
    bool is_f32,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    const uint32_t tiles = n_cols >> 7;
    for (uint32_t t = global_wave; t < tiles; t += total_waves) {
        const uint32_t tile_col = t * 128u + lane * 4u;
        float a[4];
        if (is_f32) {
            const float4 iv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(va) + tile_col);
            a[0] = iv.x; a[1] = iv.y; a[2] = iv.z; a[3] = iv.w;
        } else {
            const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(va) + tile_col);
            const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
        }
        hix2_fwht128_wave32_regs(a, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] *= hix2_rademacher_sign(HIX2_SEED_ROW, row_off + tile_col + static_cast<uint32_t>(i));
        }
        if (is_f32) {
            *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(va) + tile_col) = make_float4(a[0], a[1], a[2], a[3]);
        } else {
            *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(va) + tile_col) =
                make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
        }
    }
}

__device__ __forceinline__ bool v5_quant_matches(uint64_t a_va, uint64_t b_va) {
    G_CPTR(Hix2Hi2V5Desc) a = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(a_va);
    G_CPTR(Hix2Hi2V5Desc) b = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(b_va);
    return a->k_cols == b->k_cols &&
           a->rot_in == b->rot_in &&
           a->col_off == b->col_off &&
           a->inv_col_scale_va == b->inv_col_scale_va;
}

__device__ __forceinline__ void apply_partial_neox_rope_128(
    L_CPTR(float) s_in,
    uint32_t dim,
    uint32_t tid,
    uint32_t pos,
    uint32_t rotary_dim,
    float rope_theta,
    float& out0,
    float& out1) {
    const uint32_t half = rotary_dim >> 1;
    if (tid < half) {
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / static_cast<float>(rotary_dim));
        const float ang = static_cast<float>(pos) * freq;
        const float cs = cosf(ang);
        const float sn = sinf(ang);
        out0 = s_in[tid] * cs - s_in[tid + half] * sn;
    } else if (tid < rotary_dim) {
        const uint32_t j = tid - half;
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(j) / static_cast<float>(rotary_dim));
        const float ang = static_cast<float>(pos) * freq;
        const float cs = cosf(ang);
        const float sn = sinf(ang);
        out0 = s_in[j] * sn + s_in[j + half] * cs;
    } else {
        out0 = s_in[tid];
    }
    if (dim > 128u) {
        out1 = s_in[tid + 128u];
    }
}

__device__ __forceinline__ uint32_t nonneg_f32_to_u32(float v) {
    return (v <= 0.0f) ? 0u : __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ void qwen4_hc_sublayer_in(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    uint64_t hc_norm_va,
    uint64_t hc_down_va,
    uint64_t hc_up_va,
    uint64_t hc_inj_va,
    uint64_t out_va,
    L_PTR(float) lds_red,
    L_PTR(uint16_t) s_u16,
    bool skip_norm = false) {
    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
    const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave);
    const uint32_t total_waves = uniform_u32(mega_ctas * kMegaWaves);

    const uint32_t H = uniform_u32(st->hidden_size);
    const uint32_t HC = uniform_u32(st->hc_count);
    const uint32_t HCH = uniform_u32(HC * H);
    const uint32_t R_hc = uniform_u32(st->hc_lowrank);
    const float eps = st->rms_eps;
    const float inv_hc = st->inv_hc;

    // 1. hc_norm: s -> s_hat (skipped when fused into previous hc_combine)
    if (!skip_norm) {
        for (uint32_t c = cta; c < HC; c += mega_ctas) {
            const uint64_t off = static_cast<uint64_t>(c) * H;
            G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + off;
            G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(hc_norm_va) + off;
            G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va) + off;
            float sq = 0.0f;
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = hix2_h_bits2f(x[i]);
                sq += v * v;
            }
            const float inv_rms = rsqrtf(block_sum_256(sq, lds_red) / static_cast<float>(H) + eps);
            for (uint32_t i = tid; i < H; i += 256u) {
                out[i] = hix2_f2h_bits((hix2_h_bits2f(x[i]) * inv_rms) * (1.0f + hix2_h_bits2f(w[i])));
            }
        }
        mega_grid_sync(state_va, lds_step_gen);
    }

    // 2. hc_down_silu_inj: s_hat -> hc_u (+ optional hc_inj)
    {
        const uint32_t total_rows = uniform_u32(R_hc + ((hc_inj_va != 0ull) ? HC : 0u));
        const uint32_t n_pairs = HCH >> 1;
        const bool can_v4 = ((HCH & 7u) == 0u) &&
                            (((st->s_hat_va | hc_down_va) & 15ull) == 0ull) &&
                            (hc_inj_va == 0ull || (hc_inj_va & 15ull) == 0ull);
        const uint32_t n_v4 = HCH >> 3;
        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st->s_hat_va);
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(st->s_hat_va);
        for (uint32_t row = global_wave; row < total_rows; row += total_waves) {
            const bool is_inj = (row >= R_hc);
            const uint32_t w_row = is_inj ? (row - R_hc) : row;
            const uint64_t w_va = is_inj ? hc_inj_va : hc_down_va;
            float acc = 0.0f;
            if (can_v4) {
                G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(w_va) + static_cast<uint64_t>(w_row) * n_v4;
                for (uint32_t p = lane; p < n_v4; p += 32u) {
                    const uint4 xv = x_u4[p];
                    const uint4 wv = w_u4[p];
                    acc = hix2_dot2_u32(xv.x, wv.x, acc);
                    acc = hix2_dot2_u32(xv.y, wv.y, acc);
                    acc = hix2_dot2_u32(xv.z, wv.z, acc);
                    acc = hix2_dot2_u32(xv.w, wv.w, acc);
                }
            } else {
                G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(w_va) + static_cast<uint64_t>(w_row) * n_pairs;
                for (uint32_t p = lane; p < n_pairs; p += 32u) {
                    acc = hix2_dot2_u32(x_u32[p], w_u32[p], acc);
                }
            }
            acc = hix2_wave_sum_f32(acc);
            if (lane == 0u) {
                const float gemv_f16 = hix2_round_f16_f(acc);
                if (is_inj) {
                    reinterpret_cast<G_PTR(uint16_t)>(st->hc_inj_va)[w_row] = hix2_f2h_bits(gemv_f16);
                } else {
                    const float v = gemv_f16 * inv_hc;
                    reinterpret_cast<G_PTR(uint16_t)>(st->hc_u_va)[w_row] = hix2_f2h_bits(v / (1.0f + expf(-v)));
                }
            }
        }
    }
    mega_grid_sync(state_va, lds_step_gen);

    // 3. hc_up_gate_mix: (s_hat, hc_u) -> out_va
    {
        G_CPTR(uint16_t) u_row = reinterpret_cast<G_CPTR(uint16_t)>(st->hc_u_va);
        const bool use_lds = (R_hc <= 1024u);
        if (use_lds) {
            for (uint32_t p = tid; p < R_hc; p += 256u) {
                s_u16[p] = u_row[p];
            }
            __syncthreads();
        }
        G_CPTR(uint16_t) up_base = reinterpret_cast<G_CPTR(uint16_t)>(hc_up_va);
        G_CPTR(uint16_t) s_hat_base = reinterpret_cast<G_CPTR(uint16_t)>(st->s_hat_va);
        G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va);
        L_CPTR(uint4) su_u4 = reinterpret_cast<L_CPTR(uint4)>(s_u16);
        L_CPTR(uint32_t) su_u32 = reinterpret_cast<L_CPTR(uint32_t)>(s_u16);
        const uint32_t r_v4 = R_hc >> 3;
        const uint32_t r_pairs = R_hc >> 1;
        const bool can_v4 = use_lds && ((R_hc & 7u) == 0u) && ((hc_up_va & 15ull) == 0ull);
        const bool can_u32 = use_lds && ((R_hc & 1u) == 0u) && ((hc_up_va & 3ull) == 0ull);
        for (uint32_t i = global_wave; i < H; i += total_waves) {
            float mix_acc = 0.0f;
            for (uint32_t c = 0u; c < HC; ++c) {
                const uint64_t row_idx = static_cast<uint64_t>(c) * H + i;
                G_CPTR(uint16_t) up_row = up_base + row_idx * R_hc;
                float dot_g = 0.0f;
                if (can_v4 && ((reinterpret_cast<uint64_t>(up_row) & 15ull) == 0ull)) {
                    G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(up_row);
                    for (uint32_t p = lane; p < r_v4; p += 32u) {
                        const uint4 xv = su_u4[p];
                        const uint4 wv = w_u4[p];
                        dot_g = hix2_dot2_u32(xv.x, wv.x, dot_g);
                        dot_g = hix2_dot2_u32(xv.y, wv.y, dot_g);
                        dot_g = hix2_dot2_u32(xv.z, wv.z, dot_g);
                        dot_g = hix2_dot2_u32(xv.w, wv.w, dot_g);
                    }
                } else if (can_u32) {
                    G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(up_row);
                    for (uint32_t p = lane; p < r_pairs; p += 32u) {
                        dot_g = hix2_dot2_u32(su_u32[p], w_u32[p], dot_g);
                    }
                } else if (use_lds) {
                    for (uint32_t p = lane; p < R_hc; p += 32u) {
                        dot_g += hix2_h_bits2f(s_u16[p]) * hix2_h_bits2f(up_row[p]);
                    }
                } else {
                    for (uint32_t p = lane; p < R_hc; p += 32u) {
                        dot_g += hix2_h_bits2f(u_row[p]) * hix2_h_bits2f(up_row[p]);
                    }
                }
                dot_g = hix2_wave_sum_f32(dot_g);
                if (lane == 0u) {
                    const float gl = hix2_round_f16_f(dot_g);
                    const float sig = 1.0f / (1.0f + expf(-gl));
                    mix_acc += sig * hix2_h_bits2f(s_hat_base[row_idx]);
                }
            }
            if (lane == 0u) out_p[i] = hix2_f2h_bits(mix_acc * inv_hc);
        }
    }
    mega_grid_sync(state_va, lds_step_gen);
}

__device__ __forceinline__ void qwen4_v5_dense_1(
    uint64_t state_va,
    L_PTR(uint32_t) lds_step_gen,
    uint64_t x_va,
    uint64_t desc_va,
    uint64_t out_va,
    uint32_t out_cols,
    L_PTR(float) lds_fwht_flat,
    L_PTR(float) s_am) {
    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
    const uint32_t cta = uniform_u32(static_cast<uint32_t>(blockIdx.x));
    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub_id = tid >> 6;
    const uint32_t sub_tid = tid & 63u;
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave);
    const uint32_t total_waves = uniform_u32(mega_ctas * kMegaWaves);

    if (cta == 0u) {
        qwen4_v5_fwht_quant_desc(x_va, desc_va, st->x_i8_va, st->x_sc_va, lds_fwht_flat, s_am);
    }
    mega_grid_sync(state_va, lds_step_gen);

    const uint32_t gr = (out_cols + 63u) >> 6;
    for (uint32_t g = cta * 4u + sub_id; g < gr; g += mega_ctas * 4u) {
        qwen4_v5_gemv_f16_store(st->x_i8_va, st->x_sc_va, desc_va, out_va, g, sub_tid, 0u, 0ull);
    }
    mega_grid_sync(state_va, lds_step_gen);

    const uint32_t rot_out = static_cast<uint32_t>(reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->rot_out);
    if (rot_out > 1u) {
        const uint32_t row_off = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(desc_va)->row_off;
        qwen4_v5_unrot128(out_va, out_cols, row_off, false, global_wave, total_waves, lane);
        mega_grid_sync(state_va, lds_step_gen);
    }
}

__device__ __forceinline__ void qwen4_router_select_wave0(
    uint64_t out_ids_va,
    uint64_t out_wts_va,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane,
    L_PTR(float) s_logits) {
    const uint32_t n_chunks = (ne + 31u) >> 5;
    float max_v = -1.0e30f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) max_v = fmaxf(max_v, s_logits[e]);
    }
    max_v = hix2_wave_max_f32(max_v);

    float sum_exp = 0.0f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) {
            const float ex = expf(s_logits[e] - max_v);
            s_logits[e] = ex;
            sum_exp += ex;
        }
    }
    sum_exp = hix2_wave_sum_f32(sum_exp);
    const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) s_logits[e] *= inv_exp;
    }

    G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(out_ids_va);
    G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(out_wts_va);
    uint32_t used_mask = 0u;
    float sum_w = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = -1.0e30f;
        uint32_t be = 0xFFFFFFFFu;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < ne && ((used_mask >> j) & 1u) == 0u) {
                const float p = s_logits[e];
                if (p > bv || (p == bv && e < be)) {
                    bv = p;
                    be = e;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const uint32_t oe = static_cast<uint32_t>(__shfl_xor(static_cast<int>(be), off, 32));
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
            }
        }
        if ((be & 31u) == lane && (be >> 5) < 16u) {
            used_mask |= (1u << (be >> 5));
        }
        if (lane == 0u) {
            out_ids[k] = be;
            const float w_sel = s_logits[be];
            out_wts[k] = w_sel;
            sum_w += w_sel;
        }
    }
    if (lane == 0u && norm_topk_prob != 0u) {
        const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            out_wts[k] *= inv;
        }
    }
}

__device__ __forceinline__ void qwen4_router_topk8_cta0(
    uint64_t x_va,
    uint64_t gate_w_va,
    uint64_t out_ids_va,
    uint64_t out_wts_va,
    uint32_t H,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    L_PTR(uint32_t) sx_u32,
    L_PTR(float) s_logits) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h_words = H >> 1;

    G_CPTR(uint32_t) x_row = reinterpret_cast<G_CPTR(uint32_t)>(x_va);
    for (uint32_t w = tid; w < h_words; w += 256u) {
        sx_u32[w] = x_row[w];
    }
    __syncthreads();

    G_CPTR(uint32_t) gw_base = reinterpret_cast<G_CPTR(uint32_t)>(gate_w_va);
    const bool can_v4 = ((H & 7u) == 0u) && ((gate_w_va & 15ull) == 0ull);
    const uint32_t h_v4 = h_words >> 2;
    for (uint32_t e = wave; e < ne; e += 8u) {
        G_CPTR(uint32_t) gw = gw_base + static_cast<uint64_t>(e) * h_words;
        float acc = 0.0f;
        if (can_v4) {
            G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(gw);
            L_CPTR(uint4) sx4 = reinterpret_cast<L_CPTR(uint4)>(sx_u32);
            for (uint32_t v = lane; v < h_v4; v += 32u) {
                const uint4 xq = sx4[v];
                const uint4 gq = gw4[v];
                acc = hix2_dot2_u32(xq.x, gq.x, acc);
                acc = hix2_dot2_u32(xq.y, gq.y, acc);
                acc = hix2_dot2_u32(xq.z, gq.z, acc);
                acc = hix2_dot2_u32(xq.w, gq.w, acc);
            }
        } else {
            for (uint32_t w = lane; w < h_words; w += 32u) {
                acc = hix2_dot2_u32(sx_u32[w], gw[w], acc);
            }
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) s_logits[e] = acc;
    }
    __syncthreads();

    if (wave == 0u) {
        qwen4_router_select_wave0(out_ids_va, out_wts_va, ne, top_k, norm_topk_prob, lane, s_logits);
    }
}

__device__ __forceinline__ void qwen4_qsa_idx_topk_select_cta0(
    uint64_t scores_scratch_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint32_t n_vis,
    uint32_t max_sel,
    L_PTR(uint32_t) s_hist,
    L_PTR(uint32_t) s_prefix_ok,
    L_PTR(uint32_t) s_thresh,
    L_PTR(uint32_t) s_gt_count) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(sel_blocks_va);
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(sel_counts_va);
    G_CPTR(uint32_t) scores_u32 = reinterpret_cast<G_CPTR(uint32_t)>(scores_scratch_va);

    if (tid == 0u) {
        *s_prefix_ok = 0u;
        *s_thresh = 0u;
    }
    __syncthreads();

    uint32_t rem_k = max_sel;
    uint32_t prefix = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>((3 - pass) * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();

        for (uint32_t b = tid; b < n_vis; b += 256u) {
            const uint32_t key = scores_u32[b];
            if ((key & mask) == prefix) {
                const uint32_t bucket = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (int bkt = 255; bkt >= 0; --bkt) {
                const uint32_t cnt = s_hist[bkt];
                if (acc + cnt >= rem_k) {
                    chosen = static_cast<uint32_t>(bkt);
                    *s_prefix_ok = rem_k - acc;
                    break;
                }
                acc += cnt;
            }
            *s_thresh = prefix | (chosen << shift);
        }
        __syncthreads();
        prefix = *s_thresh;
        rem_k = *s_prefix_ok;
    }

    const uint32_t thresh = *s_thresh;
    const uint32_t chunk = (n_vis + 255u) / 256u;
    const uint32_t b0 = tid * chunk;
    const uint32_t b1 = (b0 + chunk < n_vis) ? (b0 + chunk) : n_vis;
    uint32_t local_gt = 0u;
    for (uint32_t b = b0; b < b1; ++b) {
        if (scores_u32[b] > thresh) ++local_gt;
    }
    s_hist[tid] = local_gt;
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint32_t cnt = s_hist[i];
            s_hist[i] = acc;
            acc += cnt;
        }
        *s_gt_count = acc;
        sel_counts[0] = max_sel;
    }
    __syncthreads();

    uint32_t pos_out = s_hist[tid];
    for (uint32_t b = b0; b < b1; ++b) {
        if (scores_u32[b] > thresh && pos_out < max_sel) {
            sel_blocks[pos_out++] = b;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t cursor = *s_gt_count;
        for (uint32_t b = 0u; b < n_vis && cursor < max_sel; ++b) {
            if (scores_u32[b] == thresh) {
                sel_blocks[cursor++] = b;
            }
        }
    }
}

__device__ __forceinline__ void qwen4_qsa_idx_topk_cta0(
    uint64_t q_idx_va,
    uint64_t k_comp_va,
    uint64_t scores_scratch_va,
    uint64_t sel_blocks_va,
    uint64_t sel_counts_va,
    uint32_t pos,
    uint32_t idx_n_heads,
    uint32_t compress_ratio,
    uint32_t max_sel,
    float idx_scale,
    L_PTR(uint4) s_q,
    L_PTR(uint32_t) s_hist,
    L_PTR(uint32_t) s_prefix_ok,
    L_PTR(uint32_t) s_thresh,
    L_PTR(uint32_t) s_gt_count) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t seq_len_total = pos + 1u;
    const uint32_t n_vis = seq_len_total / compress_ratio;
    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(sel_blocks_va);
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(sel_counts_va);

    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[0] = n_vis;
        return;
    }

    G_CPTR(uint16_t) q_idx = reinterpret_cast<G_CPTR(uint16_t)>(q_idx_va);
    G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(k_comp_va);
    G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(scores_scratch_va);

    if (idx_n_heads <= 4u) {
        const uint32_t total_q4 = idx_n_heads * 16u;
        G_CPTR(uint4) q4_src = reinterpret_cast<G_CPTR(uint4)>(q_idx);
        for (uint32_t idx = tid; idx < total_q4; idx += 256u) {
            s_q[idx] = q4_src[idx];
        }
        __syncthreads();

        const uint32_t sub = tid >> 4;
        const uint32_t slane = tid & 15u;
        for (uint32_t b = sub; b < n_vis; b += 16u) {
            const uint4 kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u)[slane];
            float sum_relu = 0.0f;
            for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                const uint4 qv = s_q[h * 16u + slane];
                float dot = hix2_dot2_u32(qv.x, kv.x, 0.0f);
                dot = hix2_dot2_u32(qv.y, kv.y, dot);
                dot = hix2_dot2_u32(qv.z, kv.z, dot);
                dot = hix2_dot2_u32(qv.w, kv.w, dot);
                dot += hix2_shfl_xor_f32<8>(dot);
                dot += hix2_shfl_xor_f32<4>(dot);
                dot += hix2_shfl_xor_f32<2>(dot);
                dot += hix2_shfl_xor_f32<1>(dot);
                if (dot > 0.0f) sum_relu += dot;
            }
            if (slane == 0u) {
                scores_u32[b] = nonneg_f32_to_u32(sum_relu * idx_scale);
            }
        }
    } else {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            G_CPTR(uint4) kb4 = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u);
            float sum_relu = 0.0f;
            for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                G_CPTR(uint4) qh4 = reinterpret_cast<G_CPTR(uint4)>(q_idx + static_cast<uint64_t>(h) * 128u);
                float dot = 0.0f;
                #pragma unroll 2
                for (uint32_t d = 0u; d < 16u; ++d) {
                    const uint4 qv = qh4[d];
                    const uint4 kv = kb4[d];
                    dot = hix2_dot2_u32(qv.x, kv.x, dot);
                    dot = hix2_dot2_u32(qv.y, kv.y, dot);
                    dot = hix2_dot2_u32(qv.z, kv.z, dot);
                    dot = hix2_dot2_u32(qv.w, kv.w, dot);
                }
                if (dot > 0.0f) sum_relu += dot;
            }
            scores_u32[b] = nonneg_f32_to_u32(sum_relu * idx_scale);
        }
    }
    __syncthreads();

    qwen4_qsa_idx_topk_select_cta0(scores_scratch_va, sel_blocks_va, sel_counts_va, n_vis, max_sel, s_hist, s_prefix_ok, s_thresh, s_gt_count);
}

} // namespace

extern "C" __global__ __launch_bounds__(kMegaThreads)
__attribute__((amdgpu_waves_per_eu(8, 16)))
void hix2_qwen4_decode_megakernel(Hix2Qwen4MegaLaunchArgs launch_args) {
    const uint64_t state_va = launch_args.state_va;

    __shared__ union {
        float red[8];
        struct {
            float lds_fwht[8 * 128];
            float s_am[8];
        } fwht;
        struct {
            alignas(16) uint16_t s_u16[1024];
            float lds_red[8];
        } hc;
        struct {
            uint4 xs4[1024];
        } gemv;
        struct {
            float s_q[2][128];
            float s_k[2][128];
            float s_red[2][4];
        } gdn_rec;
        struct {
            float s_x[2][256];
            float s_red[2][4];
        } qsa_prep;
        struct {
            alignas(16) uint4 s_q[64];
            uint32_t s_hist[256];
            uint32_t s_prefix_ok;
            uint32_t s_thresh;
            uint32_t s_gt_count;
        } topk;
        struct {
            float s_red[2][4];
        } qsa_attn;
        struct {
            uint32_t sx_u32[2048];
            float s_logits[512];
        } router;
        struct {
            float lds_red[8];
            float s_alpha[16];
        } moe_comb;
        struct {
            float val[kMegaWaves];
            uint32_t idx[kMegaWaves];
        } lm;
    } smem;

    __shared__ struct {
        uint64_t seen_seq;
        uint64_t t0_clk;
        uint32_t step_gen;
        uint32_t cmd;
        uint32_t token_id;
        uint32_t pos;
        uint32_t ple_buf_idx;
        uint32_t slot_idx;
        uint32_t use_sparse;
        uint32_t cta;
        float softcap;
    } s_loop;

#define Q4_PHASE_CTA_TID \
    const uint32_t cta = uniform_u32(s_loop.cta); \
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x))

#define Q4_PHASE_WAVES \
    Q4_PHASE_CTA_TID; \
    const uint32_t wave = uniform_u32(tid >> 5); \
    const uint32_t lane = tid & 31u; \
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave); \
    const uint32_t total_waves = uniform_u32(uniform_st(state_va)->mega_ctas * kMegaWaves)

    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        s_loop.seen_seq = 0ull;
        s_loop.t0_clk = 0ull;
        s_loop.step_gen = 0u;
        s_loop.cmd = 0u;
        s_loop.token_id = 0u;
        s_loop.pos = 0u;
        s_loop.ple_buf_idx = 0u;
        s_loop.slot_idx = 0u;
        s_loop.use_sparse = 0u;
        s_loop.cta = static_cast<uint32_t>(blockIdx.x);
        s_loop.softcap = 0.0f;
    }
    __syncthreads();

    #pragma nounroll
    while (true) {
        if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
            G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
            G_PTR(Hix2Qwen4StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4StepPacket)>(st->step_pkt_va);
            const uint64_t cur_seen = s_loop.seen_seq;
            do {
                const uint64_t next_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (next_seq > cur_seen) break;
                __builtin_amdgcn_s_sleep(1);
            } while (true);
            s_loop.t0_clk = gpu_wall_clock64();
        }
        mega_grid_sync<true>(state_va, &s_loop.step_gen);

        uint32_t u_num_layers = 0u;
        {
            Q4_PHASE_CTA_TID;
            G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
            G_PTR(Hix2Qwen4StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4StepPacket)>(st->step_pkt_va);
            if (tid == 0u) {
                const uint32_t cmd = __hip_atomic_load(&pkt->cmd, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                s_loop.cmd = cmd;
                if (cmd != HIX2_QWEN4_STEP_CMD_SHUTDOWN) {
                    s_loop.seen_seq = __hip_atomic_load(&pkt->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.token_id = __hip_atomic_load(&pkt->token_id, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.pos = __hip_atomic_load(&pkt->pos, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.ple_buf_idx = __hip_atomic_load(&pkt->ple_buf_idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.slot_idx = __hip_atomic_load(&pkt->slot_idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.use_sparse = __hip_atomic_load(&pkt->use_sparse, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    s_loop.softcap = pkt->softcap;
                }
            }
            __syncthreads();
            if (uniform_u32(s_loop.cmd) == HIX2_QWEN4_STEP_CMD_SHUTDOWN) {
                break;
            }
            u_num_layers = uniform_u32(st->num_layers);

            // 1. Embed INT8 lookup + HC expand -> s_va
            const uint32_t H = uniform_u32(st->hidden_size);
            const uint32_t HC = uniform_u32(st->hc_count);
            const uint32_t tok = uniform_u32(s_loop.token_id);
            const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
            const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
            if (tok < st->vocab_size) {
                const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(st->embed_row_scale_va)[tok]);
                G_CPTR(int8_t) emb_row = reinterpret_cast<G_CPTR(int8_t)>(st->embed_row_i8_va) + static_cast<uint64_t>(tok) * H;
                G_PTR(uint16_t) s_dst = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                for (uint32_t i = cta * kMegaThreads + tid; i < H; i += g_stride) {
                    const uint16_t hb = hix2_f2h_bits(static_cast<float>(emb_row[i]) * sc);
                    for (uint32_t c = 0u; c < HC; ++c) {
                        s_dst[static_cast<uint64_t>(c) * H + i] = hb;
                    }
                }
            }
            mega_grid_sync(state_va, &s_loop.step_gen);
        }

        // 2. Transformer Layer Loop
        bool s_hat_ready = false;
        #pragma nounroll
        for (uint32_t l = 0u; l < u_num_layers; l = uniform_u32(l + 1u)) {
            G_CPTR(Hix2Qwen4MegaState) st_l = uniform_st(state_va);
            G_CPTR(Hix2Qwen4MegaLayerDesc) lay = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(
                uniform_u64(reinterpret_cast<uint64_t>(
                    &reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(st_l->layers_va)[l])));
            const uint32_t sl_idx = uniform_u32(s_loop.slot_idx);
            G_CPTR(Hix2Qwen4MegaSlotLayerState) sls = reinterpret_cast<G_CPTR(Hix2Qwen4MegaSlotLayerState)>(
                uniform_u64(reinterpret_cast<uint64_t>(
                    &reinterpret_cast<G_CPTR(Hix2Qwen4MegaSlotLayerState)>(st_l->slot_layer_states_va)[
                        static_cast<uint64_t>(sl_idx) * u_num_layers + l])));

            // 2a. Optional PLE
            if (uniform_u32(lay->has_ple) != 0u) {
                s_hat_ready = false;
                Q4_PHASE_WAVES;
                G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                const uint32_t H = uniform_u32(st->hidden_size);
                const uint32_t HC = uniform_u32(st->hc_count);
                const uint32_t HCH = uniform_u32(HC * H);
                const uint32_t ple_dim = uniform_u32(st->ple_embed_dim);
                const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                const uint32_t ple_idx = uniform_u32(lay->ple_idx);

                if (uniform_u32(st->use_async_ple) != 0u) {
                    if (cta == 0u && tid == 0u) {
                        const uint64_t sig_va = reinterpret_cast<G_CPTR(uint64_t)>(st->ple_ready_sigs_va)[ple_idx];
                        G_PTR(int64_t) sig_p = reinterpret_cast<G_PTR(int64_t)>(sig_va);
                        while (__hip_atomic_load(sig_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0) {
                            __builtin_amdgcn_s_sleep(1);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                const uint64_t ple_base_va = (uniform_u32(st->use_async_ple) != 0u)
                    ? st->ple_stage_buf_vas[uniform_u32(s_loop.ple_buf_idx) & 1u]
                    : st->ple_e_va;
                const uint64_t ple_e_va = uniform_u64(ple_base_va + static_cast<uint64_t>(ple_idx) * st->ple_e_stride_bytes);

                // Stage ple_e into LDS once per CTA and compute key_proj + value_proj
                const uint32_t n_v4 = uniform_u32(ple_dim >> 3);
                G_CPTR(uint4) pe4 = reinterpret_cast<G_CPTR(uint4)>(ple_e_va);
                for (uint32_t p = tid; p < n_v4; p += kMegaThreads) {
                    const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(pe4 + p));
                    smem.gemv.xs4[p] = make_uint4(v[0], v[1], v[2], v[3]);
                }
                __syncthreads();

                dense_gemv_f16_lds(smem.gemv.xs4, lay->ple_key_proj_va, st->ple_key_va, HCH, ple_dim, global_wave, total_waves, lane);
                dense_gemv_f16_lds(smem.gemv.xs4, lay->ple_value_proj_va, st->ple_val_va, H, ple_dim, global_wave, total_waves, lane);
                mega_grid_sync(state_va, &s_loop.step_gen);

                // ple_gate: HC streams
                for (uint32_t s = cta; s < HC; s += mega_ctas) {
                    const uint64_t stream_off = static_cast<uint64_t>(s) * H;
                    G_CPTR(uint16_t) h_in = reinterpret_cast<G_CPTR(uint16_t)>(st->s_va) + stream_off;
                    G_CPTR(uint16_t) key = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_key_va) + stream_off;
                    G_CPTR(uint16_t) val = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_val_va);
                    G_CPTR(uint16_t) wk = reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_key_va) + stream_off;
                    G_CPTR(uint16_t) wq = reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_query_va) + stream_off;
                    G_CPTR(uint16_t) wc = reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_norm_conv_va) + stream_off;
                    G_PTR(uint16_t) gated_out = reinterpret_cast<G_PTR(uint16_t)>(st->ple_gated_va) + stream_off;
                    G_PTR(uint16_t) conv_in_out = reinterpret_cast<G_PTR(uint16_t)>(st->ple_conv_in_va) + stream_off;

                    float sq_k = 0.0f, sq_q = 0.0f;
                    for (uint32_t i = tid; i < H; i += 256u) {
                        const float kv = hix2_h_bits2f(key[i]);
                        const float qv = hix2_h_bits2f(h_in[i]);
                        sq_k += kv * kv;
                        sq_q += qv * qv;
                    }
                    const float inv_k = rsqrtf(block_sum_256(sq_k, smem.red) / static_cast<float>(H) + st->rms_eps);
                    const float inv_q = rsqrtf(block_sum_256(sq_q, smem.red) / static_cast<float>(H) + st->rms_eps);

                    float dot_kq = 0.0f;
                    for (uint32_t i = tid; i < H; i += 256u) {
                        const float kn = hix2_round_f16_f((hix2_h_bits2f(key[i]) * inv_k) * (1.0f + hix2_h_bits2f(wk[i])));
                        const float qn = hix2_round_f16_f((hix2_h_bits2f(h_in[i]) * inv_q) * (1.0f + hix2_h_bits2f(wq[i])));
                        dot_kq += kn * qn;
                    }
                    const float d = block_sum_256(dot_kq, smem.red) * rsqrtf(static_cast<float>(H));
                    const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
                    const float g = 1.0f / (1.0f + expf(-(sgn * sqrtf(fmaxf(fabsf(d), 1.0e-6f)))));

                    float sq_c = 0.0f;
                    for (uint32_t i = tid; i < H; i += 256u) {
                        const uint16_t gb = hix2_f2h_bits(g * hix2_h_bits2f(val[i]));
                        gated_out[i] = gb;
                        const float gf = hix2_h_bits2f(gb);
                        sq_c += gf * gf;
                    }
                    const float inv_c = rsqrtf(block_sum_256(sq_c, smem.red) / static_cast<float>(H) + st->rms_eps);
                    for (uint32_t i = tid; i < H; i += 256u) {
                        const float gf = hix2_h_bits2f(gated_out[i]);
                        conv_in_out[i] = hix2_f2h_bits((gf * inv_c) * (1.0f + hix2_h_bits2f(wc[i])));
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);

                // ple_conv_add: m=1 across all CTAs
                const uint32_t K = uniform_u32(st->ple_conv_kernel_size);
                const uint32_t dil = uniform_u32(st->ple_dilation);
                const uint32_t state_len = (K - 1u) * dil;
                const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                G_PTR(uint16_t) h_io = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                G_CPTR(uint16_t) gated = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_gated_va);
                G_CPTR(uint16_t) conv_in = reinterpret_cast<G_CPTR(uint16_t)>(st->ple_conv_in_va);
                G_CPTR(uint16_t) conv_w_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->ple_conv1d_va);
                G_PTR(uint16_t) conv_st_base = reinterpret_cast<G_PTR(uint16_t)>(sls->ple_conv_state_va);

                for (uint32_t c = cta * kMegaThreads + tid; c < HCH; c += g_stride) {
                    G_CPTR(uint16_t) conv_w = conv_w_base + static_cast<uint64_t>(c) * K;
                    G_PTR(uint16_t) conv_st = conv_st_base + static_cast<uint64_t>(c) * state_len;
                    float y = 0.0f;
                    for (uint32_t k = 0u; k < K; ++k) {
                        const int32_t src_t = -static_cast<int32_t>((K - 1u - k) * dil);
                        const float xv = (src_t < 0)
                            ? ((static_cast<int32_t>(state_len) + src_t >= 0) ? hix2_h_bits2f(conv_st[static_cast<int32_t>(state_len) + src_t]) : 0.0f)
                            : hix2_h_bits2f(conv_in[c]);
                        y += hix2_h_bits2f(conv_w[k]) * xv;
                    }
                    const float yr = hix2_round_f16_f(y);
                    const float act = yr / (1.0f + expf(-yr));
                    h_io[c] = hix2_f2h_bits(hix2_h_bits2f(h_io[c]) + hix2_h_bits2f(gated[c]) + act);
                    if (state_len > 0u) {
                        for (uint32_t j = 0u; j < state_len; ++j) {
                            const int32_t src_t = 1 - static_cast<int32_t>(state_len) + static_cast<int32_t>(j);
                            conv_st[j] = (src_t < 0) ? conv_st[static_cast<int32_t>(state_len) + src_t] : conv_in[c];
                        }
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // 2b. Attention mHC input -> blk_in_va & hc_inj_va
            qwen4_hc_sublayer_in(
                state_va, &s_loop.step_gen,
                lay->attn_hc_norm_va, lay->attn_hc_down_va, lay->attn_hc_up_va, lay->attn_hc_inj_va,
                st_l->blk_in_va, smem.hc.lds_red, smem.hc.s_u16, s_hat_ready);

            // 2c. Attention: GDN OR QSA
            if (uniform_u32(lay->attn_type) == HIX2_QWEN4_ATTN_GDN) {
                // Wave G1: FWHT quant(s) + in_proj_a + in_proj_b
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const bool z_matched = v5_quant_matches(lay->gdn_qkv_descs_va, lay->gdn_z_descs_va);
                    const uint32_t n_fwht = z_matched ? 1u : 2u;
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t H = uniform_u32(st->hidden_size);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);

                    if (cta == 0u) {
                        qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->gdn_qkv_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                    }
                    if (!z_matched) {
                        if (mega_ctas > 1u) {
                            if (cta == 1u) {
                                qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->gdn_z_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                            }
                        } else {
                            __syncthreads();
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->gdn_z_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                        }
                    }

                    // Run in_proj_a & in_proj_b on CTAs >= n_fwht (or all CTAs after sync if mega_ctas <= n_fwht)
                    if (mega_ctas > n_fwht) {
                        if (cta >= n_fwht) {
                            const uint32_t n_v4 = uniform_u32(H >> 3);
                            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                            for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                            __syncthreads();
                            const uint32_t g_w = uniform_u32((cta - n_fwht) * kMegaWaves + wave);
                            const uint32_t g_tw = uniform_u32((mega_ctas - n_fwht) * kMegaWaves);
                            dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_a_va, st->gdn_a_va, h_v, H, g_w, g_tw, lane);
                            dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_b_va, st->gdn_b_va, h_v, H, g_w, g_tw, lane);
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    } else {
                        mega_grid_sync(state_va, &s_loop.step_gen);
                        const uint32_t n_v4 = uniform_u32(H >> 3);
                        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                        for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                        __syncthreads();
                        dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_a_va, st->gdn_a_va, h_v, H, global_wave, total_waves, lane);
                        dense_gemv_f16_lds(smem.gemv.xs4, lay->gdn_in_proj_b_va, st->gdn_b_va, h_v, H, global_wave, total_waves, lane);
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    }
                }

                // Wave G2: V5 GEMVs for qkv and z
                {
                    Q4_PHASE_CTA_TID;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t h_k = uniform_u32(st->linear_num_key_heads);
                    const uint32_t d_k = uniform_u32(st->linear_key_head_dim);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);
                    const uint32_t d_v = uniform_u32(st->linear_value_head_dim);
                    const uint32_t vdim = uniform_u32(h_v * d_v);
                    const uint32_t c_gdn = uniform_u32(2u * h_k * d_k + vdim);
                    const uint32_t gr_qkv = uniform_u32((c_gdn + 63u) >> 6);
                    const uint32_t gr_z = uniform_u32((vdim + 63u) >> 6);
                    const uint32_t gr_tot = uniform_u32(gr_qkv + gr_z);
                    const bool z_matched = v5_quant_matches(lay->gdn_qkv_descs_va, lay->gdn_z_descs_va);
                    const uint64_t z_i8_va = z_matched ? st->x_i8_va : st->aux_x_i8_0_va;
                    const uint64_t z_sc_va = z_matched ? st->x_sc_va : st->aux_x_sc_0_va;
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t sub_id = tid >> 6;
                    const uint32_t sub_tid = tid & 63u;

                    for (uint32_t gi = cta * 4u + sub_id; gi < gr_tot; gi += mega_ctas * 4u) {
                        if (gi < gr_qkv) {
                            qwen4_v5_gemv_f16_store(st->x_i8_va, st->x_sc_va, lay->gdn_qkv_descs_va, st->gdn_qkv_va, gi, sub_tid, 0u, 0ull);
                        } else {
                            qwen4_v5_gemv_f16_store(z_i8_va, z_sc_va, lay->gdn_z_descs_va, st->gdn_z_va, gi - gr_qkv, sub_tid, 0u, 0ull);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Wave G3: optional unrots + gdn_conv_silu
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t h_k = uniform_u32(st->linear_num_key_heads);
                    const uint32_t d_k = uniform_u32(st->linear_key_head_dim);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);
                    const uint32_t d_v = uniform_u32(st->linear_value_head_dim);
                    const uint32_t vdim = uniform_u32(h_v * d_v);
                    const uint32_t c_gdn = uniform_u32(2u * h_k * d_k + vdim);
                    G_CPTR(Hix2Hi2V5Desc) dqkv = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->gdn_qkv_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dz = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->gdn_z_descs_va);
                    const bool rot_qkv = (dqkv->rot_out > 1u);
                    const bool rot_z = (dz->rot_out > 1u);
                    if (rot_qkv || rot_z) {
                        if (rot_qkv) qwen4_v5_unrot128(st->gdn_qkv_va, c_gdn, dqkv->row_off, false, global_wave, total_waves, lane);
                        if (rot_z) qwen4_v5_unrot128(st->gdn_z_va, vdim, dz->row_off, false, global_wave, total_waves, lane);
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    }

                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(st->gdn_qkv_va);
                    G_CPTR(uint16_t) cw_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_conv1d_va);
                    G_PTR(uint16_t) st_base = reinterpret_cast<G_PTR(uint16_t)>(sls->gdn_conv_state_va);
                    for (uint32_t c = cta * kMegaThreads + tid; c < c_gdn; c += g_stride) {
                        G_CPTR(uint16_t) cw = cw_base + static_cast<uint64_t>(c) * 4u;
                        G_PTR(uint16_t) cst = st_base + static_cast<uint64_t>(c) * 3u;
                        const uint16_t h0 = cst[0];
                        const uint16_t h1 = cst[1];
                        const uint16_t h2 = cst[2];
                        const uint16_t xb = qkv[c];
                        const float y = hix2_h_bits2f(cw[0]) * hix2_h_bits2f(h0) +
                                        hix2_h_bits2f(cw[1]) * hix2_h_bits2f(h1) +
                                        hix2_h_bits2f(cw[2]) * hix2_h_bits2f(h2) +
                                        hix2_h_bits2f(cw[3]) * hix2_h_bits2f(xb);
                        cst[0] = h1;
                        cst[1] = h2;
                        cst[2] = xb;
                        qkv[c] = hix2_f2h_bits(y / (1.0f + expf(-y)));
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Wave G4a: VGPR-resident gdn_recurrence (m=1, 2 tiles of 128 threads per CTA)
                {
                    Q4_PHASE_CTA_TID;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t h_k = uniform_u32(st->linear_num_key_heads);
                    const uint32_t h_v = uniform_u32(st->linear_num_value_heads);
                    const uint32_t total_tiles = uniform_u32(h_v * 8u);
                    const uint32_t half = tid >> 7;
                    const uint32_t htid = tid & 127u;
                    const uint32_t hwave = htid >> 5;
                    const uint32_t hlane = htid & 31u;
                    const uint32_t k_off = h_k * 128u;
                    const uint32_t v_off = 2u * k_off;
                    const uint32_t hv_per_hk = h_v / h_k;

                    G_CPTR(uint16_t) qkv_row = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_qkv_va);
                    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_a_va);
                    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_b_va);
                    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(lay->gdn_a_log_va);
                    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_dt_bias_va);
                    G_PTR(float) rec_base = reinterpret_cast<G_PTR(float)>(sls->gdn_rec_state_va);
                    G_PTR(float) y_raw_base = reinterpret_cast<G_PTR(float)>(st->gdn_y_raw_va);

                    for (uint32_t base = cta * 2u; base < total_tiles; base += mega_ctas * 2u) {
                        const uint32_t wid = base + half;
                        const bool active = (wid < total_tiles);
                        const uint32_t hv = active ? (wid >> 3) : 0u;
                        const uint32_t tile = active ? (wid & 7u) : 0u;
                        const uint32_t hk = hv / hv_per_hk;

                        const float qf = active ? hix2_h_bits2f(qkv_row[hk * 128u + htid]) : 0.0f;
                        const float kf = active ? hix2_h_bits2f(qkv_row[k_off + hk * 128u + htid]) : 0.0f;
                        const float inv_q = rsqrtf(block_sum_128_half(qf * qf, half, hwave, hlane, smem.gdn_rec.s_red[half]) + st->rms_eps) * st->gdn_q_scale;
                        const float inv_k = rsqrtf(block_sum_128_half(kf * kf, half, hwave, hlane, smem.gdn_rec.s_red[half]) + st->rms_eps);
                        smem.gdn_rec.s_q[half][htid] = qf * inv_q;
                        smem.gdn_rec.s_k[half][htid] = kf * inv_k;
                        __syncthreads();

                        if (active) {
                            const float neg_exp_a_log = -expf(a_log_p[hv]);
                            const float x_dt = hix2_h_bits2f(a_base[hv]) + hix2_h_bits2f(dt_bias_p[hv]);
                            const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
                            const float decay = expf(neg_exp_a_log * sp);
                            const float beta = 1.0f / (1.0f + expf(-hix2_h_bits2f(b_base[hv])));

                            const f32x4 k4 = *reinterpret_cast<const f32x4*>(&smem.gdn_rec.s_k[half][hlane * 4u]);
                            const f32x4 q4 = *reinterpret_cast<const f32x4*>(&smem.gdn_rec.s_q[half][hlane * 4u]);
                            G_CPTR(uint16_t) v_row = qkv_row + v_off + hv * 128u;
                            G_PTR(float) y_row = y_raw_base + static_cast<uint64_t>(hv) * 128u;
                            G_PTR(float) state_h = rec_base + static_cast<uint64_t>(hv) * 128u * 128u;

                            #pragma nounroll
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                const uint32_t j = tile * 16u + hwave + r * 4u;
                                G_PTR(f32x4) sp_j = reinterpret_cast<G_PTR(f32x4)>(state_h + static_cast<uint64_t>(j) * 128u) + hlane;
                                f32x4 sr = (*sp_j) * decay;
                                const float v_pred = hix2_wave_sum_f32(sr[0] * k4[0] + sr[1] * k4[1] + sr[2] * k4[2] + sr[3] * k4[3]);
                                const float delta = beta * (hix2_h_bits2f(v_row[j]) - v_pred);
                                sr += delta * k4;
                                *sp_j = sr;
                                const float yj = hix2_wave_sum_f32(sr[0] * q4[0] + sr[1] * q4[1] + sr[2] * q4[2] + sr[3] * q4[3]);
                                if (hlane == 0u) y_row[j] = yj;
                            }
                        }
                        __syncthreads();
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);

                    // Wave G4b: gdn_norm_gate
                    G_CPTR(float) y_raw_c = reinterpret_cast<G_CPTR(float)>(st->gdn_y_raw_va);
                    G_CPTR(uint16_t) z_p = reinterpret_cast<G_CPTR(uint16_t)>(st->gdn_z_va);
                    G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(lay->gdn_norm_va);
                    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(st->gdn_out_va);
                    const uint32_t gate_type = uniform_u32(st->output_gate_type);
                    const float nw = hix2_h_bits2f(nw_p[htid]);

                    for (uint32_t base = cta * 2u; base < h_v; base += mega_ctas * 2u) {
                        const uint32_t hv = base + half;
                        const bool active = (hv < h_v);
                        const uint64_t elem_off = static_cast<uint64_t>(hv) * 128u + htid;
                        const float yv = active ? y_raw_c[elem_off] : 0.0f;
                        const float inv_rms_y = rsqrtf(block_sum_128_half(yv * yv, half, hwave, hlane, smem.gdn_rec.s_red[half]) / 128.0f + st->rms_eps);
                        if (active) {
                            const float normed = (yv * inv_rms_y) * nw;
                            const float zv = hix2_h_bits2f(z_p[elem_off]);
                            const float sig_z = 1.0f / (1.0f + expf(-zv));
                            const float gate = (gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU) ? (zv * sig_z) : sig_z;
                            out_p[elem_off] = hix2_f2h_bits(normed * gate);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Wave G5: gdn_out -> sub_out
                qwen4_v5_dense_1(
                    state_va, &s_loop.step_gen,
                    st_l->gdn_out_va, lay->gdn_out_descs_va, st_l->sub_out_va, st_l->hidden_size,
                    smem.fwht.lds_fwht, smem.fwht.s_am);
            } else {
                // QSA Attention
                // Wave Q1: deduped FWHT quant(s) + idx_qk dense GEMV
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const bool k_match_q = v5_quant_matches(lay->qsa_q_descs_va, lay->qsa_k_descs_va);
                    const bool v_match_q = v5_quant_matches(lay->qsa_q_descs_va, lay->qsa_v_descs_va);
                    const bool v_match_k = (!k_match_q) && v5_quant_matches(lay->qsa_k_descs_va, lay->qsa_v_descs_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t H = uniform_u32(st->hidden_size);
                    const uint32_t idx_rows = uniform_u32((st->indexer_n_heads + 1u) * st->indexer_head_dim);
                    const uint32_t n_fwht = 1u + (k_match_q ? 0u : 1u) + ((!v_match_q && !v_match_k) ? 1u : 0u);

                    uint32_t task = 0u;
                    if (cta == 0u) {
                        qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->qsa_q_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                    }
                    ++task;
                    if (!k_match_q) {
                        if (mega_ctas > task) {
                            if (cta == task) qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->qsa_k_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                        } else if (cta == 0u) {
                            __syncthreads();
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->qsa_k_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                        }
                        ++task;
                    }
                    if (!v_match_q && !v_match_k) {
                        if (mega_ctas > task) {
                            if (cta == task) qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->qsa_v_descs_va, st->aux_x_i8_1_va, st->aux_x_sc_1_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                        } else if (cta == 0u) {
                            __syncthreads();
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->qsa_v_descs_va, st->aux_x_i8_1_va, st->aux_x_sc_1_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                        }
                    }

                    if (mega_ctas > n_fwht) {
                        if (cta >= n_fwht) {
                            const uint32_t n_v4 = uniform_u32(H >> 3);
                            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                            for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                            __syncthreads();
                            const uint32_t g_w = uniform_u32((cta - n_fwht) * kMegaWaves + wave);
                            const uint32_t g_tw = uniform_u32((mega_ctas - n_fwht) * kMegaWaves);
                            dense_gemv_f16_lds(smem.gemv.xs4, lay->qsa_idx_qk_va, st->qsa_idx_qk_va, idx_rows, H, g_w, g_tw, lane);
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    } else {
                        mega_grid_sync(state_va, &s_loop.step_gen);
                        const uint32_t n_v4 = uniform_u32(H >> 3);
                        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                        for (uint32_t p = tid; p < n_v4; p += kMegaThreads) smem.gemv.xs4[p] = x4[p];
                        __syncthreads();
                        dense_gemv_f16_lds(smem.gemv.xs4, lay->qsa_idx_qk_va, st->qsa_idx_qk_va, idx_rows, H, global_wave, total_waves, lane);
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    }
                }

                // Wave Q2: Q, K, V V5 GEMVs
                {
                    Q4_PHASE_CTA_TID;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t D = uniform_u32(st->head_dim);
                    const uint32_t q_rows = uniform_u32(h_q * 2u * D);
                    const uint32_t kv_rows = uniform_u32(h_kv * D);
                    const uint32_t gr_q = uniform_u32((q_rows + 63u) >> 6);
                    const uint32_t gr_k = uniform_u32((kv_rows + 63u) >> 6);
                    const uint32_t gr_tot = uniform_u32(gr_q + gr_k + gr_k);
                    const bool k_match_q = v5_quant_matches(lay->qsa_q_descs_va, lay->qsa_k_descs_va);
                    const bool v_match_q = v5_quant_matches(lay->qsa_q_descs_va, lay->qsa_v_descs_va);
                    const bool v_match_k = (!k_match_q) && v5_quant_matches(lay->qsa_k_descs_va, lay->qsa_v_descs_va);
                    const uint64_t k_i8_va = k_match_q ? st->x_i8_va : st->aux_x_i8_0_va;
                    const uint64_t k_sc_va = k_match_q ? st->x_sc_va : st->aux_x_sc_0_va;
                    const uint64_t v_i8_va = v_match_q ? st->x_i8_va : (v_match_k ? st->aux_x_i8_0_va : st->aux_x_i8_1_va);
                    const uint64_t v_sc_va = v_match_q ? st->x_sc_va : (v_match_k ? st->aux_x_sc_0_va : st->aux_x_sc_1_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t sub_id = tid >> 6;
                    const uint32_t sub_tid = tid & 63u;

                    for (uint32_t gi = cta * 4u + sub_id; gi < gr_tot; gi += mega_ctas * 4u) {
                        if (gi < gr_q) {
                            qwen4_v5_gemv_f16_store(st->x_i8_va, st->x_sc_va, lay->qsa_q_descs_va, st->qsa_q_gate_va, gi, sub_tid, 0u, 0ull);
                        } else if (gi < gr_q + gr_k) {
                            qwen4_v5_gemv_f16_store(k_i8_va, k_sc_va, lay->qsa_k_descs_va, st->qsa_k_va, gi - gr_q, sub_tid, 0u, 0ull);
                        } else {
                            qwen4_v5_gemv_f16_store(v_i8_va, v_sc_va, lay->qsa_v_descs_va, st->qsa_v_va, gi - gr_q - gr_k, sub_tid, 0u, 0ull);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Wave Q3a: optional Q/K/V unrot + qsa_idx_prep
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t D = uniform_u32(st->head_dim);
                    G_CPTR(Hix2Hi2V5Desc) dq = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_q_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dk = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_k_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dv = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->qsa_v_descs_va);
                    if (dq->rot_out > 1u) qwen4_v5_unrot128(st->qsa_q_gate_va, h_q * 2u * D, dq->row_off, false, global_wave, total_waves, lane);
                    if (dk->rot_out > 1u) qwen4_v5_unrot128(st->qsa_k_va, h_kv * D, dk->row_off, false, global_wave, total_waves, lane);
                    if (dv->rot_out > 1u) qwen4_v5_unrot128(st->qsa_v_va, h_kv * D, dv->row_off, false, global_wave, total_waves, lane);

                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t i_h = uniform_u32(st->indexer_n_heads);
                    const uint32_t R = uniform_u32(st->indexer_compress_ratio);
                    const uint32_t pos = uniform_u32(s_loop.pos);
                    const uint32_t rot_dim = uniform_u32(st->rotary_dim);
                    const float rope_theta = st->rope_theta;
                    const float eps = st->rms_eps;
                    const uint32_t half = tid >> 7;
                    const uint32_t htid = tid & 127u;
                    const uint32_t hwave = htid >> 5;
                    const uint32_t hlane = htid & 31u;
                    const bool do_k = ((pos % R) == (R - 1u));
                    const uint32_t n_idx = uniform_u32(i_h + 1u);

                    for (uint32_t base = cta * 2u; base < n_idx; base += mega_ctas * 2u) {
                        const uint32_t by = base + half;
                        const bool active = (by < n_idx);
                        const bool is_k = (by == i_h);
                        const bool work_on = active && (!is_k || do_k);
                        float xv = 0.0f;
                        uint16_t nw_b = 0u;
                        if (work_on) {
                            if (!is_k) {
                                xv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va)[static_cast<uint64_t>(by) * 128u + htid]);
                                nw_b = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_idx_q_ln_va)[htid];
                            } else {
                                const uint32_t blk_start_pos = (pos / R) * R;
                                G_CPTR(uint16_t) qk_k = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(i_h) * 128u;
                                G_CPTR(uint16_t) ring_base = reinterpret_cast<G_CPTR(uint16_t)>(sls->qsa_idx_k_ring_va);
                                float mean_v = 0.0f;
                                for (uint32_t u = 0u; u < R; ++u) {
                                    const uint32_t pu = blk_start_pos + u;
                                    const uint16_t raw_b = (pu >= pos) ? qk_k[htid] : ring_base[static_cast<uint64_t>(u) * 128u + htid];
                                    mean_v += hix2_h_bits2f(raw_b);
                                }
                                xv = hix2_round_f16_f(mean_v / static_cast<float>(R));
                                nw_b = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_idx_k_ln_va)[htid];
                            }
                        }
                        const float inv_rms = rsqrtf(block_sum_128_half(xv * xv, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 128.0f + eps);
                        if (work_on) {
                            smem.qsa_prep.s_x[half][htid] = hix2_round_f16_f((xv * inv_rms) * (1.0f + hix2_h_bits2f(nw_b)));
                        }
                        __syncthreads();
                        if (work_on) {
                            float r0 = 0.0f, r1_unused = 0.0f;
                            const uint32_t rope_pos = is_k ? ((pos / R) * R) : pos;
                            apply_partial_neox_rope_128(smem.qsa_prep.s_x[half], 128u, htid, rope_pos, rot_dim, rope_theta, r0, r1_unused);
                            if (!is_k) {
                                reinterpret_cast<G_PTR(uint16_t)>(st->qsa_idx_q_va)[static_cast<uint64_t>(by) * 128u + htid] = hix2_f2h_bits(r0);
                            } else {
                                const uint32_t blk = pos / R;
                                reinterpret_cast<G_PTR(uint16_t)>(sls->qsa_idx_k_comp_va)[static_cast<uint64_t>(blk) * 128u + htid] = hix2_f2h_bits(r0);
                            }
                        }
                        __syncthreads();
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Wave Q3b: qsa_idx_ring_commit + qsa_prep + optional qsa_idx_topk
                {
                    Q4_PHASE_CTA_TID;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t pos = uniform_u32(s_loop.pos);
                    const uint32_t R = uniform_u32(st->indexer_compress_ratio);
                    const uint32_t i_h = uniform_u32(st->indexer_n_heads);
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t rot_dim = uniform_u32(st->rotary_dim);
                    const uint32_t blk_sz = uniform_u32(st->block_size);
                    const float rope_theta = st->rope_theta;
                    const float eps = st->rms_eps;
                    const bool do_sparse = (uniform_u32(s_loop.use_sparse) != 0u);

                    auto run_ring_commit = [&]() {
                        if (tid < 128u) {
                            const uint32_t pos_end = pos + 1u;
                            const uint32_t tail_start = (pos_end / R) * R;
                            if (pos >= tail_start && pos < pos_end) {
                                G_CPTR(uint16_t) qk_k = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_idx_qk_va) + static_cast<uint64_t>(i_h) * 128u;
                                G_PTR(uint16_t) ring_base = reinterpret_cast<G_PTR(uint16_t)>(sls->qsa_idx_k_ring_va);
                                ring_base[static_cast<uint64_t>(pos % R) * 128u + tid] = qk_k[tid];
                            }
                        }
                    };

                    auto run_qsa_prep = [&](uint32_t c_off, uint32_t c_stride) {
                        const uint32_t half = tid >> 7;
                        const uint32_t htid = tid & 127u;
                        const uint32_t hwave = htid >> 5;
                        const uint32_t hlane = htid & 31u;
                        const uint32_t n_heads_tot = uniform_u32(h_q + h_kv);
                        const uint64_t pool_stride = static_cast<uint64_t>(h_kv) * blk_sz * 256u;

                        for (uint32_t base = c_off * 2u; base < n_heads_tot; base += c_stride * 2u) {
                            const uint32_t by = base + half;
                            const bool active = (by < n_heads_tot);
                            const bool is_q = (by < h_q);
                            float x0 = 0.0f, x1 = 0.0f;
                            uint16_t nw0 = 0u, nw1 = 0u;
                            if (active) {
                                if (is_q) {
                                    const uint32_t h = by;
                                    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_q_gate_va) + static_cast<uint64_t>(h) * 512u;
                                    G_CPTR(uint16_t) g_ptr = q_ptr + 256u;
                                    G_PTR(uint16_t) g_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_gate_va) + static_cast<uint64_t>(h) * 256u;
                                    g_out[htid] = g_ptr[htid];
                                    g_out[htid + 128u] = g_ptr[htid + 128u];
                                    x0 = hix2_h_bits2f(q_ptr[htid]);
                                    x1 = hix2_h_bits2f(q_ptr[htid + 128u]);
                                    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_q_norm_va);
                                    nw0 = nw[htid];
                                    nw1 = nw[htid + 128u];
                                } else {
                                    const uint32_t kh = by - h_q;
                                    G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_k_va) + static_cast<uint64_t>(kh) * 256u;
                                    x0 = hix2_h_bits2f(k_ptr[htid]);
                                    x1 = hix2_h_bits2f(k_ptr[htid + 128u]);
                                    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_k_norm_va);
                                    nw0 = nw[htid];
                                    nw1 = nw[htid + 128u];
                                }
                            }
                            const float inv_rms = rsqrtf(block_sum_128_half(x0 * x0 + x1 * x1, half, hwave, hlane, smem.qsa_prep.s_red[half]) / 256.0f + eps);
                            if (active) {
                                smem.qsa_prep.s_x[half][htid] = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw0)));
                                smem.qsa_prep.s_x[half][htid + 128u] = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw1)));
                            }
                            __syncthreads();
                            if (active) {
                                float r0 = 0.0f, r1 = 0.0f;
                                apply_partial_neox_rope_128(smem.qsa_prep.s_x[half], 256u, htid, pos, rot_dim, rope_theta, r0, r1);
                                if (is_q) {
                                    const uint32_t h = by;
                                    G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(st->qsa_q_va) + static_cast<uint64_t>(h) * 256u;
                                    q_out[htid] = hix2_f2h_bits(r0);
                                    q_out[htid + 128u] = hix2_f2h_bits(r1);
                                } else {
                                    const uint32_t kh = by - h_q;
                                    G_CPTR(uint16_t) v_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->qsa_v_va) + static_cast<uint64_t>(kh) * 256u;
                                    const uint32_t blk = reinterpret_cast<G_CPTR(uint32_t)>(sls->qsa_block_table_va)[pos / blk_sz];
                                    const uint32_t slot = pos % blk_sz;
                                    const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                                                             (static_cast<uint64_t>(kh) * blk_sz + slot) * 256u;
                                    G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(lay->qsa_kv_pool_va) + dst_off;
                                    G_PTR(uint16_t) v_dst = k_dst + pool_stride;
                                    k_dst[htid] = hix2_f2h_bits(r0);
                                    k_dst[htid + 128u] = hix2_f2h_bits(r1);
                                    v_dst[htid] = v_ptr[htid];
                                    v_dst[htid + 128u] = v_ptr[htid + 128u];
                                }
                            }
                            __syncthreads();
                        }
                    };

                    const uint32_t n_vis = (pos + 1u) / R;
                    if (do_sparse && n_vis > st->max_sel_blocks && i_h <= 4u && mega_ctas > 1u) {
                        const uint32_t total_q4 = i_h * 16u;
                        G_CPTR(uint4) q4_src = reinterpret_cast<G_CPTR(uint4)>(st->qsa_idx_q_va);
                        for (uint32_t idx = tid; idx < total_q4; idx += kMegaThreads) {
                            smem.topk.s_q[idx] = q4_src[idx];
                        }
                        __syncthreads();

                        const uint32_t sub = tid >> 4;
                        const uint32_t slane = tid & 15u;
                        G_CPTR(uint16_t) k_comp = reinterpret_cast<G_CPTR(uint16_t)>(sls->qsa_idx_k_comp_va);
                        G_PTR(uint32_t) scores_u32 = reinterpret_cast<G_PTR(uint32_t)>(st->qsa_scores_va);
                        for (uint32_t b = cta * 16u + sub; b < n_vis; b += mega_ctas * 16u) {
                            const uint4 kv = reinterpret_cast<G_CPTR(uint4)>(k_comp + static_cast<uint64_t>(b) * 128u)[slane];
                            float sum_relu = 0.0f;
                            for (uint32_t h = 0u; h < i_h; ++h) {
                                const uint4 qv = smem.topk.s_q[h * 16u + slane];
                                float dot = hix2_dot2_u32(qv.x, kv.x, 0.0f);
                                dot = hix2_dot2_u32(qv.y, kv.y, dot);
                                dot = hix2_dot2_u32(qv.z, kv.z, dot);
                                dot = hix2_dot2_u32(qv.w, kv.w, dot);
                                dot += hix2_shfl_xor_f32<8>(dot);
                                dot += hix2_shfl_xor_f32<4>(dot);
                                dot += hix2_shfl_xor_f32<2>(dot);
                                dot += hix2_shfl_xor_f32<1>(dot);
                                if (dot > 0.0f) sum_relu += dot;
                            }
                            if (slane == 0u) {
                                scores_u32[b] = nonneg_f32_to_u32(sum_relu * st->qsa_idx_scale);
                            }
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);

                        if (cta == 0u) {
                            qwen4_qsa_idx_topk_select_cta0(
                                st->qsa_scores_va, st->qsa_sel_blocks_va, st->qsa_sel_counts_va,
                                n_vis, st->max_sel_blocks,
                                smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                        } else {
                            if (cta == 1u) run_ring_commit();
                            run_qsa_prep(cta - 1u, mega_ctas - 1u);
                        }
                    } else if (do_sparse && mega_ctas > 1u) {
                        if (cta == 0u) {
                            qwen4_qsa_idx_topk_cta0(
                                st->qsa_idx_q_va, sls->qsa_idx_k_comp_va, st->qsa_scores_va,
                                st->qsa_sel_blocks_va, st->qsa_sel_counts_va,
                                pos, i_h, R, st->max_sel_blocks, st->qsa_idx_scale,
                                smem.topk.s_q, smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                        } else {
                            if (cta == 1u) run_ring_commit();
                            run_qsa_prep(cta - 1u, mega_ctas - 1u);
                        }
                    } else {
                        if (cta == 0u) run_ring_commit();
                        run_qsa_prep(cta, mega_ctas);
                        if (do_sparse && cta == 0u) {
                            __syncthreads();
                            qwen4_qsa_idx_topk_cta0(
                                st->qsa_idx_q_va, sls->qsa_idx_k_comp_va, st->qsa_scores_va,
                                st->qsa_sel_blocks_va, st->qsa_sel_counts_va,
                                pos, i_h, R, st->max_sel_blocks, st->qsa_idx_scale,
                                smem.topk.s_q, smem.topk.s_hist, &smem.topk.s_prefix_ok, &smem.topk.s_thresh, &smem.topk.s_gt_count);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Wave Q4: QSA Attention (Wave32 barrier-free per Q head, split-KV when span >= 128)
                {
                    Q4_PHASE_WAVES;
                    G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                    const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                    const uint32_t pos = uniform_u32(s_loop.pos);
                    const uint32_t seq_len_total = pos + 1u;
                    const uint32_t use_sparse = uniform_u32(s_loop.use_sparse);
                    const uint32_t h_q = uniform_u32(st->num_attention_heads);
                    const uint32_t h_kv = uniform_u32(st->num_key_value_heads);
                    const uint32_t blk_sz = uniform_u32(st->block_size);
                    const uint32_t R = uniform_u32(st->indexer_compress_ratio);
                    const float attn_scale = st->qsa_attn_scale;
                    const uint32_t gqa_ratio = h_q / h_kv;
                    const uint64_t pool_stride = static_cast<uint64_t>(h_kv) * blk_sz * 256u;
                    const bool blk16 = (blk_sz == 16u);

                    G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(sls->qsa_block_table_va);
                    G_CPTR(uint16_t) kv_pool = reinterpret_cast<G_CPTR(uint16_t)>(lay->qsa_kv_pool_va);
                    G_CPTR(uint32_t) sb = reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_blocks_va);

                    const uint32_t span = (use_sparse != 0u) ? ((seq_len_total < st->indexer_budget) ? seq_len_total : st->indexer_budget) : seq_len_total;
                    const uint32_t n_sel = (use_sparse != 0u) ? uniform_u32(reinterpret_cast<G_CPTR(uint32_t)>(st->qsa_sel_counts_va)[0]) : 0u;
                    const uint32_t sel_items = n_sel * R;
                    const uint32_t tail_start = ((pos + 1u) / R) * R;
                    const uint32_t tail_len = (seq_len_total > tail_start) ? (seq_len_total - tail_start) : 0u;
                    const uint32_t total_items = (use_sparse != 0u) ? (sel_items + tail_len) : seq_len_total;

                    auto attend_pos_w32 = [&](uint32_t kp, uint32_t kh, uint4 q4, float& m_i, float& l_i, float (&acc)[8]) {
                        const uint32_t pb = blk_tbl[blk16 ? (kp >> 4) : (kp / blk_sz)];
                        const uint32_t ps = blk16 ? (kp & 15u) : (kp % blk_sz);
                        const uint64_t kv_off = static_cast<uint64_t>(pb) * 2u * pool_stride +
                                                (static_cast<uint64_t>(kh) * blk_sz + ps) * 256u;
                        G_CPTR(uint16_t) k_src = kv_pool + kv_off;
                        G_CPTR(uint16_t) v_src = k_src + pool_stride;
                        const uint4 k4 = reinterpret_cast<G_CPTR(uint4)>(k_src)[lane];
                        float dot = hix2_dot2_u32(q4.x, k4.x, 0.0f);
                        dot = hix2_dot2_u32(q4.y, k4.y, dot);
                        dot = hix2_dot2_u32(q4.z, k4.z, dot);
                        dot = hix2_dot2_u32(q4.w, k4.w, dot);
                        const float score = hix2_wave_sum_f32(dot) * attn_scale;
                        const uint4 v4 = reinterpret_cast<G_CPTR(uint4)>(v_src)[lane];
                        const uint32_t vw[4] = { v4.x, v4.y, v4.z, v4.w };
                        const float new_m = fmaxf(m_i, score);
                        const float alpha = expf(m_i - new_m);
                        const float w = expf(score - new_m);
                        #pragma unroll
                        for (int p_i = 0; p_i < 4; ++p_i) {
                            float v0, v1;
                            hix2_unpack_h2_word(vw[p_i], v0, v1);
                            acc[2 * p_i + 0] = acc[2 * p_i + 0] * alpha + w * v0;
                            acc[2 * p_i + 1] = acc[2 * p_i + 1] * alpha + w * v1;
                        }
                        l_i = l_i * alpha + w;
                        m_i = new_m;
                    };

                    if (span >= 128u) {
                        const uint32_t n_splits = (span / 64u < 2u) ? 2u : ((span / 64u > 8u) ? 8u : (span / 64u));
                        const uint32_t total_work = uniform_u32(h_q * n_splits);
                        const uint32_t chunk = (total_items + n_splits - 1u) / n_splits;

                        for (uint32_t wid = global_wave; wid < total_work; wid += total_waves) {
                            // Group GQA heads of the same KV head on adjacent waves within a CTA.
                            const uint32_t sp = wid / h_q;
                            const uint32_t h = wid - sp * h_q;
                            const uint32_t kh = h / gqa_ratio;
                            const uint32_t start = sp * chunk;
                            const uint32_t end = (start + chunk < total_items) ? (start + chunk) : total_items;

                            const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_q_va + static_cast<uint64_t>(h) * 512u)[lane];
                            float m_i = -1.0e30f;
                            float l_i = 0.0f;
                            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                            for (uint32_t idx = start; idx < end; ++idx) {
                                uint32_t kp;
                                if (use_sparse == 0u) {
                                    kp = idx;
                                } else if (idx < sel_items) {
                                    const uint32_t si = idx / R;
                                    const uint32_t u = idx - si * R;
                                    kp = sb[si] * R + u;
                                    if (kp > pos || kp >= seq_len_total) continue;
                                } else {
                                    kp = tail_start + (idx - sel_items);
                                }
                                attend_pos_w32(kp, kh, q4, m_i, l_i, acc);
                            }

                            const uint64_t hs_idx = static_cast<uint64_t>(h) * n_splits + sp;
                            if (lane == 0u) {
                                G_PTR(float) ml = reinterpret_cast<G_PTR(float)>(st->qsa_split_ml_va) + hs_idx * 2u;
                                ml[0] = m_i;
                                ml[1] = l_i;
                            }
                            G_PTR(f32x4) pacc4 = reinterpret_cast<G_PTR(f32x4)>(st->qsa_split_acc_va + (hs_idx * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
                            pacc4[0] = f32x4{acc[0], acc[1], acc[2], acc[3]};
                            pacc4[1] = f32x4{acc[4], acc[5], acc[6], acc[7]};
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);

                        // Reduce splits across h_q (1 Wave32 per head)
                        for (uint32_t h = global_wave; h < h_q; h += total_waves) {
                            const uint64_t base_hs = static_cast<uint64_t>(h) * n_splits;
                            G_CPTR(float) ml_base = reinterpret_cast<G_CPTR(float)>(st->qsa_split_ml_va) + base_hs * 2u;

                            float g_m = -1.0e30f;
                            for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                                const float m_s = ml_base[sp * 2u];
                                const float l_s = ml_base[sp * 2u + 1u];
                                if (l_s > 0.0f && m_s > g_m) g_m = m_s;
                            }
                            float tot_l = 0.0f;
                            float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                            for (uint32_t sp = 0u; sp < n_splits; ++sp) {
                                const float m_s = ml_base[sp * 2u];
                                const float l_s = ml_base[sp * 2u + 1u];
                                if (l_s > 0.0f) {
                                    const float w = expf(m_s - g_m);
                                    tot_l += w * l_s;
                                    G_CPTR(f32x4) pa4 = reinterpret_cast<G_CPTR(f32x4)>(
                                        st->qsa_split_acc_va + ((base_hs + sp) * 256u + static_cast<uint64_t>(lane) * 8u) * 4ull);
                                    const f32x4 v0 = pa4[0];
                                    const f32x4 v1 = pa4[1];
                                    a[0] += w * v0[0]; a[1] += w * v0[1]; a[2] += w * v0[2]; a[3] += w * v0[3];
                                    a[4] += w * v1[0]; a[5] += w * v1[1]; a[6] += w * v1[2]; a[7] += w * v1[3];
                                }
                            }
                            const float inv_l = (tot_l > 0.0f) ? __builtin_amdgcn_rcpf(tot_l) : 0.0f;
                            const uint64_t q_off = static_cast<uint64_t>(h) * 512ull;
                            const uint4 g4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_gate_va + q_off)[lane];
                            const uint32_t gw[4] = { g4.x, g4.y, g4.z, g4.w };
                            uint32_t ow[4];
                            #pragma unroll
                            for (int p_i = 0; p_i < 4; ++p_i) {
                                float g0, g1;
                                hix2_unpack_h2_word(gw[p_i], g0, g1);
                                const float sig0 = __builtin_amdgcn_rcpf(1.0f + expf(-g0));
                                const float sig1 = __builtin_amdgcn_rcpf(1.0f + expf(-g1));
                                ow[p_i] = hix2_pack_h2_bits((a[2 * p_i + 0] * inv_l) * sig0, (a[2 * p_i + 1] * inv_l) * sig1);
                            }
                            reinterpret_cast<G_PTR(uint4)>(st->qsa_attn_out_va + q_off)[lane] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                        }
                    } else {
                        for (uint32_t h = global_wave; h < h_q; h += total_waves) {
                            const uint32_t kh = h / gqa_ratio;
                            const uint64_t q_off = static_cast<uint64_t>(h) * 512ull;
                            const uint4 q4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_q_va + q_off)[lane];
                            float m_i = -1.0e30f;
                            float l_i = 0.0f;
                            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                            for (uint32_t idx = 0u; idx < total_items; ++idx) {
                                uint32_t kp;
                                if (use_sparse == 0u) {
                                    kp = idx;
                                } else if (idx < sel_items) {
                                    const uint32_t si = idx / R;
                                    const uint32_t u = idx - si * R;
                                    kp = sb[si] * R + u;
                                    if (kp > pos || kp >= seq_len_total) continue;
                                } else {
                                    kp = tail_start + (idx - sel_items);
                                }
                                attend_pos_w32(kp, kh, q4, m_i, l_i, acc);
                            }

                            const float inv_l = (l_i > 0.0f) ? __builtin_amdgcn_rcpf(l_i) : 0.0f;
                            const uint4 g4 = reinterpret_cast<G_CPTR(uint4)>(st->qsa_gate_va + q_off)[lane];
                            const uint32_t gw[4] = { g4.x, g4.y, g4.z, g4.w };
                            uint32_t ow[4];
                            #pragma unroll
                            for (int p_i = 0; p_i < 4; ++p_i) {
                                float g0, g1;
                                hix2_unpack_h2_word(gw[p_i], g0, g1);
                                const float sig0 = __builtin_amdgcn_rcpf(1.0f + expf(-g0));
                                const float sig1 = __builtin_amdgcn_rcpf(1.0f + expf(-g1));
                                ow[p_i] = hix2_pack_h2_bits((acc[2 * p_i + 0] * inv_l) * sig0, (acc[2 * p_i + 1] * inv_l) * sig1);
                            }
                            reinterpret_cast<G_PTR(uint4)>(st->qsa_attn_out_va + q_off)[lane] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Wave Q5: qsa_attn_out -> sub_out
                qwen4_v5_dense_1(
                    state_va, &s_loop.step_gen,
                    st_l->qsa_attn_out_va, lay->qsa_o_descs_va, st_l->sub_out_va, st_l->hidden_size,
                    smem.fwht.lds_fwht, smem.fwht.s_am);
            }

            // 2d. Attention HC combine fused with mlp_hc_norm: s_io += alpha * sub_out, s_hat = rms_norm(s_io) * (1 + mlp_hc_norm)
            {
                Q4_PHASE_CTA_TID;
                G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                const uint32_t H = uniform_u32(st->hidden_size);
                const uint32_t HC = uniform_u32(st->hc_count);
                const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                const float inv_hc = st->inv_hc;
                const float eps = st->rms_eps;
                G_CPTR(uint16_t) inj = reinterpret_cast<G_CPTR(uint16_t)>(st->hc_inj_va);
                G_CPTR(uint16_t) sub = reinterpret_cast<G_CPTR(uint16_t)>(st->sub_out_va);
                G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                G_CPTR(uint16_t) nw_base = reinterpret_cast<G_CPTR(uint16_t)>(lay->mlp_hc_norm_va);
                G_PTR(uint16_t) s_hat_base = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va);
                for (uint32_t c = cta; c < HC; c += mega_ctas) {
                    const float alpha = 2.0f / (1.0f + expf(-(hix2_h_bits2f(inj[c]) * inv_hc)));
                    const uint64_t off = static_cast<uint64_t>(c) * H;
                    G_PTR(uint16_t) sc = s_io + off;
                    G_CPTR(uint16_t) nw = nw_base + off;
                    G_PTR(uint16_t) s_hat = s_hat_base + off;
                    float sq = 0.0f;
                    for (uint32_t i = tid; i < H; i += 256u) {
                        const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(sc[i]) + alpha * hix2_h_bits2f(sub[i]));
                        sc[i] = vb;
                        const float v = hix2_h_bits2f(vb);
                        sq += v * v;
                    }
                    const float inv_rms = rsqrtf(block_sum_256(sq, smem.red) / static_cast<float>(H) + eps);
                    for (uint32_t i = tid; i < H; i += 256u) {
                        const float v = hix2_h_bits2f(sc[i]);
                        s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // 2e. MoE mHC input (norm skipped: already fused into 2d) -> blk_in_va & hc_inj_va
            qwen4_hc_sublayer_in(
                state_va, &s_loop.step_gen,
                lay->mlp_hc_norm_va, lay->mlp_hc_down_va, lay->mlp_hc_up_va, lay->mlp_hc_inj_va,
                st_l->blk_in_va, smem.hc.lds_red, smem.hc.s_u16, true);

            // 2f. MoE: router_topk8 + overlapped shared + routed V5 + moe_hc_combine
            {
                Q4_PHASE_WAVES;
                G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
                const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
                const uint32_t H = uniform_u32(st->hidden_size);
                const uint32_t top_k = uniform_u32(st->top_k);
                const uint32_t n_exp = uniform_u32(st->n_routed_experts);
                const uint32_t inter = uniform_u32(st->intermediate_size);
                const uint32_t sh_inter = uniform_u32(st->shared_expert_intermediate_size);
                const uint32_t HC = uniform_u32(st->hc_count);
                const bool pair_q = (uniform_u32(lay->w13_needs_pair_quant) != 0u);
                const bool sh_up_matched = v5_quant_matches(lay->moe_sh_gate_descs_va, lay->moe_sh_up_descs_va);

                // Phase M1: distributed router_topk8 + sh_gate FWHT + optional sh_up FWHT + optional non-pair w13 FWHT
                {
                    const uint32_t n_fwht = 1u + (sh_up_matched ? 0u : 1u) + (pair_q ? 0u : 1u);
                    if (mega_ctas > n_fwht && (n_exp * 4u) <= (top_k * H * 2u)) {
                        if (cta == 0u) {
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_sh_gate_descs_va, st->sh_x_i8_va, st->sh_x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                        } else if (cta == 1u && !sh_up_matched) {
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_sh_up_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                        } else if (cta == (sh_up_matched ? 1u : 2u) && !pair_q) {
                            qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_w13_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                        } else {
                            const uint32_t rw = uniform_u32((cta - n_fwht) * kMegaWaves + wave);
                            const uint32_t rtw = uniform_u32((mega_ctas - n_fwht) * kMegaWaves);
                            const uint32_t h_words = H >> 1;
                            const bool can_v4 = ((H & 7u) == 0u) && (((st->blk_in_va | lay->moe_gate_va) & 15ull) == 0ull);
                            const uint32_t h_v4 = H >> 3;
                            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(st->blk_in_va);
                            G_CPTR(uint32_t) x32 = reinterpret_cast<G_CPTR(uint32_t)>(st->blk_in_va);
                            G_PTR(float) log_p = reinterpret_cast<G_PTR(float)>(st->r_out_va);
                            for (uint32_t e = rw; e < n_exp; e += rtw) {
                                float acc = 0.0f;
                                if (can_v4) {
                                    G_CPTR(uint4) gw4 = reinterpret_cast<G_CPTR(uint4)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * h_v4;
                                    for (uint32_t v = lane; v < h_v4; v += 32u) {
                                        const uint4 xq = x4[v];
                                        const uint4 gq = gw4[v];
                                        acc = hix2_dot2_u32(xq.x, gq.x, acc);
                                        acc = hix2_dot2_u32(xq.y, gq.y, acc);
                                        acc = hix2_dot2_u32(xq.z, gq.z, acc);
                                        acc = hix2_dot2_u32(xq.w, gq.w, acc);
                                    }
                                } else {
                                    G_CPTR(uint32_t) gw32 = reinterpret_cast<G_CPTR(uint32_t)>(lay->moe_gate_va) + static_cast<uint64_t>(e) * h_words;
                                    for (uint32_t w_i = lane; w_i < h_words; w_i += 32u) {
                                        acc = hix2_dot2_u32(x32[w_i], gw32[w_i], acc);
                                    }
                                }
                                acc = hix2_wave_sum_f32(acc);
                                if (lane == 0u) log_p[e] = acc;
                            }
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);

                        if (cta == 0u && wave == 0u) {
                            G_CPTR(float) log_p = reinterpret_cast<G_CPTR(float)>(st->r_out_va);
                            const uint32_t n_chunks = (n_exp + 31u) >> 5;
                            for (uint32_t j = 0u; j < n_chunks; ++j) {
                                const uint32_t e = j * 32u + lane;
                                if (e < n_exp) smem.router.s_logits[e] = log_p[e];
                            }
                            qwen4_router_select_wave0(
                                st->router_ids_va, st->router_wts_va, n_exp, top_k, st->norm_topk_prob, lane, smem.router.s_logits);
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    } else {
                        const uint32_t n_m1_tasks = n_fwht + 1u;
                        for (uint32_t tk = cta; tk < n_m1_tasks; tk += mega_ctas) {
                            if (tk == 0u) {
                                qwen4_router_topk8_cta0(
                                    st->blk_in_va, lay->moe_gate_va, st->router_ids_va, st->router_wts_va,
                                    H, n_exp, top_k, st->norm_topk_prob, smem.router.sx_u32, smem.router.s_logits);
                            } else if (tk == 1u) {
                                qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_sh_gate_descs_va, st->sh_x_i8_va, st->sh_x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                            } else if (tk == 2u && !sh_up_matched) {
                                qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_sh_up_descs_va, st->aux_x_i8_0_va, st->aux_x_sc_0_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                            } else {
                                qwen4_v5_fwht_quant_desc(st->blk_in_va, lay->moe_w13_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am);
                            }
                            if (tk + mega_ctas < n_m1_tasks) __syncthreads();
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    }
                }

                // Phase M1b: pair-quant w13 if needed
                if (pair_q) {
                    for (uint32_t pid = cta; pid < top_k; pid += mega_ctas) {
                        qwen4_v5_fwht_quant_row(
                            st->blk_in_va, 0ull, lay->moe_w13_descs_va, st->router_ids_va,
                            st->x_i8_va, st->x_sc_va, pid, top_k, n_exp, H, 128u, HIX2_ACT_SWIGLU_NONE, 0u,
                            smem.fwht.lds_fwht, smem.fwht.s_am);
                        if (pid + mega_ctas < top_k) __syncthreads();
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Phase M2: w13 GEMV (top_k * gr13) + sh_gate GEMV (gr_sh) + sh_up GEMV (gr_sh)
                {
                    const uint32_t sub_id = tid >> 6;
                    const uint32_t sub_tid = tid & 63u;
                    const uint32_t gr13 = uniform_u32((2u * inter + 63u) >> 6);
                    const uint32_t gr_sh = uniform_u32((sh_inter + 63u) >> 6);
                    const uint32_t tot_r13 = uniform_u32(top_k * gr13);
                    const uint32_t tot_m2 = uniform_u32(tot_r13 + 2u * gr_sh);
                    const uint32_t w13_x_src_div = pair_q ? 1u : top_k;
                    const uint64_t sh_up_i8_va = sh_up_matched ? st->sh_x_i8_va : st->aux_x_i8_0_va;
                    const uint64_t sh_up_sc_va = sh_up_matched ? st->sh_x_sc_va : st->aux_x_sc_0_va;
                    const uint64_t sh_up_out_va = st->sh_gu_va + static_cast<uint64_t>(sh_inter) * 2ull;
                    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va);
                    G_CPTR(Hix2Hi2V5Desc) w13_descs = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w13_descs_va);

                    for (uint32_t gi = cta * 4u + sub_id; gi < tot_m2; gi += mega_ctas * 4u) {
                        if (gi < tot_r13) {
                            const uint32_t pid = gi / gr13;
                            const uint32_t g = gi - pid * gr13;
                            const uint32_t eid = rids[pid] % n_exp;
                            const uint32_t m_base = (w13_x_src_div > 1u) ? (pid / w13_x_src_div) : pid;
                            qwen4_v5_gemv_f16_store(
                                st->x_i8_va, st->x_sc_va,
                                reinterpret_cast<uint64_t>(&w13_descs[eid]),
                                st->gu_va, g, sub_tid, m_base, static_cast<uint64_t>(pid) * (2u * inter));
                        } else if (gi < tot_r13 + gr_sh) {
                            qwen4_v5_gemv_f16_store(
                                st->sh_x_i8_va, st->sh_x_sc_va, lay->moe_sh_gate_descs_va,
                                st->sh_gu_va, gi - tot_r13, sub_tid, 0u, 0ull);
                        } else {
                            qwen4_v5_gemv_f16_store(
                                sh_up_i8_va, sh_up_sc_va, lay->moe_sh_up_descs_va,
                                sh_up_out_va, gi - tot_r13 - gr_sh, sub_tid, 0u, 0ull);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Phase M3: optional unrot for w13 / sh_gate / sh_up
                {
                    G_CPTR(Hix2Hi2V5Desc) dw13 = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w13_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshg = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_gate_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshu = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_up_descs_va);
                    if (dw13->rot_out > 1u || dshg->rot_out > 1u || dshu->rot_out > 1u) {
                        if (dw13->rot_out > 1u) {
                            const uint32_t tiles_p = (2u * inter) >> 7;
                            const uint32_t tot_t = top_k * tiles_p;
                            for (uint32_t wt = global_wave; wt < tot_t; wt += total_waves) {
                                const uint32_t p = wt / tiles_p;
                                const uint32_t t = wt - p * tiles_p;
                                const uint32_t tile_col = t * 128u + lane * 4u;
                                const uint64_t off = static_cast<uint64_t>(p) * (2u * inter) + tile_col;
                                const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(st->gu_va) + off);
                                const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
                                float a[4];
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
                                hix2_fwht128_wave32_regs(a, lane);
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) a[i] *= hix2_rademacher_sign(HIX2_SEED_ROW, dw13->row_off + tile_col + static_cast<uint32_t>(i));
                                *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(st->gu_va) + off) =
                                    make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
                            }
                        }
                        if (dshg->rot_out > 1u) qwen4_v5_unrot128(st->sh_gu_va, sh_inter, dshg->row_off, false, global_wave, total_waves, lane);
                        if (dshu->rot_out > 1u) qwen4_v5_unrot128(st->sh_gu_va + static_cast<uint64_t>(sh_inter) * 2ull, sh_inter, dshu->row_off, false, global_wave, total_waves, lane);
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    }
                }

                // Phase M4: w2 FWHT (top_k rows, PLAIN SwiGLU) + sh_down FWHT (1 row, PLAIN SwiGLU)
                {
                    G_CPTR(Hix2Hi2V5Desc) dshd = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_down_descs_va);
                    const uint32_t tot_m4 = top_k + 1u;
                    for (uint32_t tk = cta; tk < tot_m4; tk += mega_ctas) {
                        if (tk < top_k) {
                            qwen4_v5_fwht_quant_row(
                                st->gu_va, 0ull, lay->moe_w2_descs_va, st->router_ids_va,
                                st->x_i8_va, st->x_sc_va, tk, 1u, n_exp, inter, 128u, HIX2_ACT_SWIGLU_PLAIN, 0u,
                                smem.fwht.lds_fwht, smem.fwht.s_am);
                        } else {
                            qwen4_v5_fwht_quant_row(
                                st->sh_gu_va, dshd->inv_col_scale_va, 0ull, 0ull,
                                st->sh_x_i8_va, st->sh_x_sc_va, 0u, 1u, 1u, sh_inter,
                                static_cast<uint32_t>(dshd->rot_in), HIX2_ACT_SWIGLU_PLAIN, dshd->col_off,
                                smem.fwht.lds_fwht, smem.fwht.s_am);
                        }
                        if (tk + mega_ctas < tot_m4) __syncthreads();
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Phase M5: w2 GEMV (top_k * gr2) + sh_down GEMV (gr2)
                {
                    const uint32_t sub_id = tid >> 6;
                    const uint32_t sub_tid = tid & 63u;
                    const uint32_t gr2 = uniform_u32((H + 63u) >> 6);
                    const uint32_t tot_r2 = uniform_u32(top_k * gr2);
                    const uint32_t tot_m5 = uniform_u32(tot_r2 + gr2);
                    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(st->router_ids_va);
                    G_CPTR(Hix2Hi2V5Desc) w2_descs = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w2_descs_va);

                    for (uint32_t gi = cta * 4u + sub_id; gi < tot_m5; gi += mega_ctas * 4u) {
                        if (gi < tot_r2) {
                            const uint32_t pid = gi / gr2;
                            const uint32_t g = gi - pid * gr2;
                            const uint32_t eid = rids[pid] % n_exp;
                            qwen4_v5_gemv_f16_store(
                                st->x_i8_va, st->x_sc_va,
                                reinterpret_cast<uint64_t>(&w2_descs[eid]),
                                st->r_out_va, g, sub_tid, pid, static_cast<uint64_t>(pid) * H);
                        } else {
                            qwen4_v5_gemv_f16_store(
                                st->sh_x_i8_va, st->sh_x_sc_va, lay->moe_sh_down_descs_va,
                                st->sh_out_va, gi - tot_r2, sub_tid, 0u, 0ull);
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                // Phase M6: optional unrot for w2 / sh_down
                {
                    G_CPTR(Hix2Hi2V5Desc) dw2 = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_w2_descs_va);
                    G_CPTR(Hix2Hi2V5Desc) dshd = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(lay->moe_sh_down_descs_va);
                    if (dw2->rot_out > 1u || dshd->rot_out > 1u) {
                        if (dw2->rot_out > 1u) {
                            const uint32_t tiles_p = H >> 7;
                            const uint32_t tot_t = top_k * tiles_p;
                            for (uint32_t wt = global_wave; wt < tot_t; wt += total_waves) {
                                const uint32_t p = wt / tiles_p;
                                const uint32_t t = wt - p * tiles_p;
                                const uint32_t tile_col = t * 128u + lane * 4u;
                                const uint64_t off = static_cast<uint64_t>(p) * H + tile_col;
                                const uint2 iv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(st->r_out_va) + off);
                                const uint16_t* ih = reinterpret_cast<const uint16_t*>(&iv);
                                float a[4];
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) a[i] = hix2_h_bits2f(ih[i]);
                                hix2_fwht128_wave32_regs(a, lane);
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) a[i] *= hix2_rademacher_sign(HIX2_SEED_ROW, dw2->row_off + tile_col + static_cast<uint32_t>(i));
                                *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(st->r_out_va) + off) =
                                    make_uint2(hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]));
                            }
                        }
                        if (dshd->rot_out > 1u) qwen4_v5_unrot128(st->sh_out_va, H, dshd->row_off, false, global_wave, total_waves, lane);
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    }
                }

                // Phase M7: distributed moe_hc_combine fused with next non-PLE hc_norm / final_hc_norm
                uint64_t next_norm_va = 0ull;
                if (uniform_u32(l + 1u) < u_num_layers) {
                    G_CPTR(Hix2Qwen4MegaLayerDesc) next_lay = reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(
                        uniform_u64(reinterpret_cast<uint64_t>(
                            &reinterpret_cast<G_CPTR(Hix2Qwen4MegaLayerDesc)>(st_l->layers_va)[l + 1u])));
                    if (uniform_u32(next_lay->has_ple) == 0u) {
                        next_norm_va = uniform_u64(next_lay->attn_hc_norm_va);
                    }
                } else {
                    next_norm_va = uniform_u64(st_l->final_hc_norm_va);
                }

                if (cta < HC) {
                    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(st->blk_in_va);
                    G_CPTR(uint16_t) sg_w = reinterpret_cast<G_CPTR(uint16_t)>(lay->moe_sh_gate_w_va);
                    float sg_dot = 0.0f;
                    if ((H & 7u) == 0u && ((st->blk_in_va | lay->moe_sh_gate_w_va) & 15ull) == 0ull) {
                        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_row);
                        G_CPTR(uint4) w_u4 = reinterpret_cast<G_CPTR(uint4)>(sg_w);
                        const uint32_t n_v4 = H >> 3;
                        for (uint32_t p = tid; p < n_v4; p += 256u) {
                            const uint4 xv = x_u4[p];
                            const uint4 wv = w_u4[p];
                            sg_dot = hix2_dot2_u32(xv.x, wv.x, sg_dot);
                            sg_dot = hix2_dot2_u32(xv.y, wv.y, sg_dot);
                            sg_dot = hix2_dot2_u32(xv.z, wv.z, sg_dot);
                            sg_dot = hix2_dot2_u32(xv.w, wv.w, sg_dot);
                        }
                    } else if ((H & 1u) == 0u && ((st->blk_in_va | lay->moe_sh_gate_w_va) & 3ull) == 0ull) {
                        G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(x_row);
                        G_CPTR(uint32_t) w_u32 = reinterpret_cast<G_CPTR(uint32_t)>(sg_w);
                        const uint32_t n_pairs = H >> 1;
                        for (uint32_t p = tid; p < n_pairs; p += 256u) {
                            sg_dot = hix2_dot2_u32(x_u32[p], w_u32[p], sg_dot);
                        }
                    } else {
                        for (uint32_t i = tid; i < H; i += 256u) {
                            sg_dot += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
                        }
                    }
                    const float sg = 1.0f / (1.0f + expf(-block_sum_256(sg_dot, smem.moe_comb.lds_red)));
                    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(st->r_out_va);
                    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(st->sh_out_va);
                    G_CPTR(float) rw = reinterpret_cast<G_CPTR(float)>(st->router_wts_va);
                    G_PTR(uint16_t) s_io = reinterpret_cast<G_PTR(uint16_t)>(st->s_va);
                    G_PTR(uint16_t) s_hat_base = reinterpret_cast<G_PTR(uint16_t)>(st->s_hat_va);
                    G_CPTR(uint16_t) nw_base = reinterpret_cast<G_CPTR(uint16_t)>(next_norm_va);
                    const float eps = st->rms_eps;

                    for (uint32_t c = cta; c < HC; c += mega_ctas) {
                        const float inj_v = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(st->hc_inj_va)[c]) * st->inv_hc;
                        const float alpha = 2.0f / (1.0f + expf(-inj_v));
                        const uint64_t off = static_cast<uint64_t>(c) * H;
                        G_PTR(uint16_t) sc = s_io + off;
                        float sq = 0.0f;
                        for (uint32_t i = tid; i < H; i += 256u) {
                            float acc = sg * hix2_h_bits2f(shared[i]);
                            for (uint32_t k = 0u; k < top_k; ++k) {
                                acc += rw[k] * hix2_h_bits2f(routed[static_cast<uint64_t>(k) * H + i]);
                            }
                            const float sub_f16 = hix2_round_f16_f(acc);
                            const uint16_t vb = hix2_f2h_bits(hix2_h_bits2f(sc[i]) + alpha * sub_f16);
                            sc[i] = vb;
                            if (next_norm_va != 0ull) {
                                const float v = hix2_h_bits2f(vb);
                                sq += v * v;
                            }
                        }
                        if (next_norm_va != 0ull) {
                            const float inv_rms = rsqrtf(block_sum_256(sq, smem.moe_comb.lds_red) / static_cast<float>(H) + eps);
                            G_CPTR(uint16_t) nw = nw_base + off;
                            G_PTR(uint16_t) s_hat = s_hat_base + off;
                            for (uint32_t i = tid; i < H; i += 256u) {
                                const float v = hix2_h_bits2f(sc[i]);
                                s_hat[i] = hix2_f2h_bits((v * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
                            }
                        }
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
                s_hat_ready = (next_norm_va != 0ull);
            }
        } // end layer loop

        // 3. Final HC norm (if not already fused into last layer M7) + down_silu + up_gate_mix -> final_h_va
        {
            G_CPTR(Hix2Qwen4MegaState) st_f = uniform_st(state_va);
            qwen4_hc_sublayer_in(
                state_va, &s_loop.step_gen,
                st_f->final_hc_norm_va, st_f->final_hc_down_va, st_f->final_hc_up_va, 0ull,
                st_f->final_h_va, smem.hc.lds_red, smem.hc.s_u16, s_hat_ready);
        }

        // 4. LM Head V5 GEMV + Softcap + Deterministic Argmax
        {
            Q4_PHASE_WAVES;
            G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
            const uint32_t vocab_size = uniform_u32(st->vocab_size);
            const uint32_t mega_ctas = uniform_u32(st->mega_ctas);
            const float softcap = s_loop.softcap;

            if (cta == 0u) {
                qwen4_v5_fwht_quant_desc(st->final_h_va, st->lm_head_descs_va, st->x_i8_va, st->x_sc_va, smem.fwht.lds_fwht, smem.fwht.s_am);
            }
            mega_grid_sync(state_va, &s_loop.step_gen);

            G_CPTR(Hix2Hi2V5Desc) dlm = reinterpret_cast<G_CPTR(Hix2Hi2V5Desc)>(st->lm_head_descs_va);
            const uint32_t rot_out = static_cast<uint32_t>(dlm->rot_out);
            const uint32_t sub_id = tid >> 6;
            const uint32_t sub_tid = tid & 63u;
            const uint32_t gr_lm = uniform_u32((vocab_size + 63u) >> 6);

            float best_val = -1.0e30f;
            uint32_t best_idx = 0xFFFFFFFFu;

            if (rot_out <= 1u) {
                for (uint32_t g = cta * 4u + sub_id; g < gr_lm; g += mega_ctas * 4u) {
                    uint32_t row = 0u;
                    bool valid = false;
                    float lg = qwen4_v5_gemv_block64(st->x_i8_va, st->x_sc_va, st->lm_head_descs_va, g, sub_tid, 0u, row, valid);
                    if (valid) {
                        if (isnan(lg)) lg = -1.0e30f;
                        if (softcap > 0.0f) lg = tanhf(lg / softcap) * softcap;
                        if (lg > best_val || (lg == best_val && row < best_idx)) {
                            best_val = lg;
                            best_idx = row;
                        }
                    }
                }
            } else {
                G_PTR(float) logits_p = reinterpret_cast<G_PTR(float)>(st->logits_va);
                for (uint32_t g = cta * 4u + sub_id; g < gr_lm; g += mega_ctas * 4u) {
                    uint32_t row = 0u;
                    bool valid = false;
                    const float lg = qwen4_v5_gemv_block64(st->x_i8_va, st->x_sc_va, st->lm_head_descs_va, g, sub_tid, 0u, row, valid);
                    if (valid) logits_p[row] = lg;
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
                qwen4_v5_unrot128(st->logits_va, vocab_size, dlm->row_off, true, global_wave, total_waves, lane);
                mega_grid_sync(state_va, &s_loop.step_gen);

                const uint32_t g_stride = uniform_u32(mega_ctas * kMegaThreads);
                for (uint32_t row = cta * kMegaThreads + tid; row < vocab_size; row += g_stride) {
                    float lg = logits_p[row];
                    if (isnan(lg)) lg = -1.0e30f;
                    if (softcap > 0.0f) lg = tanhf(lg / softcap) * softcap;
                    if (lg > best_val || (lg == best_val && row < best_idx)) {
                        best_val = lg;
                        best_idx = row;
                    }
                }
            }

            // Reduce per-thread -> per-wave -> per-CTA
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(best_val, off, 32);
                const uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(best_idx), off, 32));
                if (ov > best_val || (ov == best_val && oi < best_idx)) {
                    best_val = ov;
                    best_idx = oi;
                }
            }
            if (lane == 0u) {
                smem.lm.val[wave] = best_val;
                smem.lm.idx[wave] = best_idx;
            }
            __syncthreads();
            if (tid == 0u) {
                float c_val = smem.lm.val[0];
                uint32_t c_idx = smem.lm.idx[0];
                for (uint32_t w = 1u; w < kMegaWaves; ++w) {
                    if (smem.lm.val[w] > c_val || (smem.lm.val[w] == c_val && smem.lm.idx[w] < c_idx)) {
                        c_val = smem.lm.val[w];
                        c_idx = smem.lm.idx[w];
                    }
                }
                reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[cta] = c_val;
                reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[cta] = c_idx;
            }
            mega_grid_sync(state_va, &s_loop.step_gen);
        }

        if (uniform_u32(s_loop.cta) == 0u && static_cast<uint32_t>(threadIdx.x) == 0u) {
            G_CPTR(Hix2Qwen4MegaState) st = uniform_st(state_va);
            G_PTR(Hix2Qwen4StepPacket) pkt = reinterpret_cast<G_PTR(Hix2Qwen4StepPacket)>(st->step_pkt_va);
            G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va);
            G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va);
            float g_val = av[0];
            uint32_t g_idx = ai[0];
            const uint32_t mc = uniform_u32(st->mega_ctas);
            for (uint32_t c = 1u; c < mc; ++c) {
                if (av[c] > g_val || (av[c] == g_val && ai[c] < g_idx)) {
                    g_val = av[c];
                    g_idx = ai[c];
                }
            }
            pkt->out_token_id = g_idx;
            pkt->status = HIX2_QWEN4_STEP_STATUS_OK;
            pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
            asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
            __hip_atomic_store(&pkt->complete_seq, s_loop.seen_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
    }

#undef Q4_PHASE_WAVES
#undef Q4_PHASE_CTA_TID
}
