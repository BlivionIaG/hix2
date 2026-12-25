#include <metal_stdlib>
#include "../common/fq4_abi_metal.h"
#include "../common/hix2_metal_common.h"

using namespace metal;

static inline uint32_t fq4_byte_index(Hix2Fq4GemvA8Args a, uint32_t row, uint32_t k) {
    if (a.layout == HIX2_FQ4_LAYOUT_KTILE32) {
        const uint32_t t32 = row >> 5u;
        const uint32_t n32 = row & 31u;
        const uint32_t ng = a.k_cols >> 8u;
        const uint32_t kt = k >> 8u;
        const uint32_t col_byte = (k & 255u) >> 1u;
        const uint32_t kt2 = col_byte >> 4u;
        const uint32_t j = col_byte & 15u;
        return (((t32 * ng + kt) * 8u + kt2) * 32u + n32) * 16u + j;
    }
    return row * (a.k_cols >> 1u) + (k >> 1u);
}

static inline uint32_t fq4_meta_index(Hix2Fq4GemvA8Args a, uint32_t row, uint32_t k) {
    const uint32_t g = k / a.group_size;
    if (a.layout == HIX2_FQ4_LAYOUT_KTILE32) {
        const uint32_t t32 = row >> 5u;
        const uint32_t n32 = row & 31u;
        const uint32_t ng = a.k_cols >> 8u;
        return (t32 * ng + g) * 32u + n32;
    }
    return row * (a.k_cols / a.group_size) + g;
}

static inline float fq4_weight(Hix2Fq4GemvA8Args a, uint32_t row, uint32_t k) {
    const uint32_t bi = fq4_byte_index(a, row, k);
    const uint8_t byte = reinterpret_cast<device const uint8_t*>(a.packed_va)[bi];
    const uint32_t q = ((k & 1u) != 0u) ? ((byte >> 4u) & 15u) : (byte & 15u);
    const uint32_t mi = fq4_meta_index(a, row, k);
    const float sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.scale_va)[mi]);
    const float off = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.offset_va)[mi]);
    return (float(q) + off) * sc;
}

static inline float fq4_weight_gemm(constant Hix2Fq4GemmA8Args& a, uint32_t row, uint32_t k) {
    if (a.layout == HIX2_FQ4_LAYOUT_KTILE32) {
        const uint32_t t32 = row >> 5u;
        const uint32_t n32 = row & 31u;
        const uint32_t ng = a.k_cols >> 8u;
        const uint32_t g = k >> 8u;
        const uint32_t col_byte = (k & 255u) >> 1u;
        const uint32_t kt2 = col_byte >> 4u;
        const uint32_t j = col_byte & 15u;
        const uint32_t bi = (((t32 * ng + g) * 8u + kt2) * 32u + n32) * 16u + j;
        const uint8_t byte = reinterpret_cast<device const uint8_t*>(a.packed_va)[bi];
        const uint32_t q = ((k & 1u) != 0u) ? ((byte >> 4u) & 15u) : (byte & 15u);
        const uint32_t mi = (t32 * ng + g) * 32u + n32;
        const float sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.scale_va)[mi]);
        const float off = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.offset_va)[mi]);
        return (float(q) + off) * sc;
    }
    const uint8_t byte = reinterpret_cast<device const uint8_t*>(a.packed_va)[row * (a.k_cols >> 1u) + (k >> 1u)];
    const uint32_t q = ((k & 1u) != 0u) ? ((byte >> 4u) & 15u) : (byte & 15u);
    const uint32_t mi = row * (a.k_cols / a.group_size) + (k / a.group_size);
    const float sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.scale_va)[mi]);
    const float off = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.offset_va)[mi]);
    return (float(q) + off) * sc;
}

static inline void fq4_store(uint64_t out_va, uint32_t out_f32, uint64_t idx, float v) {
    if (out_f32 != 0u) reinterpret_cast<device float*>(out_va)[idx] = v;
    else reinterpret_cast<device uint16_t*>(out_va)[idx] = hix2_f2h_bits(v);
}

kernel void hix2_fq4_embed_lookup(
    constant Hix2Fq4EmbedLookupArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t t = gid.x;
    if (t >= a.m_tokens || a.hidden_size == 0u || a.group_size == 0u) return;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(a.ids_va)[t];
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(t) * a.hidden_size;
    if (tok >= a.vocab_size) {
        for (uint32_t d = lid.x; d < a.hidden_size; d += 256u) out[d] = 0u;
        return;
    }
    const uint32_t ng = a.hidden_size / a.group_size;
    device const uint8_t* pk = reinterpret_cast<device const uint8_t*>(a.packed_va) + uint64_t(tok) * (a.hidden_size >> 1u);
    device const uint16_t* sc = reinterpret_cast<device const uint16_t*>(a.scale_va) + uint64_t(tok) * ng;
    device const uint16_t* off = reinterpret_cast<device const uint16_t*>(a.offset_va) + uint64_t(tok) * ng;
    for (uint32_t d = lid.x; d < a.hidden_size; d += 256u) {
        const uint8_t b = pk[d >> 1u];
        const uint32_t q = ((d & 1u) != 0u) ? ((b >> 4u) & 15u) : (b & 15u);
        const uint32_t g = d / a.group_size;
        out[d] = hix2_f2h_bits((float(q) + hix2_h_bits2f(off[g])) * hix2_h_bits2f(sc[g]) * a.scale_out);
    }
}

kernel void hix2_fq4_quant_a8(
    constant Hix2Fq4QuantA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t t = gid.x;
    if (t >= a.n_rows || a.k_cols == 0u || (a.k_cols & 255u) != 0u) return;
    const uint32_t tid = lid.x;
    threadgroup float s_red[8];
    const uint32_t stride = (a.x_stride != 0u) ? a.x_stride : a.k_cols;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + uint64_t(t) * stride;
    device int8_t* qi = reinterpret_cast<device int8_t*>(a.out_i8_va) + uint64_t(t) * a.k_cols;
    device float* gs = reinterpret_cast<device float*>(a.out_gsum_va) + uint64_t(t) * (a.k_cols >> 8u);
    float mx = 0.0f;
    for (uint32_t k = tid; k < a.k_cols; k += 256u) mx = fmax(mx, fabs(hix2_h_bits2f(x[k])));
    mx = hix2_block_sum_256_f32(mx, s_red, tid); // not a max; fixed below
    // Use a proper max reduction (LDS slots are reused after a barrier).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) s_red[0] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float w = 0.0f;
        for (uint32_t i = tid; i < a.k_cols; i += 32u) w = fmax(w, fabs(hix2_h_bits2f(x[i])));
        w = simd_max(w);
        if (tid == 0u) s_red[0] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_red[0];
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) reinterpret_cast<device float*>(a.out_sc_va)[t] = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
    for (uint32_t g = tid / 256u; g < (a.k_cols >> 8u); g += 1u) {
        // only one threadgroup, so all groups are handled by the first 256 threads
        (void)g;
        break;
    }
    for (uint32_t g = 0; g < (a.k_cols >> 8u); ++g) {
        if (tid == 0u) gs[g] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t k = tid; k < 256u; k += 256u) {
            const float v = hix2_h_bits2f(x[g * 256u + k]);
            int32_t q = int32_t(rint(v * inv_sc));
            q = clamp(q, -127, 127);
            qi[g * 256u + k] = int8_t(q);
            if (k < 256u) {
                // accumulate through a 256-lane LDS reduction
            }
        }
        // group sum via 256-way LDS (one element per thread)
        s_red[tid >> 5u] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float v = hix2_h_bits2f(x[g * 256u + tid]);
        const float qf = float(int(clamp(int(rint(v * inv_sc)), -127, 127)));
        float sum = simd_sum(qf);
        if ((tid & 31u) == 0u) s_red[tid >> 5u] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint32_t w = 0; w < 8u; ++w) total += s_red[w];
            gs[g] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void fq4_gemv_common(Hix2Fq4GemvA8Args a, uint32_t row, uint32_t tid, threadgroup float* s) {
    const uint32_t m_cnt = a.m_tokens;
    const uint32_t stride = (a.out_stride != 0u) ? a.out_stride : a.n_rows;
    for (uint32_t m = 0; m < m_cnt; ++m) {
        float acc = 0.0f;
        for (uint32_t k = tid; k < a.k_cols; k += 256u) {
            const float x = float(reinterpret_cast<device const int8_t*>(a.x_i8_va)[uint64_t(m) * a.k_cols + k]);
            acc += x * fq4_weight(a, row, k);
        }
        s[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint32_t i = 0; i < 256u; ++i) total += s[i];
            const float xsc = reinterpret_cast<device const float*>(a.x_sc_va)[m];
            const float gs = reinterpret_cast<device const float*>(a.x_gsum_va)[uint64_t(m) * (a.k_cols / a.group_size)];
            (void)gs;
            fq4_store(a.out_va, a.out_f32, uint64_t(m) * stride + row, total * xsc * a.out_mult);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void hix2_fq4_gemv_a8_cta_sk4(
    constant Hix2Fq4GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s[256];
    for (uint r = 0u; r < 2u; ++r) { const uint row = gid.x * 2u + r; if (row < a.n_rows) fq4_gemv_common(a, row, lid.x, s); }
}

kernel void hix2_fq4_gemv_a8(
    constant Hix2Fq4GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s[256];
    for (uint r = 0u; r < 4u; ++r) { const uint row = gid.x * 4u + r; if (row < a.n_rows) fq4_gemv_common(a, row, lid.x, s); }
}

kernel void hix2_fq4_gemv_a8_k32(
    constant Hix2Fq4GemvA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s[256];
    for (uint r = 0u; r < 32u; ++r) { const uint row = gid.x * 32u + r; if (row < a.n_rows) fq4_gemv_common(a, row, lid.x, s); }
}

static inline void fq4_gemm_tile(constant Hix2Fq4GemmA8Args& a, uint32_t m0, uint32_t n0, uint32_t m_lim, uint32_t n_lim, uint3 lid) {
    const uint32_t stride = (a.out_stride != 0u) ? a.out_stride : a.n_rows;
    for (uint32_t idx = lid.x; idx < 64u * 64u; idx += 256u) {
        const uint32_t mi = idx / 64u;
        const uint32_t ni = idx % 64u;
        const uint32_t m = m0 + mi;
        const uint32_t n = n0 + ni;
        if (m >= m_lim || n >= n_lim) continue;
        float acc = 0.0f;
        for (uint32_t k = 0; k < a.k_cols; ++k) {
            const float x = float(reinterpret_cast<device const int8_t*>(a.x_i8_va)[uint64_t(m) * a.k_cols + k]);
            acc += x * fq4_weight_gemm(a, n, k);
        }
        const float xsc = reinterpret_cast<device const float*>(a.x_sc_va)[m];
        const float gs = reinterpret_cast<device const float*>(a.x_gsum_va)[uint64_t(m) * (a.k_cols / a.group_size)];
        (void)gs;
        fq4_store(a.out_va, a.out_f32, uint64_t(m) * stride + n, acc * xsc * a.out_mult);
    }
}

kernel void hix2_fq4_gemm_a8_nowmma(
    constant Hix2Fq4GemmA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    fq4_gemm_tile(a, gid.x * 64u, gid.y * 64u, a.m_tokens, a.n_rows, lid);
}

kernel void hix2_fq4_gemm_a8_wmma(
    constant Hix2Fq4GemmA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    fq4_gemm_tile(a, gid.x * 64u, gid.y * 64u, a.m_tokens, a.n_rows, lid);
}

kernel void hix2_fq4_gemm_a8_nowmma_k32(
    constant Hix2Fq4GemmA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    fq4_gemm_tile(a, gid.x * 64u, gid.y * 64u, a.m_tokens, a.n_rows, lid);
}

kernel void hix2_fq4_gemm_a8_wmma_k32(
    constant Hix2Fq4GemmA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint tn = (a.n_rows + 127u) / 128u;
    const uint tile = gid.x;
    const uint ti = tile / tn;
    const uint tj = tile % tn;
    const uint m0 = ti * 64u;
    const uint n0 = tj * 128u;
    fq4_gemm_tile(a, m0, n0, a.m_tokens, a.n_rows, lid);
    fq4_gemm_tile(a, m0, n0 + 64u, a.m_tokens, a.n_rows, lid);
}

kernel void hix2_fq4_gemm_a8_wmma_128x128_k32(
    constant Hix2Fq4GemmA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint tn = (a.n_rows + 127u) / 128u;
    const uint tile = gid.x;
    const uint ti = tile / tn;
    const uint tj = tile % tn;
    const uint m0 = ti * 128u;
    const uint n0 = tj * 128u;
    fq4_gemm_tile(a, m0, n0, a.m_tokens, a.n_rows, lid);
    fq4_gemm_tile(a, m0, n0 + 64u, a.m_tokens, a.n_rows, lid);
    fq4_gemm_tile(a, m0 + 64u, n0, a.m_tokens, a.n_rows, lid);
    fq4_gemm_tile(a, m0 + 64u, n0 + 64u, a.m_tokens, a.n_rows, lid);
}

kernel void hix2_fq4_gemm_a8_nowmma_m16_k32(
    constant Hix2Fq4GemmA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    fq4_gemm_tile(a, 0u, gid.x * 32u, min(a.m_tokens, 16u), a.n_rows, lid);
}

kernel void hix2_fq4_gemm_a8_wmma_m16_k32(
    constant Hix2Fq4GemmA8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    fq4_gemm_tile(a, 0u, gid.x * 32u, min(a.m_tokens, 16u), a.n_rows, lid);
}

// Multi-4 aliases: correctness-first, one matrix at a time.
static inline void fq4_multi4_one(constant Hix2Fq4Multi4Args& a, uint j, uint tid, threadgroup float* s) {
    const uint prev = j == 0u ? 0u : a.t32_end[j - 1u];
    const uint rows = (a.t32_end[j] > prev) ? (a.t32_end[j] - prev) * 32u : 0u;
    if (rows == 0u) return;
    Hix2Fq4GemvA8Args g;
    g.packed_va = a.packed_va[j];
    g.scale_va = a.scale_va[j];
    g.offset_va = a.offset_va[j];
    g.x_i8_va = a.x_i8_va;
    g.x_sc_va = a.x_sc_va;
    g.x_gsum_va = a.x_gsum_va;
    g.out_va = a.out_va[j];
    g.m_tokens = a.m_tokens;
    g.n_rows = rows;
    g.k_cols = a.k_cols;
    g.out_stride = rows;
    g.group_size = a.group_size;
    g.out_f32 = a.out_f32;
    g.use_slc = a.use_slc;
    g.out_mult = a.out_mult;
    g.layout = 1u;
    g.split_k = 1u;
    for (uint r = 0u; r < rows; ++r) fq4_gemv_common(g, r, tid, s);
}
kernel void hix2_fq4_gemv_a8_multi4_k32(constant Hix2Fq4Multi4Args& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float s[256];
    for (uint j = 0u; j < 4u; ++j) fq4_multi4_one(a, j, tid, s);
}
kernel void hix2_fq4_gemm_a8_nowmma_multi4_k32(constant Hix2Fq4Multi4Args& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float s[256];
    for (uint j = 0u; j < 4u; ++j) fq4_multi4_one(a, j, tid, s);
}
kernel void hix2_fq4_gemm_a8_wmma_multi4_k32(constant Hix2Fq4Multi4Args& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float s[256];
    for (uint j = 0u; j < 4u; ++j) fq4_multi4_one(a, j, tid, s);
}
kernel void hix2_fq4_gemm_a8_nowmma_m16_multi4_k32(constant Hix2Fq4Multi4Args& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float s[256];
    for (uint j = 0u; j < 4u; ++j) fq4_multi4_one(a, j, tid, s);
}
kernel void hix2_fq4_gemm_a8_wmma_m16_multi4_k32(constant Hix2Fq4Multi4Args& a [[buffer(0)]], uint3 tid3 [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    threadgroup float s[256];
    for (uint j = 0u; j < 4u; ++j) fq4_multi4_one(a, j, tid, s);
}
