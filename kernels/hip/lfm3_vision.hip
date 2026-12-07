// LFM3-VL vision tower kernels (token layout = 2x2 merge blocks, raster over blocks, raster inside a block).
#include "hix2_abi.h"
#include "hix2_common.h"

namespace {

typedef uint32_t lfm3v_u32x4 __attribute__((ext_vector_type(4)));

// (y, x) of token `t` of a grid_h x grid_w frame in merge-block order.
__device__ __forceinline__ void lfm3v_yx(uint32_t t, uint32_t grid_w, uint32_t& y, uint32_t& x) {
    const uint32_t blk = t >> 2, r = t & 3u, bw = grid_w >> 1;
    y = ((blk / bw) << 1) + (r >> 1);
    x = ((blk % bw) << 1) + (r & 1u);
}

__device__ __forceinline__ uint32_t lfm3v_token(uint32_t y, uint32_t x, uint32_t grid_w) {
    return ((((y >> 1) * (grid_w >> 1)) + (x >> 1)) << 2) + ((y & 1u) << 1) + (x & 1u);
}

} // namespace

// out = C * round(dwconv3x3(round(B*x)))  with zero padding on the raster grid of each frame.
// grid=(tokens), block=(channels/8)  (8 channels per thread, 16-byte loads).
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_vconv_f16(Hix2Lfm3VConvArgs a) {
    G_CPTR(uint16_t) __restrict__ bcx = reinterpret_cast<G_CPTR(uint16_t)>(a.bcx_va);
    G_CPTR(uint16_t) __restrict__ w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t ch = a.channels, tok = blockIdx.x;
    const uint32_t c0 = threadIdx.x * 8u;
    if (c0 >= ch) return;
    const uint32_t frame = tok / a.tokens_per_frame, tf = tok % a.tokens_per_frame;
    const uint64_t fbase = static_cast<uint64_t>(frame) * a.tokens_per_frame;
    uint32_t y, x;
    lfm3v_yx(tf, a.grid_w, y, x);
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            const int yy = static_cast<int>(y) + dy, xx = static_cast<int>(x) + dx;
            if (yy < 0 || xx < 0 || yy >= static_cast<int>(a.grid_h) || xx >= static_cast<int>(a.grid_w)) continue;
            const uint64_t row = (fbase + lfm3v_token(static_cast<uint32_t>(yy), static_cast<uint32_t>(xx), a.grid_w)) * 3ull * ch;
            const lfm3v_u32x4 bv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(bcx + row + c0);
            const lfm3v_u32x4 xv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(bcx + row + 2ull * ch + c0);
            const int tap = (dy + 1) * 3 + (dx + 1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float b0, b1, x0, x1;
                hix2_unpack_h2_word(bv[i], b0, b1);
                hix2_unpack_h2_word(xv[i], x0, x1);
                acc[2 * i] += hix2_h_bits2f(w[static_cast<uint64_t>(c0 + 2 * i) * 9u + tap]) * hix2_round_f16_f(b0 * x0);
                acc[2 * i + 1] += hix2_h_bits2f(w[static_cast<uint64_t>(c0 + 2 * i + 1) * 9u + tap]) * hix2_round_f16_f(b1 * x1);
            }
        }
    }
    const uint64_t crow = static_cast<uint64_t>(tok) * 3ull * ch + ch;
    const lfm3v_u32x4 cv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(bcx + crow + c0);
    lfm3v_u32x4 ov;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float c0f, c1f;
        hix2_unpack_h2_word(cv[i], c0f, c1f);
        ov[i] = hix2_pack_h2_bits(c0f * hix2_round_f16_f(acc[2 * i]), c1f * hix2_round_f16_f(acc[2 * i + 1]));
    }
    *reinterpret_cast<G_PTR(lfm3v_u32x4)>(out + static_cast<uint64_t>(tok) * ch + c0) = ov;
}

// Per-head RMSNorm (weight * round(x*inv)) then axial 2-D RoPE (rotate_half pairs j, j+hd/2; first hd/4 pairs rotate
// by the row, the rest by the column), in place. grid=(tokens, n_q + n_kv), block=(32), head_dim == 64.
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_vqk_prep_f16(Hix2Lfm3VQkPrepArgs a) {
    const uint32_t tok = blockIdx.x, hh = blockIdx.y, lane = threadIdx.x;
    const bool is_q = hh < a.n_q;
    const uint32_t nh = is_q ? a.n_q : a.n_kv, h = is_q ? hh : hh - a.n_q;
    G_PTR(uint16_t) p = reinterpret_cast<G_PTR(uint16_t)>(is_q ? a.q_va : a.k_va) + (static_cast<uint64_t>(tok) * nh + h) * 64u;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(is_q ? a.q_norm_w_va : a.k_norm_w_va);
    const float x0 = hix2_h_bits2f(p[lane]), x1 = hix2_h_bits2f(p[lane + 32u]);
    const float inv = rsqrtf(hix2_wave_sum_f32(x0 * x0 + x1 * x1) / 64.0f + a.eps);
    const float n0 = hix2_round_f16_f(hix2_round_f16_f(x0 * inv) * hix2_h_bits2f(w[lane]));
    const float n1 = hix2_round_f16_f(hix2_round_f16_f(x1 * inv) * hix2_h_bits2f(w[lane + 32u]));
    uint32_t y, x;
    lfm3v_yx(tok % a.tokens_per_frame, a.grid_w, y, x);
    const float pos = static_cast<float>(lane < 16u ? y : x);
    const float inv_freq = 1.0f / powf(a.rope_theta, static_cast<float>(2u * (lane & 15u)) / 32.0f);
    float sn, cs;
    sincosf(pos * inv_freq, &sn, &cs);
    p[lane] = hix2_f2h_bits(n0 * cs - n1 * sn);
    p[lane + 32u] = hix2_f2h_bits(n1 * cs + n0 * sn);
}

// Bidirectional GQA attention inside each frame, head_dim == 64. grid=(ceil(T/128), n_q, frames), block=(128):
// thread = one query row of one head; 32-key K tile and transposed V tile in LDS (all lanes read the same words),
// scores and PV by V_DOT2, online softmax with P rounded to f16 (l accumulates the rounded values).
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_vattn_f16(Hix2Lfm3VAttnArgs a) {
    G_CPTR(uint16_t) __restrict__ q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) __restrict__ k = reinterpret_cast<G_CPTR(uint16_t)>(a.k_va);
    G_CPTR(uint16_t) __restrict__ v = reinterpret_cast<G_CPTR(uint16_t)>(a.v_va);
    G_PTR(uint16_t) __restrict__ out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    const uint32_t T = a.tokens_per_frame, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t tid = threadIdx.x, h = blockIdx.y, kvh = h / (n_q / n_kv);
    const uint64_t fbase = static_cast<uint64_t>(blockIdx.z) * T;
    const uint32_t qi = blockIdx.x * 128u + tid;
    const bool q_ok = qi < T;
    uint32_t qv[32];
    if (q_ok) {
        G_CPTR(lfm3v_u32x4) qp = reinterpret_cast<G_CPTR(lfm3v_u32x4)>(q + ((fbase + qi) * n_q + h) * 64u);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const lfm3v_u32x4 t = qp[i];
            qv[4 * i] = t[0]; qv[4 * i + 1] = t[1]; qv[4 * i + 2] = t[2]; qv[4 * i + 3] = t[3];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) qv[i] = 0u;
    }
    __shared__ __attribute__((aligned(16))) uint16_t Ks[16 * 64];
    __shared__ uint16_t Vt[64 * 18]; // [d][key], row stride 18 halves = 9 words
    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;
    const float scale = 0.125f;
    for (uint32_t tile0 = 0; tile0 < T; tile0 += 16u) {
        __syncthreads();
        for (uint32_t i = tid; i < 16u * 8u; i += 128u) {
            const uint32_t key = i >> 3, ch = i & 7u;
            lfm3v_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
            if (tile0 + key < T) {
                const uint64_t base = ((fbase + tile0 + key) * n_kv + kvh) * 64u + ch * 8u;
                kv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(k + base);
                vv = *reinterpret_cast<G_CPTR(lfm3v_u32x4)>(v + base);
            }
            *reinterpret_cast<lfm3v_u32x4*>(&Ks[key * 64u + ch * 8u]) = kv;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                Vt[(ch * 8u + 2 * j) * 18u + key] = static_cast<uint16_t>(vv[j] & 0xFFFFu);
                Vt[(ch * 8u + 2 * j + 1) * 18u + key] = static_cast<uint16_t>(vv[j] >> 16);
            }
        }
        __syncthreads();
        float s[16];
        float m_tile = -INFINITY;
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            float sc = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const lfm3v_u32x4 kk = *reinterpret_cast<const lfm3v_u32x4*>(&Ks[j * 64u + c * 8u]);
                sc = hix2_dot2_u32(qv[4 * c], kk[0], sc);
                sc = hix2_dot2_u32(qv[4 * c + 1], kk[1], sc);
                sc = hix2_dot2_u32(qv[4 * c + 2], kk[2], sc);
                sc = hix2_dot2_u32(qv[4 * c + 3], kk[3], sc);
            }
            sc = (tile0 + j < T) ? sc * scale : -INFINITY;
            s[j] = sc;
            m_tile = fmaxf(m_tile, sc);
            __builtin_amdgcn_sched_barrier(0);
        }
        const float m_new = fmaxf(m_run, m_tile);
        const float corr = expf(m_run - m_new);
        uint32_t pp[8];
        float lsum = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const float p0 = hix2_round_f16_f(expf(s[2 * j] - m_new)), p1 = hix2_round_f16_f(expf(s[2 * j + 1] - m_new));
            lsum += p0 + p1;
            pp[j] = hix2_pack_h2_bits(p0, p1);
        }
        l_run = l_run * corr + lsum;
        m_run = m_new;
        const uint32_t* vt = reinterpret_cast<const uint32_t*>(Vt);
#pragma unroll
        for (uint32_t d = 0; d < 64u; ++d) {
            float av = acc[d] * corr;
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) av = hix2_dot2_u32(pp[j], vt[d * 9u + j], av);
            acc[d] = av;
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    if (!q_ok) return;
    G_PTR(uint32_t) op = reinterpret_cast<G_PTR(uint32_t)>(out + ((fbase + qi) * n_q + h) * 64u);
    const float il = 1.0f / l_run;
#pragma unroll
    for (uint32_t d = 0; d < 32u; ++d) op[d] = hix2_pack_h2_bits(acc[2 * d] * il, acc[2 * d + 1] * il);
}

// ---- image preprocessing ---------------------------------------------------------------------------------------

namespace {

// Resize taps are evaluated in fp64 (a few ops per output pixel) so u8 tie-rounding matches the fp64 reference.
__device__ __forceinline__ double lfm3p_cubic(double x) {
    const double t = fabs(x);
    if (t < 1.0) return ((1.5 * t - 2.5) * t) * t + 1.0;                // a = -0.5
    if (t < 2.0) return (((-0.5 * t + 2.5) * t) - 4.0) * t + 2.0;
    return 0.0;
}

// Tap range and weight normaliser of output index `i` (PIL BICUBIC, antialiased on downscale).
__device__ __forceinline__ void lfm3p_taps(uint32_t i, uint32_t in_n, uint32_t out_n, int& x0, int& n, double& center,
                                           double& fscale, double& inv_sum) {
    const double scale = static_cast<double>(in_n) / static_cast<double>(out_n);
    fscale = fmax(scale, 1.0);
    center = (static_cast<double>(i) + 0.5) * scale;
    const double support = 2.0 * fscale;
    x0 = max(static_cast<int>(center - support + 0.5), 0);
    const int x1 = min(static_cast<int>(center + support + 0.5), static_cast<int>(in_n));
    n = x1 - x0;
    double sum = 0.0;
    for (int j = 0; j < n; ++j) sum += lfm3p_cubic((static_cast<double>(x0 + j) + 0.5 - center) / fscale);
    inv_sum = 1.0 / sum;
}

__device__ __forceinline__ uint32_t lfm3p_clamp_u8(float v) {
    return static_cast<uint32_t>(fminf(fmaxf(rintf(v), 0.0f), 255.0f));
}
__device__ __forceinline__ uint32_t lfm3p_clamp_u8(double v) {
    return static_cast<uint32_t>(fmin(fmax(rint(v), 0.0), 255.0));
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_lfm3_nv12_to_rgb(Hix2Lfm3Nv12ToRgbArgs a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= a.width * a.height) return;
    const uint32_t y = i / a.width, x = i - y * a.width;
    G_CPTR(uint8_t) yp = reinterpret_cast<G_CPTR(uint8_t)>(a.y_va);
    G_PTR(uint8_t) out = reinterpret_cast<G_PTR(uint8_t)>(a.rgb_va) + static_cast<size_t>(i) * 3u;
    const float yy = static_cast<float>(yp[static_cast<size_t>(y) * a.y_pitch + x]);
    if (a.is_gray != 0u) {
        const uint32_t g = lfm3p_clamp_u8(yy);
        out[0] = out[1] = out[2] = static_cast<uint8_t>(g);
        return;
    }
    G_CPTR(uint8_t) uvp = reinterpret_cast<G_CPTR(uint8_t)>(a.uv_va) + static_cast<size_t>(y >> 1) * a.uv_pitch + (x & ~1u);
    const float cb = static_cast<float>(uvp[0]) - 128.0f, cr = static_cast<float>(uvp[1]) - 128.0f;
    out[0] = static_cast<uint8_t>(lfm3p_clamp_u8(yy + 1.402f * cr));
    out[1] = static_cast<uint8_t>(lfm3p_clamp_u8(yy - 0.344136f * cb - 0.714136f * cr));
    out[2] = static_cast<uint8_t>(lfm3p_clamp_u8(yy + 1.772f * cb));
}

// grid = ceil(out_w * in_h / 128); one thread per (row, output column).
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_resize_h(Hix2Lfm3ResizeArgs a) {
    const uint32_t id = blockIdx.x * 128u + threadIdx.x;
    if (id >= a.out_w * a.in_h) return;
    const uint32_t y = id / a.out_w, ox = id - y * a.out_w;
    int x0, n;
    double center, fscale, inv_sum;
    lfm3p_taps(ox, a.in_w, a.out_w, x0, n, center, fscale, inv_sum);
    G_CPTR(uint8_t) row = reinterpret_cast<G_CPTR(uint8_t)>(a.src_va) + static_cast<size_t>(y) * a.in_w * 3u;
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
    for (int j = 0; j < n; ++j) {
        const double w = lfm3p_cubic((static_cast<double>(x0 + j) + 0.5 - center) / fscale) * inv_sum;
        G_CPTR(uint8_t) p = row + static_cast<size_t>(x0 + j) * 3u;
        acc0 += w * static_cast<double>(p[0]);
        acc1 += w * static_cast<double>(p[1]);
        acc2 += w * static_cast<double>(p[2]);
    }
    G_PTR(uint8_t) o = reinterpret_cast<G_PTR(uint8_t)>(a.dst_va) + (static_cast<size_t>(y) * a.out_w + ox) * 3u;
    o[0] = static_cast<uint8_t>(lfm3p_clamp_u8(acc0));
    o[1] = static_cast<uint8_t>(lfm3p_clamp_u8(acc1));
    o[2] = static_cast<uint8_t>(lfm3p_clamp_u8(acc2));
}

// src = mid [in_h, out_w, 3] u8 (in_w field = out_w), dst = patches f16. grid = ceil(out_w * out_h / 128).
// Patch row layout [channel][temporal=2][16][16]; an image is repeated over the two temporal slots (t_mode 0), a video
// pair writes one frame per slot (t_mode 1 then 2).
extern "C" __global__ __launch_bounds__(128)
void hix2_lfm3_resize_v_patchify(Hix2Lfm3ResizeArgs a) {
    const uint32_t id = blockIdx.x * 128u + threadIdx.x;
    if (id >= a.out_w * a.out_h) return;
    const uint32_t oy = id / a.out_w, ox = id - oy * a.out_w;
    int y0, n;
    double center, fscale, inv_sum;
    lfm3p_taps(oy, a.in_h, a.out_h, y0, n, center, fscale, inv_sum);
    G_CPTR(uint8_t) col = reinterpret_cast<G_CPTR(uint8_t)>(a.src_va) + static_cast<size_t>(ox) * 3u;
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
    for (int j = 0; j < n; ++j) {
        const double w = lfm3p_cubic((static_cast<double>(y0 + j) + 0.5 - center) / fscale) * inv_sum;
        G_CPTR(uint8_t) p = col + static_cast<size_t>(y0 + j) * a.out_w * 3u;
        acc0 += w * static_cast<double>(p[0]);
        acc1 += w * static_cast<double>(p[1]);
        acc2 += w * static_cast<double>(p[2]);
    }
    const uint32_t tok = lfm3v_token(oy >> 4, ox >> 4, a.out_w >> 4);
    G_PTR(_Float16) row = reinterpret_cast<G_PTR(_Float16)>(a.dst_va) + static_cast<size_t>(tok) * 1536u + ((oy & 15u) << 4) + (ox & 15u);
    const float v0 = static_cast<float>(lfm3p_clamp_u8(acc0)) * (1.0f / 127.5f) - 1.0f;
    const float v1 = static_cast<float>(lfm3p_clamp_u8(acc1)) * (1.0f / 127.5f) - 1.0f;
    const float v2 = static_cast<float>(lfm3p_clamp_u8(acc2)) * (1.0f / 127.5f) - 1.0f;
    const _Float16 h0 = static_cast<_Float16>(v0), h1 = static_cast<_Float16>(v1), h2 = static_cast<_Float16>(v2);
    if (a.t_mode != 2u) { row[0] = h0; row[512] = h1; row[1024] = h2; }
    if (a.t_mode != 1u) { row[256] = h0; row[768] = h1; row[1280] = h2; }
}
