#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_wmma.h"

namespace {

struct V6CodeMeta {
    int n_words;
    int ks_c;
    int f_bits;
    int fam;
    int delta;
    int cb_pct;
};

static __constant__ const V6CodeMeta kV6CodeMeta[33] = {
    {12, 6, 0, 0, 0, 100},
    {16, 8, 0, 0, 0, 100},
    {20, 10, 0, 0, 0, 100},
    {20, 6, 1, 0, 4, 100},
    {20, 6, 1, 0, 6, 100},
    {22, 7, 1, 0, 4, 100},
    {24, 8, 1, 0, 3, 100},
    {24, 8, 1, 0, 6, 100},
    {24, 12, 0, 0, 0, 100},
    {32, 8, 2, 0, 2, 100},
    {34, 9, 2, 0, 2, 100},
    {28, 6, 2, 1, 3, 100},
    {28, 6, 2, 1, 4, 100},
    {32, 8, 2, 2, 4, 100},
    {16, 8, 0, 3, 0, 100},
    {22, 7, 1, 3, 16, 100},
    {24, 8, 1, 3, 20, 100},
    {26, 9, 1, 3, 16, 100},
    {30, 7, 2, 3, 10, 100},
    {24, 8, 1, 4, 20, 100},
    {26, 9, 1, 4, 16, 100},
    {34, 9, 2, 4, 10, 100},
    {48, 0, 0, 5, 0, 100},
    {64, 0, 0, 6, 0, 100},
    {40, 8, 3, 3, 6, 100},
    {40, 8, 3, 4, 8, 100},
    {42, 9, 3, 3, 6, 125},
    {42, 9, 3, 4, 8, 100},
    {48, 8, 4, 3, 3, 100},
    {48, 8, 4, 4, 4, 100},
    {56, 8, 5, 3, 2, 150},
    {56, 8, 5, 4, 2, 100},
    {56, 0, 0, 7, 0, 100},
};

__device__ __forceinline__ V6CodeMeta get_v6_code_meta(int cid) {
    if (cid >= 0 && cid < 33) return kV6CodeMeta[cid];
    return {64, 0, 0, 6, 0, 100};
}

static __constant__ const uint32_t kU24K0[4] = {0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu};
static __constant__ const uint32_t kU24K1[4] = {0xA3BAE7u, 0x541CA5u, 0x64AA37u, 0xB0A0D3u};

static constexpr uint32_t kP3A_100_W0 = 0x3D362C1Au;
static constexpr uint32_t kP3A_100_W1 = 0x66544A43u;
static constexpr uint32_t kP3B_100_W0 = 0x3F3B352Bu;
static constexpr uint32_t kP3B_100_W1 = 0x554B4541u;

static constexpr uint32_t kP3A_125_W0 = 0x3C342710u;
static constexpr uint32_t kP3A_125_W1 = 0x70594C44u;
static constexpr uint32_t kP3B_125_W0 = 0x3F3A3226u;
static constexpr uint32_t kP3B_125_W1 = 0x5A4E4641u;

static constexpr uint32_t kP3A_150_W0 = 0x3C312207u;
static constexpr uint32_t kP3A_150_W1 = 0x795E4F44u;
static constexpr uint32_t kP3B_150_W0 = 0x3E383020u;
static constexpr uint32_t kP3B_150_W1 = 0x60504842u;

static __constant__ const int8_t kCb4A_Vals[16] = {-54, -40, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 40, 54};
static __constant__ const int8_t kCb4B_Vals[16] = {-26, -18, -14, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 14, 18, 26};

__device__ __forceinline__ uint32_t v6_umul24(uint32_t x, uint32_t k) {
    return (x & 0xFFFFFFu) * k;
}

__device__ __forceinline__ int32_t v6_sdot4(uint32_t w, uint32_t x, int32_t acc) {
    return sdot4_i8(static_cast<int32_t>(w), static_cast<int32_t>(x), acc);
}

__device__ __forceinline__ int v6_clamp_i8(int v) {
    return (v < -127) ? -127 : ((v > 127) ? 127 : v);
}

__device__ __forceinline__ int v6_cb_byte_signed(uint32_t w0, uint32_t w1, int idx) {
    const uint32_t w = (idx < 4) ? w0 : w1;
    const int8_t v = static_cast<int8_t>(static_cast<uint8_t>((w >> (8 * (idx & 3))) & 0xFFu));
    return static_cast<int>(v);
}

template <int PHASE>
__device__ __forceinline__ uint32_t decode_u24_cid9_step(uint32_t x_win, uint32_t fw) {
    const uint32_t a = v6_umul24(x_win, kU24K0[PHASE]);
    const uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
    const uint32_t lo = a & 0x0F0F0F0Fu;
    uint32_t fw4;
    if constexpr (PHASE == 0) {
        fw4 = (fw << 2) & 0x0C0C0C0Cu;
    } else if constexpr (PHASE == 1) {
        fw4 = fw & 0x0C0C0C0Cu;
    } else if constexpr (PHASE == 2) {
        fw4 = (fw >> 2) & 0x0C0C0C0Cu;
    } else {
        fw4 = (fw >> 4) & 0x0C0C0C0Cu;
    }
    return ((hi + fw4 + 0x7A7A7A7Au) - lo) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t decode_u24_step_generic(
    const V6CodeMeta& meta,
    uint32_t x_win,
    uint32_t fw,
    int phase,
    bool has_cb3,
    uint32_t cb3_a0,
    uint32_t cb3_a1,
    uint32_t cb3_b0,
    uint32_t cb3_b1) {
    const uint32_t a = v6_umul24(x_win, kU24K0[phase]);
    if (meta.fam == 0) {
        const uint32_t hi = (a >> 4) & 0x0F0F0F0Fu;
        const uint32_t lo = a & 0x0F0F0F0Fu;
        const uint32_t sym = (meta.f_bits > 0) ? ((1u << meta.f_bits) - 1u) : 0u;
        const uint32_t hi_t = hi + fw * static_cast<uint32_t>(2 * meta.delta) + 0x80808080u;
        const uint32_t lo_t = lo + static_cast<uint32_t>(meta.delta * sym) * 0x01010101u;
        return (hi_t - lo_t) ^ 0x80808080u;
    }
    if (meta.fam == 1) {
        const uint32_t b = v6_umul24(x_win, kU24K1[phase]);
        const uint32_t pos = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t neg = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
        const uint32_t sym = (meta.f_bits > 0) ? ((1u << meta.f_bits) - 1u) : 0u;
        const uint32_t hi_t = pos + fw * static_cast<uint32_t>(2 * meta.delta) + 0x80808080u;
        const uint32_t lo_t = neg + static_cast<uint32_t>(meta.delta * sym) * 0x01010101u;
        return (hi_t - lo_t) ^ 0x80808080u;
    }
    if (meta.fam == 2) {
        const uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t r = c + (fw << 2);
        return (((r | 0x80808080u) - 0x15151515u) ^ 0x80808080u);
    }

    uint32_t out = 0u;
    const int fb = meta.f_bits;
    const int sym = (fb > 0) ? ((1 << fb) - 1) : 0;
    const int bias_asym = (fb >= 3) ? (1 << (fb - 1)) : 0;
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const uint32_t bk = (a >> (8 * lane)) & 0xFFu;
        int val = 0;
        if (meta.fam == 3) {
            const int ia = static_cast<int>((bk >> 5) & 7u);
            const int ib = static_cast<int>((bk >> 1) & 7u);
            if (has_cb3) {
                val = v6_cb_byte_signed(cb3_a0, cb3_a1, ia) + v6_cb_byte_signed(cb3_b0, cb3_b1, ib);
            } else {
                const uint32_t wa = (ia < 4)
                    ? ((meta.cb_pct == 125) ? kP3A_125_W0 : ((meta.cb_pct == 150) ? kP3A_150_W0 : kP3A_100_W0))
                    : ((meta.cb_pct == 125) ? kP3A_125_W1 : ((meta.cb_pct == 150) ? kP3A_150_W1 : kP3A_100_W1));
                const uint32_t wb = (ib < 4)
                    ? ((meta.cb_pct == 125) ? kP3B_125_W0 : ((meta.cb_pct == 150) ? kP3B_150_W0 : kP3B_100_W0))
                    : ((meta.cb_pct == 125) ? kP3B_125_W1 : ((meta.cb_pct == 150) ? kP3B_150_W1 : kP3B_100_W1));
                val = (static_cast<int>((wa >> (8 * (ia & 3))) & 0xFFu) - 64) +
                      (static_cast<int>((wb >> (8 * (ib & 3))) & 0xFFu) - 64);
            }
        } else {
            val = static_cast<int>(kCb4A_Vals[(bk >> 4) & 15u]) +
                  static_cast<int>(kCb4B_Vals[bk & 15u]);
        }
        const int f_lane = static_cast<int>((fw >> (8 * lane)) & 0xFFu);
        if (fb >= 3) {
            val += meta.delta * (f_lane - bias_asym);
        } else if (fb > 0) {
            val += meta.delta * (2 * f_lane - sym);
        }
        const uint8_t b = static_cast<uint8_t>(static_cast<int8_t>(v6_clamp_i8(val)));
        out |= static_cast<uint32_t>(b) << (8 * lane);
    }
    return out;
}

__device__ __forceinline__ uint32_t extract_fine_word_g(
    G_CPTR(uint32_t) wf,
    int stride,
    int fb,
    int t) {
    if (fb <= 0) return 0u;
    const int bit_pos = t * fb;
    const int wi = bit_pos >> 3;
    const int sb = bit_pos & 7;
    const int lo_b = (fb < (8 - sb)) ? fb : (8 - sb);
    const uint32_t lo_m = ((1u << lo_b) - 1u) * 0x01010101u;
    uint32_t val = (wf[wi * stride] >> sb) & lo_m;
    if (lo_b < fb) {
        const uint32_t hi_m = (((1u << (fb - lo_b)) - 1u) << lo_b) * 0x01010101u;
        val |= (wf[(wi + 1) * stride] << lo_b) & hi_m;
    }
    return val;
}

__device__ __forceinline__ int v6_div_blk(int kt, int tiles_per_blk) {
    if (tiles_per_blk == 8) return kt >> 3;
    if (tiles_per_blk == 16) return kt >> 4;
    if (tiles_per_blk == 32) return kt >> 5;
    return kt / tiles_per_blk;
}

template <bool HAS_BLK_SCALE>
struct V6RowAccum;

template <>
struct V6RowAccum<false> {
    int32_t acc[16];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = 0;
    }

    __device__ __forceinline__ void add_row(
        int r,
        int32_t r_acc,
        G_CPTR(uint16_t),
        int,
        int,
        int) {
        acc[0] += (r == 0) ? r_acc : 0;
        acc[1] += (r == 1) ? r_acc : 0;
        acc[2] += (r == 2) ? r_acc : 0;
        acc[3] += (r == 3) ? r_acc : 0;
        acc[4] += (r == 4) ? r_acc : 0;
        acc[5] += (r == 5) ? r_acc : 0;
        acc[6] += (r == 6) ? r_acc : 0;
        acc[7] += (r == 7) ? r_acc : 0;
        acc[8] += (r == 8) ? r_acc : 0;
        acc[9] += (r == 9) ? r_acc : 0;
        acc[10] += (r == 10) ? r_acc : 0;
        acc[11] += (r == 11) ? r_acc : 0;
        acc[12] += (r == 12) ? r_acc : 0;
        acc[13] += (r == 13) ? r_acc : 0;
        acc[14] += (r == 14) ? r_acc : 0;
        acc[15] += (r == 15) ? r_acc : 0;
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

    __device__ __forceinline__ void add_row(
        int r,
        int32_t r_acc,
        G_CPTR(uint16_t) blk_scale,
        int rt,
        int n_blk_k,
        int b) {
        const float bs = hix2_h_bits2f(blk_scale[(static_cast<size_t>(rt) * 16 + r) * n_blk_k + b]);
        const float fr = static_cast<float>(r_acc) * bs;
        acc[0] += (r == 0) ? fr : 0.0f;
        acc[1] += (r == 1) ? fr : 0.0f;
        acc[2] += (r == 2) ? fr : 0.0f;
        acc[3] += (r == 3) ? fr : 0.0f;
        acc[4] += (r == 4) ? fr : 0.0f;
        acc[5] += (r == 5) ? fr : 0.0f;
        acc[6] += (r == 6) ? fr : 0.0f;
        acc[7] += (r == 7) ? fr : 0.0f;
        acc[8] += (r == 8) ? fr : 0.0f;
        acc[9] += (r == 9) ? fr : 0.0f;
        acc[10] += (r == 10) ? fr : 0.0f;
        acc[11] += (r == 11) ? fr : 0.0f;
        acc[12] += (r == 12) ? fr : 0.0f;
        acc[13] += (r == 13) ? fr : 0.0f;
        acc[14] += (r == 14) ? fr : 0.0f;
        acc[15] += (r == 15) ? fr : 0.0f;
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

template <bool USE_SLC>
__device__ __forceinline__ uint32_t v6_load_u32_slc(G_CPTR(uint32_t) __restrict__ p) {
    if constexpr (USE_SLC) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool HAS_BLK_SCALE, bool USE_SLC = false>
__device__ __forceinline__ void dot_tile_plain8_soa(
    G_CPTR(uint32_t) codes,
    int rt,
    int kt,
    int n_kt,
    uint32_t x0,
    uint32_t x1,
    uint32_t x2,
    uint32_t x3,
    V6RowAccum<HAS_BLK_SCALE>& acc,
    G_CPTR(uint16_t) blk_scale,
    int n_blk_k,
    int b) {
    G_CPTR(uint32_t) base = codes + static_cast<size_t>(rt) * 64 * n_kt + kt;
    #pragma nounroll
    for (int r = 0; r < 16; ++r) {
        const uint32_t w0 = v6_load_u32_slc<USE_SLC>(base + (4 * r + 0) * n_kt);
        const uint32_t w1 = v6_load_u32_slc<USE_SLC>(base + (4 * r + 1) * n_kt);
        const uint32_t w2 = v6_load_u32_slc<USE_SLC>(base + (4 * r + 2) * n_kt);
        const uint32_t w3 = v6_load_u32_slc<USE_SLC>(base + (4 * r + 3) * n_kt);
        int32_t r_acc = 0;
        r_acc = v6_sdot4(w0, x0, r_acc);
        r_acc = v6_sdot4(w1, x1, r_acc);
        r_acc = v6_sdot4(w2, x2, r_acc);
        r_acc = v6_sdot4(w3, x3, r_acc);
        acc.add_row(r, r_acc, blk_scale, rt, n_blk_k, b);
    }
}

template <bool HAS_BLK_SCALE, bool USE_SLC = false>
__device__ __forceinline__ void dot_tile_cid9_soa(
    G_CPTR(uint32_t) codes,
    int rt,
    int kt,
    int n_kt,
    uint32_t x0,
    uint32_t x1,
    uint32_t x2,
    uint32_t x3,
    V6RowAccum<HAS_BLK_SCALE>& acc,
    G_CPTR(uint16_t) blk_scale,
    int n_blk_k,
    int b) {
    G_CPTR(uint32_t) base = codes + static_cast<size_t>(rt) * 32 * n_kt + kt;
    uint32_t prev = v6_load_u32_slc<USE_SLC>(base + 15 * n_kt);
    #pragma nounroll
    for (int r = 0; r < 16; ++r) {
        const uint32_t cw = v6_load_u32_slc<USE_SLC>(base + r * n_kt);
        const uint32_t fw = v6_load_u32_slc<USE_SLC>(base + (16 + r) * n_kt);
        const uint32_t s0 = hix2_v_perm_u32(prev, cw, 0x06050403u); // (prev<<8)|(cw>>24)
        const uint32_t s1 = hix2_v_perm_u32(prev, cw, 0x05040302u); // (prev<<16)|(cw>>16)
        const uint32_t s2 = cw >> 8;
        const uint32_t s3 = cw;
        prev = cw;
        int32_t r_acc = 0;
        r_acc = v6_sdot4(decode_u24_cid9_step<0>(s0, fw), x0, r_acc);
        r_acc = v6_sdot4(decode_u24_cid9_step<1>(s1, fw), x1, r_acc);
        r_acc = v6_sdot4(decode_u24_cid9_step<2>(s2, fw), x2, r_acc);
        r_acc = v6_sdot4(decode_u24_cid9_step<3>(s3, fw), x3, r_acc);
        acc.add_row(r, r_acc, blk_scale, rt, n_blk_k, b);
    }
}

template <bool HAS_BLK_SCALE, bool USE_SLC = false>
__device__ __forceinline__ void dot_tile_generic_g(
    G_CPTR(uint32_t) tile_ptr,
    int stride,
    int cid,
    bool has_cb3,
    uint32_t cb3_a0,
    uint32_t cb3_a1,
    uint32_t cb3_b0,
    uint32_t cb3_b1,
    uint32_t x0,
    uint32_t x1,
    uint32_t x2,
    uint32_t x3,
    V6RowAccum<HAS_BLK_SCALE>& acc,
    G_CPTR(uint16_t) blk_scale,
    int rt,
    int n_blk_k,
    int b) {
    const V6CodeMeta meta = get_v6_code_meta(cid);
    if (meta.fam == 6) {
        #pragma nounroll
        for (int r = 0; r < 16; ++r) {
            int32_t r_acc = 0;
            r_acc = v6_sdot4(v6_load_u32_slc<USE_SLC>(tile_ptr + (4 * r + 0) * stride), x0, r_acc);
            r_acc = v6_sdot4(v6_load_u32_slc<USE_SLC>(tile_ptr + (4 * r + 1) * stride), x1, r_acc);
            r_acc = v6_sdot4(v6_load_u32_slc<USE_SLC>(tile_ptr + (4 * r + 2) * stride), x2, r_acc);
            r_acc = v6_sdot4(v6_load_u32_slc<USE_SLC>(tile_ptr + (4 * r + 3) * stride), x3, r_acc);
            acc.add_row(r, r_acc, blk_scale, rt, n_blk_k, b);
        }
        return;
    }
    if (meta.fam == 5) {
        #pragma nounroll
        for (int r = 0; r < 16; ++r) {
            const uint32_t w0 = v6_load_u32_slc<USE_SLC>(tile_ptr + (3 * r + 0) * stride);
            const uint32_t w1 = v6_load_u32_slc<USE_SLC>(tile_ptr + (3 * r + 1) * stride);
            const uint32_t w2 = v6_load_u32_slc<USE_SLC>(tile_ptr + (3 * r + 2) * stride);
            const uint32_t u0 = w0 & 0x3F3F3F3Fu;
            const uint32_t u1 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x0F0F0F0Fu) << 2);
            const uint32_t u2 = ((w1 >> 4) & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4);
            const uint32_t u3 = (w2 >> 2) & 0x3F3F3F3Fu;
            int32_t r_acc = 0;
            r_acc = v6_sdot4((((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x0, r_acc);
            r_acc = v6_sdot4((((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x1, r_acc);
            r_acc = v6_sdot4((((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x2, r_acc);
            r_acc = v6_sdot4((((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), x3, r_acc);
            acc.add_row(r, r_acc, blk_scale, rt, n_blk_k, b);
        }
        return;
    }
    if (meta.fam == 7) {
        #pragma nounroll
        for (int g = 0; g < 8; ++g) {
            const int wb = 7 * g;
            const uint32_t w0 = v6_load_u32_slc<USE_SLC>(tile_ptr + (wb + 0) * stride);
            const uint32_t w1 = v6_load_u32_slc<USE_SLC>(tile_ptr + (wb + 1) * stride);
            const uint32_t w2 = v6_load_u32_slc<USE_SLC>(tile_ptr + (wb + 2) * stride);
            const uint32_t w3 = v6_load_u32_slc<USE_SLC>(tile_ptr + (wb + 3) * stride);
            const uint32_t w4 = v6_load_u32_slc<USE_SLC>(tile_ptr + (wb + 4) * stride);
            const uint32_t w5 = v6_load_u32_slc<USE_SLC>(tile_ptr + (wb + 5) * stride);
            const uint32_t w6 = v6_load_u32_slc<USE_SLC>(tile_ptr + (wb + 6) * stride);
            const uint32_t u0 = w0 & 0x7F7F7F7Fu;
            const uint32_t u1 = ((w0 >> 7) & 0x01010101u) | ((w1 & 0x3F3F3F3Fu) << 1);
            const uint32_t u2 = ((w1 >> 6) & 0x03030303u) | ((w2 & 0x1F1F1F1Fu) << 2);
            const uint32_t u3 = ((w2 >> 5) & 0x07070707u) | ((w3 & 0x0F0F0F0Fu) << 3);
            const uint32_t u4 = ((w3 >> 4) & 0x0F0F0F0Fu) | ((w4 & 0x07070707u) << 4);
            const uint32_t u5 = ((w4 >> 3) & 0x1F1F1F1Fu) | ((w5 & 0x03030303u) << 5);
            const uint32_t u6 = ((w5 >> 2) & 0x3F3F3F3Fu) | ((w6 & 0x01010101u) << 6);
            const uint32_t u7 = (w6 >> 1) & 0x7F7F7F7Fu;
            int32_t r0_acc = 0;
            r0_acc = v6_sdot4((((u0 | 0x80808080u) - 0x40404040u) ^ 0x80808080u), x0, r0_acc);
            r0_acc = v6_sdot4((((u1 | 0x80808080u) - 0x40404040u) ^ 0x80808080u), x1, r0_acc);
            r0_acc = v6_sdot4((((u2 | 0x80808080u) - 0x40404040u) ^ 0x80808080u), x2, r0_acc);
            r0_acc = v6_sdot4((((u3 | 0x80808080u) - 0x40404040u) ^ 0x80808080u), x3, r0_acc);
            int32_t r1_acc = 0;
            r1_acc = v6_sdot4((((u4 | 0x80808080u) - 0x40404040u) ^ 0x80808080u), x0, r1_acc);
            r1_acc = v6_sdot4((((u5 | 0x80808080u) - 0x40404040u) ^ 0x80808080u), x1, r1_acc);
            r1_acc = v6_sdot4((((u6 | 0x80808080u) - 0x40404040u) ^ 0x80808080u), x2, r1_acc);
            r1_acc = v6_sdot4((((u7 | 0x80808080u) - 0x40404040u) ^ 0x80808080u), x3, r1_acc);
            acc.add_row(2 * g + 0, r0_acc, blk_scale, rt, n_blk_k, b);
            acc.add_row(2 * g + 1, r1_acc, blk_scale, rt, n_blk_k, b);
        }
        return;
    }

    const int wc = (64 * meta.ks_c + 31) >> 5;
    const int bc = 64 * meta.ks_c;
    G_CPTR(uint32_t) wf = tile_ptr + wc * stride;
    #pragma nounroll
    for (int r = 0; r < 16; ++r) {
        int32_t r_acc = 0;
        #pragma nounroll
        for (int p = 0; p < 4; ++p) {
            const int t = r * 4 + p;
            int s = (t + 1) * meta.ks_c - 24;
            if (s < 0) s += bc;
            const int wi = s >> 5;
            const int sb = s & 31;
            const uint32_t w_hi = v6_load_u32_slc<USE_SLC>(tile_ptr + wi * stride);
            uint32_t x_win;
            if (sb <= 8) {
                x_win = (w_hi >> (8 - sb)) & 0xFFFFFFu;
            } else {
                const uint32_t w_lo = v6_load_u32_slc<USE_SLC>(tile_ptr + ((wi + 1 < wc) ? (wi + 1) : 0) * stride);
                x_win = ((w_hi << (sb - 8)) | (w_lo >> (40 - sb))) & 0xFFFFFFu;
            }
            const uint32_t fw = extract_fine_word_g(wf, stride, meta.f_bits, t);
            const uint32_t qw = decode_u24_step_generic(meta, x_win, fw, p, has_cb3, cb3_a0, cb3_a1, cb3_b0, cb3_b1);
            const uint32_t xv = (p == 0) ? x0 : ((p == 1) ? x1 : ((p == 2) ? x2 : x3));
            r_acc = v6_sdot4(qw, xv, r_acc);
        }
        acc.add_row(r, r_acc, blk_scale, rt, n_blk_k, b);
    }
}

__device__ __forceinline__ void decode_tile_to_lds_plain8_soa(
    G_CPTR(uint32_t) codes,
    int rt,
    int kt,
    int n_kt,
    uint32_t* lds_tile_ptr,
    int lds_stride) {
    G_CPTR(uint32_t) base = codes + static_cast<size_t>(rt) * 64 * n_kt + kt;
    #pragma nounroll
    for (int r = 0; r < 16; ++r) {
        uint32_t* dst = lds_tile_ptr + r * lds_stride;
        dst[0] = base[(4 * r + 0) * n_kt];
        dst[1] = base[(4 * r + 1) * n_kt];
        dst[2] = base[(4 * r + 2) * n_kt];
        dst[3] = base[(4 * r + 3) * n_kt];
    }
}

__device__ __forceinline__ void decode_tile_to_lds_cid9_soa(
    G_CPTR(uint32_t) codes,
    int rt,
    int kt,
    int n_kt,
    uint32_t* lds_tile_ptr,
    int lds_stride) {
    G_CPTR(uint32_t) base = codes + static_cast<size_t>(rt) * 32 * n_kt + kt;
    uint32_t prev = base[15 * n_kt];
    #pragma nounroll
    for (int r = 0; r < 16; ++r) {
        const uint32_t cw = base[r * n_kt];
        const uint32_t fw = base[(16 + r) * n_kt];
        const uint32_t s0 = hix2_v_perm_u32(prev, cw, 0x06050403u);
        const uint32_t s1 = hix2_v_perm_u32(prev, cw, 0x05040302u);
        const uint32_t s2 = cw >> 8;
        const uint32_t s3 = cw;
        prev = cw;
        uint32_t* dst = lds_tile_ptr + r * lds_stride;
        dst[0] = decode_u24_cid9_step<0>(s0, fw);
        dst[1] = decode_u24_cid9_step<1>(s1, fw);
        dst[2] = decode_u24_cid9_step<2>(s2, fw);
        dst[3] = decode_u24_cid9_step<3>(s3, fw);
    }
}

__device__ __forceinline__ void decode_tile_to_lds_generic_g(
    G_CPTR(uint32_t) tile_ptr,
    int stride,
    int cid,
    bool has_cb3,
    uint32_t cb3_a0,
    uint32_t cb3_a1,
    uint32_t cb3_b0,
    uint32_t cb3_b1,
    uint32_t* lds_tile_ptr,
    int lds_stride) {
    const V6CodeMeta meta = get_v6_code_meta(cid);
    if (meta.fam == 6) {
        #pragma nounroll
        for (int r = 0; r < 16; ++r) {
            uint32_t* dst = lds_tile_ptr + r * lds_stride;
            dst[0] = tile_ptr[(4 * r + 0) * stride];
            dst[1] = tile_ptr[(4 * r + 1) * stride];
            dst[2] = tile_ptr[(4 * r + 2) * stride];
            dst[3] = tile_ptr[(4 * r + 3) * stride];
        }
        return;
    }
    if (meta.fam == 5) {
        #pragma nounroll
        for (int r = 0; r < 16; ++r) {
            const uint32_t w0 = tile_ptr[(3 * r + 0) * stride];
            const uint32_t w1 = tile_ptr[(3 * r + 1) * stride];
            const uint32_t w2 = tile_ptr[(3 * r + 2) * stride];
            const uint32_t u0 = w0 & 0x3F3F3F3Fu;
            const uint32_t u1 = ((w0 >> 6) & 0x03030303u) | ((w1 & 0x0F0F0F0Fu) << 2);
            const uint32_t u2 = ((w1 >> 4) & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4);
            const uint32_t u3 = (w2 >> 2) & 0x3F3F3F3Fu;
            uint32_t* dst = lds_tile_ptr + r * lds_stride;
            dst[0] = (((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            dst[1] = (((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            dst[2] = (((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            dst[3] = (((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        return;
    }
    if (meta.fam == 7) {
        #pragma nounroll
        for (int g = 0; g < 8; ++g) {
            const int b = 7 * g;
            const uint32_t w0 = tile_ptr[(b + 0) * stride];
            const uint32_t w1 = tile_ptr[(b + 1) * stride];
            const uint32_t w2 = tile_ptr[(b + 2) * stride];
            const uint32_t w3 = tile_ptr[(b + 3) * stride];
            const uint32_t w4 = tile_ptr[(b + 4) * stride];
            const uint32_t w5 = tile_ptr[(b + 5) * stride];
            const uint32_t w6 = tile_ptr[(b + 6) * stride];
            uint32_t* d0 = lds_tile_ptr + (2 * g + 0) * lds_stride;
            uint32_t* d1 = lds_tile_ptr + (2 * g + 1) * lds_stride;
            const uint32_t u0 = w0 & 0x7F7F7F7Fu;
            const uint32_t u1 = ((w0 >> 7) & 0x01010101u) | ((w1 & 0x3F3F3F3Fu) << 1);
            const uint32_t u2 = ((w1 >> 6) & 0x03030303u) | ((w2 & 0x1F1F1F1Fu) << 2);
            const uint32_t u3 = ((w2 >> 5) & 0x07070707u) | ((w3 & 0x0F0F0F0Fu) << 3);
            d0[0] = (((u0 | 0x80808080u) - 0x40404040u) ^ 0x80808080u);
            d0[1] = (((u1 | 0x80808080u) - 0x40404040u) ^ 0x80808080u);
            d0[2] = (((u2 | 0x80808080u) - 0x40404040u) ^ 0x80808080u);
            d0[3] = (((u3 | 0x80808080u) - 0x40404040u) ^ 0x80808080u);
            const uint32_t u4 = ((w3 >> 4) & 0x0F0F0F0Fu) | ((w4 & 0x07070707u) << 4);
            const uint32_t u5 = ((w4 >> 3) & 0x1F1F1F1Fu) | ((w5 & 0x03030303u) << 5);
            const uint32_t u6 = ((w5 >> 2) & 0x3F3F3F3Fu) | ((w6 & 0x01010101u) << 6);
            const uint32_t u7 = (w6 >> 1) & 0x7F7F7F7Fu;
            d1[0] = (((u4 | 0x80808080u) - 0x40404040u) ^ 0x80808080u);
            d1[1] = (((u5 | 0x80808080u) - 0x40404040u) ^ 0x80808080u);
            d1[2] = (((u6 | 0x80808080u) - 0x40404040u) ^ 0x80808080u);
            d1[3] = (((u7 | 0x80808080u) - 0x40404040u) ^ 0x80808080u);
        }
        return;
    }

    const int wc = (64 * meta.ks_c + 31) >> 5;
    const int bc = 64 * meta.ks_c;
    G_CPTR(uint32_t) wf = tile_ptr + wc * stride;
    #pragma nounroll
    for (int t = 0; t < 64; ++t) {
        int s = (t + 1) * meta.ks_c - 24;
        if (s < 0) s += bc;
        const int wi = s >> 5;
        const int sb = s & 31;
        const uint32_t w_hi = tile_ptr[wi * stride];
        uint32_t x_win;
        if (sb <= 8) {
            x_win = (w_hi >> (8 - sb)) & 0xFFFFFFu;
        } else {
            const uint32_t w_lo = tile_ptr[((wi + 1 < wc) ? (wi + 1) : 0) * stride];
            x_win = ((w_hi << (sb - 8)) | (w_lo >> (40 - sb))) & 0xFFFFFFu;
        }
        const uint32_t fw = extract_fine_word_g(wf, stride, meta.f_bits, t);
        lds_tile_ptr[(t >> 2) * lds_stride + (t & 3)] =
            decode_u24_step_generic(meta, x_win, fw, t & 3, has_cb3, cb3_a0, cb3_a1, cb3_b0, cb3_b1);
    }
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
    constexpr int kBK_KT = 8; // 128 K-elements = 32 uint32s (exact blk_k=128 alignment)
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
        for (int mi = 0; mi < kMTiles; ++mi) {
            acc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const int a_iters = (ci_count * kBK_KT + 127) >> 7;
    const int ucid = desc->uniform_cid;
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool has_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) tile_off = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
    G_CPTR(uint8_t) tile_cid = reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);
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
                if (is_soa && ucid == 23) {
                    decode_tile_to_lds_plain8_soa(codes, rt_t, kt_t, n_kt, lds_t_ptr, kLdsWStride);
                } else if (is_soa && ucid == 9) {
                    decode_tile_to_lds_cid9_soa(codes, rt_t, kt_t, n_kt, lds_t_ptr, kLdsWStride);
                } else {
                    const int tid_tile = rt_t * n_kt + kt_t;
                    G_CPTR(uint32_t) tile_ptr = is_soa
                        ? (codes + (static_cast<size_t>(rt_t) * desc->n_words) * n_kt + kt_t)
                        : (codes + tile_off[tid_tile]);
                    const int cid_t = is_soa ? ucid : static_cast<int>(tile_cid[tid_tile]);
                    decode_tile_to_lds_generic_g(
                        tile_ptr, is_soa ? n_kt : 1, cid_t, has_cb3,
                        desc->cb3_a_words[0], desc->cb3_a_words[1],
                        desc->cb3_b_words[0], desc->cb3_b_words[1],
                        lds_t_ptr, kLdsWStride);
                }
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
            const hix2_i32x4 b0 = {
                static_cast<int>(wv0.x), static_cast<int>(wv0.y),
                static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
            const uint4 av0 = *reinterpret_cast<const uint4*>(&lds_a[buf][l16][step * 4]);
            const hix2_i32x4 a0 = {
                static_cast<int>(av0.x), static_cast<int>(av0.y),
                static_cast<int>(av0.z), static_cast<int>(av0.w)};
            acc[0] = hix2_wmma_i32_s8(a0, b0, acc[0]);
            if constexpr (kMTiles > 1) {
                if (n_m_tiles > 1) {
                    const uint4 av1 = *reinterpret_cast<const uint4*>(&lds_a[buf][16u + l16][step * 4]);
                    const hix2_i32x4 a1 = {
                        static_cast<int>(av1.x), static_cast<int>(av1.y),
                        static_cast<int>(av1.z), static_cast<int>(av1.w)};
                    acc[1] = hix2_wmma_i32_s8(a1, b0, acc[1]);
                }
            }
        }
        if constexpr (HAS_BLK_SCALE) {
            const int blk_idx = v6_div_blk(kt_base, tiles_per_blk);
            const float bs0 = valid0 ? hix2_h_bits2f(blk_scale[static_cast<size_t>(row0) * n_blk_k + blk_idx]) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                if (kMTiles == 1 || mi < n_m_tiles) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        facc[mi][i] += static_cast<float>(acc[mi][i]) * bs0;
                    }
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
                    if (pid >= 0) {
                        const float xm = sh_xsc[m];
                        const int64_t dst_row = static_cast<int64_t>(pid) * out_stride;
                        const float v0 = HAS_BLK_SCALE ? facc[mi][i] : static_cast<float>(acc[mi][i]);
                        if (valid0) out_f32[dst_row + row0] = v0 * (sc0 * xm);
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
                        const float v0 = HAS_BLK_SCALE ? facc[mi][i] : static_cast<float>(acc[mi][i]);
                        if (valid0) out_f16[dst_row + row0] = hix2_f2h_bits(v0 * (sc0 * xm));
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
    uint32_t (&lds_a)[BM][68],
    uint32_t (&lds_w)[64][68],
    const int32_t (&sh_id)[BM],
    const int32_t (&sh_xrow)[BM],
    const float (&sh_xsc)[BM]) {
    constexpr int kBK_KT = 16;  // 256 K-elements = 64 uint32s
    constexpr int kLdsWStride = 68;
    const int tid = static_cast<int>(threadIdx.x);
    const int r_loc = tid >> 4;  // 0..3
    const int kt_loc = tid & 15; // 0..15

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
    const int tw = tid >> 4;     // 0..3 -> 8 tokens (or 4 tokens when BM=16)
    const int tc = tid & 15;     // 0..15 -> 4 output rows each = 64 rows
    constexpr int kRowsPerTw = BM / 4; // 8 (BM=32) or 4 (BM=16)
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
    const int a_iters = (nrg * kRowsPerTw * 16 + 63) >> 6;
#endif
    const int ucid = desc->uniform_cid;
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool has_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) tile_off = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
    G_CPTR(uint8_t) tile_cid = reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);
    G_CPTR(int8_t) x_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);

    for (int kt_base = 0; kt_base < n_kt; kt_base += kBK_KT) {
        for (int i = 0; i < a_iters; ++i) {
            const int idx = tid + i * 64;
            const int mr = idx >> 4;
            const int ch = idx & 15;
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
        uint32_t* lds_t_ptr = &lds_w[r_loc * 16][kt_loc * 4];
        if (rt_t < n_rt && kt_t < n_kt) {
            if (is_soa && ucid == 23) {
                decode_tile_to_lds_plain8_soa(codes, rt_t, kt_t, n_kt, lds_t_ptr, kLdsWStride);
            } else if (is_soa && ucid == 9) {
                decode_tile_to_lds_cid9_soa(codes, rt_t, kt_t, n_kt, lds_t_ptr, kLdsWStride);
            } else {
                const int tid_tile = rt_t * n_kt + kt_t;
                G_CPTR(uint32_t) tile_ptr = is_soa
                    ? (codes + (static_cast<size_t>(rt_t) * desc->n_words) * n_kt + kt_t)
                    : (codes + tile_off[tid_tile]);
                const int cid_t = is_soa ? ucid : static_cast<int>(tile_cid[tid_tile]);
                decode_tile_to_lds_generic_g(
                    tile_ptr, is_soa ? n_kt : 1, cid_t, has_cb3,
                    desc->cb3_a_words[0], desc->cb3_a_words[1],
                    desc->cb3_b_words[0], desc->cb3_b_words[1],
                    lds_t_ptr, kLdsWStride);
            }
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
        __syncthreads();

#if defined(HIX2_RDNA3)
        {
            const int rem_kt = n_kt - kt_base;
            const int n_steps = (rem_kt < kBK_KT) ? rem_kt : kBK_KT;
            auto run_wmma_range = [&](int s_lo, int s_hi) {
                #pragma nounroll
                for (int step = s_lo; step < s_hi; ++step) {
                    const uint4 av0 = *reinterpret_cast<const uint4*>(&lds_a[l16][step * 4]);
                    const hix2_i32x4 a0 = {
                        static_cast<int>(av0.x), static_cast<int>(av0.y),
                        static_cast<int>(av0.z), static_cast<int>(av0.w)};
                    const uint4 wv0 = *reinterpret_cast<const uint4*>(&lds_w[wave * 32 + l16][step * 4]);
                    const hix2_i32x4 b0 = {
                        static_cast<int>(wv0.x), static_cast<int>(wv0.y),
                        static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
                    const uint4 wv1 = *reinterpret_cast<const uint4*>(&lds_w[wave * 32 + 16u + l16][step * 4]);
                    const hix2_i32x4 b1 = {
                        static_cast<int>(wv1.x), static_cast<int>(wv1.y),
                        static_cast<int>(wv1.z), static_cast<int>(wv1.w)};
                    acc[0][0] = hix2_wmma_i32_s8(a0, b0, acc[0][0]);
                    acc[0][1] = hix2_wmma_i32_s8(a0, b1, acc[0][1]);
                    if constexpr (kMTiles > 1) {
                        if (n_m_tiles > 1) {
                            const uint4 av1 = *reinterpret_cast<const uint4*>(&lds_a[16u + l16][step * 4]);
                            const hix2_i32x4 a1 = {
                                static_cast<int>(av1.x), static_cast<int>(av1.y),
                                static_cast<int>(av1.z), static_cast<int>(av1.w)};
                            acc[1][0] = hix2_wmma_i32_s8(a1, b0, acc[1][0]);
                            acc[1][1] = hix2_wmma_i32_s8(a1, b1, acc[1][1]);
                        }
                    }
                }
            };

            if constexpr (HAS_BLK_SCALE) {
                auto flush_wmma_blk = [&](int blk_idx) {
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
                        acc[mi][0] = {0, 0, 0, 0, 0, 0, 0, 0};
                        acc[mi][1] = {0, 0, 0, 0, 0, 0, 0, 0};
                    }
                };
                #pragma unroll
                for (int mi = 0; mi < kMTiles; ++mi) {
                    acc[mi][0] = {0, 0, 0, 0, 0, 0, 0, 0};
                    acc[mi][1] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
                const int b0 = v6_div_blk(kt_base, tiles_per_blk);
                const int b1 = v6_div_blk(kt_base + 8, tiles_per_blk);
                const int n0 = (n_steps < 8) ? n_steps : 8;
                run_wmma_range(0, n0);
                if (n_steps <= 8 || b0 != b1) {
                    flush_wmma_blk(b0);
                }
                if (n_steps > 8) {
                    run_wmma_range(8, n_steps);
                    flush_wmma_blk(b1);
                }
            } else {
                run_wmma_range(0, n_steps);
            }
        }
#else
        if (tw < nrg) {
            const int rem_kt = n_kt - kt_base;
            const int k_words = (rem_kt < kBK_KT) ? (rem_kt * 4) : 64;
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
                        acc[mi][0] = v6_sdot4(w0, av, acc[mi][0]);
                        acc[mi][1] = v6_sdot4(w1, av, acc[mi][1]);
                        acc[mi][2] = v6_sdot4(w2, av, acc[mi][2]);
                        acc[mi][3] = v6_sdot4(w3, av, acc[mi][3]);
                    }
                }
            };

            if constexpr (HAS_BLK_SCALE) {
                auto flush_sdot_blk = [&](int blk_idx) {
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
                            acc[mi][j] = 0;
                        }
                    }
                };
                #pragma unroll
                for (int mi = 0; mi < kRowsPerTw; ++mi) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[mi][j] = 0;
                }
                const int b0 = v6_div_blk(kt_base, tiles_per_blk);
                const int b1 = v6_div_blk(kt_base + 8, tiles_per_blk);
                const int kw0 = (k_words < 32) ? k_words : 32;
                run_sdot_range(0, kw0);
                if (k_words <= 32 || b0 != b1) {
                    flush_sdot_blk(b0);
                }
                if (k_words > 32) {
                    run_sdot_range(32, k_words);
                    flush_sdot_blk(b1);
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
    if (tw >= nrg) return;
    if (row0 >= total_rows) return;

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
    constexpr int kBN_RT = 4;   // 64 rows per CTA
    constexpr int kLdsAStride = 68;
    constexpr int kLdsWStride = 68;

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
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va);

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

    const int n_rt = static_cast<int>(desc->r_total / HIX2_HI2V6_TILE_H);
    const int n_kt = static_cast<int>(desc->k_cols / HIX2_HI2V6_TILE_W);
    const int k = static_cast<int>(desc->k_cols);
    const int rt_base = static_cast<int>(by) * kBN_RT;
    if (rt_base >= n_rt) return;

#if defined(HIX2_RDNA3)
    constexpr int kR3LdsStride = 36;
    __shared__ uint32_t lds_a[2][BM][kR3LdsStride];
    __shared__ uint32_t lds_w[2][kBN_RT * 16][kR3LdsStride];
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

} // namespace

// ---------------------------------------------------------------------------
// 1. Wave32 Decode GEMV (M <= 8, dense & MoE direct): zero LDS, zero flat
// ---------------------------------------------------------------------------
template <bool HAS_BLK_SCALE>
__device__ __forceinline__ void v6_gemv_a8_epilogue(
    Hix2V5GemvA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t pid,
    uint32_t xrow,
    uint32_t lane,
    const V6RowAccum<HAS_BLK_SCALE>& acc) {
    const float my_row_acc = acc.reduce(lane);

    if (lane < 16u) {
        const uint32_t row = rt * 16u + lane;
        const float xs = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[xrow];
        const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
        const float rs = apply_rs ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row] : 1.0f;
        const float val = my_row_acc * (xs * rs);
        const uint64_t dst_idx = static_cast<uint64_t>(pid) * args.out_stride + row;
        if (args.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(args.out_va)[dst_idx] = val;
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[dst_idx] = hix2_f2h_bits(val);
        }
    }
}

template <bool HAS_BLK_SCALE, bool USE_SLC = false>
__device__ __forceinline__ void v6_gemv_a8_body(
    Hix2V5GemvA8Args args,
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    uint32_t pid,
    uint32_t xrow,
    uint32_t lane,
    int n_kt) {
    G_CPTR(uint32_t) x_i8x4 = reinterpret_cast<G_CPTR(uint32_t)>(
        reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va) + static_cast<uint64_t>(xrow) * desc->k_cols);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint16_t) blk_scale = HAS_BLK_SCALE ? reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) : nullptr;
    const int tiles_per_blk = HAS_BLK_SCALE ? static_cast<int>(desc->blk_k / HIX2_HI2V6_TILE_W) : 0;
    const int n_blk_k = HAS_BLK_SCALE ? (n_kt / tiles_per_blk) : 0;

    V6RowAccum<HAS_BLK_SCALE> acc;
    acc.zero();

    const int ucid = desc->uniform_cid;
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    if (is_soa && ucid == 23) {
        #pragma nounroll
        for (int kt = static_cast<int>(lane); kt < n_kt; kt += 32) {
            G_CPTR(uint32_t) xp = x_i8x4 + kt * 4;
            const int b = HAS_BLK_SCALE ? v6_div_blk(kt, tiles_per_blk) : 0;
            dot_tile_plain8_soa<HAS_BLK_SCALE, USE_SLC>(codes, static_cast<int>(rt), kt, n_kt, xp[0], xp[1], xp[2], xp[3], acc, blk_scale, n_blk_k, b);
        }
    } else if (is_soa && ucid == 9) {
        #pragma nounroll
        for (int kt = static_cast<int>(lane); kt < n_kt; kt += 32) {
            G_CPTR(uint32_t) xp = x_i8x4 + kt * 4;
            const int b = HAS_BLK_SCALE ? v6_div_blk(kt, tiles_per_blk) : 0;
            dot_tile_cid9_soa<HAS_BLK_SCALE, USE_SLC>(codes, static_cast<int>(rt), kt, n_kt, xp[0], xp[1], xp[2], xp[3], acc, blk_scale, n_blk_k, b);
        }
    } else {
        const bool has_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
        G_CPTR(uint32_t) tile_off = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
        G_CPTR(uint8_t) tile_cid = reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);
        #pragma nounroll
        for (int kt = static_cast<int>(lane); kt < n_kt; kt += 32) {
            G_CPTR(uint32_t) xp = x_i8x4 + kt * 4;
            const int tid_tile = static_cast<int>(rt) * n_kt + kt;
            G_CPTR(uint32_t) tile_ptr = is_soa
                ? (codes + (static_cast<size_t>(rt) * desc->n_words) * n_kt + kt)
                : (codes + tile_off[tid_tile]);
            const int cid_t = is_soa ? ucid : static_cast<int>(tile_cid[tid_tile]);
            const int b = HAS_BLK_SCALE ? v6_div_blk(kt, tiles_per_blk) : 0;
            dot_tile_generic_g<HAS_BLK_SCALE, USE_SLC>(
                tile_ptr, is_soa ? n_kt : 1, cid_t, has_cb3,
                desc->cb3_a_words[0], desc->cb3_a_words[1],
                desc->cb3_b_words[0], desc->cb3_b_words[1],
                xp[0], xp[1], xp[2], xp[3], acc, blk_scale, static_cast<int>(rt), n_blk_k, b);
        }
    }
    v6_gemv_a8_epilogue<HAS_BLK_SCALE>(args, desc, rt, pid, xrow, lane, acc);
}

extern "C" __global__ __launch_bounds__(32, 8)
void hix2_v6_gemv_a8(Hix2V5GemvA8Args args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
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
    if (static_cast<int>(rt) >= n_rt) return;

#if defined(HIX2_RDNA3)
    const bool use_slc = (args.use_slc != 0u);
    if (desc->blk_scale_va != 0ull) {
        if (use_slc) {
            v6_gemv_a8_body<true, true>(args, desc, rt, pid, xrow, lane, n_kt);
        } else {
            v6_gemv_a8_body<true, false>(args, desc, rt, pid, xrow, lane, n_kt);
        }
    } else {
        if (use_slc) {
            v6_gemv_a8_body<false, true>(args, desc, rt, pid, xrow, lane, n_kt);
        } else {
            v6_gemv_a8_body<false, false>(args, desc, rt, pid, xrow, lane, n_kt);
        }
    }
#else
    if (desc->blk_scale_va != 0ull) {
        v6_gemv_a8_body<true, false>(args, desc, rt, pid, xrow, lane, n_kt);
    } else {
        v6_gemv_a8_body<false, false>(args, desc, rt, pid, xrow, lane, n_kt);
    }
#endif
}

// ---------------------------------------------------------------------------
// 2. Prefill & MoE Aligned GEMM (BM=32 / BM=16, BN=64)
// ---------------------------------------------------------------------------
#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128, 2)
#else
extern "C" __global__ __launch_bounds__(64, 2)
#endif
void hix2_v6_gemm_a8(Hix2V5GemmA8Args args) {
    v6_gemm_a8_impl<32>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(128, 2)
#else
extern "C" __global__ __launch_bounds__(64, 2)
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
