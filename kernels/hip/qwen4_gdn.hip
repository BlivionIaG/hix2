#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_hi2_v5.h"
#include "hix2_qwen4.h"

#define block_sum_128 hix2_block_sum_128_f32

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_conv_silu_f16(Hix2Qwen4GdnConvSiluArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.channels || args.kernel_size != 4u) return;

    const uint32_t C = args.channels;
    const uint32_t M = args.m_tokens;
    G_PTR(uint16_t) qkv = reinterpret_cast<G_PTR(uint16_t)>(args.qkv_io_va);
    G_CPTR(uint16_t) cw = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * 4u;
    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_io_va) + static_cast<uint64_t>(c) * 3u;

    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);

    uint16_t h0 = st[0];
    uint16_t h1 = st[1];
    uint16_t h2 = st[2];

    for (uint32_t t = 0u; t < M; ++t) {
        const uint64_t idx = static_cast<uint64_t>(t) * C + c;
        const uint16_t x_b = qkv[idx];
        const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) +
                        w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(x_b);
        h0 = h1;
        h1 = h2;
        h2 = x_b;
        const float act = y / (1.0f + expf(-y));
        qkv[idx] = hix2_f2h_bits(act);
    }

    if (args.update_state != 0u) {
        st[0] = h0;
        st[1] = h1;
        st[2] = h2;
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_step_f32(Hix2Qwen4GdnStepArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    if (hv >= args.num_v_heads || args.head_dim != 128u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_y[128];
    __shared__ float s_red[8];
    __shared__ float s_yred[4];

    const uint32_t hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint32_t k_off = args.num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + args.num_v_heads * 128u;
    const uint32_t z_stride = args.num_v_heads * 128u;

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va);
    G_CPTR(uint16_t) z_base = reinterpret_cast<G_CPTR(uint16_t)>(args.z_va);
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(args.a_log_va);
    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va);
    G_CPTR(uint16_t) norm_w_p = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_PTR(float) state_base = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                              static_cast<uint64_t>(hv) * 128u * 128u;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);
    const float nw = hix2_h_bits2f(norm_w_p[tid]);

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        G_CPTR(uint16_t) qkv_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride;
        const float qf = hix2_h_bits2f(qkv_row[hk * 128u + tid]);
        const float kf = hix2_h_bits2f(qkv_row[k_off + hk * 128u + tid]);

        const float q_w = hix2_wave_sum_f32(qf * qf);
        const float k_w = hix2_wave_sum_f32(kf * kf);
        if (lane == 0) {
            s_red[wave] = q_w;
            s_red[4 + wave] = k_w;
        }
        __syncthreads();
        const float inv_q = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + args.eps) * args.q_scale;
        const float inv_k = rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) + args.eps);
        s_q[tid] = qf * inv_q;
        s_k[tid] = kf * inv_k;
        __syncthreads();

        const float av = hix2_h_bits2f(a_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float bv = hix2_h_bits2f(b_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        const float decay = expf(neg_exp_a_log * sp);
        const float beta = 1.0f / (1.0f + expf(-bv));

        const f32x4 k4 = *reinterpret_cast<const f32x4*>(&s_k[lane * 4]);
        const f32x4 q4 = *reinterpret_cast<const f32x4*>(&s_q[lane * 4]);
        G_CPTR(uint16_t) v_row = qkv_row + v_off + hv * 128u;

        for (int j = wave; j < 128; j += 4) {
            G_PTR(f32x4) s_ptr = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j) * 128u) + lane;
            f32x4 s4 = *s_ptr;
            s4 *= decay;
            const float v_pred = hix2_wave_sum_f32(
                s4[0] * k4[0] + s4[1] * k4[1] + s4[2] * k4[2] + s4[3] * k4[3]);
            const float vj = hix2_h_bits2f(v_row[j]);
            const float delta = beta * (vj - v_pred);
            s4 += delta * k4;
            if (args.update_state != 0u) {
                *s_ptr = s4;
            }
            const float yj = hix2_wave_sum_f32(
                s4[0] * q4[0] + s4[1] * q4[1] + s4[2] * q4[2] + s4[3] * q4[3]);
            if (lane == 0) {
                s_y[j] = yj;
            }
        }
        __syncthreads();

        const float yv = s_y[tid];
        const float inv_rms_y = rsqrtf(block_sum_128(yv * yv, wave, lane, s_yred) / 128.0f + args.eps);
        // CRITICAL: GDN RMSNormGated uses plain weight (NO +1), gated by output_gate_type.
        const float normed = (yv * inv_rms_y) * nw;
        const float zv = hix2_h_bits2f(z_base[static_cast<uint64_t>(t) * z_stride + hv * 128u + tid]);
        const float sig_z = 1.0f / (1.0f + expf(-zv));
        const float gate = (args.output_gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU) ? (zv * sig_z) : sig_z;
        out_base[static_cast<uint64_t>(t) * z_stride + hv * 128u + tid] = hix2_f2h_bits(normed * gate);
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_recurrence_f32(Hix2Qwen4GdnRecurrenceArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tile = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || tile >= 8u || args.head_dim != 128u || args.m_tokens == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[8];

    const uint32_t hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint32_t k_off = args.num_k_heads * 128u;
    const uint32_t v_off = 2u * k_off;
    const uint32_t qkv_stride = v_off + args.num_v_heads * 128u;

    G_CPTR(uint16_t) qkv_base = reinterpret_cast<G_CPTR(uint16_t)>(args.qkv_va);
    G_CPTR(uint16_t) a_base = reinterpret_cast<G_CPTR(uint16_t)>(args.a_va);
    G_CPTR(uint16_t) b_base = reinterpret_cast<G_CPTR(uint16_t)>(args.b_va);
    G_CPTR(float) a_log_p = reinterpret_cast<G_CPTR(float)>(args.a_log_va);
    G_CPTR(uint16_t) dt_bias_p = reinterpret_cast<G_CPTR(uint16_t)>(args.dt_bias_va);
    G_PTR(float) state_base = reinterpret_cast<G_PTR(float)>(args.state_io_va) +
                              static_cast<uint64_t>(hv) * 128u * 128u;
    G_PTR(float) y_raw_base = reinterpret_cast<G_PTR(float)>(args.y_raw_va);

    const float neg_exp_a_log = -expf(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);

    const uint32_t j0 = tile * 16u + static_cast<uint32_t>(wave);
    const uint32_t j1 = j0 + 4u;
    const uint32_t j2 = j0 + 8u;
    const uint32_t j3 = j0 + 12u;

    G_PTR(f32x4) p0 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j0) * 128u) + lane;
    G_PTR(f32x4) p1 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j1) * 128u) + lane;
    G_PTR(f32x4) p2 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j2) * 128u) + lane;
    G_PTR(f32x4) p3 = reinterpret_cast<G_PTR(f32x4)>(state_base + static_cast<uint64_t>(j3) * 128u) + lane;

    f32x4 s0 = *p0;
    f32x4 s1 = *p1;
    f32x4 s2 = *p2;
    f32x4 s3 = *p3;

    auto step_row = [&](f32x4& sr, uint32_t j, G_CPTR(uint16_t) v_row, G_PTR(float) y_row,
                        f32x4 k4, f32x4 q4, float decay, float beta) {
        sr *= decay;
        const float v_pred = hix2_wave_sum_f32(
            sr[0] * k4[0] + sr[1] * k4[1] + sr[2] * k4[2] + sr[3] * k4[3]);
        const float vj = hix2_h_bits2f(v_row[j]);
        const float delta = beta * (vj - v_pred);
        sr += delta * k4;
        const float yj = hix2_wave_sum_f32(
            sr[0] * q4[0] + sr[1] * q4[1] + sr[2] * q4[2] + sr[3] * q4[3]);
        if (lane == 0) {
            y_row[j] = yj;
        }
    };

    for (uint32_t t = 0u; t < args.m_tokens; ++t) {
        G_CPTR(uint16_t) qkv_row = qkv_base + static_cast<uint64_t>(t) * qkv_stride;
        const float qf = hix2_h_bits2f(qkv_row[hk * 128u + tid]);
        const float kf = hix2_h_bits2f(qkv_row[k_off + hk * 128u + tid]);

        const float q_w = hix2_wave_sum_f32(qf * qf);
        const float k_w = hix2_wave_sum_f32(kf * kf);
        if (lane == 0) {
            s_red[wave] = q_w;
            s_red[4 + wave] = k_w;
        }
        __syncthreads();
        const float inv_q = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + args.eps) * args.q_scale;
        const float inv_k = rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) + args.eps);
        s_q[tid] = qf * inv_q;
        s_k[tid] = kf * inv_k;
        __syncthreads();

        const float av = hix2_h_bits2f(a_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float bv = hix2_h_bits2f(b_base[static_cast<uint64_t>(t) * args.num_v_heads + hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log1pf(expf(x_dt));
        const float decay = expf(neg_exp_a_log * sp);
        const float beta = 1.0f / (1.0f + expf(-bv));

        const f32x4 k4 = *reinterpret_cast<const f32x4*>(&s_k[lane * 4]);
        const f32x4 q4 = *reinterpret_cast<const f32x4*>(&s_q[lane * 4]);
        G_CPTR(uint16_t) v_row = qkv_row + v_off + hv * 128u;
        G_PTR(float) y_row = y_raw_base + (static_cast<uint64_t>(t) * args.num_v_heads + hv) * 128u;

        step_row(s0, j0, v_row, y_row, k4, q4, decay, beta);
        step_row(s1, j1, v_row, y_row, k4, q4, decay, beta);
        step_row(s2, j2, v_row, y_row, k4, q4, decay, beta);
        step_row(s3, j3, v_row, y_row, k4, q4, decay, beta);
    }

    if (args.update_state != 0u) {
        *p0 = s0;
        *p1 = s1;
        *p2 = s2;
        *p3 = s3;
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_qwen4_gdn_norm_gate_f16(Hix2Qwen4GdnNormGateArgs args) {
    const uint32_t hv = static_cast<uint32_t>(blockIdx.x);
    const uint32_t t = static_cast<uint32_t>(blockIdx.y);
    if (hv >= args.num_v_heads || t >= args.m_tokens || args.head_dim != 128u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[4];

    const uint64_t elem_off = (static_cast<uint64_t>(t) * args.num_v_heads + hv) * 128u + tid;
    const float yv = reinterpret_cast<G_CPTR(float)>(args.y_raw_va)[elem_off];
    const float inv_rms_y = rsqrtf(block_sum_128(yv * yv, wave, lane, s_red) / 128.0f + args.eps);
    const float nw = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va)[tid]);
    const float zv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.z_va)[elem_off]);
    reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[elem_off] =
        hix2_qwen4_gdn_norm_gate_elem(yv, inv_rms_y, nw, zv, args.output_gate_type);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_gdn_norm_gate_fwht_i8(Hix2Qwen4GdnNormGateFwhtArgs args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.head_dim != 128u || args.num_v_heads == 0u || args.num_v_heads > 32u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float lds_tiles[4096];
    __shared__ float s_am[8];

    const uint32_t h_v = args.num_v_heads;
    const uint64_t tok_off = static_cast<uint64_t>(t) * h_v * 128u;
    G_CPTR(float) y_raw_t = reinterpret_cast<G_CPTR(float)>(args.y_raw_va) + tok_off;
    G_CPTR(uint16_t) z_t = reinterpret_cast<G_CPTR(uint16_t)>(args.z_va) + tok_off;
    G_CPTR(uint16_t) nw_p = reinterpret_cast<G_CPTR(uint16_t)>(args.norm_w_va);
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(args.inv_col_scale_va);
    G_PTR(int8_t) out_i8_t = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + tok_off;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    const uint2 nw_u2 = *reinterpret_cast<G_CPTR(uint2)>(nw_p + lane * 4u);
    const uint16_t* nw_h = reinterpret_cast<const uint16_t*>(&nw_u2);
    float nw4[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) nw4[i] = hix2_h_bits2f(nw_h[i]);

    float am = 0.0f;
    for (uint32_t hv = wave; hv < h_v; hv += 8u) {
        const uint32_t hv_base = hv * 128u;
        const uint32_t base_c = hv_base + lane * 4u;
        const float4 y4 = *reinterpret_cast<G_CPTR(float4)>(y_raw_t + base_c);
        lds_tiles[hv_base + lane * 4u + 0u] = y4.x;
        lds_tiles[hv_base + lane * 4u + 1u] = y4.y;
        lds_tiles[hv_base + lane * 4u + 2u] = y4.z;
        lds_tiles[hv_base + lane * 4u + 3u] = y4.w;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const float q0 = lds_tiles[hv_base + lane];
        const float q1 = lds_tiles[hv_base + 32u + lane];
        const float q2 = lds_tiles[hv_base + 64u + lane];
        const float q3 = lds_tiles[hv_base + 96u + lane];
        const float s0 = hix2_wave_sum_f32(q0 * q0);
        const float s1 = hix2_wave_sum_f32(q1 * q1);
        const float s2 = hix2_wave_sum_f32(q2 * q2);
        const float s3 = hix2_wave_sum_f32(q3 * q3);
        const float sq = s0 + s1 + s2 + s3;
        const float inv_rms_y = rsqrtf(sq / 128.0f + args.eps);

        const uint2 z_u2 = *reinterpret_cast<G_CPTR(uint2)>(z_t + base_c);
        const uint16_t* z_h = reinterpret_cast<const uint16_t*>(&z_u2);
        const float y_arr[4] = { y4.x, y4.y, y4.z, y4.w };
        float tmp[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t out_h = hix2_qwen4_gdn_norm_gate_elem(
                y_arr[i], inv_rms_y, nw4[i], hix2_h_bits2f(z_h[i]), args.output_gate_type);
            float v = hix2_h_bits2f(out_h);
            const uint32_t c = base_c + static_cast<uint32_t>(i);
            if (ics != nullptr) v *= hix2_h_bits2f(ics[c]);
            tmp[i] = v * hix2_rademacher_sign(args.seed, args.col_off + c);
        }
        hix2_fwht128_wave32_regs(tmp, lane);
        *reinterpret_cast<float4*>(lds_tiles + base_c) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(tmp[i]));
    }
    am = hix2_wave_max_f32(am);
    if (lane == 0u) s_am[wave] = am;
    __syncthreads();

    float tok_am = s_am[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;

    for (uint32_t hv = wave; hv < h_v; hv += 8u) {
        const uint32_t base_c = hv * 128u + lane * 4u;
        const float4 v = *reinterpret_cast<const float4*>(lds_tiles + base_c);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8_t + base_c) =
            hix2_v5_pack_i8x4(v.x, v.y, v.z, v.w, inv);
    }
    if (tid == 0u) out_sc[t] = tok_am * (1.0f / 127.0f);
}
