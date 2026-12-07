#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_qwen4.h"

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_ple_gate_f16(Hix2Qwen4PleGateArgs args) {
    __shared__ float lds_red[8];
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t s = static_cast<uint32_t>(blockIdx.y);
    if (t >= args.m_tokens || s >= args.hc_count) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t H = args.hidden_size;
    const uint32_t HC = args.hc_count;
    const uint64_t stream_off = (static_cast<uint64_t>(t) * HC + s) * H;
    const uint64_t w_off = static_cast<uint64_t>(s) * H;

    hix2_qwen4_ple_gate_stream(
        reinterpret_cast<G_CPTR(uint16_t)>(args.h_in_va) + stream_off,
        reinterpret_cast<G_CPTR(uint16_t)>(args.key_va) + stream_off,
        reinterpret_cast<G_CPTR(uint16_t)>(args.value_va) + static_cast<uint64_t>(t) * H,
        reinterpret_cast<G_CPTR(uint16_t)>(args.norm_key_w_va) + w_off,
        reinterpret_cast<G_CPTR(uint16_t)>(args.norm_query_w_va) + w_off,
        reinterpret_cast<G_CPTR(uint16_t)>(args.norm_conv_w_va) + w_off,
        reinterpret_cast<G_PTR(uint16_t)>(args.gated_out_va) + stream_off,
        reinterpret_cast<G_PTR(uint16_t)>(args.conv_in_out_va) + stream_off,
        H, args.eps, tid, lds_red);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_ple_conv_add_f16(Hix2Qwen4PleConvAddArgs args) {
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (c >= args.total_dim) return;

    const uint32_t M = args.m_tokens;
    const uint32_t D = args.total_dim;
    const uint32_t K = args.kernel_size;
    const uint32_t dil = args.dilation;
    const uint32_t state_len = (K - 1u) * dil;

    G_PTR(uint16_t) h_io = reinterpret_cast<G_PTR(uint16_t)>(args.h_io_va);
    G_CPTR(uint16_t) gated = reinterpret_cast<G_CPTR(uint16_t)>(args.gated_va);
    G_CPTR(uint16_t) conv_in = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_in_va);
    G_CPTR(uint16_t) conv_w = reinterpret_cast<G_CPTR(uint16_t)>(args.conv_w_va) + static_cast<uint64_t>(c) * K;
    G_PTR(uint16_t) conv_st = reinterpret_cast<G_PTR(uint16_t)>(args.conv_state_io_va) + static_cast<uint64_t>(c) * state_len;

    for (uint32_t t = 0u; t < M; ++t) {
        float y = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>((K - 1u - k) * dil);
            float xv = 0.0f;
            if (src_t < 0) {
                const int32_t st_idx = static_cast<int32_t>(state_len) + src_t;
                if (st_idx >= 0) xv = hix2_h_bits2f(conv_st[st_idx]);
            } else {
                xv = hix2_h_bits2f(conv_in[static_cast<uint64_t>(src_t) * D + c]);
            }
            y += hix2_h_bits2f(conv_w[k]) * xv;
        }
        const float yr = hix2_round_f16_f(y);
        const float act = yr / (1.0f + expf(-yr));
        const uint64_t idx = static_cast<uint64_t>(t) * D + c;
        const float cur = hix2_h_bits2f(h_io[idx]);
        const float gv = hix2_h_bits2f(gated[idx]);
        h_io[idx] = hix2_f2h_bits(cur + gv + act);
    }

    if (args.update_state != 0u && state_len > 0u) {
        // Ascending j reads old_idx = j + M >= j + 1 when reading from conv_st, so zero overwrite hazard.
        for (uint32_t j = 0u; j < state_len; ++j) {
            const int32_t src_t = static_cast<int32_t>(M) - static_cast<int32_t>(state_len) + static_cast<int32_t>(j);
            uint16_t next_b = 0u;
            if (src_t < 0) {
                const int32_t old_idx = static_cast<int32_t>(state_len) + src_t;
                if (old_idx >= 0) next_b = conv_st[old_idx];
            } else {
                next_b = conv_in[static_cast<uint64_t>(src_t) * D + c];
            }
            conv_st[j] = next_b;
        }
    }
}
