// HIX2-KIR-METAL Next-Gen HI2-KV g16+u8rel (`hi2-8b+`, `hi2-6b+`) kernel emission
// (Apple Silicon Metal 3.2 & 4.0). Mirror of kernels/hip/common/rkv_u8rel_emit.hip.
#include "hix2_metal_rkv_u8rel.h"

kernel void hix2_rkv_u8rel_encode_roundtrip_f32(
    constant Hix2RkvRoundtripArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]]) {
    const uint32_t lane = gid & 31u;
    const uint32_t head = gid >> 5;
    if (head >= a.n_heads || a.head_dim == 0u || (a.head_dim & 31u) != 0u) return;
    const uint32_t row_bytes = hix2_metal::rkv_u8rel_row_bytes(a.kv_mode, a.head_dim);
    if (row_bytes == 0u) return;
    device const float* in_row = reinterpret_cast<device const float*>(a.in_va) + uint64_t(head) * a.head_dim;
    device uint8_t* row_ptr = reinterpret_cast<device uint8_t*>(a.packed_va) + uint64_t(head) * row_bytes;
    device float* out_row = reinterpret_cast<device float*>(a.out_va) + uint64_t(head) * a.head_dim;
    const uint32_t n_chunks = a.head_dim >> 5;
    if (a.kv_mode == hix2_metal::kRkvModeHi2_8bU8Rel) {
        hix2_metal::rkv_u8rel_encode_head<8u, 32u>(in_row, a.head_dim, lane, row_ptr);
        simdgroup_barrier(mem_flags::mem_device);
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const float yh = hix2_metal::rkv_u8rel_decode_chunk32<8u, 32u>(row_ptr, c, a.head_dim, lane);
            out_row[c * 32u + lane] = hix2_metal::rkv_u8rel_rot_inv<8u, 32u>(yh, lane, c);
        }
    } else {
        hix2_metal::rkv_u8rel_encode_head<6u, 32u>(in_row, a.head_dim, lane, row_ptr);
        simdgroup_barrier(mem_flags::mem_device);
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const float yh = hix2_metal::rkv_u8rel_decode_chunk32<6u, 32u>(row_ptr, c, a.head_dim, lane);
            out_row[c * 32u + lane] = hix2_metal::rkv_u8rel_rot_inv<6u, 32u>(yh, lane, c);
        }
    }
}

kernel void hix2_rkv_u8rel_q8_dot_f32(
    constant Hix2RkvU8RelDotArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]]) {
    const uint32_t lane = gid & 31u;
    const uint32_t head = gid >> 5;
    if (head >= a.n_heads || a.head_dim == 0u || (a.head_dim & 31u) != 0u) return;
    const uint32_t bits = hix2_metal::rkv_u8rel_mode_bits(a.kv_mode);
    if (bits == 0u) return;
    const uint32_t row_bytes = hix2_metal::rkv_u8rel_row_bytes(a.kv_mode, a.head_dim);
    const uint32_t n_chunks = a.head_dim >> 5;
    const uint32_t n_g16 = a.head_dim >> 4;
    device const uint8_t* row_ptr = reinterpret_cast<device const uint8_t*>(a.packed_va) + uint64_t(head) * row_bytes;
    device const uint8_t* q_ptr = reinterpret_cast<device const uint8_t*>(a.q_i8_va) + uint64_t(head) * a.head_dim;
    device const float* qs_ptr = reinterpret_cast<device const float*>(a.q_scale_va) + uint64_t(head) * n_g16;
    const uint32_t tail_off = (bits == 8u)
        ? (a.head_dim + n_g16)
        : (n_chunks * hix2_metal::kRkv6bU8RelChunkBytes);
    const float head_s = float(as_type<half>(reinterpret_cast<device const uint16_t*>(row_ptr + tail_off)[0]));

    const uint32_t t = lane & 7u;
    const uint32_t c_sub = lane >> 3;
    float acc_f = 0.0f;
    for (uint32_t c = c_sub; c < n_chunks; c += 4u) {
        const uint32_t g16 = c * 2u + (t >> 2);
        const float s_q = qs_ptr[g16];
        const uint32_t q_w = reinterpret_cast<device const uint32_t*>(q_ptr + c * 32u)[t];
        uint32_t k_w = 0u;
        float rel_s = 0.0f;
        int32_t sum_q = 0;
        if (bits == 8u) {
            k_w = reinterpret_cast<device const uint32_t*>(row_ptr + c * 32u)[t];
            rel_s = hix2_metal::rkv_ue4m4_decode(uint32_t(row_ptr[a.head_dim + g16]));
        } else {
            device const uint8_t* cp = row_ptr + c * hix2_metal::kRkv6bU8RelChunkBytes;
            const uint16_t pk = reinterpret_cast<device const uint16_t*>(cp)[t];
            k_w = hix2_metal::rkv_u8rel_6b_unpack_i8x4(pk, cp[16u + t]);
            rel_s = hix2_metal::rkv_ue4m4_decode(uint32_t(cp[24u + (t >> 2)]));
            sum_q = int32_t(int8_t(q_w & 0xFFu)) +
                    int32_t(int8_t((q_w >> 8) & 0xFFu)) +
                    int32_t(int8_t((q_w >> 16) & 0xFFu)) +
                    int32_t(int8_t((q_w >> 24) & 0xFFu));
        }
        const int32_t dot4 = hix2_metal::rkv_u8rel_dot4_i8(q_w, k_w, 0);
        const float q_term = (bits == 6u)
            ? metal::fma(float(dot4), s_q, 0.5f * s_q * float(sum_q))
            : (float(dot4) * s_q);
        acc_f = metal::fma(rel_s, q_term, acc_f);
    }
    const float total = hix2_metal::rkv_wave_sum_asc_f32(acc_f) * head_s;
    if (lane == 0u) {
        reinterpret_cast<device float*>(a.out_va)[head] = total;
    }
}
