#pragma once
#include <metal_stdlib>
using namespace metal;
#define HIX2_FQ4_GROUP_SIZE 256u
#define HIX2_FQ4_LAYOUT_ROW_MAJOR 0u
#define HIX2_FQ4_LAYOUT_KTILE32 1u
struct Hix2Fq4Desc { uint64_t packed_va, scale_va, offset_va; uint32_t n_rows, k_cols, group_size, layout; };
struct Hix2Fq4EmbedLookupArgs { uint64_t packed_va, scale_va, offset_va, ids_va, out_va; uint32_t vocab_size, hidden_size, m_tokens, group_size; float scale_out; uint32_t pad; };
struct Hix2Fq4QuantA8Args { uint64_t x_va, out_i8_va, out_sc_va, out_gsum_va; uint32_t n_rows, k_cols, x_stride, group_size; };
struct Hix2Fq4GemvA8Args { uint64_t packed_va, scale_va, offset_va, x_i8_va, x_sc_va, x_gsum_va, out_va; uint32_t m_tokens, n_rows, k_cols, out_stride, group_size, out_f32, use_slc; float out_mult; uint32_t layout, split_k; };
struct Hix2Fq4GemmA8Args { uint64_t packed_va, scale_va, offset_va, x_i8_va, x_sc_va, x_gsum_va, out_va; uint32_t m_tokens, n_rows, k_cols, out_stride, group_size, out_f32, use_slc; float out_mult; uint32_t layout, split_k; };
struct Hix2Fq4Multi4Args { uint64_t packed_va[4], scale_va[4], offset_va[4], out_va[4]; uint32_t t32_end[4]; uint64_t x_i8_va, x_sc_va, x_gsum_va; uint32_t m_tokens, k_cols, group_size, out_f32, use_slc; float out_mult; };
