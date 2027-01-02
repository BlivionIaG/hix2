// HIX2-KIR Next-Gen HI2-KV g16+u8rel (`hi2-8b+`, `hi2-6b+`) kernel emission (RDNA1/2/3).
#include "hix2_kir_rkv_u8rel.h"

extern "C" __global__ __launch_bounds__(hix2_kir::kRkvThreads)
void hix2_rkv_u8rel_encode_roundtrip_f32(Hix2RkvRoundtripArgs args) {
    hix2_kir::rkv_u8rel_encode_roundtrip_body(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kRkvThreads)
void hix2_rkv_u8rel_q8_dot_f32(Hix2RkvU8RelDotArgs args) {
    hix2_kir::rkv_u8rel_q8_dot_body(args);
}
