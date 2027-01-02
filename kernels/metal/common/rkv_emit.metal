// HIX2-KIR-METAL Unified Rotated KV-Cache (HI2-KV) round-trip kernel emission (Apple Silicon Metal 3.2 & 4.0).
#include "hix2_metal_rkv.h"

kernel void hix2_rkv_encode_roundtrip_f32(
    constant Hix2RkvRoundtripArgs& args [[buffer(0)]],
    uint gid [[thread_position_in_grid]]) {
    hix2_metal::rkv_encode_roundtrip_body(args, gid);
}
