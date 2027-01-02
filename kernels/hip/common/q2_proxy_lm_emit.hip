// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
#include "hix2_kir_q2_proxy_lm.h"

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_q2_proxy_lm_score_part(Hix2Q2ProxyLmScoreArgs args) {
    hix2_kir::q2_proxy_lm_score_part_impl<false>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_q2_proxy_lm_score_part_h8k(Hix2Q2ProxyLmScoreArgs args) {
    hix2_kir::q2_proxy_lm_score_part_impl<true>(args);
}

extern "C" __global__ __launch_bounds__(256, 1)
void hix2_q2_proxy_lm_final_exact(Hix2Q2ProxyLmFinalArgs args) {
    hix2_kir::q2_proxy_lm_final_exact_impl(args);
}
