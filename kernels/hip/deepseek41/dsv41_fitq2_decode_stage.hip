#include "hix2_kir_fitq2_stage.h"

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_stage_prepare(Hix2Ds41Fitq2DecodeStageArgs args) {
    hix2_kir::prepare_fitq2_decode<false>(args, {});
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_stage_copy(Hix2Ds41Fitq2DecodeStageArgs args) {
    const uint32_t slot = blockIdx.x;
    G_CPTR(uint32_t) copy_list = reinterpret_cast<G_CPTR(uint32_t)>(args.copy_list_va);
    if (slot < copy_list[0]) hix2_kir::copy_fitq2_decode_page(args, copy_list[1 + slot], slot);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_loan_prepare(Hix2Ds41Fitq2DecodeLoanArgs args) {
    // The opt-in wide bank is adaptive for ordinary batched decode as well
    // as verification. Smaller legacy banks retain their fixed heat order.
    if (args.hot_slots >= 8u && args.hot_slots <= HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS && args.stage.experts <= 512u) {
        hix2_kir::prepare_fitq2_decode<true, true>(args.stage, args);
    } else {
        hix2_kir::prepare_fitq2_decode<true>(args.stage, args);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_loan_copy(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::copy_fitq2_loan<false>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_loan_copy_pipelined(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::copy_fitq2_loan<true>(args);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_adaptive_loan_prepare(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::prepare_fitq2_decode<true, true>(args.stage, args);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_frequency_prepare(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::prepare_fitq2_decode<true, true, true>(args.stage, args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_loan_copy_gate(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::copy_fitq2_loan<false, 1>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_loan_copy_down(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::copy_fitq2_loan<false, 2>(args);
}

// Keep the router's original pair index. This preserves the final top-k
// reduction order and lets the two passes write disjoint rows of one buffer.
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_partition(Hix2Ds41Fitq2PartitionArgs args) {
    const uint32_t pair = threadIdx.x;
    if (pair >= args.pairs) return;
    const uint32_t id = reinterpret_cast<G_CPTR(uint32_t)>(args.routes_va)[pair];
    const bool local = id < args.experts;
    const bool cold = local && reinterpret_cast<G_CPTR(Hix2Ds41Fitq2DecodePage)>(args.pages_va)[id].va != 0;
    reinterpret_cast<G_PTR(uint32_t)>(args.resident_va)[pair] = local && !cold ? id : HIX2_MOE_SKIP_EID;
    reinterpret_cast<G_PTR(uint32_t)>(args.cold_va)[pair] = cold ? id : HIX2_MOE_SKIP_EID;
}

// Four sequences, each with an anchor and up to five drafts. The normal
// 128-thread prepare and Qwen4 sorter retain their original contracts.
extern "C" __global__ __launch_bounds__(160)
void hix2_ds41_fitq2_prepare24(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::prepare_fitq2_decode<true, true, false, 160>(args.stage, args);
}

// Each sixth occurrence starts a group. One lane writes all members in
// pair order. The consumer uses original pair offsets for the reduction,
// so the order in which groups obtain indices has no numerical effect.
extern "C" __global__ __launch_bounds__(160)
void hix2_ds41_fitq2_group24(Hix2Qwen4MoeGroupSmallMArgs args) {
    __shared__ uint32_t ids[160];
    __shared__ uint32_t count;
    const uint32_t p = threadIdx.x;
    G_CPTR(uint32_t) routes = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
    const uint32_t id = p < args.pairs ? routes[p] : HIX2_MOE_SKIP_EID;
    ids[p] = id;
    if (p == 0) count = 0;
    __syncthreads();
    if (id < args.expert_mod) {
        uint32_t before = 0;
        for (uint32_t i = 0; i < p; ++i) before += ids[i] == id;
        if (before % 6u == 0u) {
            G_PTR(Hix2MoeUniqueGroup) out =
                reinterpret_cast<G_PTR(Hix2MoeUniqueGroup)>(args.groups_va) + atomicAdd(&count, 1u);
            out->eid = id;
            uint32_t n = 0;
            for (uint32_t i = p; i < args.pairs && n < 6; ++i) {
                if (ids[i] != id) continue;
                out->xrow[n] = i / 6u;
                out->out_pid[n++] = i;
            }
            out->count = n;
        }
    }
    __syncthreads();
    if (p == 0) *reinterpret_cast<G_PTR(uint32_t)>(args.num_uniq_va) = count;
}
