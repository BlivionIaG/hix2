#!/usr/bin/env python3
"""Offline Pareto microbench autotuner for HIX2-KIR kernels (zero runtime Python)."""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import glob
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

IR_DIR = Path(__file__).resolve().parent
KERNELS_DIR = IR_DIR.parent
REPO_ROOT = KERNELS_DIR.parent

for _p in (str(IR_DIR), str(KERNELS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check_isa  # noqa: E402
import verify_isa  # noqa: E402
from ir import EpilogueDAG, KernelSchedule, TargetSpec, TileProblem  # noqa: E402
from planner import DEFAULT_TARGETS_PATH, load_targets, solve_schedule  # noqa: E402

SCHEMA_VERSION = "hix2_kir_autotune_v1"

# Conservative silicon reference peaks used for % peak BW / TFLOPS normalization.
# Can be overridden per invocation via --peak-bw-gbs and --peak-tflops.
ARCH_PEAK_SPECS: dict[str, dict[str, float]] = {
    "gfx1030": {"peak_hbm_gbs": 512.0, "peak_l3_gbs": 1800.0, "peak_fp16_tflops": 20.0},
    "gfx1031": {"peak_hbm_gbs": 384.0, "peak_l3_gbs": 1200.0, "peak_fp16_tflops": 13.2},
    "gfx1100": {"peak_hbm_gbs": 960.0, "peak_l3_gbs": 3500.0, "peak_fp16_tflops": 122.0},
    "gfx1101": {"peak_hbm_gbs": 624.0, "peak_l3_gbs": 2200.0, "peak_fp16_tflops": 74.0},
    "gfx1150": {"peak_hbm_gbs": 128.0, "peak_l3_gbs": 128.0, "peak_fp16_tflops": 30.0},
    "gfx1151": {"peak_hbm_gbs": 256.0, "peak_l3_gbs": 1000.0, "peak_fp16_tflops": 60.0},
    "gfx1200": {"peak_hbm_gbs": 640.0, "peak_l3_gbs": 2200.0, "peak_fp16_tflops": 72.0},
    "gfx1201": {"peak_hbm_gbs": 640.0, "peak_l3_gbs": 2400.0, "peak_fp16_tflops": 97.0},
}


@dataclasses.dataclass(frozen=True)
class AnalyticalMetrics:
    mma_op: str
    threads: int
    waves: int
    kstep: int
    vgpr_estimate: int
    vgpr_alloc: int
    max_vgprs_bound: int
    lds_bytes: int
    vgpr_waves_per_simd: int
    lds_waves_per_simd: int
    effective_waves_per_simd: int
    vgpr_headroom_to_cliff: int
    max_blocks_per_cu: int
    bank_conflict_free: bool
    split_k_factor: int
    rast_m: int
    tile_ai: float
    cu_efficiency: float
    working_set_bytes: int
    fits_l1: bool
    fits_l2: bool
    fits_l3: bool
    use_slc: bool
    est_score: float


@dataclasses.dataclass(frozen=True)
class LlvmKnobConfig:
    """Tier 2 CompileIQ-style AMDGPU LLVM compiler knob configuration."""

    unroll_threshold: int | None = None
    sched_strategy: str = "default"
    waves_per_eu: int | None = None
    max_waves: int | None = None
    use_slc: bool | None = None

    def clang_flags(self) -> list[str]:
        flags: list[str] = []
        if self.unroll_threshold is not None:
            flags.extend(["-mllvm", f"-unroll-threshold={self.unroll_threshold}"])
        if self.sched_strategy == "ilp":
            flags.extend(["-mllvm", "-misched=ilp"])
        elif self.sched_strategy == "converge":
            flags.extend(["-mllvm", "-misched=converge"])
        elif self.sched_strategy == "regpressure":
            flags.extend(["-mllvm", "-misched-regpressure=true"])
        elif self.sched_strategy != "default":
            raise ValueError(f"Unsupported sched_strategy {self.sched_strategy!r}")
        return flags

    def tag(self) -> str:
        if (
            self.unroll_threshold is None
            and self.sched_strategy == "default"
            and self.waves_per_eu is None
            and self.max_waves is None
            and self.use_slc is None
        ):
            return "default"
        parts: list[str] = []
        if self.unroll_threshold is not None:
            parts.append(f"u{self.unroll_threshold}")
        if self.sched_strategy != "default":
            parts.append(self.sched_strategy)
        if self.waves_per_eu is not None or self.max_waves is not None:
            lo = self.waves_per_eu if self.waves_per_eu is not None else 1
            hi = self.max_waves if self.max_waves is not None else lo
            parts.append(f"w{lo}-{hi}")
        if self.use_slc is not None:
            parts.append(f"slc{int(self.use_slc)}")
        return "_".join(parts) if parts else "default"

    def to_dict(self) -> dict[str, object]:
        return {
            "tag": self.tag(),
            "unroll_threshold": self.unroll_threshold,
            "sched_strategy": self.sched_strategy,
            "waves_per_eu": self.waves_per_eu,
            "max_waves": self.max_waves,
            "use_slc": self.use_slc,
            "clang_flags": self.clang_flags(),
        }


@dataclasses.dataclass
class AutotuneCandidate:
    schedule: KernelSchedule
    metrics: AnalyticalMetrics
    llvm_knobs: LlvmKnobConfig = dataclasses.field(default_factory=LlvmKnobConfig)
    rank: int = 0
    isa_audit: dict[str, object] | None = None
    isa_verify: dict[str, object] | None = None
    bench: dict[str, object] | None = None


@dataclasses.dataclass(frozen=True)
class OpSpec:
    name: str
    header: str
    dtype_a: str
    dtype_b: str
    dtype_out: str
    enumerate_fn: Callable[[TargetSpec, int, int, int, int | None], tuple[list[KernelSchedule], int]]
    emit_hip_fn: Callable[[KernelSchedule, TargetSpec], str]


OP_REGISTRY: dict[str, OpSpec] = {}


def register_op(spec: OpSpec) -> OpSpec:
    """Register a KIR operator family for offline Pareto autotuning."""
    OP_REGISTRY[spec.name] = spec
    return spec


def get_peak_specs(
    arch: str,
    peak_bw_override: float | None = None,
    peak_tflops_override: float | None = None,
) -> dict[str, float]:
    base = dict(
        ARCH_PEAK_SPECS.get(
            arch,
            {"peak_hbm_gbs": 512.0, "peak_l3_gbs": 1600.0, "peak_fp16_tflops": 20.0},
        )
    )
    if peak_bw_override is not None:
        base["peak_hbm_gbs"] = float(peak_bw_override)
    if peak_tflops_override is not None:
        base["peak_fp16_tflops"] = float(peak_tflops_override)
    return base


def _is_valid_wmma_tile(sc: KernelSchedule) -> bool:
    if not sc.mma_op.startswith("wmma_"):
        return True
    if sc.wm < 1 or sc.wn < 1:
        return False
    return (sc.problem.bm % (sc.mwaves * 16) == 0) and (sc.problem.bn % (sc.nwaves * 16) == 0)


def enumerate_dense_gemm_candidates(
    target: TargetSpec,
    m: int,
    n: int,
    k: int,
    num_cus: int | None = None,
) -> tuple[list[KernelSchedule], int]:
    """Enumerate valid dense_gemm TileProblem schedules for (target, M, N, K)."""
    schedules: list[KernelSchedule] = []
    enumerated = 0
    b_rots = (0,) if target.family in ("rdna3", "rdna4") else (0, 1)

    for bm in (32, 64, 128):
        for bn in (32, 64, 128):
            for bk in (16, 32, 64):
                cpr = bk // 8
                nat_srp = max(1, 8 // cpr)
                srp_opts = (0,) if nat_srp == 0 else (0, nat_srp)
                for tm, tn in ((4, 4), (4, 8), (8, 4), (8, 8), (8, 16), (16, 8)):
                    if bm % tm != 0 or bn % tn != 0:
                        continue
                    tx = bn // tn
                    ty = bm // tm
                    if tx % 8 != 0 or ty % 8 != 0:
                        continue
                    threads = tx * ty
                    waves = threads // target.wave_size
                    if waves not in (4, 8):
                        continue
                    for nbuf in (1, 2):
                        for srp_ov in srp_opts:
                            for b_rot in b_rots:
                                for split_k in (False, True):
                                    enumerated += 1
                                    name = (
                                        f"hix2_dense_gemm_t{bm}x{bn}x{bk}_{tm}x{tn}"
                                        f"_nb{nbuf}_srp{srp_ov}_br{b_rot}_sk{int(split_k)}"
                                    )
                                    prob = TileProblem(
                                        name=name,
                                        bm=bm,
                                        bn=bn,
                                        bk=bk,
                                        tm=tm,
                                        tn=tn,
                                        nbuf=nbuf,
                                        pad=0,
                                        swizzle=True,
                                        b_rot=b_rot,
                                        srp_override=srp_ov,
                                        rast_m=None,
                                        split_k=split_k,
                                        k_tailed=True,
                                        dtype_a="f16",
                                        dtype_b="f16",
                                        dtype_acc="f32",
                                        dtype_out="f16",
                                    )
                                    try:
                                        sc = solve_schedule(
                                            prob,
                                            target,
                                            epilogue=EpilogueDAG(),
                                            m=m,
                                            n=n,
                                            k=k,
                                            num_cus=num_cus,
                                        )
                                    except ValueError:
                                        continue
                                    if not _is_valid_wmma_tile(sc):
                                        continue
                                    if split_k and sc.cache_policy.recommended_split_k <= 1:
                                        continue
                                    schedules.append(sc)
    return schedules, enumerated


def emit_dense_gemm_candidate_hip(
    sc: KernelSchedule,
    target: TargetSpec,
    llvm_knobs: LlvmKnobConfig | None = None,
) -> str:
    """Emit a standalone HIP translation unit for a single dense_gemm candidate."""
    del target
    p = sc.problem
    swz = "true" if p.swizzle else "false"
    sk = "true" if p.split_k else "false"
    knobs = llvm_knobs or LlvmKnobConfig()

    waves_attr = ""
    if knobs.waves_per_eu is not None or knobs.max_waves is not None:
        min_w = knobs.waves_per_eu if knobs.waves_per_eu is not None else sc.waves_per_simd
        max_w = knobs.max_waves if knobs.max_waves is not None else max(min_w, sc.waves_per_simd)
        waves_attr = f" __attribute__((amdgpu_waves_per_eu({min_w}, {max_w})))"

    use_slc_aux = knobs.use_slc if knobs.use_slc is not None else sc.cache_policy.use_slc
    if use_slc_aux:
        dispatch_body = [
            "    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);",
            "    uint32_t s = 0u;",
            "    #pragma unroll",
            "    for (uint32_t i = 0u; i < HIX2_PREFILL_MAX_GEMM_SEG; ++i) {",
            "        if (i < p.n_seg && bid >= p.seg[i].g_begin && bid < p.seg[i].g_end) s = i;",
            "    }",
            "    const Hix2DenseGemmSeg& sg = p.seg[s];",
            "    if (s >= p.n_seg || bid < sg.g_begin || bid >= sg.g_end) return;",
            "    const int M = static_cast<int>(p.m_tokens);",
            "    const int K = static_cast<int>(p.k_cols);",
            "    const int N = static_cast<int>(sg.n_rows);",
            "    if (M <= 0 || K <= 0 || N <= 0) return;",
            f"    const int ntm = (M + {p.name}_Sched::BM - 1) / {p.name}_Sched::BM;",
            f"    const int ntn = (N + {p.name}_Sched::BN - 1) / {p.name}_Sched::BN;",
            "    int tm = 0, tn = 0;",
            f"    hix2_kir::kir_rasterize_tile<{p.name}_Sched::RAST>(static_cast<int>(bid - sg.g_begin), ntm, ntn, tm, tn);",
            "    int kt0 = 0, kt1 = -1;",
            "    uint64_t out_va = sg.out_va;",
            "    bool out_f32 = (sg.out_f32 != 0u);",
            "    const int ldo = static_cast<int>(sg.ldo);",
            f"    if constexpr ({sk}) {{",
            "        const int z = static_cast<int>(blockIdx.y);",
            f"        const int nk_total = (K + {p.name}_Sched::BK - 1) / {p.name}_Sched::BK;",
            "        hix2_kir::kir_split_k_range(nk_total, static_cast<int>(gridDim.y), z, kt0, kt1);",
            "        out_va = sg.out_va + static_cast<uint64_t>(z) * static_cast<uint64_t>(M) * static_cast<uint64_t>(ldo) * sizeof(float);",
            "        out_f32 = true;",
            "    }",
            "    const hix2_kir::KirDenseStoreEpilogue ep{",
            "        reinterpret_cast<G_PTR(float)>(out_va),",
            "        reinterpret_cast<G_PTR(uint16_t)>(out_va),",
            "        ldo,",
            "        out_f32,",
            "    };",
            f"    hix2_kir::kir_dense_gemm_run<{p.name}_Sched, true, 0, 2>(",
            "        M, N, K, static_cast<int>(sg.ldx), K, tm, tn, sg.x_va, sg.w_va, ep, kt0, kt1);",
        ]
    else:
        dispatch_body = [f"    hix2_kir::kir_dense_gemm_dispatch<{p.name}_Sched, {sk}>(p);"]

    return "\n".join(
        [
            '#include "hix2_abi.h"',
            '#include "hix2_common.h"',
            '#include "hix2_wmma.h"',
            '#include "hix2_kir_gemm.h"',
            "",
            f"using {p.name}_Sched = hix2_kir::KirTileSchedule<"
            f"{p.bm}, {p.bn}, {p.bk}, {p.tm}, {p.tn}, {p.nbuf}, {p.pad}, "
            f"{sc.cache_policy.rast_m}, {swz}, {p.b_rot}, {p.srp_override}>;",
            "",
            f'extern "C" __global__ __launch_bounds__({p.name}_Sched::T){waves_attr}',
            f"void {p.name}(Hix2DenseGemmArgs p) {{",
            *dispatch_body,
            "}",
            "",
            'extern "C" __global__ __launch_bounds__(256)',
            "void hix2_dense_gemm_sk_reduce(hix2_kir::DenseGemmSkReduceArgs args) {",
            "    hix2_kir::kir_dense_gemm_sk_reduce_run(args);",
            "}",
            "",
        ]
    )


register_op(
    OpSpec(
        name="dense_gemm",
        header="hix2_kir_gemm.h",
        dtype_a="f16",
        dtype_b="f16",
        dtype_out="f16",
        enumerate_fn=enumerate_dense_gemm_candidates,
        emit_hip_fn=emit_dense_gemm_candidate_hip,
    )
)


def enumerate_llvm_knob_configs(
    target: TargetSpec,
    sc: KernelSchedule,
    base_metrics: AnalyticalMetrics,
) -> list[LlvmKnobConfig]:
    """Enumerate a pruned CompileIQ-style AMDGPU LLVM knob frontier for one schedule."""
    eff_w = max(1, base_metrics.effective_waves_per_simd)
    max_w = target.max_waves_per_simd
    base_slc = base_metrics.use_slc

    configs: list[LlvmKnobConfig] = [
        LlvmKnobConfig(use_slc=base_slc),
    ]
    if base_metrics.vgpr_headroom_to_cliff >= 16:
        configs.append(
            LlvmKnobConfig(
                unroll_threshold=450,
                sched_strategy="ilp",
                waves_per_eu=eff_w,
                max_waves=max_w,
                use_slc=base_slc,
            )
        )
        configs.append(
            LlvmKnobConfig(
                unroll_threshold=300,
                sched_strategy="converge",
                waves_per_eu=eff_w,
                max_waves=max_w,
                use_slc=base_slc,
            )
        )
    else:
        configs.append(
            LlvmKnobConfig(
                unroll_threshold=150,
                sched_strategy="regpressure",
                waves_per_eu=min(max_w, eff_w),
                max_waves=max_w,
                use_slc=base_slc,
            )
        )
        configs.append(
            LlvmKnobConfig(
                unroll_threshold=300,
                sched_strategy="converge",
                waves_per_eu=eff_w,
                max_waves=max_w,
                use_slc=base_slc,
            )
        )

    if (not base_metrics.fits_l3) or base_slc or sc.problem.split_k:
        configs.append(
            LlvmKnobConfig(
                unroll_threshold=300,
                sched_strategy="default",
                waves_per_eu=eff_w,
                max_waves=max_w,
                use_slc=not base_slc,
            )
        )

    dedup: list[LlvmKnobConfig] = []
    seen: set[LlvmKnobConfig] = set()
    for cfg in configs:
        if cfg not in seen:
            seen.add(cfg)
            dedup.append(cfg)
    return dedup


def compute_analytical_metrics(
    sc: KernelSchedule,
    m: int,
    n: int,
    k: int,
    num_cus: int | None = None,
    peak_bw_override: float | None = None,
    peak_tflops_override: float | None = None,
    llvm_knobs: LlvmKnobConfig | None = None,
) -> AnalyticalMetrics:
    """Compute analytical occupancy, cliff headroom, AI, cache fit, and roofline score."""
    p = sc.problem
    t = sc.target
    cus = max(1, num_cus if num_cus is not None else t.default_cus)
    elem_bytes = 2 if p.dtype_a in ("f16", "bf16") else 1
    out_bytes = 2 if p.dtype_out in ("f16", "bf16") else 4

    vgpr_estimate = sc.vgpr_estimate
    vgpr_alloc = sc.vgpr_alloc
    vgpr_waves_per_simd = sc.waves_per_simd
    eff_use_slc = sc.cache_policy.use_slc
    pipe_knob_mult = 1.0
    bw_knob_mult = 1.0

    if llvm_knobs is not None:
        if llvm_knobs.use_slc is not None:
            eff_use_slc = llvm_knobs.use_slc
        if llvm_knobs.sched_strategy == "regpressure":
            vgpr_estimate = max(16, sc.vgpr_estimate - 4)
            if (llvm_knobs.unroll_threshold or 300) <= 150:
                pipe_knob_mult = 0.99
        elif llvm_knobs.sched_strategy == "ilp" or (llvm_knobs.unroll_threshold or 0) >= 400:
            vgpr_estimate = sc.vgpr_estimate + (4 if sc.vgpr_estimate + 4 <= sc.max_vgprs_bound else 0)
            pipe_knob_mult = 1.02
        elif llvm_knobs.sched_strategy == "converge":
            pipe_knob_mult = 1.01
        if llvm_knobs.use_slc is not None:
            if not sc.cache_policy.fits_l3:
                bw_knob_mult = 1.03 if eff_use_slc else 0.98
            else:
                bw_knob_mult = 0.97 if eff_use_slc else 1.01

        pool, gran = check_isa.vgpr_file_spec(t.name)
        vgpr_alloc = max(gran, ((max(1, vgpr_estimate) + gran - 1) // gran) * gran)
        vgpr_waves_per_simd = min(t.max_waves_per_simd, pool // vgpr_alloc)
        if llvm_knobs.max_waves is not None:
            vgpr_waves_per_simd = min(vgpr_waves_per_simd, max(1, llvm_knobs.max_waves))

    lds_waves_per_simd = check_isa.calc_lds_occupancy(t.name, sc.lds_bytes, sc.threads)
    effective_waves_per_simd = min(vgpr_waves_per_simd, lds_waves_per_simd)
    cliff_headroom = check_isa.calc_vgpr_headroom_to_cliff(t.name, vgpr_alloc)
    kstep = 8 if p.srp_override > 0 else 4

    ntm = max(1, (m + p.bm - 1) // p.bm)
    ntn = max(1, (n + p.bn - 1) // p.bn)
    split_k_factor = sc.cache_policy.recommended_split_k if p.split_k else 1
    total_ctas = ntm * ntn * split_k_factor

    tile_active_ratio = (m * n) / float(ntm * p.bm * ntn * p.bn)
    blocks_per_cu_cap = max(1, min(effective_waves_per_simd * t.simds_per_cu // max(1, sc.waves), sc.max_blocks_per_cu))
    cu_cap = cus * blocks_per_cu_cap
    wave_rounds = max(1, (total_ctas + cu_cap - 1) // cu_cap)
    cu_fill_ratio = total_ctas / float(wave_rounds * cu_cap)
    cu_sat_ratio = min(1.0, total_ctas / float(cus))
    split_k_penalty = 1.0 if split_k_factor <= 1 else (1.0 / (1.0 + 0.04 * (split_k_factor - 1)))
    cu_efficiency = round(tile_active_ratio * cu_fill_ratio * cu_sat_ratio * split_k_penalty, 6)

    tile_ai = round((2.0 * p.bm * p.bn * p.bk) / float((p.bm + p.bn) * p.bk * elem_bytes), 4)

    # Problem-level traffic model with L2/L3 reuse and Split-K partial write/read overhead.
    a_bytes = m * k * elem_bytes
    b_bytes = n * k * elem_bytes
    c_bytes = m * n * out_bytes
    sk_extra = (2 * (split_k_factor - 1) * m * n * 4) if split_k_factor > 1 else 0
    eff_traffic = (
        a_bytes * (1.0 + 0.15 * max(0, ntn - 1))
        + b_bytes * (1.0 + 0.25 * max(0, ntm - 1))
        + c_bytes
        + sk_extra
    )
    eff_ai = (2.0 * m * n * k) / max(1.0, eff_traffic)

    peaks = get_peak_specs(t.name, peak_bw_override, peak_tflops_override)
    eff_bw_gbs = peaks["peak_l3_gbs"] if sc.cache_policy.fits_l3 else peaks["peak_hbm_gbs"]
    peak_tflops = peaks["peak_fp16_tflops"]

    latency_hide = (effective_waves_per_simd / (effective_waves_per_simd + 2.0)) * (
        1.0 if p.nbuf == 2 else 0.88
    )
    # Account for K-loop barrier (s_barrier) + loop-control overhead per BK step,
    # plus global-to-LDS chunk load thread utilization.
    bk_barrier_eff = p.bk / float(p.bk + 12.0)
    cpr = max(1, p.bk // 8)
    load_util = min(1.0, ((p.bm + p.bn) * cpr) / float(max(1, 2 * sc.threads)))
    pipe_eff = bk_barrier_eff * (0.7 + 0.3 * load_util) * pipe_knob_mult

    compute_bound = peak_tflops * cu_efficiency * latency_hide * pipe_eff
    bw_bound = (eff_ai * (eff_bw_gbs / 1000.0)) * cu_efficiency * pipe_eff * (1.0 if p.nbuf == 2 else 0.92) * bw_knob_mult
    est_score = round(min(compute_bound, bw_bound), 4)

    return AnalyticalMetrics(
        mma_op=sc.mma_op,
        threads=sc.threads,
        waves=sc.waves,
        kstep=kstep,
        vgpr_estimate=vgpr_estimate,
        vgpr_alloc=vgpr_alloc,
        max_vgprs_bound=sc.max_vgprs_bound,
        lds_bytes=sc.lds_bytes,
        vgpr_waves_per_simd=vgpr_waves_per_simd,
        lds_waves_per_simd=lds_waves_per_simd,
        effective_waves_per_simd=effective_waves_per_simd,
        vgpr_headroom_to_cliff=cliff_headroom,
        max_blocks_per_cu=sc.max_blocks_per_cu,
        bank_conflict_free=sc.bank_conflict_free,
        split_k_factor=split_k_factor,
        rast_m=sc.cache_policy.rast_m,
        tile_ai=tile_ai,
        cu_efficiency=cu_efficiency,
        working_set_bytes=sc.cache_policy.working_set_bytes,
        fits_l1=sc.cache_policy.fits_l1,
        fits_l2=sc.cache_policy.fits_l2,
        fits_l3=sc.cache_policy.fits_l3,
        use_slc=eff_use_slc,
        est_score=est_score,
    )


def dominates(a: AutotuneCandidate, b: AutotuneCandidate) -> bool:
    """Return True if candidate `a` strictly Pareto-dominates `b`."""
    ma, mb = a.metrics, b.metrics
    if not (
        ma.effective_waves_per_simd >= mb.effective_waves_per_simd
        and ma.tile_ai >= mb.tile_ai
        and ma.cu_efficiency >= mb.cu_efficiency
        and ma.kstep >= mb.kstep
        and ma.lds_bytes <= mb.lds_bytes
        and a.schedule.problem.nbuf >= b.schedule.problem.nbuf
    ):
        return False
    if a.llvm_knobs != b.llvm_knobs:
        if (
            ma.use_slc != mb.use_slc
            or ma.vgpr_headroom_to_cliff < mb.vgpr_headroom_to_cliff
            or ma.est_score < mb.est_score
        ):
            return False
        return (
            ma.effective_waves_per_simd > mb.effective_waves_per_simd
            or ma.tile_ai > mb.tile_ai
            or ma.cu_efficiency > mb.cu_efficiency
            or ma.kstep > mb.kstep
            or ma.lds_bytes < mb.lds_bytes
            or a.schedule.problem.nbuf > b.schedule.problem.nbuf
            or ma.vgpr_headroom_to_cliff > mb.vgpr_headroom_to_cliff
            or ma.est_score > mb.est_score
        )
    return (
        ma.effective_waves_per_simd > mb.effective_waves_per_simd
        or ma.tile_ai > mb.tile_ai
        or ma.cu_efficiency > mb.cu_efficiency
        or ma.kstep > mb.kstep
        or ma.lds_bytes < mb.lds_bytes
        or a.schedule.problem.nbuf > b.schedule.problem.nbuf
    )


def pareto_prune(candidates: list[AutotuneCandidate]) -> list[AutotuneCandidate]:
    """Filter `candidates` to the non-dominated Pareto frontier, sorted by `est_score`."""
    frontier: list[AutotuneCandidate] = []
    for cand in candidates:
        if any(dominates(other, cand) for other in candidates if other is not cand):
            continue
        frontier.append(cand)
    frontier.sort(
        key=lambda c: (
            c.metrics.est_score,
            c.metrics.effective_waves_per_simd,
            c.metrics.cu_efficiency,
            c.metrics.tile_ai,
            c.metrics.vgpr_headroom_to_cliff,
            -c.metrics.lds_bytes,
        ),
        reverse=True,
    )
    for idx, cand in enumerate(frontier, start=1):
        cand.rank = idx
    return frontier


def resolve_rocm_path(llvm_bin: Path | None, rocm_path: Path | None) -> tuple[Path, Path]:
    """Locate ROCm root and LLVM bin directory using check_isa conventions."""
    resolved_llvm = llvm_bin if llvm_bin is not None else Path(check_isa.default_llvm_bin())
    if rocm_path is not None:
        return resolved_llvm, rocm_path
    # /opt/rocm-7.2.4/llvm/bin -> /opt/rocm-7.2.4
    if resolved_llvm.name == "bin" and resolved_llvm.parent.name == "llvm":
        return resolved_llvm, resolved_llvm.parent.parent
    for cand in (
        Path("/opt/rocm-7.2.4"),
        Path("/opt/rocm-7.2.3"),
        Path("/opt/rocm-7.2.2"),
        Path("/opt/rocm-7.2.1"),
        Path("/opt/rocm/core-7.14"),
        Path("/opt/rocm"),
    ):
        if cand.is_dir():
            return resolved_llvm, cand
    return resolved_llvm, Path("/opt/rocm")


def _emit_candidate_hip(op_spec: OpSpec, cand: AutotuneCandidate, target: TargetSpec) -> str:
    if op_spec.emit_hip_fn is emit_dense_gemm_candidate_hip:
        return emit_dense_gemm_candidate_hip(cand.schedule, target, llvm_knobs=cand.llvm_knobs)
    return op_spec.emit_hip_fn(cand.schedule, target)


def compile_and_audit_candidate(
    cand: AutotuneCandidate,
    op_spec: OpSpec,
    target: TargetSpec,
    workdir: Path,
    llvm_bin: Path,
    rocm_path: Path,
    max_occ_delta: int = 0,
    timeout_s: int = 60,
    verify_isa_enabled: bool = True,
    check_p2p: bool = False,
) -> tuple[Path | None, dict[str, object], dict[str, object] | None]:
    """Compile candidate HIP -> HSACO (timeout 60s), run check_isa.py --json, and Tier 1 verify_isa."""
    clang = llvm_bin / "clang"
    llvm_mc = llvm_bin / "llvm-mc"
    ld_lld = llvm_bin / "ld.lld"
    for tool in (clang, llvm_mc, ld_lld):
        if not tool.is_file():
            raise FileNotFoundError(f"Required ROCm LLVM tool not found: {tool}")

    kname = cand.schedule.problem.name
    knob_tag = cand.llvm_knobs.tag()
    stem = kname if knob_tag == "default" else f"{kname}__{knob_tag}"
    hip_path = workdir / f"{stem}.hip"
    asm_path = workdir / f"{stem}.s"
    obj_path = workdir / f"{stem}.o"
    hsaco_path = workdir / f"{stem}.hsaco"

    hip_path.write_text(_emit_candidate_hip(op_spec, cand, target), encoding="utf-8")

    inc_dirs = [
        REPO_ROOT / "abi",
        REPO_ROOT / "kernels/hip/common",
        REPO_ROOT / "kernels/hip/quant",
        REPO_ROOT / "kernels/hip/qwen4",
        REPO_ROOT / "kernels/hip/inkling2",
        REPO_ROOT / "kernels/hip/lfm3",
    ]
    inc_args: list[str] = []
    for inc in inc_dirs:
        if inc.is_dir():
            inc_args.extend(["-I", str(inc)])

    knob_flags = cand.llvm_knobs.clang_flags()

    try:
        subprocess.run(
            [
                str(clang),
                "-x",
                "hip",
                "--cuda-device-only",
                f"--rocm-path={rocm_path}",
                "-O3",
                f"--offload-arch={target.name}",
                *knob_flags,
                "-S",
                *inc_args,
                str(hip_path),
                "-o",
                str(asm_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        subprocess.run(
            [
                str(llvm_mc),
                "-triple",
                "amdgcn-amd-amdhsa",
                f"-mcpu={target.name}",
                "-filetype=obj",
                str(asm_path),
                "-o",
                str(obj_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        subprocess.run(
            [str(ld_lld), "-shared", str(obj_path), "-o", str(hsaco_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        err_msg = f"compile failed/timeout: {exc}"
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            err_msg = f"compile failed ({exc.returncode}): {exc.stderr.strip().splitlines()[-1]}"
        return None, {"kernel": kname, "mcpu": target.name, "passed": False, "errors": [err_msg]}, None

    cmd = [
        sys.executable,
        str(KERNELS_DIR / "check_isa.py"),
        "--llvm-bin",
        str(llvm_bin),
        "--mcpu",
        target.name,
        "--hsaco",
        str(hsaco_path),
        "--kernel",
        kname,
        "--max-vgprs",
        str(cand.schedule.isa_manifest.max_vgprs),
        "--threads-per-wg",
        str(cand.metrics.threads),
        "--expected-waves-per-simd",
        str(cand.metrics.effective_waves_per_simd),
        "--max-occupancy-delta",
        str(max_occ_delta),
        "--json",
    ]
    for pat in cand.schedule.isa_manifest.require_insns:
        cmd.extend(["--require-insn", pat])
    for pat in cand.schedule.isa_manifest.forbid_insns:
        cmd.extend(["--forbid-insn", pat])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    try:
        audit = json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        audit = {
            "kernel": kname,
            "mcpu": target.name,
            "passed": False,
            "errors": [f"check_isa.py returned invalid JSON (rc={proc.returncode}): {proc.stderr.strip()}"],
        }

    verify_report: dict[str, object] | None = None
    verify_ok = True
    if verify_isa_enabled:
        asm_text = asm_path.read_text(encoding="utf-8")
        verify_report = verify_isa.verify_asm_text(
            asm_text,
            kernel=kname,
            mcpu=target.name,
            check_p2p=check_p2p,
            source=str(asm_path),
        )
        verify_ok = bool(verify_report.get("passed"))

    passed = bool(audit.get("passed")) and verify_ok
    return (hsaco_path if passed else None), audit, verify_report


def find_gpu_power_sysfs_paths(gpu_idx: int) -> list[Path]:
    """Return candidate sysfs hwmon power1_{average,input} paths for GPU index."""
    render_nodes = sorted(glob.glob("/sys/class/drm/renderD*/device/hwmon/hwmon*"))
    if render_nodes and 0 <= gpu_idx < len(render_nodes):
        base = Path(render_nodes[gpu_idx])
        return [base / "power1_average", base / "power1_input"]
    all_hwmon = sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*"))
    if all_hwmon and 0 <= gpu_idx < len(all_hwmon):
        base = Path(all_hwmon[gpu_idx])
        return [base / "power1_average", base / "power1_input"]
    return []


def read_gpu_power_watts(gpu_idx: int) -> float | None:
    """Read live GPU board power in Watts from DRM hwmon sysfs (uW -> W)."""
    for path in find_gpu_power_sysfs_paths(gpu_idx):
        if path.is_file():
            try:
                uw = int(path.read_text(encoding="utf-8").strip())
                if uw > 0:
                    return round(uw / 1_000_000.0, 2)
            except (OSError, ValueError):
                continue
    return None


def _emit_hip_bench_runner_cpp() -> str:
    return r"""#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include "hix2_abi.h"

namespace {
struct DenseGemmSkReduceArgs {
    uint64_t partial_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t ldo;
    uint32_t split_k;
    uint32_t out_f32;
    uint32_t apply_silu_scale;
    float inv_scale;
    uint32_t pad;
};

static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float v = std::ldexp(float(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

#define HIP_CHK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", int(_e), hipGetErrorString(_e), __FILE__, __LINE__); \
        return 2; \
    } \
} while (0)
} // namespace

int main(int argc, char** argv) {
    if (argc < 12) {
        std::fprintf(stderr, "usage: bench_runner gpu hsaco kernel M N K bm bn threads split_k warmup iters\n");
        return 1;
    }
    const int gpu = std::atoi(argv[1]);
    const char* hsaco = argv[2];
    const char* kernel_name = argv[3];
    const int M = std::atoi(argv[4]);
    const int N = std::atoi(argv[5]);
    const int K = std::atoi(argv[6]);
    const int bm = std::atoi(argv[7]);
    const int bn = std::atoi(argv[8]);
    const int threads = std::atoi(argv[9]);
    const int split_k = std::atoi(argv[10]);
    const int warmup = std::atoi(argv[11]);
    const int iters = (argc > 12) ? std::atoi(argv[12]) : 50;

    HIP_CHK(hipSetDevice(gpu));
    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    hipFunction_t sk_fn = nullptr;
    HIP_CHK(hipModuleLoad(&mod, hsaco));
    HIP_CHK(hipModuleGetFunction(&fn, mod, kernel_name));
    if (split_k > 1) {
        HIP_CHK(hipModuleGetFunction(&sk_fn, mod, "hix2_dense_gemm_sk_reduce"));
    }

    const size_t a_elems = size_t(M) * size_t(K);
    const size_t w_elems = size_t(N) * size_t(K);
    const size_t c_elems = size_t(M) * size_t(N);
    std::vector<uint16_t> h_a(a_elems), h_w(w_elems), h_out(c_elems, 0);
    for (size_t i = 0; i < a_elems; ++i) {
        float v = (float((i * 17u + 3u) % 29u) - 14.0f) * 0.03125f;
        h_a[i] = f32_to_f16(v);
    }
    for (size_t i = 0; i < w_elems; ++i) {
        float v = (float((i * 31u + 7u) % 23u) - 11.0f) * 0.03125f;
        h_w[i] = f32_to_f16(v);
    }

    void *d_a = nullptr, *d_w = nullptr, *d_out = nullptr, *d_part = nullptr;
    HIP_CHK(hipMalloc(&d_a, a_elems * 2));
    HIP_CHK(hipMalloc(&d_w, w_elems * 2));
    HIP_CHK(hipMalloc(&d_out, c_elems * 2));
    HIP_CHK(hipMemcpy(d_a, h_a.data(), a_elems * 2, hipMemcpyHostToDevice));
    HIP_CHK(hipMemcpy(d_w, h_w.data(), w_elems * 2, hipMemcpyHostToDevice));
    if (split_k > 1) {
        HIP_CHK(hipMalloc(&d_part, size_t(split_k) * c_elems * sizeof(float)));
    }

    const uint32_t ntm = uint32_t((M + bm - 1) / bm);
    const uint32_t ntn = uint32_t((N + bn - 1) / bn);
    Hix2DenseGemmArgs args{};
    args.m_tokens = uint32_t(M);
    args.k_cols = uint32_t(K);
    args.n_seg = 1;
    args.seg[0].x_va = reinterpret_cast<uint64_t>(d_a);
    args.seg[0].w_va = reinterpret_cast<uint64_t>(d_w);
    args.seg[0].out_va = reinterpret_cast<uint64_t>((split_k > 1) ? d_part : d_out);
    args.seg[0].g_begin = 0;
    args.seg[0].g_end = ntm * ntn;
    args.seg[0].n_rows = uint32_t(N);
    args.seg[0].ldx = uint32_t(K);
    args.seg[0].ldo = uint32_t(N);
    args.seg[0].out_f32 = (split_k > 1) ? 1u : 0u;

    DenseGemmSkReduceArgs sk_args{};
    sk_args.partial_va = reinterpret_cast<uint64_t>(d_part);
    sk_args.out_va = reinterpret_cast<uint64_t>(d_out);
    sk_args.m_tokens = uint32_t(M);
    sk_args.n_rows = uint32_t(N);
    sk_args.ldo = uint32_t(N);
    sk_args.split_k = uint32_t(split_k);
    sk_args.out_f32 = 0u;
    sk_args.apply_silu_scale = 0u;
    sk_args.inv_scale = 1.0f;
    sk_args.pad = 1u;

    void* kparams[] = {&args};
    void* skparams[] = {&sk_args};
    const uint32_t sk_gx = uint32_t(((N / 4) + 255) / 256);

    auto launch_once = [&]() -> hipError_t {
        hipError_t e = hipModuleLaunchKernel(fn, ntm * ntn, uint32_t(split_k), 1, uint32_t(threads), 1, 1, 0, nullptr, kparams, nullptr);
        if (e != hipSuccess || split_k <= 1) return e;
        return hipModuleLaunchKernel(sk_fn, sk_gx > 0 ? sk_gx : 1u, uint32_t(M), 1, 256, 1, 1, 0, nullptr, skparams, nullptr);
    };

    for (int i = 0; i < warmup; ++i) HIP_CHK(launch_once());
    HIP_CHK(hipDeviceSynchronize());

    hipEvent_t ev0, ev1;
    HIP_CHK(hipEventCreate(&ev0));
    HIP_CHK(hipEventCreate(&ev1));
    std::vector<double> lat_us;
    lat_us.reserve(size_t(iters));
    for (int i = 0; i < iters; ++i) {
        HIP_CHK(hipEventRecord(ev0, nullptr));
        HIP_CHK(launch_once());
        HIP_CHK(hipEventRecord(ev1, nullptr));
        HIP_CHK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHK(hipEventElapsedTime(&ms, ev0, ev1));
        lat_us.push_back(double(ms) * 1000.0);
    }

    HIP_CHK(hipMemcpy(h_out.data(), d_out, c_elems * 2, hipMemcpyDeviceToHost));
    std::sort(lat_us.begin(), lat_us.end());
    double median_us = lat_us[lat_us.size() / 2];
    double min_us = lat_us.front();
    double p95_us = lat_us[std::min(lat_us.size() - 1, (lat_us.size() * 95) / 100)];

    // Verify numerical parity on a deterministic sample (or full output when small).
    double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    const int row_step = std::max(1, M / 16);
    const int col_step = std::max(1, N / 64);
    for (int i = 0; i < M; i += row_step) {
        for (int j = 0; j < N; j += col_step) {
            double acc = 0.0;
            for (int kk = 0; kk < K; ++kk) {
                acc += double(f16_to_f32(h_a[size_t(i) * K + kk])) * double(f16_to_f32(h_w[size_t(j) * K + kk]));
            }
            double got = double(f16_to_f32(h_out[size_t(i) * N + j]));
            double diff = std::abs(got - acc);
            if (diff > max_abs) max_abs = diff;
            sum_sq_err += diff * diff;
            sum_sq_ref += acc * acc;
        }
    }
    double rel_l2 = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
    std::printf("{\"median_us\":%.3f,\"min_us\":%.3f,\"p95_us\":%.3f,\"max_abs_err\":%.6f,\"rel_l2_err\":%.6f}\n",
                median_us, min_us, p95_us, max_abs, rel_l2);

    HIP_CHK(hipEventDestroy(ev0));
    HIP_CHK(hipEventDestroy(ev1));
    if (d_part) HIP_CHK(hipFree(d_part));
    HIP_CHK(hipFree(d_out));
    HIP_CHK(hipFree(d_w));
    HIP_CHK(hipFree(d_a));
    HIP_CHK(hipModuleUnload(mod));
    return 0;
}
"""


def build_hip_bench_runner(workdir: Path, rocm_path: Path, llvm_bin: Path) -> Path:
    """Compile the isolated HIP/HSACO microbench host binary once per session."""
    src = workdir / "kir_bench_runner.cpp"
    exe = workdir / "kir_bench_runner"
    src.write_text(_emit_hip_bench_runner_cpp(), encoding="utf-8")
    hipcc = rocm_path / "bin/hipcc"
    cxx = hipcc if hipcc.is_file() else (llvm_bin / "clang++")
    cmd = [
        str(cxx),
        "-O3",
        f"-I{REPO_ROOT / 'abi'}",
        str(src),
        "-o",
        str(exe),
    ]
    if cxx != hipcc:
        cmd.extend(["-x", "hip", f"--rocm-path={rocm_path}", "-lamdhip64"])
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
    return exe


def bench_candidate(
    runner_exe: Path,
    hsaco_path: Path,
    cand: AutotuneCandidate,
    m: int,
    n: int,
    k: int,
    gpu_idx: int,
    warmup: int,
    iters: int,
    peak_bw_override: float | None = None,
    peak_tflops_override: float | None = None,
) -> dict[str, object]:
    """Run one audited candidate HSACO on GPU and collect latency, BW, TFLOPS, power, parity."""
    p = cand.schedule.problem
    met = cand.metrics
    p0 = read_gpu_power_watts(gpu_idx)
    t0 = time.monotonic()
    proc = subprocess.run(
        [
            str(runner_exe),
            str(gpu_idx),
            str(hsaco_path),
            p.name,
            str(m),
            str(n),
            str(k),
            str(p.bm),
            str(p.bn),
            str(met.threads),
            str(met.split_k_factor),
            str(warmup),
            str(iters),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    _ = time.monotonic() - t0
    p1 = read_gpu_power_watts(gpu_idx)
    power_samples = [x for x in (p0, p1) if x is not None]
    power_watts = round(statistics.mean(power_samples), 2) if power_samples else None

    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    median_us = float(raw["median_us"])
    lat_s = max(1e-9, median_us * 1e-6)
    elem_bytes = 2 if p.dtype_a in ("f16", "bf16") else 1
    out_bytes = 2 if p.dtype_out in ("f16", "bf16") else 4
    bytes_moved = (m * k + n * k) * elem_bytes + (m * n * out_bytes)
    achieved_bw_gbs = round((bytes_moved / lat_s) / 1e9, 2)
    achieved_tflops = round(((2.0 * m * n * k) / lat_s) / 1e12, 3)

    peaks = get_peak_specs(cand.schedule.target.name, peak_bw_override, peak_tflops_override)
    bw_domain = "L3" if met.fits_l3 else "HBM"
    denom_bw = peaks["peak_l3_gbs"] if met.fits_l3 else peaks["peak_hbm_gbs"]
    pct_peak_bw = round(100.0 * achieved_bw_gbs / max(1e-6, denom_bw), 2)
    pct_peak_tflops = round(100.0 * achieved_tflops / max(1e-6, peaks["peak_fp16_tflops"]), 2)
    parity_ok = float(raw["rel_l2_err"]) <= 1e-2 and float(raw["max_abs_err"]) <= 0.1

    return {
        "latency_us": round(median_us, 3),
        "min_us": round(float(raw["min_us"]), 3),
        "p95_us": round(float(raw["p95_us"]), 3),
        "achieved_bw_gbs": achieved_bw_gbs,
        "pct_peak_bw": pct_peak_bw,
        "bw_domain": bw_domain,
        "achieved_tflops": achieved_tflops,
        "pct_peak_tflops": pct_peak_tflops,
        "power_watts": power_watts,
        "max_abs_err": float(raw["max_abs_err"]),
        "rel_l2_err": float(raw["rel_l2_err"]),
        "parity_ok": parity_ok,
    }


def serialize_candidate(cand: AutotuneCandidate) -> dict[str, object]:
    p = cand.schedule.problem
    m = cand.metrics
    return {
        "rank": cand.rank,
        "kernel": p.name,
        "params": {
            "bm": p.bm,
            "bn": p.bn,
            "bk": p.bk,
            "tm": p.tm,
            "tn": p.tn,
            "nbuf": p.nbuf,
            "pad": p.pad,
            "swizzle": p.swizzle,
            "b_rot": p.b_rot,
            "srp_override": p.srp_override,
            "split_k": p.split_k,
            "split_k_factor": m.split_k_factor,
            "rast_m": m.rast_m,
        },
        "llvm_knobs": cand.llvm_knobs.to_dict(),
        "analytical": dataclasses.asdict(m),
        "isa_audit": cand.isa_audit,
        "isa_verify": cand.isa_verify,
        "bench": cand.bench,
    }


def format_target_patch(winner: AutotuneCandidate, op: str, m: int, n: int, k: int) -> str:
    """Render a suggested diff/patch snippet for emit.py / planner.py / targets.json."""
    p = winner.schedule.problem
    t = winner.schedule.target
    met = winner.metrics
    sk_tag = "_sk" if p.split_k else ""
    canon_name = f"hix2_{op}_{p.bm}x{p.bn}{sk_tag}"
    new_line = (
        f'    TileProblem("{canon_name}", {p.bm}, {p.bn}, {p.bk}, {p.tm}, {p.tn}, '
        f"nbuf={p.nbuf}, pad={p.pad}, swizzle={p.swizzle}, b_rot={p.b_rot}, "
        f"srp_override={p.srp_override}, rast_m={met.rast_m}, "
        f"split_k={p.split_k}),"
    )
    emit_path = KERNELS_DIR / "ir/emit.py"
    old_lines = emit_path.read_text(encoding="utf-8").splitlines()
    target_idx = None
    for i, ln in enumerate(old_lines):
        if f'TileProblem("{canon_name}"' in ln:
            target_idx = i
            break
    if target_idx is not None:
        new_lines = list(old_lines)
        new_lines[target_idx] = new_line
        diff_txt = "\n".join(
            difflib.unified_diff(
                old_lines[max(0, target_idx - 2) : target_idx + 3],
                new_lines[max(0, target_idx - 2) : target_idx + 3],
                fromfile="a/kernels/ir/emit.py",
                tofile="b/kernels/ir/emit.py",
                lineterm="",
            )
        )
    else:
        diff_txt = f"--- a/kernels/ir/emit.py\n+++ b/kernels/ir/emit.py\n+{new_line}"

    eff_w = (
        winner.isa_audit["effective_waves_per_simd"]
        if winner.isa_audit and "effective_waves_per_simd" in winner.isa_audit
        else met.effective_waves_per_simd
    )
    knob_line = (
        f"# llvm_knobs: {winner.llvm_knobs.tag()} flags={winner.llvm_knobs.clang_flags()}\n"
        if winner.llvm_knobs.tag() != "default"
        else ""
    )
    notes = (
        f"# Tuned winner for ({t.name}, {op}, M={m}, N={n}, K={k}): {p.name}\n"
        f"# Analytical vs Audit waves/simd: planner={met.effective_waves_per_simd}w/simd, "
        f"effective={eff_w}w/simd, lds={met.lds_bytes}B, vgpr_alloc={met.vgpr_alloc}\n"
        f"# planner.py / targets.json cache hints: rast_m={met.rast_m}, "
        f"use_slc={met.use_slc}, split_k_factor={met.split_k_factor}\n"
        f"{knob_line}"
    )
    return notes + diff_txt


def _candidate_gate_passed(cand: AutotuneCandidate, verify_isa_enabled: bool) -> bool:
    audit_ok = bool(cand.isa_audit and cand.isa_audit.get("passed"))
    if not verify_isa_enabled:
        return audit_ok
    verify_ok = bool(cand.isa_verify and cand.isa_verify.get("passed"))
    return audit_ok and verify_ok


def run_autotune(
    *,
    arch: str,
    op: str,
    m: int,
    n: int,
    k: int,
    mode: str = "dry-run",
    num_cus: int | None = None,
    top_k: int = 8,
    gpu_idx: int = 0,
    warmup: int = 10,
    iters: int = 50,
    max_occ_delta: int = 0,
    llvm_bin: Path | None = None,
    rocm_path: Path | None = None,
    targets_path: Path = DEFAULT_TARGETS_PATH,
    peak_bw_gbs: float | None = None,
    peak_tflops: float | None = None,
    show_target_patch: bool = False,
    sweep_llvm_knobs: bool = False,
    verify_isa_enabled: bool = True,
    check_p2p: bool = False,
) -> dict[str, object]:
    """Execute dry-run, compile-audit, or bench autotuning and return the JSON receipt."""
    if op not in OP_REGISTRY:
        raise ValueError(f"Unsupported op {op!r}; registered: {sorted(OP_REGISTRY)}")
    targets = load_targets(targets_path)
    if arch not in targets:
        raise ValueError(f"Unknown arch {arch!r}; available: {sorted(targets)}")

    target = targets[arch]
    op_spec = OP_REGISTRY[op]
    schedules, enumerated = op_spec.enumerate_fn(target, m, n, k, num_cus)

    candidates = [
        AutotuneCandidate(
            schedule=sc,
            metrics=compute_analytical_metrics(
                sc,
                m=m,
                n=n,
                k=k,
                num_cus=num_cus,
                peak_bw_override=peak_bw_gbs,
                peak_tflops_override=peak_tflops,
            ),
        )
        for sc in schedules
    ]
    frontier = pareto_prune(candidates)

    llvm_knob_candidates = 0
    if sweep_llvm_knobs:
        expanded: list[AutotuneCandidate] = []
        for base_cand in frontier:
            for knobs in enumerate_llvm_knob_configs(target, base_cand.schedule, base_cand.metrics):
                llvm_knob_candidates += 1
                expanded.append(
                    AutotuneCandidate(
                        schedule=base_cand.schedule,
                        metrics=compute_analytical_metrics(
                            base_cand.schedule,
                            m=m,
                            n=n,
                            k=k,
                            num_cus=num_cus,
                            peak_bw_override=peak_bw_gbs,
                            peak_tflops_override=peak_tflops,
                            llvm_knobs=knobs,
                        ),
                        llvm_knobs=knobs,
                    )
                )
        frontier = pareto_prune(expanded)

    selected = frontier[: max(1, top_k)] if top_k > 0 else frontier

    audit_passed_count: int | None = None
    verify_passed_count: int | None = None
    benchmarked_count: int | None = None

    if mode in ("compile-audit", "bench"):
        resolved_llvm, resolved_rocm = resolve_rocm_path(llvm_bin, rocm_path)
        audit_passed_count = 0
        verify_passed_count = 0 if verify_isa_enabled else None
        survivors: list[tuple[AutotuneCandidate, Path]] = []
        with tempfile.TemporaryDirectory(prefix="hix2_kir_autotune_") as td:
            workdir = Path(td)
            for cand in selected:
                hsaco_path, audit, verify_rep = compile_and_audit_candidate(
                    cand,
                    op_spec=op_spec,
                    target=target,
                    workdir=workdir,
                    llvm_bin=resolved_llvm,
                    rocm_path=resolved_rocm,
                    max_occ_delta=max_occ_delta,
                    verify_isa_enabled=verify_isa_enabled,
                    check_p2p=check_p2p,
                )
                cand.isa_audit = audit
                cand.isa_verify = verify_rep
                if audit.get("passed"):
                    audit_passed_count += 1
                if verify_isa_enabled and verify_rep and verify_rep.get("passed"):
                    assert verify_passed_count is not None
                    verify_passed_count += 1
                if hsaco_path is not None:
                    survivors.append((cand, hsaco_path))

            if mode == "bench" and survivors:
                benchmarked_count = 0
                runner_exe = build_hip_bench_runner(workdir, resolved_rocm, resolved_llvm)
                for cand, hsaco_path in survivors:
                    cand.bench = bench_candidate(
                        runner_exe,
                        hsaco_path,
                        cand,
                        m=m,
                        n=n,
                        k=k,
                        gpu_idx=gpu_idx,
                        warmup=warmup,
                        iters=iters,
                        peak_bw_override=peak_bw_gbs,
                        peak_tflops_override=peak_tflops,
                    )
                    benchmarked_count += 1

    # Rank final list: measured latency when benchmarked, otherwise gate pass + est_score.
    if mode == "bench":
        selected.sort(
            key=lambda c: (
                0 if (_candidate_gate_passed(c, verify_isa_enabled) and c.bench and c.bench.get("parity_ok")) else 1,
                c.bench["latency_us"] if c.bench else math.inf,
                -c.metrics.est_score,
            )
        )
    elif mode == "compile-audit":
        selected.sort(
            key=lambda c: (
                0 if _candidate_gate_passed(c, verify_isa_enabled) else 1,
                -c.metrics.est_score,
            )
        )

    for idx, cand in enumerate(selected, start=1):
        cand.rank = idx

    winner: AutotuneCandidate | None = selected[0] if selected else None
    if mode == "compile-audit":
        passed_cands = [c for c in selected if _candidate_gate_passed(c, verify_isa_enabled)]
        winner = passed_cands[0] if passed_cands else None
    elif mode == "bench":
        ok_cands = [
            c for c in selected
            if _candidate_gate_passed(c, verify_isa_enabled) and c.bench and c.bench.get("parity_ok")
        ]
        winner = ok_cands[0] if ok_cands else None

    peaks = get_peak_specs(arch, peak_bw_gbs, peak_tflops)
    target_patch = format_target_patch(winner, op, m, n, k) if (show_target_patch and winner) else None

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "arch": arch,
        "op": op,
        "problem": {
            "m": m,
            "n": n,
            "k": k,
            "num_cus": num_cus if num_cus is not None else target.default_cus,
        },
        "target": {
            "name": target.name,
            "family": target.family,
            "wave_size": target.wave_size,
            "simds_per_cu": target.simds_per_cu,
            "vgprs_per_simd": target.vgprs_per_simd,
            "vgpr_granule": target.vgpr_granule,
            "lds_per_cu_bytes": target.lds_per_cu_bytes,
            "l1_kb": target.l1_kb,
            "l2_mb": target.l2_mb,
            "l3_infinity_cache_mb": target.l3_infinity_cache_mb,
            **peaks,
        },
        "search_stats": {
            "enumerated": enumerated,
            "valid": len(schedules),
            "pareto_survivors": len(frontier),
            "evaluated": len(selected),
            "audit_passed": audit_passed_count,
            "verify_passed": verify_passed_count,
            "benchmarked": benchmarked_count,
            "sweep_llvm_knobs": sweep_llvm_knobs,
            "llvm_knob_candidates": llvm_knob_candidates,
        },
        "winner": serialize_candidate(winner) if winner is not None else None,
        "candidates": [serialize_candidate(c) for c in selected],
        "target_patch": target_patch,
    }


def format_summary_table(receipt: dict[str, object]) -> str:
    prob = receipt["problem"]
    stats = receipt["search_stats"]
    show_knobs = bool(stats.get("sweep_llvm_knobs"))
    knob_w = 0
    if show_knobs:
        knob_w = max(
            20,
            max((len(str((c.get("llvm_knobs") or {}).get("tag", "default"))) for c in receipt["candidates"]), default=20),
        )
    knob_hdr = f"  {'knobs':<{knob_w}}" if show_knobs else ""
    lines = [
        f"[HIX2-KIR AUTOTUNE] mode={receipt['mode']} arch={receipt['arch']} op={receipt['op']} "
        f"shape=({prob['m']}x{prob['n']}x{prob['k']}) cus={prob['num_cus']} "
        f"enumerated={stats['enumerated']} valid={stats['valid']} pareto={stats['pareto_survivors']}"
        + (f" llvm_knobs={stats['llvm_knob_candidates']}" if show_knobs else ""),
        f"rank kernel                                          vgpr(alloc)  lds_B  w/simd(v/l/eff) cliff    ai  cu_eff  score{knob_hdr}  status",
    ]
    for c in receipt["candidates"]:
        a = c["analytical"]
        status = "PARETO"
        if c["bench"] is not None:
            b = c["bench"]
            status = f"{b['latency_us']}us {b['achieved_tflops']}TF {b['achieved_bw_gbs']}GB/s"
        elif c["isa_verify"] is not None and not c["isa_verify"].get("passed"):
            status = "VERIFY-FAIL"
        elif c["isa_audit"] is not None:
            aud = c["isa_audit"]
            if aud.get("passed"):
                v_tag = "+VERIFY" if (c["isa_verify"] and c["isa_verify"].get("passed")) else ""
                status = f"AUDIT{v_tag}-PASS(kd={aud['kd_vgpr']},d={aud['occupancy_delta']})"
            else:
                status = "AUDIT-FAIL"
        w_str = f"{a['vgpr_waves_per_simd']}/{a['lds_waves_per_simd']}/{a['effective_waves_per_simd']}"
        knob_col = ""
        if show_knobs:
            ktag = str((c.get("llvm_knobs") or {}).get("tag", "default"))
            knob_col = f"  {ktag:<{knob_w}}"
        lines.append(
            f"{c['rank']:>4} {c['kernel']:<48} {a['vgpr_estimate']:>3}({a['vgpr_alloc']:>3}) "
            f"{a['lds_bytes']:>6}  {w_str:<15} {a['vgpr_headroom_to_cliff']:>5} "
            f"{a['tile_ai']:>5.1f}  {a['cu_efficiency']:>6.3f} {a['est_score']:>6.2f}{knob_col}  {status}"
        )
    if receipt.get("target_patch"):
        lines.extend(["", "--- Suggested Target Patch ---", str(receipt["target_patch"])])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline HIX2-KIR Pareto microbench autotuner")
    ap.add_argument("--arch", required=True, help="Target RDNA arch (e.g. gfx1030, gfx1100)")
    ap.add_argument("--op", default="dense_gemm", choices=sorted(OP_REGISTRY))
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--mode", default="dry-run", choices=("dry-run", "compile-audit", "bench"))
    ap.add_argument("--num-cus", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--max-occupancy-delta", type=int, default=0)
    ap.add_argument("--llvm-bin", type=Path, default=None)
    ap.add_argument("--rocm-path", type=Path, default=None)
    ap.add_argument("--targets", type=Path, default=DEFAULT_TARGETS_PATH)
    ap.add_argument("--peak-bw-gbs", type=float, default=None)
    ap.add_argument("--peak-tflops", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None, help="Write JSON receipt to path")
    ap.add_argument("--json", action="store_true", help="Emit JSON receipt on stdout")
    ap.add_argument("--show-target-patch", action="store_true")
    ap.add_argument(
        "--sweep-llvm-knobs",
        action="store_true",
        help="Expand Pareto tile frontier across pruned Tier 2 AMDGPU LLVM compiler knobs",
    )
    ap.add_argument(
        "--verify-isa",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Tier 1 static CFG/happens-before verifier in compile-audit and bench (default: enabled)",
    )
    ap.add_argument(
        "--check-p2p",
        action="store_true",
        help="Also enforce Tier 1 P2P/cross-WG ordering checks during verify_isa",
    )
    args = ap.parse_args()

    receipt = run_autotune(
        arch=args.arch,
        op=args.op,
        m=args.m,
        n=args.n,
        k=args.k,
        mode=args.mode,
        num_cus=args.num_cus,
        top_k=args.top_k,
        gpu_idx=args.gpu,
        warmup=args.warmup,
        iters=args.iters,
        max_occ_delta=args.max_occupancy_delta,
        llvm_bin=args.llvm_bin,
        rocm_path=args.rocm_path,
        targets_path=args.targets,
        peak_bw_gbs=args.peak_bw_gbs,
        peak_tflops=args.peak_tflops,
        show_target_patch=args.show_target_patch,
        sweep_llvm_knobs=args.sweep_llvm_knobs,
        verify_isa_enabled=args.verify_isa,
        check_p2p=args.check_p2p,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(receipt, separators=(",", ":")))
    else:
        print(format_summary_table(receipt))

    if args.mode in ("compile-audit", "bench") and receipt["winner"] is None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
