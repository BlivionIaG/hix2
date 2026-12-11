#!/usr/bin/env python3
"""Unit tests for HIX2-KIR IR, resource planner, cache policy, and deterministic emitter."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from emit import (
    DENSE_GEMM_PROBLEMS,
    REPO_ROOT,
    emit_arch_spec_h,
    emit_arch_spec_zig,
    emit_check_isa_manifest,
    emit_dense_gemm_hip,
    write_or_check,
)
from ir import EpilogueDAG, EpilogueOp, QuantDecoderSpec, TileProblem
from planner import (
    calc_wave32_occupancy,
    load_targets,
    plan_cache_policy,
    solve_schedule,
)


class TestKirTargetsAndPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = load_targets()

    def test_all_eight_targets_present_and_wave32(self) -> None:
        expected = {
            "gfx1030", "gfx1031",
            "gfx1100", "gfx1101", "gfx1150", "gfx1151",
            "gfx1200", "gfx1201",
        }
        self.assertEqual(set(self.targets.keys()), expected)
        for name, spec in self.targets.items():
            self.assertEqual(spec.wave_size, 32, name)
            self.assertEqual(spec.simds_per_cu, 2, name)
            self.assertEqual(spec.lds_banks, 32, name)
            self.assertEqual(spec.lds_per_cu_bytes, 65536, name)
            self.assertTrue(spec.has_dot2_f16 and spec.has_dot4_i8, name)

    def test_vgpr_granule_and_occupancy_math(self) -> None:
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1030"], 65), (80, 12))
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1030"], 128), (128, 8))
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1100"], 190), (192, 8))
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1100"], 216), (216, 7))
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1150"], 65), (80, 12))
        self.assertEqual(calc_wave32_occupancy(self.targets["gfx1151"], 190), (192, 8))

    def test_mma_selection_rdna2_vs_rdna3_rdna4(self) -> None:
        prob = TileProblem("g64x64", 64, 64, 64, 8, 4)
        self.assertEqual(solve_schedule(prob, self.targets["gfx1030"]).mma_op, "dot2_f16")
        self.assertEqual(solve_schedule(prob, self.targets["gfx1031"]).mma_op, "dot2_f16")
        self.assertEqual(solve_schedule(prob, self.targets["gfx1100"]).mma_op, "wmma_f16")
        self.assertEqual(solve_schedule(prob, self.targets["gfx1151"]).mma_op, "wmma_f16")
        self.assertEqual(solve_schedule(prob, self.targets["gfx1201"]).mma_op, "wmma_f16")

        i8_prob = TileProblem("q8_64x64", 64, 64, 64, 8, 4, dtype_a="i8", dtype_b="i8")
        self.assertEqual(solve_schedule(i8_prob, self.targets["gfx1030"]).mma_op, "dot4_i8")
        self.assertEqual(solve_schedule(i8_prob, self.targets["gfx1100"]).mma_op, "wmma_i8")

    def test_bank_conflict_free_swizzle_and_double_buffer_limits(self) -> None:
        for prob in DENSE_GEMM_PROBLEMS:
            for arch in ("gfx1030", "gfx1100"):
                sc = solve_schedule(prob, self.targets[arch])
                self.assertTrue(sc.bank_conflict_free, f"{prob.name} on {arch}")
                self.assertLessEqual(
                    2 * sc.stage_bytes,
                    self.targets[arch].lds_per_cu_bytes // sc.min_blocks_per_cu,
                )

        # Simulate 32-bank 16B store mapping across 8 consecutive rows for BK=64 (CPR=8, SRP=1):
        # Every 2 rows (128B = 32 banks) hit disjoint 4-bank groups per chunk.
        cpr, srp, ld = 8, 1, 64
        for row_pair in range(0, 8, 2):
            banks = set()
            for r in (row_pair, row_pair + 1):
                sw = (r // srp) & (cpr - 1)
                byte_off = r * ld * 2 + ((0 ^ sw) << 4)
                b0 = (byte_off // 4) % 32
                for k in range(4):
                    banks.add((b0 + k) % 32)
            self.assertEqual(len(banks), 8)

        # Reject unswizzled power-of-2 stride without padding.
        bad = TileProblem("bad_lds", 64, 64, 64, 8, 4, pad=0, swizzle=False)
        with self.assertRaises(ValueError):
            solve_schedule(bad, self.targets["gfx1030"])

        # Reject LDS overflow on double-buffered oversized tile.
        huge = TileProblem("huge_lds", 128, 128, 128, 8, 16, nbuf=2)
        with self.assertRaises(ValueError):
            solve_schedule(huge, self.targets["gfx1030"])

    def test_l2_l3_cache_policy_and_cu_split_k_scaling(self) -> None:
        prob_sk = TileProblem("sk", 64, 64, 64, 8, 4, split_k=True)
        c36 = plan_cache_policy(self.targets["gfx1030"], prob_sk, m=256, n=256, k=8192, num_cus=36)
        c72 = plan_cache_policy(self.targets["gfx1030"], prob_sk, m=256, n=256, k=8192, num_cus=72)
        c96 = plan_cache_policy(self.targets["gfx1100"], prob_sk, m=256, n=256, k=8192, num_cus=96)
        self.assertLess(c36.recommended_split_k, c72.recommended_split_k)
        self.assertLess(c72.recommended_split_k, c96.recommended_split_k)
        self.assertEqual(c72.rast_m, 8)

        # Decode-like huge cold weights exceeding L3 enable SLC streaming.
        prob_dec = TileProblem("dec", 32, 64, 64, 4, 4)
        cold = plan_cache_policy(self.targets["gfx1030"], prob_dec, m=16, n=16384, k=8192, num_cus=72)
        self.assertTrue(cold.use_slc)

        # Zero-L3 APU (gfx1150) detects large working set exceeding L2/L3 and shrinks rast_m.
        apu_big = plan_cache_policy(self.targets["gfx1150"], prob_sk, m=1024, n=4096, k=8192, num_cus=16)
        self.assertLessEqual(apu_big.rast_m, 4)
        self.assertFalse(apu_big.fits_l3)

    def test_epilogue_and_quant_vgpr_accounting(self) -> None:
        base = TileProblem("qbase", 64, 64, 64, 8, 4)
        sc0 = solve_schedule(base, self.targets["gfx1030"])
        ep = EpilogueDAG((EpilogueOp("bias"), EpilogueOp("gelu_erf"), EpilogueOp("store_f16")))
        qd = QuantDecoderSpec(scheme="hi2_v6", bits=4, group_size=64, hadamard_len=128, use_sdot4=True)
        sc1 = solve_schedule(base, self.targets["gfx1030"], epilogue=ep, quant=qd)
        self.assertGreater(sc1.vgpr_estimate, sc0.vgpr_estimate)

    def test_check_isa_manifest_and_emitter_determinism(self) -> None:
        m2 = emit_check_isa_manifest("gfx1030")
        m3 = emit_check_isa_manifest("gfx1100")
        self.assertEqual(len(m2), 7)
        self.assertEqual(len(m3), 7)
        self.assertIn("v_dot2", m2[0]["require_insns"][0])
        self.assertIn("v_wmma", m3[0]["require_insns"][0])

        self.assertEqual(emit_arch_spec_h(self.targets), emit_arch_spec_h(self.targets))
        self.assertEqual(emit_arch_spec_zig(self.targets), emit_arch_spec_zig(self.targets))
        self.assertEqual(emit_dense_gemm_hip(self.targets), emit_dense_gemm_hip(self.targets))

        # Generated files on disk match emitter output byte-for-byte.
        drifts = write_or_check(REPO_ROOT, check_only=True)
        self.assertEqual(drifts, [], f"Generated files drifted: {drifts}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
