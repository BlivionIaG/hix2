#!/usr/bin/env python3
"""Unit and optional LLVM hardware-probe tests for RDNA 2 / RDNA 3 VGPR & occupancy checks."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_isa


ALL_RDNA_TARGETS = (
    "gfx1030",
    "gfx1031",
    "gfx1032",
    "gfx1033",
    "gfx1034",
    "gfx1035",
    "gfx1036",
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
)


def test_occupancy_tables() -> None:
    for arch in ("gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036", "gfx1102", "gfx1103"):
        assert check_isa.vgpr_file_spec(arch) == (1024, 16), arch
        assert check_isa.calc_wave32_occupancy(arch, 4) == (16, 16)
        assert check_isa.calc_wave32_occupancy(arch, 64) == (64, 16)
        assert check_isa.calc_wave32_occupancy(arch, 65) == (80, 12)
        assert check_isa.calc_wave32_occupancy(arch, 112) == (112, 9)
        assert check_isa.calc_wave32_occupancy(arch, 128) == (128, 8)
        assert check_isa.calc_wave32_occupancy(arch, 144) == (144, 7)
        assert check_isa.calc_wave32_occupancy(arch, 160) == (160, 6)
        assert check_isa.calc_wave32_occupancy(arch, 192) == (192, 5)
        assert check_isa.calc_wave32_occupancy(arch, 239) == (240, 4)
        assert check_isa.calc_wave32_occupancy(arch, 256) == (256, 4)

    for arch in ("gfx1100", "gfx1101"):
        assert check_isa.vgpr_file_spec(arch) == (1536, 24), arch
        assert check_isa.calc_wave32_occupancy(arch, 4) == (24, 16)
        assert check_isa.calc_wave32_occupancy(arch, 96) == (96, 16)
        assert check_isa.calc_wave32_occupancy(arch, 97) == (120, 12)
        assert check_isa.calc_wave32_occupancy(arch, 144) == (144, 10)
        assert check_isa.calc_wave32_occupancy(arch, 168) == (168, 9)
        assert check_isa.calc_wave32_occupancy(arch, 191) == (192, 8)
        assert check_isa.calc_wave32_occupancy(arch, 192) == (192, 8)
        assert check_isa.calc_wave32_occupancy(arch, 216) == (216, 7)
        assert check_isa.calc_wave32_occupancy(arch, 240) == (240, 6)
        assert check_isa.calc_wave32_occupancy(arch, 248) == (264, 5)


def compile_probe(llvm_bin: Path, rocm_path: Path, arch: str, waves: int, tmpdir: Path, tag: str) -> tuple[Path, int]:
    hip = tmpdir / f"{tag}.hip"
    asm = tmpdir / f"{tag}.s"
    obj = tmpdir / f"{tag}.o"
    hsaco = tmpdir / f"{tag}.hsaco"
    hip.write_text(
        f"""#include <hip/hip_runtime.h>
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32), amdgpu_waves_per_eu({waves}, {waves})))
void probe_k(float* p) {{
    p[threadIdx.x] = 1.0f;
}}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            str(llvm_bin / "clang"),
            "-x",
            "hip",
            "--cuda-device-only",
            f"--rocm-path={rocm_path}",
            "-O3",
            f"--offload-arch={arch}",
            "-S",
            str(hip),
            "-o",
            str(asm),
        ],
        check=True,
    )
    subprocess.run(
        [str(llvm_bin / "llvm-mc"), "-triple", "amdgcn-amd-amdhsa", f"-mcpu={arch}", "-filetype=obj", str(asm), "-o", str(obj)],
        check=True,
    )
    subprocess.run([str(llvm_bin / "ld.lld"), "-shared", str(obj), "-o", str(hsaco)], check=True)
    m = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm.read_text(encoding="utf-8"))
    assert m, f"Missing .amdhsa_next_free_vgpr in {asm}"
    return hsaco, int(m.group(1))


def test_llvm_probes(llvm_bin: Path, rocm_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        for arch in ALL_RDNA_TARGETS:
            for req_waves in (4, 6, 8, 10, 12, 16):
                hsaco, next_free = compile_probe(llvm_bin, rocm_path, arch, req_waves, tmpdir, f"{arch}_w{req_waves}")
                kd_vgprs = check_isa.read_kd_allocated_vgprs(hsaco, "probe_k", 32)
                expected_kd = max(8, ((next_free + 7) // 8) * 8)
                assert kd_vgprs == expected_kd, f"{arch} w={req_waves}: kd={kd_vgprs} != expected {expected_kd}"
                _, got_waves = check_isa.calc_wave32_occupancy(arch, kd_vgprs)
                _, min_waves_hw_cap = check_isa.calc_wave32_occupancy(arch, 256)
                expected_min_waves = max(req_waves, min_waves_hw_cap)
                assert got_waves == expected_min_waves, (
                    f"{arch} w={req_waves}: next_free={next_free} kd={kd_vgprs} -> {got_waves}w/simd != {expected_min_waves}"
                )

        # Verify .kd hardware occupancy is reported accurately even when body uses only 2 VGPRs.
        bad_hsaco, next_free = compile_probe(llvm_bin, rocm_path, "gfx1100", 2, tmpdir, "gfx1100_w2_bad")
        assert next_free > 192, f"Expected inflated next_free_vgpr > 192, got {next_free}"
        ok_proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "check_isa.py"),
                "--llvm-bin",
                str(llvm_bin),
                "--mcpu",
                "gfx1100",
                "--hsaco",
                str(bad_hsaco),
                "--kernel",
                "probe_k",
                "--max-vgprs",
                "192",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_proc.returncode == 0, f"Unexpected check_isa.py failure: {ok_proc.stderr}"
        assert "kd=248, 5w/simd" in ok_proc.stdout, f"Missing .kd occupancy in stdout: {ok_proc.stdout}"
        fail_proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "check_isa.py"),
                "--llvm-bin",
                str(llvm_bin),
                "--mcpu",
                "gfx1100",
                "--hsaco",
                str(bad_hsaco),
                "--kernel",
                "probe_k",
                "--max-vgprs",
                "1",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert fail_proc.returncode != 0, "check_isa.py must fail when .vgpr_count exceeds --max-vgprs"
        print(f"[TEST-CHECK-ISA PASS] Verified all {len(ALL_RDNA_TARGETS)} RDNA targets against {llvm_bin}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llvm-bin", type=Path, default=None)
    ap.add_argument("--rocm-path", type=Path, default=Path("/opt/rocm"))
    args = ap.parse_args()

    test_occupancy_tables()
    if args.llvm_bin is not None:
        test_llvm_probes(args.llvm_bin, args.rocm_path)
    else:
        print("[TEST-CHECK-ISA PASS] Pure Python occupancy table assertions passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
