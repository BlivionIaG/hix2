#!/usr/bin/env python3
"""ISA and metadata audit gate for offline-compiled gfx1030 .hsaco binaries."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


def run_tool(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    return proc.stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llvm-bin", default="/opt/rocm/core-7.14/llvm/bin")
    ap.add_argument("--mcpu", default="gfx1030")
    ap.add_argument("--hsaco", required=True)
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--max-vgprs", type=int, required=True)
    ap.add_argument("--require-insn", action="append", default=[])
    ap.add_argument("--forbid-insn", action="append", default=[])
    args = ap.parse_args()

    llvm_bin = Path(args.llvm_bin)
    notes = run_tool([str(llvm_bin / "llvm-readelf"), "--notes", args.hsaco])
    disasm = run_tool([str(llvm_bin / "llvm-objdump"), f"--mcpu={args.mcpu}", "-d", args.hsaco])

    # Extract kernel metadata block from NT_AMDGPU_METADATA YAML.
    # Look for the block mentioning .name: <kernel> or .symbol: <kernel>.kd
    kpat = re.compile(
        rf"-\s+\.agpr_count:.*?(?=\n\s*-\s+\.agpr_count:|\n\s*amdhsa\.target:|\Z)",
        re.S,
    )
    block = None
    for m in kpat.finditer(notes):
        chunk = m.group(0)
        if f".name:           {args.kernel}" in chunk or f".name: {args.kernel}" in chunk or re.search(
            rf"\.name:\s+{re.escape(args.kernel)}\b", chunk
        ):
            block = chunk
            break
    if block is None:
        # Fallback if keys are ordered differently
        idx = notes.find(args.kernel)
        if idx < 0:
            raise AssertionError(f"Kernel {args.kernel!r} missing from NT_AMDGPU_METADATA")
        lo = notes.rfind("- .", 0, idx)
        hi = notes.find("\n  - .", idx)
        block = notes[lo if lo >= 0 else 0 : hi if hi >= 0 else len(notes)]

    def get_int(key: str) -> int:
        m = re.search(rf"\.{re.escape(key)}:\s+(\d+)", block)
        if not m:
            raise AssertionError(f"Missing .{key} in metadata for {args.kernel}:\n{block}")
        return int(m.group(1))

    private_sz = get_int("private_segment_fixed_size")
    vgprs = get_int("vgpr_count")
    sgprs = get_int("sgpr_count")
    wave_sz = get_int("wavefront_size")
    lds_sz = get_int("group_segment_fixed_size")

    assert private_sz == 0, f"{args.kernel}: scratch spill detected (private_segment_fixed_size={private_sz})"
    assert wave_sz == 32, f"{args.kernel}: expected wave32, got wavefront_size={wave_sz}"
    assert vgprs <= args.max_vgprs, f"{args.kernel}: vgpr_count={vgprs} exceeds max {args.max_vgprs}"

    # Slice disassembly for this kernel symbol if multiple exist
    k_dis = disasm
    m_sym = re.search(rf"<{re.escape(args.kernel)}>:", disasm)
    if m_sym:
        start = m_sym.start()
        m_next = re.search(r"\n[0-9a-f]+\s+<[^>]+>:", disasm[m_sym.end() :])
        end = m_sym.end() + m_next.start() if m_next else len(disasm)
        k_dis = disasm[start:end]

    for pat in args.require_insn:
        if not re.search(pat, k_dis):
            raise AssertionError(f"{args.kernel}: required ISA pattern {pat!r} not found in:\n{k_dis}")
    for pat in (*args.forbid_insn, r"\bs_atomic_", r"\bbuffer_wbinvl1\b"):
        if re.search(pat, k_dis):
            raise AssertionError(f"{args.kernel}: forbidden ISA pattern {pat!r} found in:\n{k_dis}")

    # On gfx1100, Wave32 allocates in multiples of 8 out of 384 VGPRs/SIMD; gfx1030 allocates 4 out of 256.
    if args.mcpu.startswith("gfx11"):
        vgpr_alloc = max(8, ((vgprs + 7) // 8) * 8)
        waves_per_simd = min(16, 384 // vgpr_alloc)
    else:
        vgpr_alloc = max(4, ((vgprs + 3) // 4) * 4)
        waves_per_simd = min(16, 256 // vgpr_alloc)
    print(
        f"[ISA-AUDIT PASS] {args.kernel}: wave={wave_sz} vgpr={vgprs}/{args.max_vgprs} "
        f"({waves_per_simd}w/simd) sgpr={sgprs} lds={lds_sz}B scratch={private_sz}B"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
