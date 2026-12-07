#!/usr/bin/env python3
"""ISA and metadata audit gate for offline-compiled RDNA 2 / RDNA 3 .hsaco binaries."""

from __future__ import annotations

import argparse
import re
import struct
import subprocess
import sys
from pathlib import Path


_RDNA3_LARGE_VGPR_ARCHES = {"gfx1100", "gfx1101", "gfx1151"}
DEFAULT_FORBID_INSNS = (
    r"\bs_atomic_",
    r"\bbuffer_wbinvl1\b",
    r"\bv_movrel",
    r"flat_load_|flat_store_",
)


def vgpr_file_spec(mcpu: str) -> tuple[int, int]:
    """Return (vgprs_per_simd, wave32_occupancy_granularity) for the target RDNA arch."""
    base = mcpu.split(":", 1)[0].strip().lower()
    if base in _RDNA3_LARGE_VGPR_ARCHES:
        # Phoenix/Navi31/Navi32 big pools: 1536 VGPRs/SIMD, occupancy step 24 in Wave32.
        return 1536, 24
    # RDNA 2 (gfx103x) and Navi33/Phoenix2 (gfx1102/gfx1103): 1024 VGPRs/SIMD, occupancy step 16.
    return 1024, 16


def calc_wave32_occupancy(mcpu: str, vgprs: int) -> tuple[int, int]:
    """Return (granulated_vgprs_for_occupancy, waves_per_simd) for Wave32."""
    pool, gran = vgpr_file_spec(mcpu)
    vgpr_alloc = max(gran, ((max(1, vgprs) + gran - 1) // gran) * gran)
    waves_per_simd = min(16, pool // vgpr_alloc)
    return vgpr_alloc, waves_per_simd


def read_kd_allocated_vgprs(hsaco_path: str | Path, kernel_name: str, wave_sz: int) -> int:
    """Decode hardware COMPUTE_PGM_RSRC1.VGPRS from `<kernel>.kd` in an AMDGPU ELF64 code object."""
    data = Path(hsaco_path).read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise AssertionError(f"{hsaco_path}: expected 64-bit little-endian ELF HSACO")
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 58)
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    kd_sym = f"{kernel_name}.kd".encode("utf-8")
    for _name, sh_type, _flags, _addr, sh_off, sh_size, sh_link, _info, _align, sh_entsize in sections:
        if sh_type not in (2, 11) or sh_entsize == 0:  # SHT_SYMTAB or SHT_DYNSYM
            continue
        strtab = sections[sh_link]
        strs = data[strtab[4] : strtab[4] + strtab[5]]
        for off in range(sh_off, sh_off + sh_size, sh_entsize):
            st_name, _info_b, _other, st_shndx, st_value, _st_size = struct.unpack_from("<IBBHQQ", data, off)
            end = strs.find(b"\x00", st_name)
            sym_name = strs[st_name : end if end >= 0 else len(strs)]
            if sym_name == kd_sym:
                if st_shndx >= len(sections):
                    raise AssertionError(f"{kernel_name}.kd has invalid section index {st_shndx}")
                sec = sections[st_shndx]
                kd_off = sec[4] + (st_value - sec[3])
                if kd_off + 0x34 > len(data):
                    raise AssertionError(f"{kernel_name}.kd truncated at offset 0x{kd_off:x}")
                rsrc1 = struct.unpack_from("<I", data, kd_off + 0x30)[0]
                gran_vgpr = rsrc1 & 0x3F
                step = 8 if wave_sz == 32 else 4
                return (gran_vgpr + 1) * step
    raise AssertionError(f"Kernel descriptor symbol {kernel_name}.kd not found in {hsaco_path}")


def run_tool(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    return proc.stdout


def extract_kernel_disasm(disasm: str, kernel_name: str) -> str:
    """Slice disassembly for a specific kernel symbol if present."""
    m_sym = re.search(rf"<{re.escape(kernel_name)}>:", disasm)
    if not m_sym:
        return disasm
    start = m_sym.start()
    m_next = re.search(r"\n[0-9a-f]+\s+<[^>]+>:", disasm[m_sym.end() :])
    end = m_sym.end() + m_next.start() if m_next else len(disasm)
    return disasm[start:end]


def check_disasm_insns(
    kernel_name: str,
    k_dis: str,
    require_insns: list[str] | tuple[str, ...] = (),
    forbid_insns: list[str] | tuple[str, ...] = (),
) -> None:
    """Verify required and forbidden ISA instruction regexes against kernel disassembly."""
    for pat in require_insns:
        if not re.search(pat, k_dis):
            raise AssertionError(f"{kernel_name}: required ISA pattern {pat!r} not found in:\n{k_dis}")
    for pat in (*forbid_insns, *DEFAULT_FORBID_INSNS):
        if re.search(pat, k_dis):
            raise AssertionError(f"{kernel_name}: forbidden ISA pattern {pat!r} found in:\n{k_dis}")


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
    kd_vgprs = read_kd_allocated_vgprs(args.hsaco, args.kernel, wave_sz)
    assert vgprs <= args.max_vgprs, f"{args.kernel}: vgpr_count={vgprs} exceeds max {args.max_vgprs}"

    # Slice disassembly for this kernel symbol if multiple exist
    k_dis = extract_kernel_disasm(disasm, args.kernel)
    check_disasm_insns(args.kernel, k_dis, args.require_insn, args.forbid_insn)

    eff_vgprs = max(vgprs, kd_vgprs)
    _, waves_per_simd = calc_wave32_occupancy(args.mcpu, eff_vgprs)
    print(
        f"[ISA-AUDIT PASS] {args.kernel}: wave={wave_sz} vgpr={vgprs}/{args.max_vgprs} "
        f"(kd={kd_vgprs}, {waves_per_simd}w/simd) sgpr={sgprs} lds={lds_sz}B scratch={private_sz}B"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
