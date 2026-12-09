#!/usr/bin/env python3
"""Query and summarize AMD official machine-readable RDNA 1 / RDNA 2 / RDNA 3 / RDNA 3.5 ISA XMLs."""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SPECS_DIR = Path(__file__).resolve().parent.parent / "specs"
ARCH_XML = {
    "rdna1": SPECS_DIR / "amdgpu_isa_rdna1.xml",
    "rdna2": SPECS_DIR / "amdgpu_isa_rdna2.xml",
    "rdna3": SPECS_DIR / "amdgpu_isa_rdna3.xml",
    "rdna35": SPECS_DIR / "amdgpu_isa_rdna3_5.xml",
}

CORE_HIX2_INSNS = [
    "V_DOT2_F32_F16",
    "V_DOT4_I32_I8",
    "V_PERM_B32",
    "V_PERMLANE16_B32",
    "V_PERMLANEX16_B32",
    "V_FMA_MIXLO_F16",
    "V_CVT_PKRTZ_F16_F32",
    "DS_BPERMUTE_B32",
    "DS_SWIZZLE_B32",
    "DS_READ_B128",
    "DS_WRITE_B128",
    "GLOBAL_LOAD_DWORDX4",
    "GLOBAL_STORE_DWORDX2",
    "BUFFER_LOAD_DWORDX4",
    "S_LOAD_DWORDX4",
    "S_ATOMIC_ADD",
    "S_WAITCNT",
    "S_WAITCNT_VSCNT",
    "S_BARRIER",
    "S_MEMREALTIME",
]

CORE_HIX2_ENCODINGS = [
    "ENC_FLAT_GLBL",
    "ENC_MUBUF",
    "ENC_VOP3P",
    "ENC_VOP1_DPP16",
    "ENC_VOP1_DPP8",
    "ENC_SMEM",
]

RDNA3_CORE_HIX2_INSNS = [
    "V_DOT2_F32_F16",
    "V_DOT2ACC_F32_F16",
    "V_DUAL_DOT2ACC_F32_F16",
    "V_DOT4_I32_IU8",
    "V_PERM_B32",
    "V_PERMLANE16_B32",
    "V_PERMLANEX16_B32",
    "V_PERMLANE64_B32",
    "V_FMA_MIXLO_F16",
    "V_CVT_PK_RTZ_F16_F32",
    "V_EXP_F32",
    "DS_BPERMUTE_B32",
    "DS_SWIZZLE_B32",
    "DS_LOAD_B128",
    "DS_STORE_B128",
    "GLOBAL_LOAD_B128",
    "GLOBAL_LOAD_B32",
    "GLOBAL_STORE_B64",
    "GLOBAL_STORE_B32",
    "BUFFER_LOAD_B128",
    "S_LOAD_B128",
    "S_WAITCNT",
    "S_WAITCNT_VSCNT",
    "S_WAITCNT_DEPCTR",
    "S_DELAY_ALU",
    "S_BARRIER",
    "S_SENDMSG_RTN_B64",
]

RDNA3_WMMA_BF16_INSNS = [
    "V_WMMA_F32_16X16X16_F16",
    "V_WMMA_F32_16X16X16_BF16",
    "V_WMMA_F16_16X16X16_F16",
    "V_WMMA_BF16_16X16X16_BF16",
    "V_WMMA_I32_16X16X16_IU8",
    "V_WMMA_I32_16X16X16_IU4",
    "V_DOT2_F32_BF16",
    "V_DOT2_BF16_BF16",
    "V_DUAL_DOT2ACC_F32_BF16",
]

RDNA3_CORE_HIX2_ENCODINGS = [
    "ENC_FLAT_GLOBAL",
    "ENC_MUBUF",
    "ENC_VOP3P",
    "VOPDXY",
    "VOP1_VOP_DPP16",
    "VOP1_VOP_DPP8",
    "ENC_SMEM",
]


def load_isa(xml_path: Path) -> tuple[ET.Element, ET.Element]:
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"Missing ISA XML at {xml_path}. See specs/README.md for download URL."
        )
    root = ET.parse(xml_path).getroot()
    isa = root.find("ISA")
    if isa is None:
        raise RuntimeError(f"Unexpected XML structure in {xml_path}")
    return root, isa


def enc_fields(enc: ET.Element) -> list[tuple[str, str, str, str]]:
    out = []
    for f in enc.findall(".//Field"):
        fname = f.findtext("FieldName") or ""
        ranges = f.findall("BitLayout/Range")
        if ranges:
            off = ", ".join((r.findtext("BitOffset") or "?") for r in ranges)
            cnt = ", ".join((r.findtext("BitCount") or "?") for r in ranges)
        else:
            off = "?"
            cnt = "?"
        desc = " ".join((f.findtext("Description") or "").split())
        out.append((fname, off, cnt, desc))
    return out


def format_insn(insn: ET.Element, enc_map: dict[str, ET.Element]) -> str:
    name = insn.findtext("InstructionName") or "?"
    fg = insn.findtext("FunctionalGroup/Name") or insn.findtext("FunctionalGroup/FunctionalGroupName") or "-"
    desc = " ".join((insn.findtext("Description") or "").split())
    lines = [f"### `{name}`", f"- **Group:** {fg}", f"- **Description:** {desc}"]
    seen_enc: set[str] = set()
    for ie in insn.findall("InstructionEncodings/InstructionEncoding"):
        ename = ie.findtext("EncodingName") or "?"
        if ename in seen_enc:
            continue
        seen_enc.add(ename)
        op = ie.findtext("Opcode") or "?"
        ops = []
        for o in ie.findall("Operands/Operand"):
            fn = o.findtext("FieldName") or "-"
            df = o.findtext("DataFormatName") or "-"
            ot = o.findtext("OperandType") or "-"
            sz = o.findtext("OperandSize") or "?"
            ops.append(f"`{fn}` ({df}, {ot}, {sz}b)")
        lines.append(f"- **Encoding `{ename}` (opcode `{op}`):** " + ", ".join(ops))
    return "\n".join(lines)


def append_insn_section(
    parts: list[str],
    title: str,
    names: list[str],
    insn_map: dict[str, ET.Element],
    enc_map: dict[str, ET.Element],
) -> None:
    parts.extend([title, ""])
    for name in names:
        insn = insn_map.get(name.upper())
        if insn is None:
            parts.append(f"### `{name}`\n- *Not found in XML*")
        else:
            parts.append(format_insn(insn, enc_map))
        parts.append("")


def append_encoding_section(
    parts: list[str],
    title: str,
    names: list[str],
    enc_map: dict[str, ET.Element],
) -> None:
    parts.extend([title, ""])
    for ename in names:
        enc = enc_map.get(ename)
        if enc is None:
            continue
        bits = enc.findtext("BitCount") or "?"
        parts.extend([
            f"### `{ename}` ({bits}-bit)",
            "",
            "| Field | Offset | Width | Description |",
            "| --- | ---: | ---: | --- |",
        ])
        for fn, off, cnt, desc in enc_fields(enc):
            parts.append(f"| `{fn}` | {off} | {cnt} | {desc or '-'} |")
        parts.append("")


def cmd_search(isa: ET.Element, pattern: str) -> int:
    rx = re.compile(pattern, re.IGNORECASE)
    hits = 0
    insns_el = isa.find("Instructions")
    for insn in (insns_el if insns_el is not None else []):
        name = insn.findtext("InstructionName") or ""
        if rx.search(name):
            encs = sorted({ie.findtext("EncodingName") or "?" for ie in insn.findall("InstructionEncodings/InstructionEncoding")})
            desc = " ".join((insn.findtext("Description") or "").split())
            print(f"{name:28s} [{', '.join(encs)}]  {desc[:100]}")
            hits += 1
    print(f"\nTotal matches: {hits}", file=sys.stderr)
    return 0


def cmd_insn(isa: ET.Element, target: str) -> int:
    encs_el = isa.find("Encodings")
    enc_map = {e.findtext("EncodingName") or "": e for e in (encs_el if encs_el is not None else [])}
    t_up = target.upper()
    insns_el = isa.find("Instructions")
    for insn in (insns_el if insns_el is not None else []):
        if (insn.findtext("InstructionName") or "").upper() == t_up:
            print(format_insn(insn, enc_map))
            first_enc = insn.findtext("InstructionEncodings/InstructionEncoding/EncodingName")
            if first_enc and first_enc in enc_map:
                print(f"\nBitfields of `{first_enc}`:")
                for fn, off, cnt, desc in enc_fields(enc_map[first_enc]):
                    print(f"  [{off:>2s} + {cnt:>2s}b] {fn:16s} {desc}")
            return 0
    print(f"Instruction {target!r} not found", file=sys.stderr)
    return 1


def cmd_emit_quickref(root: ET.Element, isa: ET.Element, arch: str, out_path: Path) -> int:
    encs_el = isa.find("Encodings")
    insns_el = isa.find("Instructions")
    enc_map = {e.findtext("EncodingName") or "": e for e in (encs_el if encs_el is not None else [])}
    insn_map = {(i.findtext("InstructionName") or "").upper(): i for i in (insns_el if insns_el is not None else [])}
    arch_id = isa.findtext("Architecture/ArchitectureId") or "?"
    schema_ver = root.findtext("Document/SchemaVersion") or "1.1.1"

    if arch in ("rdna1", "rdna2"):
        title = (
            "# RDNA 1 (`gfx1010` / `gfx1011` BC-160 / `gfx1012`) Machine-Readable ISA Quick Reference for `hix2`"
            if arch == "rdna1"
            else "# RDNA 2 (`gfx1030`) Machine-Readable ISA Quick Reference for `hix2`"
        )
        xml_name = "amdgpu_isa_rdna1.xml" if arch == "rdna1" else "amdgpu_isa_rdna2.xml"
        parts = [
            title,
            "",
            f"Generated directly from AMD's official `specs/{xml_name}` (`ArchitectureId={arch_id}`, Schema `{schema_ver}`) via `tools/query_isa.py --arch {arch}`.",
            "",
        ]
        append_insn_section(parts, "## 1. Core `hix2` Instructions", CORE_HIX2_INSNS, insn_map, enc_map)
        append_encoding_section(parts, "## 2. Key Encoding Bitfields (`GLC` / `SLC` / `DLC`, `VOP3P`, `DPP`, `MUBUF`)", CORE_HIX2_ENCODINGS, enc_map)
    else:
        is_rdna35 = arch == "rdna35"
        title = (
            "# RDNA 3.5 (`gfx115x` / `gfx1151` Strix Halo) Machine-Readable ISA Quick Reference for `hix2`"
            if is_rdna35
            else "# RDNA 3 (`gfx110x` / `gfx1100`) Machine-Readable ISA Quick Reference for `hix2`"
        )
        xml_name = "amdgpu_isa_rdna3_5.xml" if is_rdna35 else "amdgpu_isa_rdna3.xml"
        fam_label = "RDNA 3.5" if is_rdna35 else "RDNA 3"
        parts = [
            title,
            "",
            f"Generated directly from AMD's official `specs/{xml_name}` (`ArchitectureId={arch_id}`, Schema `{schema_ver}`) via `tools/query_isa.py --arch {arch}`.",
            "",
        ]
        append_insn_section(parts, "## 1. Core `hix2` Instructions", RDNA3_CORE_HIX2_INSNS, insn_map, enc_map)
        append_insn_section(parts, f"## 2. {fam_label} WMMA & BF16 Instructions (Future `hix2` Compute Roadmap)", RDNA3_WMMA_BF16_INSNS, insn_map, enc_map)
        append_encoding_section(
            parts,
            "## 3. Key Encoding Bitfields (`GLC` / `SLC` / `DLC`, `VOP3P`, `VOPD`, `DPP`, `MUBUF`, `SMEM`)",
            RDNA3_CORE_HIX2_ENCODINGS,
            enc_map,
        )
        if not is_rdna35:
            parts.extend([
                "## 4. RDNA 2 (`gfx103x`) vs. RDNA 3 (`gfx110x`) Architecture & Hazard Delta for `hix2`",
                "",
                "| Area | RDNA 2 (`gfx103x`) | RDNA 3 (`gfx110x`) | Impact in `hix2` |",
                "| --- | --- | --- | --- |",
                "| VGPR file & granularity | 1024 VGPRs/SIMD, Wave32 alloc gran 16 (`<= 128` for 8w, `<= 256` for 4w/simd) | `gfx1100`/`1101`: 1536 VGPRs/SIMD, Wave32 alloc gran 24 (`<= 192` for 8w, `<= 216` for 7w, `<= 240` for 6w/simd); `gfx1102`/`1103`: 1024 VGPRs/SIMD, gran 16 | Exact pool/granularity occupancy & `.kd` hardware VGPR check in `kernels/check_isa.py`; adjusted RDNA3 caps in `build.zig` (`hix2_prefill_attn_*`: 216, `hix2_hi2_gemv_f16`: 96, `hix2_dspark_mix_rms`: 72) |",
                "| INT8 4-way dot product | `V_DOT4_I32_I8` (`__builtin_amdgcn_sdot4`) | `V_DOT4_I32_IU8` (`__builtin_amdgcn_sudot4`) | Unified via `sdot4_i8()` in `kernels/hip/common/hix2_rdna.h` |",
                "| Transcendental (`v_exp_f32`) hazard | No `VA_VDST` hazard | `VALUTransUseHazard`: inline-asm TRANS opaque to LLVM scheduler | Emit `s_waitcnt_depctr depctr_va_vdst(0)` inside `hw_exp2_f32()` in `kernels/hip/common/hix2_rdna.h` |",
                "| Global/LDS memory mnemonics | `global_{load,store}_dword*`, `ds_{read,write}_b128` | Renamed `global_{load,store}_b*`, `ds_{load,store}_b128` | Inline asm in `mega_grid_sync` (`inkling2/inkling2_megakernel.hip`) & `common/doorbell_ping.hip` guarded by `HIX2_RDNA3` |",
                "| Wall-clock timer | `S_MEMREALTIME` (SMEM) | `S_SENDMSG_RTN_B64` (`wall_clock64()`) | Unified via `gpu_wall_clock64()` in `kernels/hip/common/hix2_rdna.h` |",
                "| Wait states & dual-issue | `s_waitcnt`, `s_waitcnt_vscnt` | Adds `S_WAITCNT_DEPCTR`, `S_DELAY_ALU`, `VOPDXY` dual-issue (`V_DUAL_DOT2ACC_F32_*`) | Compiler emits `VOPD` / `S_DELAY_ALU` automatically at `-O3 -mcpu=gfx1100` |",
                "| Matrix cores (`WMMA`) & `BF16` | Scalar/VALU FP16/INT8 only | Wave32 `V_WMMA_{F32,F16,BF16}_16X16X16_*` & `V_WMMA_I32_16X16X16_IU{8,4}`, `V_DOT2_F32_BF16`, `V_DOT2_BF16_BF16` | Candidate fast path for prefill GEMM (`M >= 16`) & native BF16 weights/activations in future `hix2` kernels |",
                "",
            ])

    out_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out_path} ({len(parts)} lines)")
    return 0


def infer_arch(xml_path: Path, explicit_arch: str | None) -> str:
    if explicit_arch:
        return explicit_arch
    name = xml_path.name.lower()
    if "rdna3_5" in name or "rdna35" in name:
        return "rdna35"
    if "rdna3" in name:
        return "rdna3"
    if "rdna1" in name:
        return "rdna1"
    return "rdna2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["rdna1", "rdna2", "rdna3", "rdna35"], default=None, help="Target ISA profile (default: inferred or rdna2)")
    ap.add_argument("--xml", type=Path, default=None, help="Path to AMD MR ISA XML (defaults based on --arch)")
    ap.add_argument("--search", help="Regex over instruction names")
    ap.add_argument("--insn", help="Exact instruction name")
    ap.add_argument("--emit-quickref", type=Path, help="Generate markdown quick reference")
    args = ap.parse_args()

    arch = infer_arch(args.xml, args.arch) if args.xml else (args.arch or "rdna2")
    xml_path = args.xml or ARCH_XML[arch]
    root, isa = load_isa(xml_path)
    if args.search:
        return cmd_search(isa, args.search)
    if args.insn:
        return cmd_insn(isa, args.insn)
    if args.emit_quickref:
        return cmd_emit_quickref(root, isa, arch, args.emit_quickref)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
