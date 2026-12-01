#!/usr/bin/env python3
"""Query and summarize AMD's official machine-readable RDNA 2 (gfx1030) ISA XML."""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

DEFAULT_XML = Path(__file__).resolve().parent.parent / "specs" / "amdgpu_isa_rdna2.xml"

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


def load_isa(xml_path: Path) -> ET.Element:
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"Missing RDNA2 XML at {xml_path}. See specs/README.md for download URL."
        )
    tree = ET.parse(xml_path)
    isa = tree.getroot().find("ISA")
    if isa is None:
        raise RuntimeError(f"Unexpected XML structure in {xml_path}")
    return isa


def enc_fields(enc: ET.Element) -> list[tuple[str, str, str, str]]:
    out = []
    for f in enc.findall(".//Field"):
        fname = f.findtext("FieldName") or ""
        off = f.findtext("BitLayout/Range/BitOffset") or "?"
        cnt = f.findtext("BitLayout/Range/BitCount") or "?"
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


def cmd_emit_quickref(isa: ET.Element, out_path: Path) -> int:
    encs_el = isa.find("Encodings")
    insns_el = isa.find("Instructions")
    enc_map = {e.findtext("EncodingName") or "": e for e in (encs_el if encs_el is not None else [])}
    insn_map = {(i.findtext("InstructionName") or "").upper(): i for i in (insns_el if insns_el is not None else [])}

    parts = [
        "# RDNA 2 (`gfx1030`) Machine-Readable ISA Quick Reference for `hix2`",
        "",
        "Generated directly from AMD's official `specs/amdgpu_isa_rdna2.xml` (`ArchitectureId=6`, Schema `1.1.1`) via `tools/query_isa.py`.",
        "",
        "## 1. Core `hix2` Instructions",
        "",
    ]

    for name in CORE_HIX2_INSNS:
        insn = insn_map.get(name.upper())
        if insn is None:
            parts.append(f"### `{name}`\n- *Not found in XML*")
        else:
            parts.append(format_insn(insn, enc_map))
        parts.append("")

    parts.extend([
        "## 2. Key Encoding Bitfields (`GLC` / `SLC` / `DLC`, `VOP3P`, `DPP`, `MUBUF`)",
        "",
    ])

    for ename in CORE_HIX2_ENCODINGS:
        enc = enc_map.get(ename)
        if enc is None:
            continue
        bits = enc.findtext("BitCount") or "?"
        parts.append(f"### `{ename}` ({bits}-bit)")
        parts.append("")
        parts.append("| Field | Offset | Width | Description |")
        parts.append("| --- | ---: | ---: | --- |")
        for fn, off, cnt, desc in enc_fields(enc):
            parts.append(f"| `{fn}` | {off} | {cnt} | {desc or '-'} |")
        parts.append("")

    out_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out_path} ({len(parts)} lines)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=Path, default=DEFAULT_XML)
    ap.add_argument("--search", help="Regex over instruction names")
    ap.add_argument("--insn", help="Exact instruction name")
    ap.add_argument("--emit-quickref", type=Path, help="Generate markdown quick reference")
    args = ap.parse_args()

    isa = load_isa(args.xml)
    if args.search:
        return cmd_search(isa, args.search)
    if args.insn:
        return cmd_insn(isa, args.insn)
    if args.emit_quickref:
        return cmd_emit_quickref(isa, args.emit_quickref)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
