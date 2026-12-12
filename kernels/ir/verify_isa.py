#!/usr/bin/env python3
"""Tier 1 static AMDGCN RDNA2/RDNA3 CFG and happens-before safety verifier.

Zero runtime dependencies (pure Python stdlib). Parses either AMDGCN `.s`
assembly text or `llvm-objdump -d` disassembly from `.hsaco`, constructs per-kernel
basic-block Control-Flow Graphs, and statically verifies:

  1. Divergent `s_barrier` detection via EXEC-mask divergence depth lattice.
  2. LDS race & double-buffer ordering (`ds_write*` -> `s_waitcnt lgkmcnt(0)` ->
     `s_barrier` -> `ds_read*`, plus loop back-edge / overwrite checks),
     excluding intra-wave register shuffles (`ds_bpermute*`, `ds_swizzle*`).
  3. Cross-WG / P2P memory ordering (`s_waitcnt_vscnt(0)` / `s_waitcnt vmcnt(0)`
     before release stores/atomics, acquire bypass/invalidation `glc`/`dlc`/
     `sc0`/`sc1`/`buffer_gl0_inv`/`buffer_gl1_inv`, and `s_sleep` in spin-wait
     loops).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

SCHEMA_VERSION = "hix2_isa_verify_v1"

_OBJDUMP_SYM_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
_OBJDUMP_PREFIX_ADDR_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(.*)$")
_OBJDUMP_TRAIL_ADDR_RE = re.compile(r"//\s*([0-9a-fA-F]+)\s*:")
_LABEL_RE = re.compile(r"^\s*([A-Za-z_.$][A-Za-z0-9_.$]*):\s*$")
_GLBL_OR_KERNEL_RE = re.compile(
    r"^\s*\.(?:globl|global|amdhsa_kernel)\s+([A-Za-z_.$][A-Za-z0-9_.$]*)\b"
)
_TYPE_FUNC_RE = re.compile(
    r"^\s*\.type\s+([A-Za-z_.$][A-Za-z0-9_.$]*)\s*,\s*[@%]function\b"
)
_LGKMCNT_RE = re.compile(r"\blgkmcnt\((\d+)\)")
_VMCNT_RE = re.compile(r"\bvmcnt\((\d+)\)")
_VSCNT_PAREN_RE = re.compile(r"\bvscnt\((\d+)\)")
_OFFSET_MOD_RE = re.compile(r"\boffset:(-?(?:0x[0-9a-fA-F]+|\d+))")
_HEX_TARGET_RE = re.compile(r"\b(?:0x)?([0-9a-fA-F]+)\b")
_SYM_OFF_TARGET_RE = re.compile(r"<([^+>]+)(?:\+0x([0-9a-fA-F]+))?>")

_SAVEEXEC_RE = re.compile(
    r"^s_(?:and|or|xor|andn2|orn2|nand|nor|xnor)_saveexec_(?:b32|b64)$"
)
_EXEC_NARROW_RE = re.compile(r"^s_(?:and|andn2)_b(?:32|64)$")
_EXEC_RESTORE_RE = re.compile(r"^s_(?:mov|or|xor)_b(?:32|64)$")

_SHUFFLE_PREFIXES = ("ds_bpermute", "ds_permute", "ds_swizzle")
_LDS_ATOMIC_PREFIXES = (
    "ds_add",
    "ds_sub",
    "ds_rsub",
    "ds_inc",
    "ds_dec",
    "ds_min",
    "ds_max",
    "ds_and",
    "ds_or",
    "ds_xor",
    "ds_cmpswap",
    "ds_wrxchg",
    "ds_mskor",
    "ds_condxchg",
)


@dataclasses.dataclass(frozen=True)
class ParsedInsn:
    line: int
    mnemonic: str
    operands: tuple[str, ...]
    modifiers: frozenset[str]
    offset: int | None
    raw: str
    pc: int | None = None
    label: str | None = None


@dataclasses.dataclass
class ParsedKernel:
    name: str
    insns: list[ParsedInsn]
    labels: dict[str, int]
    pc_to_idx: dict[int, int]
    start_line: int


@dataclasses.dataclass
class BasicBlock:
    bid: int
    label: str
    start_idx: int
    end_idx: int
    insns: list[ParsedInsn]
    succs: list[int] = dataclasses.field(default_factory=list)
    preds: list[int] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class KernelCfg:
    kernel: ParsedKernel
    blocks: list[BasicBlock]
    insn_to_block: dict[int, int]
    back_edges: list[tuple[int, int]]
    loops: list[tuple[int, frozenset[int]]]


@dataclasses.dataclass(frozen=True)
class Diagnostic:
    severity: str
    rule: str
    kernel: str
    block: str
    line: int
    instruction: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)

    def format_text(self) -> str:
        return (
            f"[{self.severity.upper()}] {self.kernel} ({self.block}, line {self.line}) "
            f"[{self.rule}] `{self.instruction}`: {self.message}"
        )


def default_llvm_bin() -> str:
    """Locate ROCm LLVM bin directory matching check_isa.py conventions."""
    for ver in ("7.2.4", "7.2.3", "7.2.2", "7.2.1"):
        cand = Path(f"/opt/rocm-{ver}/llvm/bin")
        if (cand / "llvm-objdump").is_file():
            return str(cand)
    rocm_ver = Path("/opt/rocm/.info/version")
    if rocm_ver.is_file():
        ver_text = rocm_ver.read_text(encoding="utf-8", errors="ignore").strip()
        if ver_text.startswith("7.2.") and Path("/opt/rocm/llvm/bin/llvm-objdump").is_file():
            return "/opt/rocm/llvm/bin"
    if Path("/opt/rocm/core-7.14/llvm/bin/llvm-objdump").is_file():
        return "/opt/rocm/core-7.14/llvm/bin"
    if Path("/opt/rocm/llvm/bin/llvm-objdump").is_file():
        return "/opt/rocm/llvm/bin"
    return "/opt/rocm/core-7.14/llvm/bin"


def _strip_comment(line: str) -> tuple[str, int | None]:
    """Strip assembly comments and extract optional trailing objdump PC address."""
    pc: int | None = None
    m_pc = _OBJDUMP_TRAIL_ADDR_RE.search(line)
    if m_pc:
        try:
            pc = int(m_pc.group(1), 16)
        except ValueError:
            pc = None

    for marker in ("//", ";", "#"):
        idx = line.find(marker)
        if idx >= 0:
            line = line[:idx]
    return line.strip(), pc


def _split_operands(rest: str) -> tuple[tuple[str, ...], frozenset[str], int | None]:
    """Split operand string into comma-separated operands plus AMDGCN modifiers."""
    if not rest:
        return (), frozenset(), None

    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in rest:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur or parts:
        parts.append("".join(cur).strip())

    modifiers: set[str] = set()
    offset_val: int | None = None
    cleaned_ops: list[str] = []

    for idx, part in enumerate(parts):
        if not part:
            continue
        m_off = _OFFSET_MOD_RE.search(part)
        if m_off:
            try:
                offset_val = int(m_off.group(1), 0)
            except ValueError:
                offset_val = None
            part = _OFFSET_MOD_RE.sub("", part).strip()

        tokens = part.split()
        if not tokens:
            continue

        # In AMDGCN, trailing space-separated tokens on the last operand are
        # instruction modifiers such as glc/dlc/slc/sc0/sc1/nt/offen/idxen/lds.
        if idx == len(parts) - 1 and len(tokens) > 1:
            cleaned_ops.append(tokens[0])
            for mod in tokens[1:]:
                modifiers.add(mod.lower())
        else:
            cleaned_ops.append(" ".join(tokens))

    return tuple(cleaned_ops), frozenset(modifiers), offset_val


def _parse_insn(line_no: int, code: str, pc: int | None, pending_label: str | None) -> ParsedInsn | None:
    if not code:
        return None
    parts = code.split(None, 1)
    mnemonic = parts[0].lower()
    if mnemonic.startswith("."):
        return None
    rest = parts[1].strip() if len(parts) > 1 else ""
    operands, modifiers, offset = _split_operands(rest)
    return ParsedInsn(
        line=line_no,
        mnemonic=mnemonic,
        operands=operands,
        modifiers=modifiers,
        offset=offset,
        raw=code,
        pc=pc,
        label=pending_label,
    )


def _is_branch_mnemonic(mnemonic: str) -> bool:
    return mnemonic == "s_branch" or mnemonic.startswith("s_cbranch_")


def _is_conditional_branch(mnemonic: str) -> bool:
    return mnemonic.startswith("s_cbranch_")


def _is_terminator(mnemonic: str) -> bool:
    return mnemonic in ("s_endpgm", "s_endpgm_saved", "s_trap")


def _extract_branch_target_text(insn: ParsedInsn) -> str | None:
    if not insn.operands:
        return None
    return insn.operands[0].strip()


def _parse_objdump_kernels(lines: list[str]) -> list[ParsedKernel]:
    kernels: list[ParsedKernel] = []
    cur: ParsedKernel | None = None
    pending_label: str | None = None
    base_pc: int | None = None

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        m_sym = _OBJDUMP_SYM_RE.match(stripped)
        if m_sym:
            sym_addr = int(m_sym.group(1), 16)
            sym_name = m_sym.group(2)
            # Local basic-block labels in objdump appear as `<.LBB...>` or `<sym+0x...>`
            if sym_name.startswith(".L") and cur is not None:
                pending_label = sym_name
                continue
            cur = ParsedKernel(name=sym_name, insns=[], labels={}, pc_to_idx={}, start_line=line_no)
            kernels.append(cur)
            pending_label = sym_name
            base_pc = sym_addr
            continue

        if stripped.startswith("Disassembly of section"):
            continue
        if cur is None:
            continue

        code, pc = _strip_comment(raw_line)
        m_pref = _OBJDUMP_PREFIX_ADDR_RE.match(code)
        if m_pref:
            try:
                pc = int(m_pref.group(1), 16)
            except ValueError:
                pass
            code = m_pref.group(2).strip()

        m_lbl = _LABEL_RE.match(code)
        if m_lbl:
            lbl = m_lbl.group(1)
            cur.labels[lbl] = len(cur.insns)
            pending_label = lbl
            continue

        insn = _parse_insn(line_no, code, pc, pending_label)
        if insn is None:
            continue
        if pending_label is not None and pending_label not in cur.labels:
            cur.labels[pending_label] = len(cur.insns)
        if pc is not None:
            cur.pc_to_idx[pc] = len(cur.insns)
            if base_pc is not None and pc >= base_pc:
                cur.pc_to_idx.setdefault(pc - base_pc, len(cur.insns))
        cur.insns.append(insn)
        pending_label = None

    return [k for k in kernels if k.insns]


def _parse_asm_text_kernels(lines: list[str]) -> list[ParsedKernel]:
    declared_funcs: set[str] = set()
    branch_targets: set[str] = set()

    in_ignored_block = False
    in_text_section = True
    for raw_line in lines:
        code, _ = _strip_comment(raw_line)
        if not code:
            continue
        low = code.lower()
        if low.startswith(".amdgpu_metadata") or low.startswith(".amdhsa_kernel"):
            m_k = _GLBL_OR_KERNEL_RE.match(code)
            if m_k:
                declared_funcs.add(m_k.group(1))
            in_ignored_block = True
            continue
        if low.startswith(".end_amdgpu_metadata") or low.startswith(".end_amdhsa_kernel"):
            in_ignored_block = False
            continue
        if in_ignored_block:
            continue
        m_gl = _GLBL_OR_KERNEL_RE.match(code)
        if m_gl:
            declared_funcs.add(m_gl.group(1))
        m_tf = _TYPE_FUNC_RE.match(code)
        if m_tf:
            declared_funcs.add(m_tf.group(1))
        if low.startswith(".section"):
            in_text_section = ".text" in low
            continue
        if low == ".text":
            in_text_section = True
            continue
        if not in_text_section:
            continue
        parts = code.split(None, 1)
        if parts and _is_branch_mnemonic(parts[0].lower()) and len(parts) > 1:
            tgt = parts[1].split(",")[0].strip()
            branch_targets.add(tgt)

    kernels: list[ParsedKernel] = []
    cur: ParsedKernel | None = None
    pending_label: str | None = None
    in_ignored_block = False
    in_text_section = True
    ended = False

    for line_no, raw_line in enumerate(lines, start=1):
        code, pc = _strip_comment(raw_line)
        if not code:
            continue
        low = code.lower()
        if low.startswith(".amdgpu_metadata") or low.startswith(".amdhsa_kernel"):
            in_ignored_block = True
            continue
        if low.startswith(".end_amdgpu_metadata") or low.startswith(".end_amdhsa_kernel"):
            in_ignored_block = False
            continue
        if in_ignored_block:
            continue
        if low.startswith(".section"):
            in_text_section = ".text" in low
            continue
        if low == ".text":
            in_text_section = True
            continue
        if not in_text_section:
            continue

        m_lbl = _LABEL_RE.match(code)
        if m_lbl:
            lbl = m_lbl.group(1)
            is_local_dot = lbl.startswith(".L") or lbl.startswith("LBB") or lbl.startswith("BB")
            starts_new_kernel = (
                cur is None
                or lbl in declared_funcs
                or (not is_local_dot and lbl not in branch_targets and (ended or not lbl.startswith(".")))
            )
            if starts_new_kernel and not lbl.startswith(".Lfunc_end"):
                cur = ParsedKernel(name=lbl, insns=[], labels={}, pc_to_idx={}, start_line=line_no)
                kernels.append(cur)
                pending_label = lbl
                ended = False
            elif cur is not None:
                cur.labels[lbl] = len(cur.insns)
                pending_label = lbl
            continue

        if code.startswith("."):
            continue

        if cur is None:
            cur = ParsedKernel(name="<anonymous>", insns=[], labels={}, pc_to_idx={}, start_line=line_no)
            kernels.append(cur)

        insn = _parse_insn(line_no, code, pc, pending_label)
        if insn is None:
            continue
        if pending_label is not None and pending_label not in cur.labels:
            cur.labels[pending_label] = len(cur.insns)
        if pc is not None:
            cur.pc_to_idx[pc] = len(cur.insns)
        cur.insns.append(insn)
        pending_label = None
        if _is_terminator(insn.mnemonic):
            ended = True

    return [k for k in kernels if k.insns]


def parse_asm_kernels(text: str, *, is_objdump: bool = False) -> list[ParsedKernel]:
    """Parse AMDGCN `.s` text or `llvm-objdump -d` disassembly into per-kernel instruction lists."""
    lines = text.splitlines()
    if is_objdump or any(_OBJDUMP_SYM_RE.match(ln.strip()) for ln in lines):
        return _parse_objdump_kernels(lines)
    return _parse_asm_text_kernels(lines)


def _resolve_target_idx(kernel: ParsedKernel, insn: ParsedInsn) -> int | None:
    tgt = _extract_branch_target_text(insn)
    if not tgt:
        return None
    if tgt in kernel.labels:
        return kernel.labels[tgt]

    m_sym = _SYM_OFF_TARGET_RE.search(tgt)
    if m_sym:
        sym_name, hex_off = m_sym.group(1), m_sym.group(2)
        if sym_name in kernel.labels and hex_off is None:
            return kernel.labels[sym_name]
        if hex_off is not None:
            off_val = int(hex_off, 16)
            if off_val in kernel.pc_to_idx:
                return kernel.pc_to_idx[off_val]

    m_hex = _HEX_TARGET_RE.search(tgt)
    if m_hex and (tgt.startswith("0x") or any(c in "abcdefABCDEF" for c in m_hex.group(1))):
        addr = int(m_hex.group(1), 16)
        if addr in kernel.pc_to_idx:
            return kernel.pc_to_idx[addr]

    # Signed 16-bit dword immediate relative to PC+4 in raw llvm-objdump output.
    if insn.pc is not None:
        try:
            simm16 = int(tgt, 0)
            if -32768 <= simm16 <= 32767:
                rel_pc = insn.pc + 4 + simm16 * 4
                if rel_pc in kernel.pc_to_idx:
                    return kernel.pc_to_idx[rel_pc]
        except ValueError:
            pass
    return None


def build_cfg(kernel: ParsedKernel) -> KernelCfg:
    """Build basic-block CFG and detect DFS back-edges + natural loops."""
    n = len(kernel.insns)
    if n == 0:
        return KernelCfg(kernel=kernel, blocks=[], insn_to_block={}, back_edges=[], loops=[])

    leaders: set[int] = {0}
    idx_to_label: dict[int, str] = {}
    for lbl, idx in kernel.labels.items():
        if 0 <= idx < n:
            leaders.add(idx)
            idx_to_label.setdefault(idx, lbl)

    branch_targets: dict[int, int] = {}
    for i, insn in enumerate(kernel.insns):
        if _is_branch_mnemonic(insn.mnemonic):
            tgt_idx = _resolve_target_idx(kernel, insn)
            if tgt_idx is not None and 0 <= tgt_idx < n:
                leaders.add(tgt_idx)
                branch_targets[i] = tgt_idx
            if i + 1 < n:
                leaders.add(i + 1)
        elif _is_terminator(insn.mnemonic):
            if i + 1 < n:
                leaders.add(i + 1)

    sorted_leaders = sorted(leaders)
    blocks: list[BasicBlock] = []
    insn_to_block: dict[int, int] = {}
    for bid, start in enumerate(sorted_leaders):
        end = (sorted_leaders[bid + 1] - 1) if (bid + 1 < len(sorted_leaders)) else (n - 1)
        lbl = idx_to_label.get(start) or kernel.insns[start].label or f"BB{bid}"
        blk_name = f"BB{bid} ({lbl})" if not lbl.startswith("BB") else lbl
        blk = BasicBlock(
            bid=bid,
            label=blk_name,
            start_idx=start,
            end_idx=end,
            insns=kernel.insns[start : end + 1],
        )
        blocks.append(blk)
        for ii in range(start, end + 1):
            insn_to_block[ii] = bid

    for blk in blocks:
        last_idx = blk.end_idx
        last_insn = kernel.insns[last_idx]
        if _is_terminator(last_insn.mnemonic):
            continue
        if _is_branch_mnemonic(last_insn.mnemonic):
            if last_idx in branch_targets:
                tgt_bid = insn_to_block[branch_targets[last_idx]]
                if tgt_bid not in blk.succs:
                    blk.succs.append(tgt_bid)
            if _is_conditional_branch(last_insn.mnemonic) and blk.bid + 1 < len(blocks):
                fall_bid = blk.bid + 1
                if fall_bid not in blk.succs:
                    blk.succs.append(fall_bid)
        else:
            if blk.bid + 1 < len(blocks):
                fall_bid = blk.bid + 1
                if fall_bid not in blk.succs:
                    blk.succs.append(fall_bid)

    for blk in blocks:
        for s in blk.succs:
            if blk.bid not in blocks[s].preds:
                blocks[s].preds.append(blk.bid)

    # DFS back-edge detection (0=unvisited, 1=active, 2=done).
    state = [0] * len(blocks)
    back_edges: list[tuple[int, int]] = []

    def dfs(u: int) -> None:
        state[u] = 1
        for v in blocks[u].succs:
            if state[v] == 0:
                dfs(v)
            elif state[v] == 1:
                back_edges.append((u, v))
        state[u] = 2

    dfs(0)

    # Natural loop body per back-edge (u -> header).
    loops: list[tuple[int, frozenset[int]]] = []
    by_header: dict[int, set[int]] = {}
    for tail, header in back_edges:
        body = {header, tail}
        stack = [tail] if tail != header else []
        while stack:
            cur = stack.pop()
            for p in blocks[cur].preds:
                if p not in body:
                    body.add(p)
                    stack.append(p)
        by_header.setdefault(header, set()).update(body)
    for header, body in sorted(by_header.items()):
        loops.append((header, frozenset(body)))

    return KernelCfg(
        kernel=kernel,
        blocks=blocks,
        insn_to_block=insn_to_block,
        back_edges=back_edges,
        loops=loops,
    )


def _is_exec_reg(op: str) -> bool:
    return op.strip().lower() in ("exec", "exec_lo", "exec_hi")


def _is_full_exec_literal(op: str) -> bool:
    tok = op.strip().lower()
    return tok in ("-1", "0xffffffff", "0xffffffffffffffff")


def _step_exec_state(
    insn: ParsedInsn,
    depth: int,
    saved: dict[str, int],
) -> tuple[int, dict[str, int], bool]:
    """Update EXEC divergence depth across one instruction.

    Returns (new_depth, new_saved_map, is_barrier).
    """
    mnem = insn.mnemonic
    ops = insn.operands
    is_barrier = mnem in ("s_barrier", "s_barrier_wait")

    if _SAVEEXEC_RE.match(mnem) and ops:
        dst = ops[0].lower()
        new_saved = dict(saved)
        new_saved[dst] = depth
        return min(16, depth + 1), new_saved, is_barrier

    if _EXEC_NARROW_RE.match(mnem) and ops and _is_exec_reg(ops[0]):
        return min(16, depth + 1), dict(saved), is_barrier

    if _EXEC_RESTORE_RE.match(mnem) and len(ops) >= 2 and _is_exec_reg(ops[0]):
        if mnem.startswith("s_mov_"):
            src = ops[1].lower()
            if _is_full_exec_literal(src):
                return 0, dict(saved), is_barrier
            if src in saved:
                return saved[src], dict(saved), is_barrier
            return max(0, depth - 1), dict(saved), is_barrier

        # s_or_b32 exec_lo, exec_lo, s_saved  /  s_xor_b32 exec_lo, exec_lo, s_saved
        src_candidates = [o.lower() for o in ops[1:] if not _is_exec_reg(o)]
        for src in src_candidates:
            if src in saved:
                return saved[src], dict(saved), is_barrier
        return max(0, depth - 1), dict(saved), is_barrier

    return depth, dict(saved), is_barrier


def _check_divergent_barriers(cfg: KernelCfg) -> tuple[list[Diagnostic], int, int]:
    """Run forward lattice dataflow for EXEC divergence depth and flag s_barrier with depth > 0."""
    n_blocks = len(cfg.blocks)
    if n_blocks == 0:
        return [], 0, 0

    entry_depth: list[int | None] = [None] * n_blocks
    entry_saved: list[dict[str, int] | None] = [None] * n_blocks
    exit_depth: list[int | None] = [None] * n_blocks
    exit_saved: list[dict[str, int] | None] = [None] * n_blocks

    entry_depth[0] = 0
    entry_saved[0] = {}
    worklist: deque[int] = deque([0])

    while worklist:
        bid = worklist.popleft()
        d = entry_depth[bid]
        sv = entry_saved[bid]
        if d is None or sv is None:
            continue
        cur_d = d
        cur_sv = dict(sv)
        for insn in cfg.blocks[bid].insns:
            cur_d, cur_sv, _ = _step_exec_state(insn, cur_d, cur_sv)
        exit_depth[bid] = cur_d
        exit_saved[bid] = cur_sv

        for succ in cfg.blocks[bid].succs:
            pred_depths = [exit_depth[p] for p in cfg.blocks[succ].preds if exit_depth[p] is not None]
            if not pred_depths:
                continue
            joined_d = max(pred_depths)
            pred_svs = [exit_saved[p] for p in cfg.blocks[succ].preds if exit_saved[p] is not None]
            common_keys = set(pred_svs[0].keys())
            for psv in pred_svs[1:]:
                common_keys &= set(psv.keys())
            joined_sv = {k: max(psv[k] for psv in pred_svs) for k in common_keys}

            if (
                entry_depth[succ] is None
                or joined_d != entry_depth[succ]
                or joined_sv != entry_saved[succ]
            ):
                entry_depth[succ] = joined_d
                entry_saved[succ] = joined_sv
                worklist.append(succ)

    diagnostics: list[Diagnostic] = []
    max_depth = 0
    barrier_count = 0
    for blk in cfg.blocks:
        if entry_depth[blk.bid] is None or entry_saved[blk.bid] is None:
            continue
        cur_d = entry_depth[blk.bid] or 0
        cur_sv = dict(entry_saved[blk.bid] or {})
        max_depth = max(max_depth, cur_d)
        for insn in blk.insns:
            cur_d, cur_sv, is_bar = _step_exec_state(insn, cur_d, cur_sv)
            max_depth = max(max_depth, cur_d)
            if is_bar:
                barrier_count += 1
                if cur_d > 0:
                    diagnostics.append(
                        Diagnostic(
                            severity="error",
                            rule="divergent_barrier",
                            kernel=cfg.kernel.name,
                            block=blk.label,
                            line=insn.line,
                            instruction=insn.raw,
                            message=(
                                f"`{insn.mnemonic}` reachable with EXEC divergence depth={cur_d} "
                                "(Wave32 deadlock/hang risk)"
                            ),
                        )
                    )

    return diagnostics, max_depth, barrier_count


def _is_ds_shuffle(mnemonic: str) -> bool:
    return mnemonic.startswith(_SHUFFLE_PREFIXES)


def _is_ds_write(mnemonic: str) -> bool:
    if _is_ds_shuffle(mnemonic):
        return False
    return mnemonic.startswith("ds_write") or mnemonic.startswith(_LDS_ATOMIC_PREFIXES)


def _is_ds_read(mnemonic: str) -> bool:
    if _is_ds_shuffle(mnemonic):
        return False
    return mnemonic.startswith("ds_read")


def _ds_addr_key(insn: ParsedInsn, is_read: bool) -> tuple[str, int | None]:
    ops = insn.operands
    if is_read:
        addr = ops[1].lower() if len(ops) >= 2 else (ops[0].lower() if ops else "*")
    else:
        addr = ops[0].lower() if ops else "*"
    return addr, insn.offset


def _waits_lgkmcnt0(insn: ParsedInsn) -> bool:
    if insn.mnemonic == "s_waitcnt":
        raw = insn.raw.lower()
        m = _LGKMCNT_RE.search(raw)
        return bool(m and int(m.group(1)) == 0)
    if insn.mnemonic in ("s_wait_dscnt", "s_wait_kmcnt"):
        if insn.operands:
            try:
                return int(insn.operands[0], 0) == 0
            except ValueError:
                return False
    return False


def _waits_vmcnt0(insn: ParsedInsn) -> bool:
    if insn.mnemonic == "s_waitcnt":
        raw = insn.raw.lower()
        m = _VMCNT_RE.search(raw)
        return bool(m and int(m.group(1)) == 0)
    if insn.mnemonic == "s_wait_loadcnt":
        if insn.operands:
            try:
                return int(insn.operands[0], 0) == 0
            except ValueError:
                return False
    return False


def _waits_vscnt0(insn: ParsedInsn) -> bool:
    if insn.mnemonic == "s_waitcnt_vscnt":
        # s_waitcnt_vscnt null, 0  or  s_waitcnt_vscnt s0, 0  or  s_waitcnt_vscnt 0
        for op in reversed(insn.operands):
            try:
                return int(op, 0) == 0
            except ValueError:
                continue
        return False
    if insn.mnemonic == "s_waitcnt":
        m = _VSCNT_PAREN_RE.search(insn.raw.lower())
        return bool(m and int(m.group(1)) == 0)
    if insn.mnemonic == "s_wait_storecnt":
        if insn.operands:
            try:
                return int(insn.operands[0], 0) == 0
            except ValueError:
                return False
    return False


def _keys_disjoint_double_buffer(
    wkey: tuple[str, int | None],
    rkey: tuple[str, int | None],
) -> bool:
    """Return True when static LDS offsets clearly target disjoint double buffers."""
    _, w_off = wkey
    _, r_off = rkey
    if w_off is not None and r_off is not None and abs(w_off - r_off) >= 1024:
        return True
    return False


@dataclasses.dataclass(frozen=True)
class _LdsState:
    unwaited_writes: frozenset[tuple[str, int | None]]
    unbarriered_writes: frozenset[tuple[str, int | None]]
    active_reads: frozenset[tuple[str, int | None]]
    read_before_write: bool
    backedge_reads: frozenset[tuple[str, int | None]]


_EMPTY_LDS_STATE = _LdsState(
    unwaited_writes=frozenset(),
    unbarriered_writes=frozenset(),
    active_reads=frozenset(),
    read_before_write=False,
    backedge_reads=frozenset(),
)


def _step_lds_state(
    insn: ParsedInsn,
    state: _LdsState,
    *,
    kernel_name: str,
    block_label: str,
    emit_diags: list[Diagnostic] | None,
) -> _LdsState:
    mnem = insn.mnemonic

    if _is_ds_shuffle(mnem):
        return state

    if _waits_lgkmcnt0(insn):
        return dataclasses.replace(state, unwaited_writes=frozenset())

    if mnem in ("s_barrier", "s_barrier_wait"):
        if emit_diags is not None and state.unwaited_writes:
            emit_diags.append(
                Diagnostic(
                    severity="error",
                    rule="lds_unwaited_barrier",
                    kernel=kernel_name,
                    block=block_label,
                    line=insn.line,
                    instruction=insn.raw,
                    message=(
                        f"`{mnem}` reached with unwaited `ds_write*`; insert `s_waitcnt lgkmcnt(0)` "
                        "before `s_barrier`"
                    ),
                )
            )
        return _EMPTY_LDS_STATE

    if _is_ds_write(mnem):
        wkey = _ds_addr_key(insn, is_read=False)
        if emit_diags is not None:
            if wkey in state.active_reads or state.backedge_reads:
                why = (
                    "across loop back-edge without trailing `s_barrier`"
                    if state.backedge_reads
                    else f"same LDS slot `{wkey}` while active `ds_read*` not retired by `s_barrier`"
                )
                emit_diags.append(
                    Diagnostic(
                        severity="error",
                        rule="lds_war_overwrite",
                        kernel=kernel_name,
                        block=block_label,
                        line=insn.line,
                        instruction=insn.raw,
                        message=(
                            f"`{mnem}` overwrites LDS {why}; insert `s_barrier` after consumer reads"
                        ),
                    )
                )
        return _LdsState(
            unwaited_writes=state.unwaited_writes | {wkey},
            unbarriered_writes=state.unbarriered_writes | {wkey},
            active_reads=state.active_reads,
            read_before_write=state.read_before_write,
            backedge_reads=frozenset(),
        )

    if _is_ds_read(mnem):
        rkey = _ds_addr_key(insn, is_read=True)
        pending = state.unwaited_writes | state.unbarriered_writes
        if emit_diags is not None and pending:
            exact_hit = rkey in pending
            disjoint_dbuf = state.read_before_write and not exact_hit
            all_offset_disjoint = all(_keys_disjoint_double_buffer(wk, rkey) for wk in pending)
            if exact_hit or (not disjoint_dbuf and not all_offset_disjoint):
                missing = (
                    "`s_waitcnt lgkmcnt(0)` + `s_barrier`"
                    if state.unwaited_writes
                    else "`s_barrier`"
                )
                emit_diags.append(
                    Diagnostic(
                        severity="error",
                        rule="lds_raw_hazard",
                        kernel=kernel_name,
                        block=block_label,
                        line=insn.line,
                        instruction=insn.raw,
                        message=(
                            f"`{mnem}` follows unsynchronized `ds_write*` without intervening {missing}"
                        ),
                    )
                )
        rbw = state.read_before_write or (not state.unbarriered_writes)
        return _LdsState(
            unwaited_writes=state.unwaited_writes,
            unbarriered_writes=state.unbarriered_writes,
            active_reads=state.active_reads | {rkey},
            read_before_write=rbw,
            backedge_reads=state.backedge_reads,
        )

    return state


def _join_lds_states(states: list[_LdsState]) -> _LdsState:
    unwaited: set[tuple[str, int | None]] = set()
    unbar: set[tuple[str, int | None]] = set()
    reads: set[tuple[str, int | None]] = set()
    back_reads: set[tuple[str, int | None]] = set()
    rbw = True
    for st in states:
        unwaited |= st.unwaited_writes
        unbar |= st.unbarriered_writes
        reads |= st.active_reads
        back_reads |= st.backedge_reads
        rbw = rbw and st.read_before_write
    return _LdsState(
        unwaited_writes=frozenset(unwaited),
        unbarriered_writes=frozenset(unbar),
        active_reads=frozenset(reads),
        read_before_write=rbw,
        backedge_reads=frozenset(back_reads),
    )


def _check_lds_ordering(cfg: KernelCfg) -> tuple[list[Diagnostic], int, int, int]:
    """Verify ds_write* -> s_waitcnt lgkmcnt(0) -> s_barrier -> ds_read* and WAR overwrite safety."""
    n_blocks = len(cfg.blocks)
    if n_blocks == 0:
        return [], 0, 0, 0

    back_set = set(cfg.back_edges)
    entry_state: list[_LdsState | None] = [None] * n_blocks
    exit_state: list[_LdsState | None] = [None] * n_blocks

    entry_state[0] = _EMPTY_LDS_STATE
    worklist: deque[int] = deque([0])

    while worklist:
        bid = worklist.popleft()
        st = entry_state[bid]
        if st is None:
            continue
        cur = st
        for insn in cfg.blocks[bid].insns:
            cur = _step_lds_state(
                insn,
                cur,
                kernel_name=cfg.kernel.name,
                block_label=cfg.blocks[bid].label,
                emit_diags=None,
            )
        exit_state[bid] = cur

        for succ in cfg.blocks[bid].succs:
            incoming: list[_LdsState] = []
            for p in cfg.blocks[succ].preds:
                pst = exit_state[p]
                if pst is None:
                    continue
                if (p, succ) in back_set and pst.active_reads:
                    pst = dataclasses.replace(pst, backedge_reads=pst.backedge_reads | pst.active_reads)
                incoming.append(pst)
            if not incoming:
                continue
            joined = _join_lds_states(incoming)
            if entry_state[succ] != joined:
                entry_state[succ] = joined
                worklist.append(succ)

    diagnostics: list[Diagnostic] = []
    seen_diags: set[tuple[str, int, str]] = set()
    ds_writes = 0
    ds_reads = 0
    ds_shuffles = 0

    for blk in cfg.blocks:
        if entry_state[blk.bid] is None:
            continue
        cur = entry_state[blk.bid] or _EMPTY_LDS_STATE
        for insn in blk.insns:
            if _is_ds_shuffle(insn.mnemonic):
                ds_shuffles += 1
            elif _is_ds_write(insn.mnemonic):
                ds_writes += 1
            elif _is_ds_read(insn.mnemonic):
                ds_reads += 1
            blk_diags: list[Diagnostic] = []
            cur = _step_lds_state(
                insn,
                cur,
                kernel_name=cfg.kernel.name,
                block_label=blk.label,
                emit_diags=blk_diags,
            )
            for d in blk_diags:
                sig = (d.rule, d.line, d.block)
                if sig not in seen_diags:
                    seen_diags.add(sig)
                    diagnostics.append(d)

    return diagnostics, ds_writes, ds_reads, ds_shuffles


def _has_cache_bypass(insn: ParsedInsn) -> bool:
    return bool(insn.modifiers & {"glc", "dlc", "sc0", "sc1", "nt"})


def _is_global_or_buffer_store(mnemonic: str) -> bool:
    return mnemonic.startswith(("global_store", "buffer_store", "flat_store"))


def _is_global_or_buffer_load(mnemonic: str) -> bool:
    return mnemonic.startswith(("global_load", "buffer_load", "flat_load"))


def _is_global_atomic(mnemonic: str) -> bool:
    return mnemonic.startswith(("global_atomic", "buffer_atomic", "flat_atomic"))


def _is_compute_payload(mnemonic: str) -> bool:
    return mnemonic.startswith(("ds_write", "ds_read", "v_dot", "v_wmma", "v_mfma"))


@dataclasses.dataclass(frozen=True)
class _P2pState:
    unwaited_payload_vstore: bool
    unwaited_release_vstore: bool
    unwaited_vload: bool
    needs_acquire_inv: bool


_EMPTY_P2P_STATE = _P2pState(False, False, False, False)


def _step_p2p_state(
    insn: ParsedInsn,
    state: _P2pState,
    *,
    kernel_name: str,
    block_label: str,
    in_spin_loop: bool,
    emit_diags: list[Diagnostic] | None,
) -> _P2pState:
    mnem = insn.mnemonic
    payload_vs = state.unwaited_payload_vstore
    release_vs = state.unwaited_release_vstore
    vload = state.unwaited_vload
    need_inv = state.needs_acquire_inv

    if _waits_vscnt0(insn):
        payload_vs = False
        release_vs = False
    if _waits_vmcnt0(insn):
        vload = False
    if mnem in ("buffer_gl0_inv", "buffer_gl1_inv", "buffer_inv"):
        need_inv = False

    if mnem in ("s_barrier", "s_barrier_wait"):
        if emit_diags is not None and (payload_vs or release_vs):
            emit_diags.append(
                Diagnostic(
                    severity="error",
                    rule="p2p_missing_wait_vscnt",
                    kernel=kernel_name,
                    block=block_label,
                    line=insn.line,
                    instruction=insn.raw,
                    message=(
                        f"`{mnem}` reached with unwaited vector store; insert `s_waitcnt_vscnt null, 0`"
                    ),
                )
            )
        return _P2pState(False, False, vload, need_inv)

    if _is_global_atomic(mnem):
        if emit_diags is not None:
            if payload_vs:
                emit_diags.append(
                    Diagnostic(
                        severity="error",
                        rule="p2p_missing_wait_vscnt",
                        kernel=kernel_name,
                        block=block_label,
                        line=insn.line,
                        instruction=insn.raw,
                        message=(
                            f"Cross-WG/P2P atomic `{mnem}` issued after unwaited store without "
                            "`s_waitcnt_vscnt null, 0`"
                        ),
                    )
                )
            if vload:
                emit_diags.append(
                    Diagnostic(
                        severity="error",
                        rule="p2p_missing_wait_vmcnt",
                        kernel=kernel_name,
                        block=block_label,
                        line=insn.line,
                        instruction=insn.raw,
                        message=(
                            f"Cross-WG/P2P atomic `{mnem}` issued with unwaited load without "
                            "`s_waitcnt vmcnt(0)`"
                        ),
                    )
                )
        return _P2pState(False, False, False, True)

    if _is_global_or_buffer_store(mnem):
        is_release = mnem.startswith("global_store") and _has_cache_bypass(insn)
        if is_release:
            if emit_diags is not None:
                if payload_vs:
                    emit_diags.append(
                        Diagnostic(
                            severity="error",
                            rule="p2p_missing_wait_vscnt",
                            kernel=kernel_name,
                            block=block_label,
                            line=insn.line,
                            instruction=insn.raw,
                            message=(
                                f"P2P release store `{mnem}` issued after unwaited payload store without "
                                "`s_waitcnt_vscnt null, 0`"
                            ),
                        )
                    )
                if vload:
                    emit_diags.append(
                        Diagnostic(
                            severity="error",
                            rule="p2p_missing_wait_vmcnt",
                            kernel=kernel_name,
                            block=block_label,
                            line=insn.line,
                            instruction=insn.raw,
                            message=(
                                f"P2P release store `{mnem}` issued with unwaited load without "
                                "`s_waitcnt vmcnt(0)`"
                            ),
                        )
                    )
            return _P2pState(payload_vs, True, vload, need_inv)
        return _P2pState(True, release_vs, vload, need_inv)

    if _is_global_or_buffer_load(mnem):
        has_bypass = _has_cache_bypass(insn)
        if emit_diags is not None and not has_bypass and (in_spin_loop or need_inv):
            emit_diags.append(
                Diagnostic(
                    severity="error",
                    rule="p2p_missing_acquire_inv",
                    kernel=kernel_name,
                    block=block_label,
                    line=insn.line,
                    instruction=insn.raw,
                    message=(
                        f"P2P/cross-WG acquire load `{mnem}` lacks cache bypass (`glc`/`dlc`/`sc0`/`sc1`) "
                        "or prior `buffer_gl0_inv`/`buffer_gl1_inv`"
                    ),
                )
            )
        return _P2pState(payload_vs, release_vs, True, need_inv)

    return _P2pState(payload_vs, release_vs, vload, need_inv)


def _join_p2p_states(states: list[_P2pState]) -> _P2pState:
    return _P2pState(
        unwaited_payload_vstore=any(s.unwaited_payload_vstore for s in states),
        unwaited_release_vstore=any(s.unwaited_release_vstore for s in states),
        unwaited_vload=any(s.unwaited_vload for s in states),
        needs_acquire_inv=any(s.needs_acquire_inv for s in states),
    )


def _detect_spin_wait_loops(cfg: KernelCfg) -> tuple[set[int], list[Diagnostic]]:
    """Identify spin-wait loops and flag any lacking `s_sleep` or scalar/vector cache bypass."""
    spin_blocks: set[int] = set()
    diagnostics: list[Diagnostic] = []

    for header_bid, body in cfg.loops:
        insns_in_loop = [insn for b in sorted(body) for insn in cfg.blocks[b].insns]
        has_vec_load = any(_is_global_or_buffer_load(i.mnemonic) or _is_global_atomic(i.mnemonic) for i in insns_in_loop)
        has_scalar_load = any(i.mnemonic.startswith("s_load") for i in insns_in_loop)
        has_compute = any(_is_compute_payload(i.mnemonic) for i in insns_in_loop)
        has_store = any(_is_global_or_buffer_store(i.mnemonic) for i in insns_in_loop)
        has_bypass = any(_has_cache_bypass(i) or i.mnemonic in ("buffer_gl0_inv", "buffer_gl1_inv", "s_dcache_inv") for i in insns_in_loop)
        has_sleep = any(i.mnemonic == "s_sleep" for i in insns_in_loop)

        if has_compute:
            continue
        if not (has_vec_load or (has_scalar_load and not has_store)):
            continue
        # Data-processing/reduction loops store outputs without cache-bypass polling flags.
        if has_store and not has_bypass and not has_sleep:
            continue

        spin_blocks |= body
        has_inv_in_loop = any(i.mnemonic in ("buffer_gl0_inv", "buffer_gl1_inv") for i in insns_in_loop)
        if not has_vec_load and has_scalar_load:
            has_s_inv = any(i.mnemonic == "s_dcache_inv" for i in insns_in_loop)
            for b in sorted(body):
                for insn in cfg.blocks[b].insns:
                    if insn.mnemonic.startswith("s_load") and not _has_cache_bypass(insn) and not has_s_inv:
                        diagnostics.append(
                            Diagnostic(
                                severity="error",
                                rule="p2p_missing_acquire_inv",
                                kernel=cfg.kernel.name,
                                block=cfg.blocks[b].label,
                                line=insn.line,
                                instruction=insn.raw,
                                message=(
                                    f"Scalar spin-wait load `{insn.mnemonic}` lacks `glc` or `s_dcache_inv`"
                                ),
                            )
                        )
        elif has_inv_in_loop:
            # Loop explicitly invalidates L0/L1 vector cache on each poll iteration.
            pass

        if not has_sleep:
            hdr_blk = cfg.blocks[header_bid]
            first_insn = hdr_blk.insns[0]
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    rule="p2p_spin_missing_sleep",
                    kernel=cfg.kernel.name,
                    block=hdr_blk.label,
                    line=first_insn.line,
                    instruction=first_insn.raw,
                    message=(
                        f"P2P/cross-WG spin-wait loop at {hdr_blk.label} lacks `s_sleep` "
                        "(risks starving co-scheduled Wave32 waves)"
                    ),
                )
            )

    return spin_blocks, diagnostics


def _check_p2p_ordering(cfg: KernelCfg) -> list[Diagnostic]:
    """Verify release/acquire ordering and spin-wait s_sleep discipline for P2P/cross-WG code."""
    n_blocks = len(cfg.blocks)
    if n_blocks == 0:
        return []

    spin_blocks, spin_diags = _detect_spin_wait_loops(cfg)
    loop_inv_blocks: set[int] = set()
    for _, body in cfg.loops:
        if any(i.mnemonic in ("buffer_gl0_inv", "buffer_gl1_inv") for b in body for i in cfg.blocks[b].insns):
            loop_inv_blocks |= body

    entry_state: list[_P2pState | None] = [None] * n_blocks
    exit_state: list[_P2pState | None] = [None] * n_blocks
    entry_state[0] = _EMPTY_P2P_STATE
    worklist: deque[int] = deque([0])

    while worklist:
        bid = worklist.popleft()
        st = entry_state[bid]
        if st is None:
            continue
        cur = st
        in_spin = bid in spin_blocks
        for insn in cfg.blocks[bid].insns:
            cur = _step_p2p_state(
                insn,
                cur,
                kernel_name=cfg.kernel.name,
                block_label=cfg.blocks[bid].label,
                in_spin_loop=(in_spin and bid not in loop_inv_blocks),
                emit_diags=None,
            )
        if in_spin and bid not in loop_inv_blocks:
            cur = dataclasses.replace(cur, needs_acquire_inv=True)
        exit_state[bid] = cur

        for succ in cfg.blocks[bid].succs:
            incoming = [exit_state[p] for p in cfg.blocks[succ].preds if exit_state[p] is not None]
            if not incoming:
                continue
            joined = _join_p2p_states(incoming)
            if entry_state[succ] != joined:
                entry_state[succ] = joined
                worklist.append(succ)

    diagnostics: list[Diagnostic] = list(spin_diags)
    seen: set[tuple[str, int, str]] = {(d.rule, d.line, d.block) for d in diagnostics}

    for blk in cfg.blocks:
        if entry_state[blk.bid] is None:
            continue
        cur = entry_state[blk.bid] or _EMPTY_P2P_STATE
        in_spin = blk.bid in spin_blocks and blk.bid not in loop_inv_blocks
        for insn in blk.insns:
            blk_diags: list[Diagnostic] = []
            cur = _step_p2p_state(
                insn,
                cur,
                kernel_name=cfg.kernel.name,
                block_label=blk.label,
                in_spin_loop=in_spin,
                emit_diags=blk_diags,
            )
            for d in blk_diags:
                sig = (d.rule, d.line, d.block)
                if sig not in seen:
                    seen.add(sig)
                    diagnostics.append(d)

    return diagnostics


def verify_kernel(
    kernel: ParsedKernel,
    *,
    mcpu: str = "gfx1030",
    check_p2p: bool = False,
) -> dict[str, object]:
    """Run all Tier 1 static CFG + happens-before checks on a single ParsedKernel."""
    cfg = build_cfg(kernel)

    bar_diags, max_exec_depth, barrier_count = _check_divergent_barriers(cfg)
    lds_diags, ds_writes, ds_reads, ds_shuffles = _check_lds_ordering(cfg)

    global_atomics = sum(1 for i in kernel.insns if _is_global_atomic(i.mnemonic))
    sleeps = sum(1 for i in kernel.insns if i.mnemonic == "s_sleep")
    auto_p2p = (global_atomics > 0) or (sleeps > 0)
    run_p2p = check_p2p or auto_p2p
    p2p_diags = _check_p2p_ordering(cfg) if run_p2p else []

    all_diags = [*bar_diags, *lds_diags, *p2p_diags]
    all_diags.sort(key=lambda d: (d.line, d.rule))

    edge_count = sum(len(b.succs) for b in cfg.blocks)
    return {
        "kernel": kernel.name,
        "mcpu": mcpu,
        "passed": len(all_diags) == 0,
        "p2p_checked": run_p2p,
        "p2p_auto_triggered": (not check_p2p) and auto_p2p,
        "stats": {
            "blocks": len(cfg.blocks),
            "edges": edge_count,
            "back_edges": len(cfg.back_edges),
            "instructions": len(kernel.insns),
            "max_exec_depth": max_exec_depth,
            "barriers": barrier_count,
            "ds_writes": ds_writes,
            "ds_reads": ds_reads,
            "ds_shuffles": ds_shuffles,
            "global_atomics": global_atomics,
            "sleeps": sleeps,
        },
        "diagnostics": [d.to_dict() for d in all_diags],
        "errors": [d.format_text() for d in all_diags],
    }


def verify_asm_text(
    text: str,
    *,
    kernel: str | None = None,
    mcpu: str = "gfx1030",
    check_p2p: bool = False,
    is_objdump: bool = False,
    source: str = "<memory>",
) -> dict[str, object]:
    """Parse AMDGCN assembly/disassembly text and verify selected or all kernels."""
    parsed = parse_asm_kernels(text, is_objdump=is_objdump)
    if kernel is not None:
        matched = [k for k in parsed if k.name == kernel]
        if not matched:
            msg = f"Kernel {kernel!r} not found in {source} (found: {[k.name for k in parsed]})"
            return {
                "schema_version": SCHEMA_VERSION,
                "mcpu": mcpu,
                "source": source,
                "passed": False,
                "kernels": [],
                "errors": [msg],
            }
        parsed = matched
    elif not parsed:
        msg = f"No AMDGCN instructions/kernels parsed from {source}"
        return {
            "schema_version": SCHEMA_VERSION,
            "mcpu": mcpu,
            "source": source,
            "passed": False,
            "kernels": [],
            "errors": [msg],
        }

    k_reports = [verify_kernel(k, mcpu=mcpu, check_p2p=check_p2p) for k in parsed]
    all_errors: list[str] = []
    for rep in k_reports:
        all_errors.extend(rep["errors"])  # type: ignore[arg-type]

    return {
        "schema_version": SCHEMA_VERSION,
        "mcpu": mcpu,
        "source": source,
        "passed": len(all_errors) == 0,
        "kernels": k_reports,
        "errors": all_errors,
    }


def verify_hsaco(
    hsaco_path: Path,
    *,
    kernel: str | None = None,
    mcpu: str = "gfx1030",
    llvm_bin: Path | None = None,
    check_p2p: bool = False,
) -> dict[str, object]:
    """Disassemble `.hsaco` with `llvm-objdump -d` and run Tier 1 static verification."""
    resolved_llvm = llvm_bin if llvm_bin is not None else Path(default_llvm_bin())
    objdump = resolved_llvm / "llvm-objdump"
    if not objdump.is_file():
        raise FileNotFoundError(f"llvm-objdump not found at {objdump}")
    proc = subprocess.run(
        [str(objdump), f"--mcpu={mcpu}", "-d", str(hsaco_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"llvm-objdump failed ({proc.returncode}) on {hsaco_path}:\n{proc.stderr}"
        )
    return verify_asm_text(
        proc.stdout,
        kernel=kernel,
        mcpu=mcpu,
        check_p2p=check_p2p,
        is_objdump=True,
        source=str(hsaco_path),
    )


def format_report_text(report: dict[str, object]) -> str:
    """Format a human-readable summary of a verify_isa report."""
    lines: list[str] = []
    for krep in report.get("kernels", []):  # type: ignore[attr-defined]
        st = krep["stats"]
        tag = "PASS" if krep["passed"] else "FAIL"
        p2p_tag = " p2p=on" if krep["p2p_checked"] else ""
        lines.append(
            f"[ISA-VERIFY {tag}] {krep['kernel']} ({krep['mcpu']}): "
            f"bb={st['blocks']} edges={st['edges']} back={st['back_edges']} "
            f"insns={st['instructions']} max_exec_depth={st['max_exec_depth']} "
            f"barriers={st['barriers']} ds_w={st['ds_writes']} ds_r={st['ds_reads']} "
            f"shuf={st['ds_shuffles']}{p2p_tag}"
        )
    for err in report.get("errors", []):  # type: ignore[attr-defined]
        lines.append(f"  {err}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Tier 1 static AMDGCN RDNA2/RDNA3 CFG & happens-before verifier"
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--asm", type=Path, help="Path to AMDGCN .s assembly file")
    src.add_argument("--hsaco", type=Path, help="Path to compiled .hsaco ELF code object")
    ap.add_argument("--kernel", default=None, help="Verify only this kernel symbol")
    ap.add_argument("--mcpu", default="gfx1030", help="Target AMDGPU architecture")
    ap.add_argument("--llvm-bin", type=Path, default=None, help="Path to LLVM bin directory")
    ap.add_argument(
        "--check-p2p",
        action="store_true",
        help="Enforce P2P/cross-WG release/acquire/spin-wait ordering checks",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON report on stdout")
    args = ap.parse_args()

    try:
        if args.asm is not None:
            text = args.asm.read_text(encoding="utf-8")
            report = verify_asm_text(
                text,
                kernel=args.kernel,
                mcpu=args.mcpu,
                check_p2p=args.check_p2p,
                source=str(args.asm),
            )
        else:
            report = verify_hsaco(
                args.hsaco,
                kernel=args.kernel,
                mcpu=args.mcpu,
                llvm_bin=args.llvm_bin,
                check_p2p=args.check_p2p,
            )
    except (OSError, FileNotFoundError, RuntimeError) as exc:
        err_report = {
            "schema_version": SCHEMA_VERSION,
            "mcpu": args.mcpu,
            "source": str(args.asm or args.hsaco),
            "passed": False,
            "kernels": [],
            "errors": [str(exc)],
        }
        if args.json:
            print(json.dumps(err_report, separators=(",", ":")))
        else:
            print(f"[ISA-VERIFY ERROR] {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, separators=(",", ":")))
    else:
        print(format_report_text(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
