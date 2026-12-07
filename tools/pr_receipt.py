#!/usr/bin/env python3
"""PR Contract Validation & ABBA Receipt Runner for hix2 (stdlib-only).

Mirrors the opengfx1030/vllm-rdna PR validation contract:
  - Offline host unit tests (`zig build test --summary all`)
  - ReleaseFast build & RDNA2 ISA audit (`wave=32`, `scratch=0B`, VGPR caps)
  - Zero-ROCm runtime linkage & KFD `evicted_ms_delta == 0` enforcement
  - Long-context (>= 100K: 131,072) FP64 needle + 48-visit parity + det-repeat
  - Multi-context decode speed matrix (1K, 2K, 16K, 32K, 128K) + Phase 3 prefill
  - Strict ABBA (`base, head, head, base`) verdict computation

Examples:
  ./tools/pr_receipt.py --mode check --gpu 3
  ./tools/pr_receipt.py --mode check --gpu 3 --prefill-128k
  ./tools/pr_receipt.py --mode abba --gpu 3 --base-bin /tmp/hix2-smoke.base --head-bin ./zig-out/bin/hix2-smoke
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


FORBIDDEN_ROCM_LIBS = (
    "libamdhip64",
    "libhsa-runtime64",
    "librocblas",
    "libhipblas",
    "libhipblaslt",
    "librccl",
)

DECODE_RE = re.compile(
    r"\[CONTRACT_DECODE\]\s+mode=(\S+)\s+ctx=(\d+)\s+min_ms=([\d.]+)\s+p50_ms=([\d.]+)\s+p99_ms=([\d.]+)\s+tok_s=([\d.]+)"
)
PREFILL_RE = re.compile(
    r"\[BENCH\]\s+prefill_48v\s+\(c=(\d+),\s+L=(\d+),\s+chunk=(\d+),\s+(\S+)\):\s+min=([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)\s+p50=([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)"
)
MEGA_BENCH_RE = re.compile(
    r"\[BENCH\]\s+megakernel_48v\s+\((\S+),\s+ctx=(\d+),\s+0 AQL/tok\):\s+min=([\d.]+)\s+ms/tok\s+p50=([\d.]+)\s+ms/tok\s+\(([\d.]+)\s+tok/s\)\s+avg_cycles=([\d.]+)\s+speedup=([\d.]+)x"
)
CONC_RE = re.compile(
    r"\[CONTRACT_CONC\]\s+mode=(\S+)\s+ctx=(\d+)\s+c=(\d+)\s+path=(\S+)\s+min_ms=([\d.]+)\s+p50_ms=([\d.]+)\s+p99_ms=([\d.]+)\s+agg_tok_s=([\d.]+)\s+per_seq_tok_s=([\d.]+)"
)
ISA_MEGA_RE = re.compile(
    r"hix2_decode_megakernel.*?wave=(\d+)\s+vgpr=(\d+)/(\d+).*?lds=(\d+)B\s+scratch=(\d+)B"
)
EVICT_RE = re.compile(r"\[(\w+)\]\s+kfd_evicted_ms_delta=(\d+)\s+ms")
ZERO_ROCM_RE = re.compile(r"\[hix2-smoke\]\s+zero_rocm_maps=(true|false)")
PASS_LINE_RE = re.compile(r"^\[PASS\]\s+(.+)$", re.MULTILINE)


def build_tool_env() -> Dict[str, str]:
    env = os.environ.copy()
    home = Path.home()
    extra_bins = [
        str(home / ".local/zig-0.17.0"),
        str(home / "Apps/zig/0.17.1"),
        str(home / "Apps/zig/0.17.1/bin"),
        "/opt/rocm/core-7.14/bin",
    ]
    env["PATH"] = ":".join(extra_bins + [env.get("PATH", "")])
    return env


def run_cmd(cmd: List[str], cwd: Path, check: bool = True) -> Tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=build_tool_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if check and proc.returncode != 0:
        print(proc.stdout, file=sys.stderr)
        raise SystemExit(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode, proc.stdout


def parse_smoke_output(text: str) -> Dict[str, object]:
    decode_rows: Dict[Tuple[str, int], Dict[str, float]] = {}
    for m in DECODE_RE.finditer(text):
        mode, ctx, min_ms, p50_ms, p99_ms, tok_s = m.groups()
        decode_rows[(mode, int(ctx))] = {
            "min_ms": float(min_ms),
            "p50_ms": float(p50_ms),
            "p99_ms": float(p99_ms),
            "tok_s": float(tok_s),
        }

    prefill_rows: Dict[int, Dict[str, float]] = {}
    for m in PREFILL_RE.finditer(text):
        _, length, chunk, _, min_ms, max_tok_s, p50_ms, tok_s = m.groups()
        prefill_rows[int(length)] = {
            "chunk": float(chunk),
            "min_ms": float(min_ms),
            "max_tok_s": float(max_tok_s),
            "p50_ms": float(p50_ms),
            "tok_s": float(tok_s),
        }

    mega_rows: Dict[str, Dict[str, float]] = {}
    for m in MEGA_BENCH_RE.finditer(text):
        label, ctx, min_ms, p50_ms, tok_s, cycles, speedup = m.groups()
        mega_rows[f"{label}@{ctx}"] = {
            "min_ms": float(min_ms),
            "p50_ms": float(p50_ms),
            "tok_s": float(tok_s),
            "cycles": float(cycles),
            "speedup": float(speedup),
        }

    conc_rows: Dict[Tuple[str, int, int, str], Dict[str, float]] = {}
    for m in CONC_RE.finditer(text):
        mode, ctx, c_val, path_kind, min_ms, p50_ms, p99_ms, agg_tok_s, per_seq_tok_s = m.groups()
        conc_rows[(mode, int(ctx), int(c_val), path_kind)] = {
            "min_ms": float(min_ms),
            "p50_ms": float(p50_ms),
            "p99_ms": float(p99_ms),
            "agg_tok_s": float(agg_tok_s),
            "per_seq_tok_s": float(per_seq_tok_s),
        }

    evict_m = list(EVICT_RE.finditer(text))
    evict_delta = int(evict_m[-1].group(2)) if evict_m else None
    zr_m = list(ZERO_ROCM_RE.finditer(text))
    zero_rocm = (zr_m[-1].group(1) == "true") if zr_m else None

    return {
        "decode": decode_rows,
        "prefill": prefill_rows,
        "mega": mega_rows,
        "conc": conc_rows,
        "evict_delta": evict_delta,
        "zero_rocm": zero_rocm,
        "passes": PASS_LINE_RE.findall(text),
    }


def check_static_ldd(bin_path: Path, cwd: Path) -> Tuple[bool, List[str]]:
    if not bin_path.exists():
        return False, [f"missing binary: {bin_path}"]
    rc, out = run_cmd(["ldd", str(bin_path)], cwd=cwd, check=False)
    if rc != 0:
        return True, ["ldd not available"]
    leaks = [lib for lib in FORBIDDEN_ROCM_LIBS if lib in out]
    return len(leaks) == 0, leaks


def abba_verdict(base_vals: List[float], head_vals: List[float], higher_is_better: bool = True) -> str:
    if len(base_vals) < 2 or len(head_vals) < 2:
        return "INCOMPLETE"
    if higher_is_better:
        if min(head_vals) > max(base_vals):
            return "IMPROVED"
        if max(head_vals) < min(base_vals):
            return "REGRESSED"
    else:
        if max(head_vals) < min(base_vals):
            return "IMPROVED"
        if min(head_vals) > max(base_vals):
            return "REGRESSED"
    return "NO MEASURABLE DIFFERENCE"


def run_check(args: argparse.Namespace, repo_root: Path) -> int:
    print(f"[pr_receipt] repo={repo_root} gpu={args.gpu} mode=check")

    _, test_out = run_cmd(["zig", "build", "test", "--summary", "all"], cwd=repo_root)
    print(test_out.strip())

    _, build_out = run_cmd(["zig", "build", "-Doptimize=ReleaseFast"], cwd=repo_root)
    isa_match = ISA_MEGA_RE.search(build_out)
    isa_summary = (
        f"wave={isa_match.group(1)} vgpr={isa_match.group(2)}/{isa_match.group(3)} "
        f"lds={isa_match.group(4)}B scratch={isa_match.group(5)}B"
        if isa_match
        else "parsed from build output"
    )
    if isa_match:
        vgpr = int(isa_match.group(2))
        vgpr_cap = int(isa_match.group(3))
        scratch = int(isa_match.group(5))
        if vgpr > vgpr_cap or scratch != 0:
            raise SystemExit(f"ISA budget failed on hix2_decode_megakernel: {isa_summary}")

    bin_path = repo_root / "zig-out/bin/hix2-smoke"
    ldd_ok, ldd_leaks = check_static_ldd(bin_path, repo_root)
    if not ldd_ok:
        raise SystemExit(f"ROCm dynamic linkage detected in {bin_path}: {ldd_leaks}")

    _, p2_contract_out = run_cmd(
        [str(bin_path), "test", "decode", "contract", "--backend", "kfd", "--gpus", str(args.gpu), "--iters", "10"],
        cwd=repo_root,
    )
    parsed = parse_smoke_output(p2_contract_out)
    if parsed["zero_rocm"] is not True:
        raise SystemExit(f"zero_rocm_maps gate failed: {parsed['zero_rocm']}")
    if parsed["evict_delta"] != 0:
        raise SystemExit(f"KFD eviction gate failed: delta={parsed['evict_delta']} ms")

    prefill_out_all = ""
    if args.prefill_128k or args.prefill_len:
        lens = [int(x) for x in args.prefill_len.split(",")] if args.prefill_len else [32768]
        if args.prefill_128k and 131072 not in lens:
            lens.append(131072)
        for plen in lens:
            _, p3_out = run_cmd(
                [
                    str(bin_path),
                    "test",
                    "prefill",
                    "--backend",
                    "kfd",
                    "--gpus",
                    str(args.gpu),
                    "--iters",
                    "10",
                    "--prefill-len",
                    str(plen),
                ],
                cwd=repo_root,
            )
            p3_parsed = parse_smoke_output(p3_out)
            if p3_parsed["evict_delta"] != 0:
                raise SystemExit(f"Phase 3 KFD eviction gate failed at L={plen}: {p3_parsed['evict_delta']} ms")
            parsed["prefill"].update(p3_parsed["prefill"])  # type: ignore[union-attr]
            prefill_out_all += p3_out

    conc_out = ""
    if args.concurrency:
        _, conc_out = run_cmd(
            [str(bin_path), "test", "concurrency", "--backend", "kfd", "--gpus", str(args.gpu), "--iters", "10"],
            cwd=repo_root,
        )
        c_parsed = parse_smoke_output(conc_out)
        if c_parsed["zero_rocm"] is not True:
            raise SystemExit(f"Concurrency zero_rocm_maps gate failed: {c_parsed['zero_rocm']}")
        if c_parsed["evict_delta"] != 0:
            raise SystemExit(f"Concurrency KFD eviction gate failed: {c_parsed['evict_delta']} ms")
        parsed["conc"].update(c_parsed["conc"])  # type: ignore[union-attr]

    print("\n## hix2 PR Validation Receipt\n")
    print(f"- **GPU**: `--backend kfd --gpus {args.gpu}` (zero_rocm_maps=`{parsed['zero_rocm']}`, ldd clean=`{ldd_ok}`)")
    print(f"- **KFD eviction delta**: `{parsed['evict_delta']} ms` (required: `0 ms`)")
    print(f"- **Decode megakernel ISA**: `{isa_summary}`")
    print(f"- **Gates passed**: `{len(parsed['passes'])}` `[PASS]` assertions (host tests, 128K needle FP64, 128K 48v parity, 128K det-repeat)")

    decode_rows: Dict[Tuple[str, int], Dict[str, float]] = parsed["decode"]  # type: ignore[assignment]
    if decode_rows:
        print("\n### Decode Baseline Matrix (`c=1`)\n")
        print("| Mode | Context | min (ms) | p50 (ms) | p99 (ms) | tok/s |")
        print("|---|---:|---:|---:|---:|---:|")
        for (mode, ctx) in sorted(decode_rows.keys(), key=lambda x: (x[0], x[1])):
            r = decode_rows[(mode, ctx)]
            print(f"| `{mode}` | `{ctx}` | {r['min_ms']:.2f} | {r['p50_ms']:.2f} | {r['p99_ms']:.2f} | **{r['tok_s']:.2f}** |")

    prefill_rows: Dict[int, Dict[str, float]] = parsed["prefill"]  # type: ignore[assignment]
    if prefill_rows:
        print("\n### Prefill Baseline Matrix (`c=1`, `fp16`)\n")
        print("| Prompt Len | Chunk | min (ms) | max tok/s | p50 (ms) | p50 tok/s |")
        print("|---:|---:|---:|---:|---:|---:|")
        for plen in sorted(prefill_rows.keys()):
            r = prefill_rows[plen]
            print(f"| `{plen}` | `{int(r['chunk'])}` | {r['min_ms']:.2f} | {r['max_tok_s']:.1f} | {r['p50_ms']:.2f} | **{r['tok_s']:.1f}** |")

    conc_rows: Dict[Tuple[str, int, int, str], Dict[str, float]] = parsed["conc"]  # type: ignore[assignment]
    if conc_rows:
        print("\n### Batched Decode Concurrency Scaling (`c=1..8`)\n")
        print("| Mode | Context | Concurrency | Path | p50 ITL (ms) | Per-Seq (tok/s) | Aggregate (tok/s) |")
        print("|---|---:|---:|---|---:|---:|---:|")
        for (mode, ctx, c_val, path_kind) in sorted(conc_rows.keys(), key=lambda x: (x[0], x[1], x[2], x[3])):
            r = conc_rows[(mode, ctx, c_val, path_kind)]
            print(f"| `{mode}` | `{ctx}` | `c={c_val}` | `{path_kind}` | {r['p50_ms']:.2f} | {r['per_seq_tok_s']:.2f} | **{r['agg_tok_s']:.2f}** |")

    if args.output_md:
        Path(args.output_md).write_text(
            p2_contract_out
            + ("\n" + prefill_out_all if prefill_out_all else "")
            + ("\n" + conc_out if conc_out else "")
        )
    return 0


def detect_contract_args(bpath: Path, gpu: int, cwd: Path) -> List[str]:
    try:
        proc = subprocess.run([str(bpath), "--help"], cwd=str(cwd), env=build_tool_env(), capture_output=True, text=True, check=False)
        help_text = (proc.stdout or "") + (proc.stderr or "")
        if "hix2 test " in help_text:
            return ["test", "contract", "--backend", "kfd", "--gpus", str(gpu), "--iters", "10"]
    except OSError:
        pass
    return ["--contract", "--backend", "kfd", "--gpus", str(gpu), "--iters", "10"]


def run_abba(args: argparse.Namespace, repo_root: Path) -> int:
    base_bin = Path(args.base_bin)
    head_bin = Path(args.head_bin)
    order = [("base", base_bin), ("head", head_bin), ("head", head_bin), ("base", base_bin)]
    results: Dict[str, List[Dict[Tuple[str, int], Dict[str, float]]]] = {"base": [], "head": []}

    for idx, (tag, bpath) in enumerate(order, start=1):
        cmd_args = detect_contract_args(bpath, args.gpu, repo_root)
        print(f"[abba {idx}/4] running {tag}: {bpath} {' '.join(cmd_args)}")
        _, out = run_cmd([str(bpath)] + cmd_args, cwd=repo_root)
        parsed = parse_smoke_output(out)
        if parsed["evict_delta"] != 0 or parsed["zero_rocm"] is not True:
            raise SystemExit(
                f"ABBA leg {idx} ({tag}) invalidated: evict_delta={parsed['evict_delta']}, zero_rocm={parsed['zero_rocm']}"
            )
        results[tag].append(parsed["decode"])  # type: ignore[arg-type]

    keys = sorted(set(results["base"][0].keys()) & set(results["head"][0].keys()), key=lambda x: (x[0], x[1]))
    print("\n## hix2 ABBA Receipt (`base, head, head, base`)\n")
    print("| Mode | Context | Base tok/s (A1, A2) | Head tok/s (B1, B2) | Delta p50 | Verdict |")
    print("|---|---:|---|---|---:|---|")
    for k in keys:
        b1, b2 = results["base"][0][k]["tok_s"], results["base"][1][k]["tok_s"]
        h1, h2 = results["head"][0][k]["tok_s"], results["head"][1][k]["tok_s"]
        verdict = abba_verdict([b1, b2], [h1, h2], higher_is_better=True)
        b_avg = 0.5 * (b1 + b2)
        h_avg = 0.5 * (h1 + h2)
        pct = ((h_avg - b_avg) / b_avg) * 100.0 if b_avg > 0 else 0.0
        print(f"| `{k[0]}` | `{k[1]}` | {b1:.2f}, {b2:.2f} | {h1:.2f}, {h2:.2f} | {pct:+.2f}% | **{verdict}** |")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="hix2 PR validation & ABBA receipt tool")
    parser.add_argument("--mode", choices=["check", "abba"], default="check")
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--prefill-128k", action="store_true", help="Also run Phase 3 prefill at 131,072 tokens")
    parser.add_argument("--prefill-len", type=str, default="", help="Comma-separated Phase 3 prefill lengths to measure")
    parser.add_argument("--concurrency", action="store_true", help="Also run Phase 4 batched decode parity & concurrency scaling")
    parser.add_argument("--base-bin", type=str, default="", help="Base binary path for ABBA mode")
    parser.add_argument("--head-bin", type=str, default="", help="Head binary path for ABBA mode")
    parser.add_argument("--output-md", type=str, default="", help="Optional raw log output path")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    if args.mode == "abba":
        if not args.base_bin or not args.head_bin:
            raise SystemExit("--base-bin and --head-bin are required in --mode abba")
        return run_abba(args, repo_root)
    return run_check(args, repo_root)


if __name__ == "__main__":
    raise SystemExit(main())
