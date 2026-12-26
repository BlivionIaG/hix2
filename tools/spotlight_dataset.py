"""Shared pure-stdlib SWE git-diff / JSONL dataset extraction for Spotlight trainers."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import re
import subprocess
from typing import Any


@dataclass
class SpotlightExample:
    """One training/distillation example (`context items + query -> labels`)."""

    query: str
    items: list[str]
    hard_labels: list[float]
    soft_scores: list[float] | None = None
    source_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


_HUNK_HDR_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def parse_unified_diff_to_items(
    diff_text: str,
    query: str,
    *,
    max_items: int = 256,
    graded_neighbor_score: float = 0.0,
    source_id: str = "",
) -> list[SpotlightExample]:
    """Converts a unified git diff / SWE patch into line-level `SpotlightExample`s.

    Touched lines (`-` / modified pre-image lines or `+` anchor context) are labeled `1.0`
    while unchanged context lines in the file hunks are labeled `0.0` (or `graded_neighbor_score`
    for immediately adjacent lines when `graded_neighbor_score > 0`).
    """
    files: list[tuple[str, list[tuple[str, float]]]] = []
    cur_file: str | None = None
    cur_lines: list[tuple[str, float]] = []
    in_hunk = False
    prev_was_del = False

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            if cur_file and cur_lines:
                files.append((cur_file, cur_lines))
            cur_file = raw_line.split(" b/")[-1].strip()
            cur_lines = []
            in_hunk = False
            prev_was_del = False
            continue
        if raw_line.startswith("--- ") or raw_line.startswith("+++ "):
            if raw_line.startswith("+++ b/"):
                cur_file = raw_line[6:].strip()
            elif cur_file is None and raw_line.startswith("--- a/"):
                cur_file = raw_line[6:].strip()
            continue
        m = _HUNK_HDR_RE.match(raw_line)
        if m:
            in_hunk = True
            prev_was_del = False
            hdr_ctx = m.group(5).strip()
            if hdr_ctx:
                cur_lines.append((f"// {cur_file or 'file'}: {hdr_ctx}", 0.25 if graded_neighbor_score > 0 else 0.0))
            continue
        if not in_hunk:
            continue
        if raw_line.startswith("-") and not raw_line.startswith("---"):
            cur_lines.append((f"{cur_file or 'file'} | {raw_line[1:]}", 1.0))
            prev_was_del = True
        elif raw_line.startswith(" "):
            cur_lines.append((f"{cur_file or 'file'} | {raw_line[1:]}", 0.0))
            prev_was_del = False
        elif raw_line.startswith("+") and not raw_line.startswith("+++"):
            if not prev_was_del:
                # Mark preceding context as an anchor and include the added line itself
                # so pure-addition hunks (e.g., new files or start-of-file inserts) are retained.
                if cur_lines and cur_lines[-1][1] == 0.0:
                    txt, _ = cur_lines[-1]
                    cur_lines[-1] = (txt, 1.0)
                cur_lines.append((f"{cur_file or 'file'} | {raw_line[1:]}", 1.0))
        if len(cur_lines) >= max_items:
            in_hunk = False

    if cur_file and cur_lines:
        files.append((cur_file, cur_lines))

    # Build a combined example across touched files up to `max_items`
    items: list[str] = []
    labels: list[float] = []
    for fname, lines in files:
        if len(items) >= max_items:
            break
        items.append(f"# File: {fname}")
        labels.append(0.0)
        for text, lbl in lines:
            if len(items) >= max_items:
                break
            items.append(text)
            labels.append(lbl)

    if graded_neighbor_score > 0.0 and len(labels) >= 2:
        for i, lbl in enumerate(list(labels)):
            if lbl >= 0.9:
                if i > 0 and labels[i - 1] == 0.0:
                    labels[i - 1] = graded_neighbor_score
                if i + 1 < len(labels) and labels[i + 1] == 0.0:
                    labels[i + 1] = graded_neighbor_score

    if not items or sum(1 for x in labels if x >= 0.5) == 0:
        return []
    return [SpotlightExample(query=query, items=items, hard_labels=labels, source_id=source_id)]


def extract_swe_examples_from_git(
    repo_path: str | Path,
    max_commits: int = 50,
    *,
    max_items: int = 256,
    context_lines: int = 12,
    graded_neighbor_score: float = 0.0,
    min_neg: int = 4,
    max_pos_frac: float = 0.65,
    add_distractors: bool = False,
    seed: int = 42,
) -> list[SpotlightExample]:
    """Extracts free SWE git-diff supervision examples from local git commits."""
    cmd = [
        "git",
        "-C",
        str(repo_path),
        "log",
        f"-n{max_commits}",
        "--no-merges",
        f"-U{context_lines}",
        "--format=__HIX2_COMMIT__%H%x00%s%n%b__HIX2_DIFF__",
        "-p",
        "--",
        ".",
        ":!*.lock",
        ":!*.png",
        ":!*.jpg",
        ":!*.jpeg",
        ":!*.svg",
        ":!*.safetensors",
        ":!*.bin",
        ":!*.min.js",
        ":!*.json",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    repo_tag = Path(repo_path).name
    raw_examples: list[SpotlightExample] = []
    neg_blocks: list[tuple[str, list[str]]] = []
    for chunk in proc.stdout.split("__HIX2_COMMIT__"):
        if "__HIX2_DIFF__" not in chunk:
            continue
        hdr, diff = chunk.split("__HIX2_DIFF__", 1)
        if "\x00" not in hdr:
            continue
        sha, msg = hdr.split("\x00", 1)
        query = " ".join(msg.strip().split())
        if len(query) < 8 or not diff.strip():
            continue
        parsed = parse_unified_diff_to_items(
            diff,
            query=query,
            max_items=max_items,
            graded_neighbor_score=graded_neighbor_score,
            source_id=f"{repo_tag}:{sha[:12]}",
        )
        for ex in parsed:
            n_pos = sum(1 for x in ex.hard_labels if x >= 0.5)
            n_neg = sum(1 for x in ex.hard_labels if x < 0.5)
            if n_pos >= 1 and n_neg >= min_neg:
                raw_examples.append(ex)
                cur_neg: list[str] = []
                for it, lbl in zip(ex.items, ex.hard_labels):
                    if lbl < 0.5 and not it.startswith("# File: "):
                        cur_neg.append(it)
                if len(cur_neg) >= 6:
                    neg_blocks.append((ex.source_id, cur_neg[:40]))

    if not add_distractors or len(neg_blocks) < 2:
        return [
            ex
            for ex in raw_examples
            if (sum(1 for x in ex.hard_labels if x >= 0.5) / max(1, len(ex.hard_labels))) <= max_pos_frac
        ]

    rng = random.Random(seed)
    enriched: list[SpotlightExample] = []
    target_cap = max(24, max_items // 2)
    for ex in raw_examples:
        t_items = list(ex.items[:target_cap])
        t_labels = list(ex.hard_labels[:target_cap])
        if sum(1 for x in t_labels if x >= 0.5) == 0:
            continue
        blocks: list[tuple[list[str], list[float]]] = [(t_items, t_labels)]
        rem = max(0, max_items - len(t_items))
        candidates = [b for sid, b in neg_blocks if sid != ex.source_id]
        rng.shuffle(candidates)
        for blk in candidates:
            if rem < 4:
                break
            fname = blk[0].split(" | ", 1)[0] if " | " in blk[0] else "distractor.txt"
            take = min(len(blk), max(6, max_items // 5), rem - 1)
            b_items = [f"# File: {fname}"] + blk[:take]
            b_labels = [0.0] * len(b_items)
            blocks.append((b_items, b_labels))
            rem -= len(b_items)
        rng.shuffle(blocks)
        items = [x for b_it, _ in blocks for x in b_it]
        labels = [y for _, b_lb in blocks for y in b_lb]
        n_pos = sum(1 for x in labels if x >= 0.5)
        if n_pos >= 1 and (n_pos / max(1, len(labels))) <= max_pos_frac:
            enriched.append(
                SpotlightExample(
                    query=ex.query,
                    items=items,
                    hard_labels=labels,
                    soft_scores=ex.soft_scores,
                    source_id=ex.source_id,
                    meta=ex.meta,
                )
            )
    return enriched


def load_jsonl_examples(path: str | Path) -> list[SpotlightExample]:
    """Loads pre-built or Option-A distilled JSONL examples (`query`, `items`/`lines`, `labels`, `soft_scores?`)."""
    examples: list[SpotlightExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "patch" in row and "items" not in row and "lines" not in row:
                q = row.get("problem_statement") or row.get("question") or row.get("query") or ""
                examples.extend(
                    parse_unified_diff_to_items(
                        row["patch"],
                        query=str(q),
                        source_id=str(row.get("instance_id", f"row-{idx}")),
                    )
                )
                continue
            items = list(row.get("items") or row.get("lines") or [])
            query = str(row.get("query") or row.get("question") or "")
            hard = [float(x) for x in (row.get("hard_labels") or row.get("labels") or [0.0] * len(items))]
            soft_raw = row.get("soft_scores") or row.get("scores")
            soft = [float(x) for x in soft_raw] if soft_raw is not None else None
            if items and query and len(hard) == len(items):
                if soft is not None and len(soft) != len(items):
                    soft = None
                examples.append(
                    SpotlightExample(
                        query=query,
                        items=items,
                        hard_labels=hard,
                        soft_scores=soft,
                        source_id=str(row.get("id", f"row-{idx}")),
                    )
                )
    return examples
