#!/usr/bin/env python3
"""Zero-BF16 Qwen4 Spotlight sidecar head trainer backed by `hix2 serve`.

Queries a running `hix2 serve <Qwen4>` instance via legacy `POST /v1/spotlight`
(`per_head: true`, matching the exact quantized checkpoint being served — no
`105 GiB` BF16 PyTorch Qwen4 checkpoint needed!) across unbiased SWE git diffs.

Extracts exact per-(layer, head) pooled item features `[mean, max, sum, log1p(100*sum)]`
(`10 * 16 = 160` heads -> `640` dims by default, configurable via `--n-layers` / `--n-heads`),
trains `head_weights` + `logit_scale` + `logit_bias` + optional 2-layer SiLU MLP,
and exports `spotlight_head.safetensors` (`~166 KiB` for `[10, 16]`, `mlp_hidden=64`)
compatible with `hix2`'s `SpotlightHead.loadFromFileForShape(..., n_layers, n_heads)`.

Uses NumPy when installed and falls back cleanly to pure Python stdlib so offline
tests work even on bare Python installs with zero third-party packages.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import struct
import sys
from typing import Any, Sequence
import urllib.request

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from spotlight_dataset import (
    SpotlightExample,
    extract_swe_examples_from_git,
    load_jsonl_examples,
)

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

DEFAULT_N_LAYERS: int = 10
DEFAULT_N_HEADS: int = 16


# ---------------------------------------------------------------------------
# Pure-Python safetensors F32 writer & reader (matches hix2 SpotlightHead)
# ---------------------------------------------------------------------------


def _to_flat_f32_bytes(arr: Any) -> tuple[list[int], bytes]:
    if HAS_NUMPY and isinstance(arr, np.ndarray):
        a = np.asarray(arr, dtype="<f4", order="C")
        return list(a.shape), a.tobytes()

    shape: list[int] = []
    cur: Any = arr
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        cur = cur[0] if cur else []
    flat: list[float] = []

    def _flatten(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for x in node:
                _flatten(x)
        else:
            flat.append(float(node))

    _flatten(arr)
    return shape, struct.pack(f"<{len(flat)}f", *flat)


def save_safetensors_f32(
    path: str | Path,
    tensors: dict[str, Any],
    metadata: dict[str, str] | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    chunks: list[bytes] = []
    for name in sorted(tensors.keys()):
        shape, raw = _to_flat_f32_bytes(tensors[name])
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) & 7
    if pad:
        hdr_bytes += b" " * pad
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    return out_path


def load_safetensors_f32(path: str | Path) -> tuple[dict[str, tuple[list[int], list[float]]], dict[str, str]]:
    data = Path(path).read_bytes()
    if len(data) < 8:
        raise ValueError(f"Truncated safetensors file: {path}")
    hdr_len = struct.unpack_from("<Q", data, 0)[0]
    hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    meta = hdr.pop("__metadata__", {})
    payload = memoryview(data)[8 + hdr_len :]
    out: dict[str, tuple[list[int], list[float]]] = {}
    for name, info in hdr.items():
        if info["dtype"] != "F32":
            raise ValueError(f"Expected F32 for {name}, got {info['dtype']}")
        s, e = info["data_offsets"]
        raw = bytes(payload[s:e])
        n = len(raw) // 4
        vals = list(struct.unpack(f"<{n}f", raw))
        out[name] = (list(info["shape"]), vals)
    return out, meta


# ---------------------------------------------------------------------------
# Scalar math & metrics helpers (exact match with hix2 SpotlightHead)
# ---------------------------------------------------------------------------


def _sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _binary_auroc(scores: Sequence[float], labels: Sequence[float]) -> float:
    pos = [s for s, y in zip(scores, labels) if y >= 0.5]
    neg = [s for s, y in zip(scores, labels) if y < 0.5]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def evaluate_logits(examples: Sequence[tuple[Sequence[float], Sequence[float]]]) -> dict[str, float]:
    """Computes `hit@1`, `hit@5`, `mrr@10`, `macro_auroc` across examples."""
    if not examples:
        return {"n_examples": 0.0, "hit@1": 0.0, "hit@5": 0.0, "mrr@10": 0.0, "macro_auroc": 0.5}
    hit1 = 0.0
    hit5 = 0.0
    mrr10 = 0.0
    aurocs: list[float] = []
    for logits, labels in examples:
        probs = [_sigmoid(float(x)) for x in logits]
        order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
        if order and labels[order[0]] >= 0.5:
            hit1 += 1.0
        if any(labels[i] >= 0.5 for i in order[:5]):
            hit5 += 1.0
        rr = 0.0
        for rank, idx in enumerate(order[:10], start=1):
            if labels[idx] >= 0.5:
                rr = 1.0 / float(rank)
                break
        mrr10 += rr
        aurocs.append(_binary_auroc(probs, labels))
    n = float(len(examples))
    return {
        "n_examples": n,
        "hit@1": hit1 / n,
        "hit@5": hit5 / n,
        "mrr@10": mrr10 / n,
        "macro_auroc": sum(aurocs) / len(aurocs),
    }


# ---------------------------------------------------------------------------
# Feature fetching via running `hix2 serve <Qwen4>` (`POST /v1/spotlight`)
# ---------------------------------------------------------------------------


@dataclass
class PooledExample:
    source_id: str
    num_items: int
    n_total_heads: int
    # `[num_items, n_total_heads]` row-major nested lists (converted to ndarray when NumPy is used)
    f_sum: list[list[float]]
    # `[num_items, 4 * n_total_heads]` = concat([mean, max, sum, log1p(100*sum)])
    feats: list[list[float]]
    hard_labels: list[float]
    soft_scores: list[float] | None = None


def _post_spotlight_per_head(
    url: str,
    query: str,
    items: Sequence[str],
    aggregation: str,
    *,
    bypass_layer: int | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "query": query,
        "lines": list(items),
        "per_head": True,
        "aggregation": aggregation,
        "top_k": 0,
        "threshold": 0.0,
        "return_lines": False,
    }
    if bypass_layer is not None:
        # Setting a non-empty `heads` list disables any auto-detected sidecar on `hix2 serve`
        # so returned per-head scores use unit head_temps (matching exported `head_temps = 1.0`).
        body["heads"] = [{"layer": int(bypass_layer), "head": 0, "weight": 1.0}]
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def discover_attention_layer(url: str, *, timeout: float = 120.0) -> int:
    """Probes `hix2 serve` once to find a valid global-attention layer index for sidecar bypass."""
    probe = _post_spotlight_per_head(url, "q", ["a"], "sum", bypass_layer=None, timeout=timeout)
    head_scores = probe.get("head_scores")
    if not isinstance(head_scores, list) or not head_scores:
        raise ValueError("Server probe missing legacy `head_scores` (ensure Spotlight is enabled)")
    return min(int(h["layer"]) for h in head_scores)


def _unpack_head_matrix(
    data: dict[str, Any],
    num_items: int,
    n_layers: int,
    n_heads: int,
) -> list[list[float]]:
    head_scores = data.get("head_scores")
    if not isinstance(head_scores, list) or not head_scores:
        raise ValueError("Server response missing legacy `head_scores` (ensure `per_head: true` succeeded)")
    layers_sorted = sorted({int(h["layer"]) for h in head_scores})
    if len(layers_sorted) != n_layers:
        raise ValueError(f"Expected {n_layers} layers in head_scores, got {len(layers_sorted)}: {layers_sorted}")
    layer_to_idx = {l: i for i, l in enumerate(layers_sorted)}
    n_total = n_layers * n_heads
    mat = [[0.0] * n_total for _ in range(num_items)]
    for entry in head_scores:
        li = layer_to_idx[int(entry["layer"])]
        hi = int(entry["head"])
        if not (0 <= hi < n_heads):
            raise ValueError(f"Unexpected head index {hi} for n_heads={n_heads}")
        col = li * n_heads + hi
        for r in entry.get("results", []):
            row = int(r["line"]) - 1
            if 0 <= row < num_items:
                val = float(r["score"])
                mat[row][col] = val if math.isfinite(val) else 0.0
    return mat


def fetch_pooled_example_from_server(
    url: str,
    ex: SpotlightExample,
    *,
    n_layers: int = DEFAULT_N_LAYERS,
    n_heads: int = DEFAULT_N_HEADS,
    bypass_layer: int | None = None,
    timeout: float = 120.0,
) -> PooledExample:
    """Queries `hix2 serve` for `mean`, `max`, and `sum` per-head line aggregations.

    Matches `SpotlightHead.scoreTokensAndLines` 1:1 (`[mean, max, sum, log1p(100*sum)]`).
    Always passes an explicit `heads` entry so any loaded sidecar's non-unit `head_temps`
    are bypassed and collected features match the exported `head_temps = 1.0`.
    """
    eff_layer = bypass_layer if bypass_layer is not None else discover_attention_layer(url, timeout=timeout)
    n_items = len(ex.items)
    n_total = n_layers * n_heads
    resp_sum = _post_spotlight_per_head(url, ex.query, ex.items, "sum", bypass_layer=eff_layer, timeout=timeout)
    resp_mean = _post_spotlight_per_head(url, ex.query, ex.items, "mean", bypass_layer=eff_layer, timeout=timeout)
    resp_max = _post_spotlight_per_head(url, ex.query, ex.items, "max", bypass_layer=eff_layer, timeout=timeout)

    f_sum = _unpack_head_matrix(resp_sum, n_items, n_layers, n_heads)
    f_mean = _unpack_head_matrix(resp_mean, n_items, n_layers, n_heads)
    f_max = _unpack_head_matrix(resp_max, n_items, n_layers, n_heads)

    feats: list[list[float]] = []
    for i in range(n_items):
        s_row = f_sum[i]
        m_row = f_mean[i]
        x_row = f_max[i]
        log_row = [math.log1p(100.0 * max(0.0, s)) for s in s_row]
        feats.append(m_row + x_row + s_row + log_row)

    return PooledExample(
        source_id=ex.source_id,
        num_items=n_items,
        n_total_heads=n_total,
        f_sum=f_sum,
        feats=feats,
        hard_labels=[float(y) for y in ex.hard_labels],
        soft_scores=[float(s) for s in ex.soft_scores] if ex.soft_scores is not None else None,
    )


def save_pooled_cache(path: str | Path, pooled: Sequence[PooledExample]) -> None:
    rows = [
        {
            "source_id": pe.source_id,
            "n_total_heads": pe.n_total_heads,
            "f_sum": pe.f_sum,
            "feats": pe.feats,
            "hard_labels": pe.hard_labels,
            "soft_scores": pe.soft_scores,
        }
        for pe in pooled
    ]
    Path(path).write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n", encoding="utf-8")


def load_pooled_cache(path: str | Path) -> list[PooledExample]:
    out: list[PooledExample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        soft_raw = r.get("soft_scores")
        out.append(
            PooledExample(
                source_id=r["source_id"],
                num_items=len(r["hard_labels"]),
                n_total_heads=int(r["n_total_heads"]),
                f_sum=r["f_sum"],
                feats=r["feats"],
                hard_labels=r["hard_labels"],
                soft_scores=[float(s) for s in soft_raw] if soft_raw is not None else None,
            )
        )
    return out


# ---------------------------------------------------------------------------
# NumPy + Pure-Python AdamW Trainer (matches hix2 SpotlightHead math 1:1)
# ---------------------------------------------------------------------------


def _compute_bce_and_listnet_grads(
    logits: list[float],
    labels: list[float],
    *,
    soft_scores: list[float] | None = None,
    alpha: float = 0.5,
    beta_rank: float,
    rank_temp: float,
    pos_weight_cap: float,
) -> tuple[float, list[float]]:
    n = len(logits)
    if soft_scores is not None and len(soft_scores) != n:
        raise ValueError(f"soft_scores length {len(soft_scores)} != logits length {n}")
    n_pos = max(1.0, sum(labels))
    n_neg = max(1.0, float(n) - sum(labels))
    pw = min(max(n_neg / n_pos, 1.0), pos_weight_cap)

    dlogits = [0.0] * n
    bce_hard_sum = 0.0
    bce_soft_sum = 0.0
    eff_alpha = alpha if soft_scores is not None else 1.0
    for i in range(n):
        z = logits[i]
        y = labels[i]
        # Numerically stable BCE: y*log(1+e^-z) + (1-y)*log(1+e^z)
        if z >= 0.0:
            sp_pos = z + math.log1p(math.exp(-z))
            sp_neg = math.log1p(math.exp(-z))
        else:
            sp_pos = math.log1p(math.exp(z))
            sp_neg = -z + math.log1p(math.exp(z))
        bce_hard_sum += pw * y * sp_neg + (1.0 - y) * sp_pos
        p = _sigmoid(z)
        # d/dz [pw*y*(-log p) + (1-y)*(-log(1-p))] = (pw*y + (1-y))*p - pw*y
        w_i = pw * y + (1.0 - y)
        d_i = eff_alpha * (w_i * p - pw * y)
        if soft_scores is not None:
            sc = min(max(soft_scores[i], 1e-5), 1.0 - 1e-5)
            sw = 1.0 + (pw - 1.0) * sc
            bce_soft_sum += sw * (sc * sp_neg + (1.0 - sc) * sp_pos)
            d_i += (1.0 - eff_alpha) * sw * (p - sc)
        dlogits[i] = d_i / float(n)
    total_loss = (eff_alpha * bce_hard_sum + (1.0 - eff_alpha) * bce_soft_sum) / float(n)

    target_for_rank = (
        [eff_alpha * y + (1.0 - eff_alpha) * s for y, s in zip(labels, soft_scores)]
        if soft_scores is not None
        else labels
    )
    if beta_rank > 0.0 and n >= 2 and (max(target_for_rank) - min(target_for_rank)) > 1e-4:
        t_max = max(y / 0.15 for y in target_for_rank)
        t_exp = [math.exp(y / 0.15 - t_max) for y in target_for_rank]
        t_sum = sum(t_exp)
        p_t = [v / t_sum for v in t_exp]

        z_max = max(z / rank_temp for z in logits)
        z_exp = [math.exp(z / rank_temp - z_max) for z in logits]
        z_sum = sum(z_exp)
        p_z = [v / z_sum for v in z_exp]

        kl = 0.0
        for i in range(n):
            pt = p_t[i]
            if pt > 1e-12:
                kl += pt * (math.log(pt) - math.log(max(p_z[i], 1e-12)))
            dlogits[i] += beta_rank * (p_z[i] - pt) / rank_temp
        total_loss += beta_rank * max(0.0, kl)

    return total_loss, dlogits


class _PyHeadTrainer:
    """Pure-Python fallback matching `_NumpyHeadTrainer` when NumPy is absent."""

    def __init__(self, n_layers: int, n_heads: int, mlp_hidden: int, seed: int) -> None:
        rng = random.Random(seed)
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.total_heads = n_layers * n_heads
        self.mlp_hidden = mlp_hidden
        self.mlp_in_dim = 4 * self.total_heads if mlp_hidden > 0 else 0

        self.head_weights = [1.0 / self.total_heads] * self.total_heads
        self.logit_scale = 1.0
        self.logit_bias = 0.0

        if mlp_hidden > 0:
            bound = 1.0 / math.sqrt(self.mlp_in_dim)
            self.mlp_w1 = [
                [rng.uniform(-bound, bound) for _ in range(self.mlp_in_dim)]
                for _ in range(mlp_hidden)
            ]
            self.mlp_b1 = [0.0] * mlp_hidden
            self.mlp_w2 = [rng.gauss(0.0, 1e-2) for _ in range(mlp_hidden)]
            self.mlp_b2 = 0.0
        else:
            self.mlp_w1 = []
            self.mlp_b1 = []
            self.mlp_w2 = []
            self.mlp_b2 = 0.0

        # AdamW state
        self.step_t = 0
        self.m_hw = [0.0] * self.total_heads
        self.v_hw = [0.0] * self.total_heads
        self.m_ls = 0.0
        self.v_ls = 0.0
        self.m_lb = 0.0
        self.v_lb = 0.0
        self.m_w1 = [[0.0] * self.mlp_in_dim for _ in range(mlp_hidden)]
        self.v_w1 = [[0.0] * self.mlp_in_dim for _ in range(mlp_hidden)]
        self.m_b1 = [0.0] * mlp_hidden
        self.v_b1 = [0.0] * mlp_hidden
        self.m_w2 = [0.0] * mlp_hidden
        self.v_w2 = [0.0] * mlp_hidden
        self.m_b2 = 0.0
        self.v_b2 = 0.0

    def forward(self, pe: PooledExample) -> tuple[list[float], list[float], list[list[float]], list[list[float]]]:
        n = pe.num_items
        lin_list: list[float] = []
        logits: list[float] = []
        z1_list: list[list[float]] = []
        h_list: list[list[float]] = []
        for i in range(n):
            fs = pe.f_sum[i]
            lin = sum(self.head_weights[j] * fs[j] for j in range(self.total_heads))
            lin_list.append(lin)
            logit = self.logit_scale * lin + self.logit_bias
            if self.mlp_hidden > 0:
                x = pe.feats[i]
                z1: list[float] = []
                h: list[float] = []
                mlp_out = self.mlp_b2
                for hid in range(self.mlp_hidden):
                    row = self.mlp_w1[hid]
                    acc = self.mlp_b1[hid] + sum(row[k] * x[k] for k in range(self.mlp_in_dim))
                    s = _sigmoid(acc)
                    hv = acc * s
                    z1.append(acc)
                    h.append(hv)
                    mlp_out += self.mlp_w2[hid] * hv
                z1_list.append(z1)
                h_list.append(h)
                logit += mlp_out
            logits.append(logit)
        return logits, lin_list, z1_list, h_list

    def predict_logits(self, pe: PooledExample) -> list[float]:
        return self.forward(pe)[0]

    def _adamw_scalar(self, p: float, g: float, m: float, v: float, lr: float, wd: float, bc1: float, bc2: float) -> tuple[float, float, float]:
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g * g)
        m_hat = m / bc1
        v_hat = v / bc2
        p = p * (1.0 - lr * wd) - lr * m_hat / (math.sqrt(v_hat) + 1e-8)
        return p, m, v

    def train_epoch(
        self,
        examples: Sequence[PooledExample],
        *,
        lr: float,
        weight_decay: float,
        alpha: float,
        beta_rank: float,
        rank_temp: float,
        pos_weight_cap: float,
    ) -> float:
        g_hw = [0.0] * self.total_heads
        g_ls = 0.0
        g_lb = 0.0
        g_w1 = [[0.0] * self.mlp_in_dim for _ in range(self.mlp_hidden)]
        g_b1 = [0.0] * self.mlp_hidden
        g_w2 = [0.0] * self.mlp_hidden
        g_b2 = 0.0

        inv_n_ex = 1.0 / float(max(1, len(examples)))
        loss_sum = 0.0
        for pe in examples:
            logits, lin_list, z1_list, h_list = self.forward(pe)
            loss, dlogits = _compute_bce_and_listnet_grads(
                logits,
                pe.hard_labels,
                soft_scores=pe.soft_scores,
                alpha=alpha,
                beta_rank=beta_rank,
                rank_temp=rank_temp,
                pos_weight_cap=pos_weight_cap,
            )
            loss_sum += loss * inv_n_ex
            for i in range(pe.num_items):
                dz = dlogits[i] * inv_n_ex
                g_ls += dz * lin_list[i]
                g_lb += dz
                fs = pe.f_sum[i]
                ls_dz = self.logit_scale * dz
                for j in range(self.total_heads):
                    g_hw[j] += ls_dz * fs[j]
                if self.mlp_hidden > 0:
                    g_b2 += dz
                    x = pe.feats[i]
                    z1 = z1_list[i]
                    h = h_list[i]
                    for hid in range(self.mlp_hidden):
                        g_w2[hid] += dz * h[hid]
                        sz = _sigmoid(z1[hid])
                        silu_grad = sz * (1.0 + z1[hid] * (1.0 - sz))
                        da = dz * self.mlp_w2[hid] * silu_grad
                        g_b1[hid] += da
                        row = g_w1[hid]
                        for k in range(self.mlp_in_dim):
                            row[k] += da * x[k]

        self.step_t += 1
        bc1 = 1.0 - (0.9 ** self.step_t)
        bc2 = 1.0 - (0.999 ** self.step_t)
        for j in range(self.total_heads):
            self.head_weights[j], self.m_hw[j], self.v_hw[j] = self._adamw_scalar(
                self.head_weights[j], g_hw[j], self.m_hw[j], self.v_hw[j], lr, weight_decay, bc1, bc2
            )
        self.logit_scale, self.m_ls, self.v_ls = self._adamw_scalar(
            self.logit_scale, g_ls, self.m_ls, self.v_ls, lr, 0.0, bc1, bc2
        )
        self.logit_bias, self.m_lb, self.v_lb = self._adamw_scalar(
            self.logit_bias, g_lb, self.m_lb, self.v_lb, lr, 0.0, bc1, bc2
        )
        if self.mlp_hidden > 0:
            self.mlp_b2, self.m_b2, self.v_b2 = self._adamw_scalar(
                self.mlp_b2, g_b2, self.m_b2, self.v_b2, lr, 0.0, bc1, bc2
            )
            for hid in range(self.mlp_hidden):
                self.mlp_w2[hid], self.m_w2[hid], self.v_w2[hid] = self._adamw_scalar(
                    self.mlp_w2[hid], g_w2[hid], self.m_w2[hid], self.v_w2[hid], lr, weight_decay, bc1, bc2
                )
                self.mlp_b1[hid], self.m_b1[hid], self.v_b1[hid] = self._adamw_scalar(
                    self.mlp_b1[hid], g_b1[hid], self.m_b1[hid], self.v_b1[hid], lr, 0.0, bc1, bc2
                )
                for k in range(self.mlp_in_dim):
                    self.mlp_w1[hid][k], self.m_w1[hid][k], self.v_w1[hid][k] = self._adamw_scalar(
                        self.mlp_w1[hid][k], g_w1[hid][k], self.m_w1[hid][k], self.v_w1[hid][k], lr, weight_decay, bc1, bc2
                    )
        return loss_sum

    def export_tensors(self) -> dict[str, Any]:
        hw = [
            self.head_weights[li * self.n_heads : (li + 1) * self.n_heads]
            for li in range(self.n_layers)
        ]
        ht = [[1.0] * self.n_heads for _ in range(self.n_layers)]
        out: dict[str, Any] = {
            "head_weights": hw,
            "head_temps": ht,
            "logit_scale": [self.logit_scale],
            "logit_bias": [self.logit_bias],
        }
        if self.mlp_hidden > 0:
            out["mlp_w1"] = self.mlp_w1
            out["mlp_b1"] = self.mlp_b1
            out["mlp_w2"] = [self.mlp_w2]
            out["mlp_b2"] = [self.mlp_b2]
        return out


class _NumpyHeadTrainer:
    """Vectorized NumPy AdamW trainer matching `src/model/spotlight_head.zig` 1:1."""

    def __init__(self, n_layers: int, n_heads: int, mlp_hidden: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.total_heads = n_layers * n_heads
        self.mlp_hidden = mlp_hidden
        self.mlp_in_dim = 4 * self.total_heads if mlp_hidden > 0 else 0

        self.head_weights = np.full((self.total_heads,), 1.0 / self.total_heads, dtype=np.float32)
        self.logit_scale = np.array([1.0], dtype=np.float32)
        self.logit_bias = np.array([0.0], dtype=np.float32)

        if mlp_hidden > 0:
            bound = 1.0 / math.sqrt(self.mlp_in_dim)
            self.mlp_w1 = rng.uniform(-bound, bound, size=(mlp_hidden, self.mlp_in_dim)).astype(np.float32)
            self.mlp_b1 = np.zeros((mlp_hidden,), dtype=np.float32)
            self.mlp_w2 = rng.normal(0.0, 1e-2, size=(mlp_hidden,)).astype(np.float32)
            self.mlp_b2 = np.zeros((1,), dtype=np.float32)
        else:
            self.mlp_w1 = np.zeros((0, 0), dtype=np.float32)
            self.mlp_b1 = np.zeros((0,), dtype=np.float32)
            self.mlp_w2 = np.zeros((0,), dtype=np.float32)
            self.mlp_b2 = np.zeros((1,), dtype=np.float32)

        self.step_t = 0
        self.state: dict[str, tuple[Any, Any]] = {}

    def _adamw(self, name: str, p: Any, g: Any, lr: float, wd: float, bc1: float, bc2: float) -> Any:
        m, v = self.state.get(name, (np.zeros_like(p), np.zeros_like(p)))
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g * g)
        self.state[name] = (m, v)
        m_hat = m / bc1
        v_hat = v / bc2
        return (p * (1.0 - lr * wd) - lr * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)

    @staticmethod
    def _sigmoid_np(x: Any) -> Any:
        xc = np.clip(x, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-xc))

    def predict_logits(self, pe: PooledExample) -> list[float]:
        fs = np.asarray(pe.f_sum, dtype=np.float32)
        logits = self.logit_scale[0] * (fs @ self.head_weights) + self.logit_bias[0]
        if self.mlp_hidden > 0:
            x = np.asarray(pe.feats, dtype=np.float32)
            z1 = x @ self.mlp_w1.T + self.mlp_b1
            h = z1 * self._sigmoid_np(z1)
            logits = logits + h @ self.mlp_w2 + self.mlp_b2[0]
        return logits.astype(float).tolist()

    def train_epoch(
        self,
        examples: Sequence[PooledExample],
        *,
        lr: float,
        weight_decay: float,
        alpha: float,
        beta_rank: float,
        rank_temp: float,
        pos_weight_cap: float,
    ) -> float:
        g_hw = np.zeros_like(self.head_weights)
        g_ls = np.zeros_like(self.logit_scale)
        g_lb = np.zeros_like(self.logit_bias)
        g_w1 = np.zeros_like(self.mlp_w1)
        g_b1 = np.zeros_like(self.mlp_b1)
        g_w2 = np.zeros_like(self.mlp_w2)
        g_b2 = np.zeros_like(self.mlp_b2)

        inv_n_ex = 1.0 / float(max(1, len(examples)))
        loss_sum = 0.0
        for pe in examples:
            fs = np.asarray(pe.f_sum, dtype=np.float32)
            lin = fs @ self.head_weights
            logits = self.logit_scale[0] * lin + self.logit_bias[0]
            if self.mlp_hidden > 0:
                x = np.asarray(pe.feats, dtype=np.float32)
                z1 = x @ self.mlp_w1.T + self.mlp_b1
                sz = self._sigmoid_np(z1)
                h = z1 * sz
                logits = logits + h @ self.mlp_w2 + self.mlp_b2[0]

            loss, dlogits_list = _compute_bce_and_listnet_grads(
                logits.astype(float).tolist(),
                pe.hard_labels,
                soft_scores=pe.soft_scores,
                alpha=alpha,
                beta_rank=beta_rank,
                rank_temp=rank_temp,
                pos_weight_cap=pos_weight_cap,
            )
            loss_sum += loss * inv_n_ex
            dz = np.asarray(dlogits_list, dtype=np.float32) * inv_n_ex
            g_ls[0] += float(np.dot(dz, lin))
            g_lb[0] += float(np.sum(dz))
            g_hw += (self.logit_scale[0] * dz) @ fs
            if self.mlp_hidden > 0:
                g_b2[0] += float(np.sum(dz))
                g_w2 += dz @ h
                silu_grad = sz * (1.0 + z1 * (1.0 - sz))
                da = (dz[:, None] * self.mlp_w2[None, :]) * silu_grad
                g_b1 += np.sum(da, axis=0)
                g_w1 += da.T @ x

        self.step_t += 1
        bc1 = 1.0 - (0.9 ** self.step_t)
        bc2 = 1.0 - (0.999 ** self.step_t)
        self.head_weights = self._adamw("hw", self.head_weights, g_hw, lr, weight_decay, bc1, bc2)
        self.logit_scale = self._adamw("ls", self.logit_scale, g_ls, lr, 0.0, bc1, bc2)
        self.logit_bias = self._adamw("lb", self.logit_bias, g_lb, lr, 0.0, bc1, bc2)
        if self.mlp_hidden > 0:
            self.mlp_w1 = self._adamw("w1", self.mlp_w1, g_w1, lr, weight_decay, bc1, bc2)
            self.mlp_b1 = self._adamw("b1", self.mlp_b1, g_b1, lr, 0.0, bc1, bc2)
            self.mlp_w2 = self._adamw("w2", self.mlp_w2, g_w2, lr, weight_decay, bc1, bc2)
            self.mlp_b2 = self._adamw("b2", self.mlp_b2, g_b2, lr, 0.0, bc1, bc2)
        return loss_sum

    def export_tensors(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "head_weights": self.head_weights.reshape(self.n_layers, self.n_heads),
            "head_temps": np.ones((self.n_layers, self.n_heads), dtype=np.float32),
            "logit_scale": self.logit_scale,
            "logit_bias": self.logit_bias,
        }
        if self.mlp_hidden > 0:
            out["mlp_w1"] = self.mlp_w1
            out["mlp_b1"] = self.mlp_b1
            out["mlp_w2"] = self.mlp_w2.reshape(1, self.mlp_hidden)
            out["mlp_b2"] = self.mlp_b2
        return out


def make_trainer(n_layers: int, n_heads: int, mlp_hidden: int, seed: int) -> Any:
    if HAS_NUMPY:
        return _NumpyHeadTrainer(n_layers=n_layers, n_heads=n_heads, mlp_hidden=mlp_hidden, seed=seed)
    return _PyHeadTrainer(n_layers=n_layers, n_heads=n_heads, mlp_hidden=mlp_hidden, seed=seed)


def save_head_safetensors(path: str | Path, trainer: Any) -> Path:
    meta = {
        "format": "hix2.spotlight_head.v1",
        "arch": "qwen4",
        "n_global_layers": str(trainer.n_layers),
        "n_q_heads": str(trainer.n_heads),
        "feature_mode": "mean_max_sum_log" if trainer.mlp_hidden > 0 else "linear_sum",
    }
    return save_safetensors_f32(path, trainer.export_tensors(), metadata=meta)


# ---------------------------------------------------------------------------
# Synthetic dry-run & main CLI
# ---------------------------------------------------------------------------


def make_synthetic_pooled_examples(
    *,
    num_examples: int = 12,
    num_items: int = 20,
    n_layers: int = DEFAULT_N_LAYERS,
    n_heads: int = DEFAULT_N_HEADS,
    seed: int = 42,
) -> list[PooledExample]:
    rng = random.Random(seed)
    n_total = n_layers * n_heads
    examples: list[PooledExample] = []
    for ei in range(num_examples):
        pos_idx = rng.randrange(num_items)
        f_sum: list[list[float]] = []
        feats: list[list[float]] = []
        labels: list[float] = []
        for ii in range(num_items):
            is_pos = (ii == pos_idx)
            s_row = [rng.uniform(0.0, 0.03) for _ in range(n_total)]
            m_row = [v * 0.5 for v in s_row]
            x_row = [v * 0.8 for v in s_row]
            if is_pos:
                for hi in (3, 47, 131):
                    if hi < n_total:
                        s_row[hi] = rng.uniform(0.45, 0.85)
                        m_row[hi] = s_row[hi] * 0.8
                        x_row[hi] = min(1.0, s_row[hi] * 1.1)
            log_row = [math.log1p(100.0 * max(0.0, s)) for s in s_row]
            f_sum.append(s_row)
            feats.append(m_row + x_row + s_row + log_row)
            labels.append(1.0 if is_pos else 0.0)
        examples.append(
            PooledExample(
                source_id=f"synth-qwen4-{ei}",
                num_items=num_items,
                n_total_heads=n_total,
                f_sum=f_sum,
                feats=feats,
                hard_labels=labels,
            )
        )
    return examples


def train_and_export(
    train_examples: Sequence[PooledExample],
    eval_examples: Sequence[PooledExample],
    out_path: str | Path,
    *,
    n_layers: int = DEFAULT_N_LAYERS,
    n_heads: int = DEFAULT_N_HEADS,
    mlp_hidden: int = 64,
    epochs: int = 40,
    lr: float = 3e-2,
    weight_decay: float = 1e-3,
    alpha: float = 0.5,
    beta_rank: float = 0.35,
    rank_temp: float = 0.5,
    pos_weight_cap: float = 4.0,
    seed: int = 42,
) -> dict[str, Any]:
    trainer = make_trainer(n_layers=n_layers, n_heads=n_heads, mlp_hidden=mlp_hidden, seed=seed)
    before = evaluate_logits([(trainer.predict_logits(pe), pe.hard_labels) for pe in eval_examples])
    losses: list[float] = []
    for _ in range(epochs):
        loss = trainer.train_epoch(
            train_examples,
            lr=lr,
            weight_decay=weight_decay,
            alpha=alpha,
            beta_rank=beta_rank,
            rank_temp=rank_temp,
            pos_weight_cap=pos_weight_cap,
        )
        losses.append(loss)
    after = evaluate_logits([(trainer.predict_logits(pe), pe.hard_labels) for pe in eval_examples])
    saved = save_head_safetensors(out_path, trainer)
    return {
        "backend": "numpy" if HAS_NUMPY else "stdlib",
        "saved_path": str(saved),
        "saved_bytes": saved.stat().st_size,
        "initial_loss": losses[0] if losses else 0.0,
        "final_loss": losses[-1] if losses else 0.0,
        "loss_decreased": bool(losses and losses[-1] < losses[0] * 0.5),
        "eval_before": before,
        "eval_after": after,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Qwen4 Spotlight sidecar head via running `hix2 serve` (zero BF16 checkpoint).")
    ap.add_argument("--server-url", default="http://127.0.0.1:8080/v1/spotlight", help="Running hix2 serve POST /v1/spotlight URL")
    ap.add_argument("--out", default="spotlight_head.safetensors", help="Output safetensors path")
    ap.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS, help="Number of QSA layers (10 for Qwen4-35B-A3B)")
    ap.add_argument("--n-heads", type=int, default=DEFAULT_N_HEADS, help="Global query heads per QSA layer (16 for Qwen4-35B-A3B)")
    ap.add_argument("--bypass-layer", type=int, default=None, help="Global-attention layer index sent in `heads` to bypass any loaded sidecar (auto-discovered if omitted)")
    ap.add_argument("--mlp-hidden", type=int, default=64, help="0 disables 2-layer MLP (linear-only head)")
    ap.add_argument("--from-git-repo", action="append", default=[], help="Extract unbiased SWE git-diff examples from repo (repeatable)")
    ap.add_argument("--commits", type=int, default=120, help="Max git commits to parse per repo")
    ap.add_argument("--context-lines", type=int, default=12, help="Unified diff context lines per hunk")
    ap.add_argument("--add-distractors", action="store_true", help="Mix distractor code blocks from unrelated commits")
    ap.add_argument("--swe-jsonl", default=None, help="JSONL with SWE patches or items/labels")
    ap.add_argument("--max-items", type=int, default=160)
    ap.add_argument("--eval-frac", type=float, default=0.2)
    ap.add_argument("--cache-features", default=None, help="Optional JSONL path to save/load pooled server features")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=0.5, help="Hard vs soft distillation BCE blend when soft_scores are present")
    ap.add_argument("--beta-rank", type=float, default=0.35)
    ap.add_argument("--rank-temp", type=float, default=0.5)
    ap.add_argument("--pos-weight-cap", type=float, default=4.0)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-eval-json", default=None, help="Optional JSON path to save before/after held-out metrics")
    ap.add_argument("--dry-run", action="store_true", help="Run offline synthetic training & safetensors export test")
    args = ap.parse_args(argv)

    if args.dry_run:
        all_ex = make_synthetic_pooled_examples(
            num_examples=12,
            num_items=20,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            seed=args.seed,
        )
        split = max(1, int(round(len(all_ex) * (1.0 - args.eval_frac))))
        report = train_and_export(
            all_ex[:split],
            all_ex[split:],
            args.out,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            mlp_hidden=args.mlp_hidden,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            alpha=args.alpha,
            beta_rank=args.beta_rank,
            rank_temp=args.rank_temp,
            pos_weight_cap=args.pos_weight_cap,
            seed=args.seed,
        )
        print(json.dumps(report, indent=2))
        return 0

    pooled: list[PooledExample]
    cache_path = Path(args.cache_features) if args.cache_features else None
    if cache_path is not None and cache_path.is_file():
        pooled = load_pooled_cache(cache_path)
    else:
        raw_examples: list[SpotlightExample] = []
        for repo in args.from_git_repo:
            raw_examples.extend(
                extract_swe_examples_from_git(
                    repo,
                    max_commits=args.commits,
                    max_items=args.max_items,
                    context_lines=args.context_lines,
                    add_distractors=args.add_distractors,
                    seed=args.seed,
                )
            )
        if args.swe_jsonl:
            raw_examples.extend(load_jsonl_examples(args.swe_jsonl))
        if not raw_examples:
            print("Error: no examples loaded; pass --from-git-repo, --swe-jsonl, or --dry-run", file=sys.stderr)
            return 2

        bypass_layer = args.bypass_layer if args.bypass_layer is not None else discover_attention_layer(args.server_url, timeout=args.timeout)
        pooled = []
        for idx, ex in enumerate(raw_examples):
            pe = fetch_pooled_example_from_server(
                args.server_url,
                ex,
                n_layers=args.n_layers,
                n_heads=args.n_heads,
                bypass_layer=bypass_layer,
                timeout=args.timeout,
            )
            pooled.append(pe)
            if (idx + 1) % 20 == 0 or (idx + 1) == len(raw_examples):
                print(f"[fetch] {idx + 1}/{len(raw_examples)} ({ex.source_id})")
        if cache_path is not None:
            save_pooled_cache(cache_path, pooled)

    rng = random.Random(args.seed)
    idx_order = list(range(len(pooled)))
    rng.shuffle(idx_order)
    n_eval = max(1, int(round(len(pooled) * args.eval_frac))) if len(pooled) >= 2 else 1
    eval_ex = [pooled[i] for i in idx_order[:n_eval]]
    train_ex = [pooled[i] for i in idx_order[n_eval:]] if len(pooled) >= 2 else list(pooled)

    report = train_and_export(
        train_ex,
        eval_ex,
        args.out,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        mlp_hidden=args.mlp_hidden,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        alpha=args.alpha,
        beta_rank=args.beta_rank,
        rank_temp=args.rank_temp,
        pos_weight_cap=args.pos_weight_cap,
        seed=args.seed,
    )
    if args.save_eval_json:
        Path(args.save_eval_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
