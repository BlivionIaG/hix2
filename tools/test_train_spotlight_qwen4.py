"""Unit & offline dry-run tests for `tools/train_spotlight_qwen4.py`.

Executable both directly (`python3 tools/test_train_spotlight_qwen4.py`) with pure
stdlib Python and under `pytest` with NumPy installed.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import train_spotlight_qwen4 as tq


def _validate_safetensors_for_qwen4_shape(path: Path, n_layers: int = 10, n_heads: int = 16, mlp_hidden: int = 64) -> None:
    """Checks exact binary header/dtype/shape invariants expected by `SpotlightHead.loadFromFileForShape`."""
    raw = path.read_bytes()
    assert len(raw) >= 8
    hdr_len = struct.unpack_from("<Q", raw, 0)[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    meta = hdr.pop("__metadata__")
    assert meta["format"] == "hix2.spotlight_head.v1"
    assert meta["arch"] == "qwen4"
    assert meta["n_global_layers"] == str(n_layers)
    assert meta["n_q_heads"] == str(n_heads)

    n_total = n_layers * n_heads
    expected_shapes = {
        "head_weights": [n_layers, n_heads],
        "head_temps": [n_layers, n_heads],
        "logit_scale": [1],
        "logit_bias": [1],
    }
    if mlp_hidden > 0:
        expected_shapes.update(
            {
                "mlp_w1": [mlp_hidden, 4 * n_total],
                "mlp_b1": [mlp_hidden],
                "mlp_w2": [1, mlp_hidden],
                "mlp_b2": [1],
            }
        )
    assert sorted(hdr.keys()) == sorted(expected_shapes.keys())
    payload_len = len(raw) - 8 - hdr_len
    for name, want_shape in expected_shapes.items():
        info = hdr[name]
        assert info["dtype"] == "F32", f"{name} dtype={info['dtype']}"
        assert info["shape"] == want_shape, f"{name} shape={info['shape']} != {want_shape}"
        s, e = info["data_offsets"]
        numel = 1
        for d in want_shape:
            numel *= d
        assert e - s == numel * 4, f"{name} bytes={e - s} != {numel * 4}"
        assert 0 <= s <= e <= payload_len


class TestTrainSpotlightQwen4(unittest.TestCase):
    def test_dry_run_qwen4_10x16_safetensors_compat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "spotlight_head.safetensors"
            rc = tq.main(
                [
                    "--dry-run",
                    "--out",
                    str(out_path),
                    "--n-layers",
                    "10",
                    "--n-heads",
                    "16",
                    "--mlp-hidden",
                    "64",
                    "--epochs",
                    "35",
                    "--lr",
                    "0.05",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            # 10*16*4*2 + 64*640*4 + 64*4*2 + 12 ~= 165.6 KiB
            self.assertGreater(out_path.stat().st_size, 150 * 1024)
            self.assertLess(out_path.stat().st_size, 190 * 1024)
            _validate_safetensors_for_qwen4_shape(out_path, n_layers=10, n_heads=16, mlp_hidden=64)

            tensors, _ = tq.load_safetensors_f32(out_path)
            self.assertEqual(tensors["head_weights"][0], [10, 16])
            self.assertEqual(tensors["head_temps"][0], [10, 16])
            self.assertTrue(all(abs(v - 1.0) < 1e-6 for v in tensors["head_temps"][1]))
            self.assertEqual(tensors["mlp_w1"][0], [64, 640])
            self.assertEqual(tensors["mlp_w2"][0], [1, 64])

    def test_dry_run_linear_only_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "linear_head.safetensors"
            ex = tq.make_synthetic_pooled_examples(num_examples=10, num_items=16, seed=7)
            rep = tq.train_and_export(ex[:8], ex[8:], out_path, mlp_hidden=0, epochs=40, lr=0.08)
            self.assertTrue(rep["loss_decreased"], f"expected loss decrease: {rep}")
            self.assertGreaterEqual(rep["eval_after"]["hit@1"], 0.99)
            self.assertGreaterEqual(rep["eval_after"]["hit@5"], 0.99)
            self.assertGreaterEqual(rep["eval_after"]["mrr@10"], 0.99)
            self.assertGreaterEqual(rep["eval_after"]["macro_auroc"], 0.95)
            _validate_safetensors_for_qwen4_shape(out_path, n_layers=10, n_heads=16, mlp_hidden=0)

    def test_fetch_pooled_features_from_mock_hix2_server(self) -> None:
        seen_aggs: list[str] = []
        seen_heads: list[object] = []
        qsa_layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                assert req["per_head"] is True
                assert req["top_k"] == 0
                agg = req["aggregation"]
                seen_aggs.append(agg)
                seen_heads.append(req.get("heads"))
                scale = {"sum": 0.4, "mean": 0.2, "max": 0.6}[agg]
                head_scores = []
                for li in qsa_layers:
                    for hi in range(16):
                        # Simulate a loaded sidecar whose non-unit head_temps distort responses when `heads` is omitted.
                        base = scale if (li == 3 and hi == 0) else 0.0
                        val = base if req.get("heads") else base * 3.0
                        head_scores.append(
                            {
                                "layer": li,
                                "head": hi,
                                "results": [
                                    {"line": 1, "score": 0.0},
                                    {"line": 2, "score": val},
                                ],
                            }
                        )
                body = json.dumps({"object": "spotlight.score", "head_scores": head_scores}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1/spotlight"
            ex = tq.SpotlightExample(query="find bug", items=["ctx", "bug"], hard_labels=[0.0, 1.0], source_id="m1")
            pe = tq.fetch_pooled_example_from_server(url, ex, n_layers=10, n_heads=16)
            # First POST probes the valid attention layer; subsequent sum/mean/max POSTs pass `heads` to bypass sidecar temps.
            self.assertEqual(seen_aggs, ["sum", "sum", "mean", "max"])
            self.assertIsNone(seen_heads[0])
            expected_heads = [{"layer": 3, "head": 0, "weight": 1.0}]
            self.assertEqual(seen_heads[1:], [expected_heads, expected_heads, expected_heads])
            self.assertEqual(pe.num_items, 2)
            self.assertEqual(len(pe.feats[1]), 640)
            self.assertAlmostEqual(pe.feats[1][0], 0.2, places=6)  # mean
            self.assertAlmostEqual(pe.feats[1][160], 0.6, places=6)  # max
            self.assertAlmostEqual(pe.feats[1][320], 0.4, places=6)  # sum
            self.assertAlmostEqual(pe.feats[1][480], __import__("math").log1p(40.0), places=6)  # log1p(100*sum)
        finally:
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=2.0)

    def test_extract_swe_examples_shared_from_git_repo(self) -> None:
        repo_root = TOOLS_DIR.parent
        examples = tq.extract_swe_examples_from_git(repo_root, max_commits=5, max_items=64)
        self.assertGreaterEqual(len(examples), 1)
        for ex in examples:
            self.assertTrue(ex.query)
            self.assertEqual(len(ex.items), len(ex.hard_labels))
            self.assertGreaterEqual(max(ex.hard_labels), 0.5)

    def test_parse_unified_diff_retains_pure_additions(self) -> None:
        import spotlight_dataset as sd

        new_file_diff = (
            "diff --git a/src/new_helper.py b/src/new_helper.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/src/new_helper.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+def compute_score(x):\n"
            "+    return x * 2\n"
        )
        examples = sd.parse_unified_diff_to_items(new_file_diff, query="Add compute_score helper", source_id="new1")
        self.assertEqual(len(examples), 1)
        ex = examples[0]
        self.assertTrue(any("compute_score" in it and lbl == 1.0 for it, lbl in zip(ex.items, ex.hard_labels)))
        self.assertTrue(any("return x * 2" in it and lbl == 1.0 for it, lbl in zip(ex.items, ex.hard_labels)))

        start_of_file_diff = (
            "diff --git a/src/top.py b/src/top.py\n"
            "--- a/src/top.py\n"
            "+++ b/src/top.py\n"
            "@@ -1,3 +1,4 @@\n"
            "+import math\n"
            " def existing():\n"
            "     return 1\n"
        )
        top_ex = sd.parse_unified_diff_to_items(start_of_file_diff, query="Import math at top", source_id="top1")
        self.assertEqual(len(top_ex), 1)
        self.assertTrue(any("import math" in it and lbl == 1.0 for it, lbl in zip(top_ex[0].items, top_ex[0].hard_labels)))
        self.assertTrue(any("def existing():" in it and lbl == 0.0 for it, lbl in zip(top_ex[0].items, top_ex[0].hard_labels)))

        replace_diff = (
            "diff --git a/src/rep.py b/src/rep.py\n"
            "--- a/src/rep.py\n"
            "+++ b/src/rep.py\n"
            "@@ -1,3 +1,3 @@\n"
            " def f():\n"
            "-    return old_val\n"
            "+    return new_val\n"
            " pass\n"
        )
        rep_ex = sd.parse_unified_diff_to_items(replace_diff, query="Switch return value", source_id="rep1")
        self.assertEqual(len(rep_ex), 1)
        self.assertTrue(any("old_val" in it and lbl == 1.0 for it, lbl in zip(rep_ex[0].items, rep_ex[0].hard_labels)))
        self.assertFalse(any("new_val" in it for it in rep_ex[0].items))

    def test_soft_scores_preserved_through_pooling_cache_and_loss(self) -> None:
        qsa_layers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                head_scores = [
                    {"layer": li, "head": hi, "results": [{"line": 1, "score": 0.1}, {"line": 2, "score": 0.8}]}
                    for li in qsa_layers
                    for hi in range(16)
                ]
                body = json.dumps({"object": "spotlight.score", "head_scores": head_scores}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1/spotlight"
            ex = tq.SpotlightExample(
                query="find bug",
                items=["ctx", "bug"],
                hard_labels=[0.0, 1.0],
                soft_scores=[0.2, 0.75],
                source_id="soft1",
            )
            pe = tq.fetch_pooled_example_from_server(url, ex, n_layers=10, n_heads=16)
            self.assertEqual(pe.soft_scores, [0.2, 0.75])
            with tempfile.TemporaryDirectory() as td:
                cache_p = Path(td) / "cache.jsonl"
                tq.save_pooled_cache(cache_p, [pe])
                loaded = tq.load_pooled_cache(cache_p)
                self.assertEqual(loaded[0].soft_scores, [0.2, 0.75])
        finally:
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=2.0)

        logits = [-0.5, 0.5]
        labels = [0.0, 1.0]
        loss_hard, grad_hard = tq._compute_bce_and_listnet_grads(
            logits, labels, soft_scores=None, alpha=0.5, beta_rank=0.35, rank_temp=0.5, pos_weight_cap=4.0
        )
        loss_soft, grad_soft = tq._compute_bce_and_listnet_grads(
            logits, labels, soft_scores=[0.85, 0.15], alpha=0.5, beta_rank=0.35, rank_temp=0.5, pos_weight_cap=4.0
        )
        self.assertNotAlmostEqual(loss_hard, loss_soft, places=4)
        self.assertGreater(abs(grad_hard[0] - grad_soft[0]), 1e-2)
        self.assertGreater(abs(grad_hard[1] - grad_soft[1]), 1e-2)

        # Finite-difference check on gradient wrt logits with soft_scores active
        eps = 1e-6
        for idx in range(2):
            lp = list(logits)
            lm = list(logits)
            lp[idx] += eps
            lm[idx] -= eps
            fp, _ = tq._compute_bce_and_listnet_grads(
                lp, labels, soft_scores=[0.2, 0.75], alpha=0.4, beta_rank=0.35, rank_temp=0.5, pos_weight_cap=4.0
            )
            fm, _ = tq._compute_bce_and_listnet_grads(
                lm, labels, soft_scores=[0.2, 0.75], alpha=0.4, beta_rank=0.35, rank_temp=0.5, pos_weight_cap=4.0
            )
            _, gs = tq._compute_bce_and_listnet_grads(
                logits, labels, soft_scores=[0.2, 0.75], alpha=0.4, beta_rank=0.35, rank_temp=0.5, pos_weight_cap=4.0
            )
            self.assertAlmostEqual(gs[idx], (fp - fm) / (2.0 * eps), places=5)

    def test_main_forwards_alpha_to_train_and_export(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            cache_p = Path(td) / "cache.jsonl"
            out_p = Path(td) / "head.safetensors"
            ex = tq.make_synthetic_pooled_examples(num_examples=4, num_items=6, n_layers=2, n_heads=2, seed=3)
            for pe in ex:
                pe.soft_scores = [0.2] * pe.num_items
            tq.save_pooled_cache(cache_p, ex)
            with mock.patch.object(tq, "train_and_export", wraps=tq.train_and_export) as spy:
                rc = tq.main(
                    [
                        "--cache-features",
                        str(cache_p),
                        "--out",
                        str(out_p),
                        "--n-layers",
                        "2",
                        "--n-heads",
                        "2",
                        "--mlp-hidden",
                        "0",
                        "--epochs",
                        "1",
                        "--alpha",
                        "0.15",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(spy.call_count, 1)
            self.assertAlmostEqual(spy.call_args.kwargs["alpha"], 0.15, places=8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
