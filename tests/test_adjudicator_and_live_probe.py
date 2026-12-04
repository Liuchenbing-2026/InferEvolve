# SPDX-License-Identifier: Apache-2.0
"""Tests for AB/BA interleaved statistical adjudicator and live SSE serving probe."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from infer_evolve import ABBAInterleavedAdjudicator, LiveServingProbe, QualityGate, cli


class TestABBAAndLiveProbe(unittest.TestCase):
    def test_abba_cancels_monotonic_drift_and_verifies_real_speedup(self) -> None:
        # Simulate +4ms/call monotonic thermal drift; candidate is genuinely 15% faster
        call_clock = {"t": 0}

        def _base(_idx: int):
            call_clock["t"] += 1
            return (100.0 + 4.0 * call_clock["t"], 0.920)

        def _cand(_idx: int):
            call_clock["t"] += 1
            return (85.0 + 4.0 * call_clock["t"], 0.918)

        adj = ABBAInterleavedAdjudicator(
            higher_is_better=False,
            min_relative_gain=0.05,
            quality_gate=QualityGate(min_relative_ratio=0.995),
        )
        rep = adj.run(_base, _cand, num_pairs=6, warmup_runs=1)
        self.assertEqual(rep.verdict, "PASS", rep.reason)
        self.assertTrue(rep.quality_passed)
        self.assertGreater(rep.relative_gain, 0.10)
        self.assertLessEqual(rep.p_value, 0.05)

    def test_abba_rejects_lossy_quality_regression_even_when_faster(self) -> None:
        adj = ABBAInterleavedAdjudicator(
            higher_is_better=False,
            min_relative_gain=0.05,
            quality_gate=QualityGate(min_relative_ratio=0.995),
        )
        rep = adj.run(
            lambda _i: (100.0, 0.90),
            lambda _i: (70.0, 0.85),  # 30% faster, but 5.5% quality drop!
            num_pairs=6,
            warmup_runs=0,
        )
        self.assertEqual(rep.verdict, "FAIL")
        self.assertFalse(rep.quality_passed)
        self.assertIn("quality gate failed", rep.reason)

    def test_abba_marks_noisy_zero_gain_inconclusive_and_slowdown_fail(self) -> None:
        adj = ABBAInterleavedAdjudicator(higher_is_better=True, min_relative_gain=0.03)
        noise = [100.0, 102.0, 98.0, 101.0, 99.0, 100.5]
        rep_inc = adj.run(
            lambda i: (100.0, 1.0),
            lambda i: (noise[i % len(noise)], 1.0),
            num_pairs=6,
            warmup_runs=0,
        )
        self.assertEqual(rep_inc.verdict, "INCONCLUSIVE")

        rep_fail = adj.run(
            lambda _i: (100.0, 1.0),
            lambda _i: (88.0, 1.0),
            num_pairs=6,
            warmup_runs=0,
        )
        self.assertEqual(rep_fail.verdict, "FAIL")

    def test_live_sse_probe_measures_ttft_tpot_and_detects_accuracy_drift(self) -> None:
        state = {"corrupt": False}

        class _MockOpenAISSE(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = req["messages"][0]["content"]
                tokens = (
                    ["BROKEN", " OUTPUT"]
                    if state["corrupt"]
                    else ["KV", " paging", f" [{len(prompt)}]"]
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok in tokens:
                    time.sleep(0.01)
                    chunk = {"choices": [{"delta": {"content": tok}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAISSE)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                receipt_path = str(Path(tmpdir) / "baseline.json")
                probe = LiveServingProbe(f"http://127.0.0.1:{port}", model="mock-qwen")
                prompts = ["hello world", "optimize aclgraph"]

                base = probe.probe(prompts, concurrency=2, save_receipt_path=receipt_path)
                self.assertEqual(base.succeeded, 2)
                self.assertGreater(base.mean_ttft_ms, 0.0)
                self.assertGreater(base.mean_tpot_ms, 0.0)
                self.assertGreater(base.est_tokens_per_sec, 0.0)

                # Identical run locks at 100% baseline agreement
                same = probe.probe(prompts, concurrency=2, baseline_receipt_path=receipt_path)
                self.assertEqual(same.baseline_match_rate, 1.0)

                # Silent output corruption caught immediately
                state["corrupt"] = True
                drifted = probe.probe(prompts, concurrency=2, baseline_receipt_path=receipt_path)
                self.assertEqual(drifted.baseline_match_rate, 0.0)

                # CLI probe-server smoke
                rc = cli.main(
                    [
                        "probe-server",
                        "--base-url",
                        f"http://127.0.0.1:{port}",
                        "--model",
                        "mock-qwen",
                        "--prompt",
                        "cli check",
                    ]
                )
                self.assertEqual(rc, 0)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
