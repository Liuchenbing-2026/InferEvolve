# SPDX-License-Identifier: Apache-2.0
"""Tests for LiveHotSwapRuntime, GraphEpochGuard, ACLGraph target, HTTP sandbox, and HTML dashboard."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from infer_evolve import (
    GraphEpochGuard,
    LiveHotSwapRuntime,
    RSIEngine,
    RunConfig,
    StaleGraphError,
)
from infer_evolve.sandbox.runner import RemoteHTTPSandbox
from infer_evolve.sandbox.worker_server import create_sandbox_server


class TestHotSwapHTTPAndDashboard(unittest.TestCase):
    def test_graph_epoch_guard_blocks_stale_replay_and_routes_omitted_to_eager(self) -> None:
        guard = GraphEpochGuard(initial_buckets=(1, 4, 8))
        self.assertEqual(guard.verify_replay(4), "graph")
        self.assertEqual(guard.verify_replay(16), "eager")

        guard.advance_epoch()
        with self.assertRaises(StaleGraphError):
            guard.verify_replay(4)

        guard.stamp_bucket(4)
        guard.drop_bucket(8)
        self.assertEqual(guard.verify_replay(4), "graph")
        self.assertEqual(guard.verify_replay(8), "eager")

    def test_live_hotswap_atomic_commit_rollback_and_redline_rejection(self) -> None:
        rt = LiveHotSwapRuntime(
            "policy",
            "def policy(x):\n    return x + 1\n",
            initial_buckets=(1, 4, 8),
        )
        self.assertEqual(rt.current_fn(10), 11)
        self.assertEqual(rt.epoch, 0)

        # 1) AST redline violation rejected before advancing epoch
        bad_ast = rt.apply_transaction("cache = {}\ndef policy(x):\n    cache[x] = 1\n    return x\n")
        self.assertFalse(bad_ast.committed)
        self.assertEqual(rt.epoch, 0)
        self.assertEqual(rt.current_fn(10), 11)

        # 2) Failing verification rolls back atomically to exact prior callable and graph epoch
        rolled = rt.apply_transaction(
            "def policy(x):\n    return x * 2\n",
            recapture_buckets=(1, 4),
            verify_fn=lambda fn, g: (fn(10) == 15, "accuracy mismatch"),
        )
        self.assertFalse(rolled.committed)
        self.assertTrue(rolled.rolled_back)
        self.assertEqual(rt.epoch, 0)
        self.assertEqual(rt.current_fn(10), 11)
        self.assertEqual(rt.graph_guard.verify_replay(8), "graph")

        # 3) Verified hot-swap commits with selective recapture (1, 4 in graph; 8 in eager)
        ok = rt.apply_transaction(
            "def policy(x):\n    return x + 5\n",
            recapture_buckets=(1, 4),
            verify_fn=lambda fn, g: (fn(10) == 15 and g.verify_replay(4) == "graph", ""),
        )
        self.assertTrue(ok.committed)
        self.assertEqual(rt.epoch, 1)
        self.assertEqual(rt.current_fn(10), 15)
        self.assertEqual(ok.recaptured_buckets, (1, 4))
        self.assertEqual(ok.eager_buckets, (8,))
        self.assertEqual(rt.graph_guard.verify_replay(8), "eager")

    def test_aclgraph_hotswap_target_evolves_and_renders_bilingual_dashboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RunConfig(
                target="vllm_ascend_aclgraph_hotswap",
                output_dir=tmpdir,
                generations=3,
                children_per_gen=3,
                num_islands=2,
            )
            summary = RSIEngine(cfg).run(verbose=False)
            self.assertGreater(summary["archive"]["best_score"], summary["seed_score"])
            dash = Path(summary["dashboard_path"])
            self.assertTrue(dash.is_file())
            html_text = dash.read_text(encoding="utf-8")
            self.assertIn("lang-zh", html_text)
            self.assertIn("vllm_ascend_aclgraph_hotswap", html_text)
            self.assertIn("<svg", html_text)

    def test_decoupled_http_sandbox_server_end_to_end(self) -> None:
        os.environ["INFER_EVOLVE_SANDBOX_QUIET"] = "1"
        server = create_sandbox_server("127.0.0.1", 0, api_key="test-token")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)

            # Wrong key fails cleanly
            bad_client = RemoteHTTPSandbox(f"http://127.0.0.1:{port}", api_key="wrong")
            bad_res = bad_client.run_python({"a.py": "print(1)"}, "a.py")
            self.assertNotEqual(bad_res.exit_code, 0)

            # Full evolution loop driven over RemoteHTTPSandbox
            good_client = RemoteHTTPSandbox(f"http://127.0.0.1:{port}", api_key="test-token")
            with tempfile.TemporaryDirectory() as tmpdir:
                cfg = RunConfig(
                    target="self_play_swe",
                    output_dir=tmpdir,
                    generations=2,
                    children_per_gen=2,
                )
                summary = RSIEngine(cfg, sandbox=good_client).run(verbose=False)
                self.assertEqual(summary["archive"]["best_score"], 1.0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
