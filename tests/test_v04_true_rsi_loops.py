# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for InferEvolve v0.4 True RSI engines: Self-Play, Meta-RSI, and Weight-Closed-Loop."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from infer_evolve import (
    LoRAReloadHook,
    MetaRSIEvolver,
    SelfPlayCoevolver,
    SelfPlayConfig,
    WeightClosedLoopConfig,
    WeightClosedLoopCoordinator,
    cli,
)


class TestTrueRSILoops(unittest.TestCase):
    def test_challenger_solver_self_play_coevolution_and_dual_rlvr_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = SelfPlayConfig(
                output_dir=tmpdir,
                rounds=2,
                tasks_per_round=3,
                solver_children_per_round=3,
            )
            summary = SelfPlayCoevolver(cfg).run(verbose=False)
            self.assertGreater(summary["seed_anchor_score"], 0.0)
            self.assertGreater(summary["best_anchor_score"], summary["seed_anchor_score"])
            self.assertGreater(summary["admitted_curriculum_tasks"], 0)
            self.assertGreater(summary["challenger_rlvr_count"], 0)
            self.assertGreater(summary["solver_rlvr_count"], 0)
            self.assertTrue(Path(summary["best_solver_path"]).is_file())
            self.assertTrue(Path(summary["challenger_rlvr_path"]).is_file())
            self.assertTrue(Path(summary["solver_rlvr_path"]).is_file())
            report_html = Path(summary["report_path"]).read_text(encoding="utf-8")
            self.assertIn("lang-zh", report_html)
            self.assertIn("challenger_solver_self_play", report_html)

    def test_darwin_hgm_recursive_meta_self_improvement_promotes_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            evolver = MetaRSIEvolver(
                output_dir=tmpdir,
                meta_generations=2,
                candidates_per_meta_gen=2,
                train_targets=("vllm_scheduler",),
                heldout_targets=("vllm_ascend_aclgraph_hotswap",),
                inner_generations=2,
                inner_children=2,
            )
            summary = evolver.run(verbose=False)
            self.assertGreater(summary["best_meta_score"], summary["seed_meta_score"])
            self.assertGreaterEqual(summary["promotions"], 1)
            # Confirm unsafe mutable-global meta-policy was rejected by meta-AST guard
            rejected = [x for x in summary["lineage"] if not x["passed"] and "meta_ast_guard" in x["error"]]
            self.assertGreaterEqual(len(rejected), 1)
            self.assertTrue(Path(summary["best_meta_policy_path"]).is_file())
            self.assertTrue(Path(summary["lineage_path"]).is_file())
            self.assertTrue(Path(summary["report_path"]).is_file())

    def test_weight_closed_loop_live_lora_reload_promotion_and_auto_rollback(self) -> None:
        loaded_adapters = []

        class _MockLoRAServer(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                if self.path != "/v1/load_lora_adapter":
                    self.send_response(404)
                    self.end_headers()
                    return
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                loaded_adapters.append(body["lora_path"])
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"loaded"}')

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLoRAServer)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                # Round 1 (ckpt_theta_1): genuine +15% speedup, quality intact -> PROMOTED
                # Round 2 (ckpt_theta_2): quality collapses to 0.80 -> REJECTED & AUTO-ROLLED BACK to ckpt_theta_1
                def _anchor_eval(ckpt: str, trial: int):
                    if ckpt.endswith("ckpt_theta_0"):
                        return (0.60, 0.95)
                    if ckpt.endswith("ckpt_theta_1"):
                        return (0.72, 0.95)
                    return (0.85, 0.80)  # faster but fails quality gate

                cfg = WeightClosedLoopConfig(
                    target="vllm_scheduler",
                    output_dir=tmpdir,
                    initial_checkpoint="ckpt_theta_0",
                    rounds=2,
                    rollout_generations=2,
                    rollout_children=2,
                    abba_pairs=6,
                )
                reloader = LoRAReloadHook(f"http://127.0.0.1:{port}")
                summary = WeightClosedLoopCoordinator(
                    cfg,
                    reloader=reloader,
                    anchor_eval_fn=_anchor_eval,
                ).run(verbose=False)

                self.assertEqual(summary["promotions"], 1)
                self.assertEqual(summary["rollbacks"], 1)
                self.assertTrue(summary["final_active_checkpoint"].endswith("ckpt_theta_1"))
                # Live HTTP server must have loaded theta_1, tried theta_2, and rolled back to theta_1
                self.assertEqual(len(loaded_adapters), 3)
                self.assertTrue(loaded_adapters[0].endswith("ckpt_theta_1"))
                self.assertTrue(loaded_adapters[1].endswith("ckpt_theta_2"))
                self.assertTrue(loaded_adapters[2].endswith("ckpt_theta_1"))
                self.assertTrue(Path(summary["report_path"]).is_file())

                # CLI smoke for rsi-loop
                cli_out = str(Path(tmpdir) / "cli_rsi")
                self.assertEqual(
                    cli.main(["rsi-loop", "--target", "vllm_scheduler", "--rounds", "1", "--generations", "2", "--children", "2", "--output-dir", cli_out]),
                    0,
                )
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
