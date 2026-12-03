# SPDX-License-Identifier: Apache-2.0
"""End-to-end RSI closed-loop tests across all built-in targets and CLI commands."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from infer_evolve import RSIEngine, RunConfig, cli


class TestEndToEndTargetsAndCLI(unittest.TestCase):
    def test_vllm_scheduler_evolves_above_seed_and_exports_rlvr(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RunConfig(
                target="vllm_scheduler",
                output_dir=tmpdir,
                generations=3,
                children_per_gen=3,
                num_islands=2,
                migration_interval=2,
            )
            summary = RSIEngine(cfg).run(verbose=False)
            seed_score = summary["seed_score"]
            best_score = summary["archive"]["best_score"]
            self.assertGreater(seed_score, 0.0)
            self.assertGreater(best_score, seed_score)
            self.assertGreater(summary["sim_memory"]["improved"], 0)
            self.assertGreater(summary["rlvr_export"]["exported_trajectories"], 0)
            self.assertTrue((Path(tmpdir) / "best_candidate.py").is_file())
            self.assertTrue((Path(tmpdir) / "sim_ledger.jsonl").is_file())
            self.assertTrue((Path(tmpdir) / "rlvr_trajectories.jsonl").is_file())

    def test_vllm_ascend_triton_evolves_above_seed_within_ub_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RunConfig(
                target="vllm_ascend_triton",
                output_dir=tmpdir,
                generations=3,
                children_per_gen=3,
                num_islands=2,
            )
            summary = RSIEngine(cfg).run(verbose=False)
            self.assertGreater(summary["archive"]["best_score"], summary["seed_score"])
            self.assertTrue((Path(tmpdir) / "best_candidate.py").is_file())

    def test_self_play_swe_repairs_buggy_kv_allocator(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RunConfig(
                target="self_play_swe",
                output_dir=tmpdir,
                generations=2,
                children_per_gen=3,
                num_islands=2,
            )
            summary = RSIEngine(cfg).run(verbose=False)
            self.assertEqual(summary["seed_score"], 0.0)
            self.assertEqual(summary["archive"]["best_score"], 1.0)
            self.assertGreater(summary["rlvr_export"]["exported_trajectories"], 0)

    def test_cli_subcommands(self) -> None:
        self.assertEqual(cli.main(["doctor"]), 0)
        self.assertEqual(cli.main(["list-targets"]), 0)
        with tempfile.TemporaryDirectory() as tmpdir:
            clean_file = Path(tmpdir) / "clean.py"
            clean_file.write_text("def ok(x):\n    return x + 1\n", encoding="utf-8")
            self.assertEqual(cli.main(["guard", str(clean_file)]), 0)

            bad_file = Path(tmpdir) / "bad.py"
            bad_file.write_text("global_state = []\ndef f(): return global_state\n", encoding="utf-8")
            self.assertEqual(cli.main(["guard", str(bad_file)]), 1)

            demo_out = Path(tmpdir) / "demo_out"
            rc = cli.main(
                [
                    "demo",
                    "--target",
                    "vllm_scheduler",
                    "--generations",
                    "2",
                    "--children",
                    "2",
                    "--output-dir",
                    str(demo_out),
                ]
            )
            self.assertEqual(rc, 0)
            run_summary = json.loads((demo_out / "run_summary.json").read_text(encoding="utf-8"))
            self.assertGreater(run_summary["archive"]["best_score"], run_summary["seed_score"])


if __name__ == "__main__":
    unittest.main()
