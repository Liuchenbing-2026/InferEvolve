# SPDX-License-Identifier: Apache-2.0
"""Tests for SEARCH/REPLACE patcher, SIMLedger persistence, RLVR exporter, and SubprocessSandbox."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from infer_evolve.core.memory import SIMLedger
from infer_evolve.core.patcher import apply_llm_patch, extract_rationale
from infer_evolve.core.types import Candidate, EvalResult, MemoryEntry
from infer_evolve.rlvr.exporter import RLVRDatasetExporter
from infer_evolve.sandbox.runner import TIMEOUT_EXIT_CODE, SubprocessSandbox


class TestPatcherMemoryRLVRSandbox(unittest.TestCase):
    def test_search_replace_and_fenced_patching(self) -> None:
        base = "def add(a, b):\n    return a - b\n"
        reply = (
            "RATIONALE: Fix subtraction typo to addition.\n"
            "<<<<<<< SEARCH\n"
            "    return a - b\n"
            "=======\n"
            "    return a + b\n"
            ">>>>>>> REPLACE\n"
        )
        self.assertEqual(extract_rationale(reply), "Fix subtraction typo to addition.")
        new_code, diff, err = apply_llm_patch(base, reply)
        self.assertEqual(err, "")
        self.assertIsNotNone(new_code)
        self.assertIn("return a + b", new_code)
        self.assertIn("-    return a - b", diff)
        self.assertIn("+    return a + b", diff)

        # Missing hunk fails cleanly
        bad_code, _, bad_err = apply_llm_patch(base, "<<<<<<< SEARCH\nnot_here\n=======\nx\n>>>>>>> REPLACE")
        self.assertIsNone(bad_code)
        self.assertIn("not found", bad_err)

    def test_sim_ledger_persists_and_formats_reflection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = str(Path(tmpdir) / "sim.jsonl")
            ledger = SIMLedger(ledger_path)
            ledger.record(
                MemoryEntry("c1", "seed", 1, "surgical_diff", "prioritize decode", True, 0.5, 0.72, 0.71, 0.22)
            )
            ledger.record(
                MemoryEntry("c2", "seed", 1, "redesign", "bad cache", False, 0.5, 0.0, 0.0, -0.5, error="ast_guard")
            )
            ctx = ledger.format_reflection_context()
            self.assertIn("prioritize decode", ctx)
            self.assertIn("ast_guard", ctx)

            reloaded = SIMLedger(ledger_path)
            self.assertEqual(len(reloaded), 2)
            self.assertEqual(reloaded.stats()["improved"], 1)

    def test_rlvr_exporter_drops_dead_groups_and_adds_teacher_prompt(self) -> None:
        c_win = Candidate(
            candidate_id="c1",
            parent_id="p_live",
            generation=1,
            island_id=0,
            code="def f(): return 2\n",
            diff="+ return 2",
            rationale="faster tile",
            eval_result=EvalResult(passed=True, score=0.9, heldout_score=0.88, correctness=True),
        )
        c_lose = Candidate(
            candidate_id="c2",
            parent_id="p_live",
            generation=1,
            island_id=0,
            code="def f(): return 1\n",
            diff="+ return 1",
            rationale="naive",
            eval_result=EvalResult(passed=False, score=0.0, heldout_score=0.0, correctness=False),
        )
        dead_a = Candidate(
            candidate_id="d1",
            parent_id="p_dead",
            generation=1,
            island_id=0,
            code="def f(): return 0\n",
            eval_result=EvalResult(passed=True, score=0.5, heldout_score=0.5, correctness=True),
        )
        dead_b = Candidate(
            candidate_id="d2",
            parent_id="p_dead",
            generation=1,
            island_id=0,
            code="def f(): return 0\n",
            eval_result=EvalResult(passed=True, score=0.5, heldout_score=0.5, correctness=True),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "rlvr.jsonl"
            stats = RLVRDatasetExporter().export([c_win, c_lose, dead_a, dead_b], str(out_file), target_name="demo")
            self.assertEqual(stats["admitted_groups"], 1)
            self.assertEqual(stats["dropped_dead_groups"], 1)
            self.assertEqual(stats["exported_trajectories"], 2)
            rows = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertIn("Privileged Reference Rationale", rows[0]["teacher_prompt"])
            self.assertIn("faster tile", rows[1]["teacher_prompt"])

    def test_subprocess_sandbox_isolation_and_timeout(self) -> None:
        sbx = SubprocessSandbox(timeout_s=5.0)
        ok = sbx.run_python({"run.py": "print('hello_sandbox')\n"}, "run.py")
        self.assertEqual(ok.exit_code, 0)
        self.assertIn("hello_sandbox", ok.stdout)

        with self.assertRaises(ValueError):
            sbx.run_python({"../escape.py": "print(1)"}, "escape.py")

        tmo = sbx.run_python({"hang.py": "import time\ntime.sleep(5)\n"}, "hang.py", timeout_s=0.3)
        self.assertTrue(tmo.timed_out)
        self.assertEqual(tmo.exit_code, TIMEOUT_EXIT_CODE)


if __name__ == "__main__":
    unittest.main()
