# SPDX-License-Identifier: Apache-2.0
"""Tests for GitRepoEvolutionTarget (real git worktrees), parallel workers, checkpoint/resume, and KV tiering."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional

from infer_evolve import GitRepoEvolutionTarget, RSIEngine, RunConfig
from infer_evolve.llm.client import LLMClient


class _RepoStubMutator(LLMClient):
    """Proposes one failing patch and one winning SEARCH/REPLACE patch for the test Git repo."""

    def __init__(self) -> None:
        self._n = 0

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> str:
        self._n += 1
        if self._n == 1:
            return (
                "RATIONALE: Deliberately break output to verify rollback & worktree isolation.\n"
                "<<<<<<< SEARCH\n"
                "    return sum(x * 2 for x in xs)\n"
                "=======\n"
                "    return -1\n"
                ">>>>>>> REPLACE\n"
            )
        return (
            "RATIONALE: Vectorize sum with algebraic factor extraction (2 * sum(xs)).\n"
            "<<<<<<< SEARCH\n"
            "    return sum(x * 2 for x in xs)\n"
            "=======\n"
            "    return 2 * sum(xs)\n"
            ">>>>>>> REPLACE\n"
        )


class TestGitRepoParallelAndResume(unittest.TestCase):
    def test_git_repo_worktree_evolution_leaves_main_tree_clean_and_emits_applicable_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir) / "sample_engine"
            repo.mkdir()
            (repo / "kernel.py").write_text(
                "def fast_sum(xs):\n    return sum(x * 2 for x in xs)\n",
                encoding="utf-8",
            )
            (repo / "bench.py").write_text(
                "import inspect\n"
                "from kernel import fast_sum\n"
                "assert fast_sum([1, 2, 3, 4]) == 20\n"
                "src = inspect.getsource(fast_sum)\n"
                "score = 0.95 if '2 * sum(xs)' in src else 0.40\n"
                "print(f'SCORE={score}')\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, stdout=subprocess.DEVNULL)

            out_dir = Path(tmpdir) / "out"
            eval_cmd = f"{sys.executable} bench.py"
            target = GitRepoEvolutionTarget(
                repo_path=str(repo),
                target_relpath="kernel.py",
                eval_cmd=eval_cmd,
                heldout_cmd=eval_cmd,
            )
            cfg = RunConfig(
                target="git_repo",
                output_dir=str(out_dir),
                generations=1,
                children_per_gen=2,
                max_workers=2,
            )
            summary = RSIEngine(cfg, target=target, llm=_RepoStubMutator()).run(verbose=False)
            self.assertAlmostEqual(summary["seed_score"], 0.40, places=4)
            self.assertAlmostEqual(summary["archive"]["best_score"], 0.95, places=4)

            # Primary repo working tree must remain 100% clean
            st = subprocess.run(["git", "-C", str(repo), "status", "--short"], capture_output=True, text=True, check=True)
            self.assertEqual(st.stdout.strip(), "")

            # Exported best_patch.diff must apply cleanly with git apply --check
            patch_file = Path(summary["best_patch_path"])
            self.assertTrue(patch_file.is_file())
            chk = subprocess.run(
                ["git", "-C", str(repo), "apply", "--check", str(patch_file)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_kv_tiering_parallel_workers_and_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Phase 1: run generations 1..2 with 3 parallel workers
            cfg1 = RunConfig(
                target="vllm_ascend_kv_tiering",
                output_dir=tmpdir,
                generations=2,
                children_per_gen=3,
                max_workers=3,
            )
            s1 = RSIEngine(cfg1).run(verbose=False)
            self.assertGreater(s1["archive"]["best_score"], s1["seed_score"])
            self.assertFalse(s1["resumed"])
            ckpt = json.loads((Path(tmpdir) / "checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(ckpt["completed_generation"], 2)
            cands_after_2 = s1["archive"]["total_candidates"]

            # Phase 2: resume from checkpoint.json through generation 4
            cfg2 = RunConfig(
                target="vllm_ascend_kv_tiering",
                output_dir=tmpdir,
                generations=4,
                children_per_gen=2,
                max_workers=2,
                resume=True,
            )
            s2 = RSIEngine(cfg2).run(verbose=False)
            self.assertTrue(s2["resumed"])
            self.assertGreater(s2["archive"]["total_candidates"], cands_after_2)
            self.assertGreaterEqual(s2["archive"]["best_score"], s1["archive"]["best_score"])

            # Dashboard v0.2 contains curve, MAP-Elites heatmap, and unified diff
            html_doc = Path(s2["dashboard_path"]).read_text(encoding="utf-8")
            self.assertIn("MAP-Elites Heatmap", html_doc)
            self.assertIn("Evolution Curve", html_doc)
            self.assertIn("Best Evolved Unified Diff", html_doc)


if __name__ == "__main__":
    unittest.main()
