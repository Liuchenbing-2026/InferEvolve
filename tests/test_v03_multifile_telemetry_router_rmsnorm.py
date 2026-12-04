# SPDX-License-Identifier: Apache-2.0
"""Tests for v0.3 features: multi-file git worktree evolution, NPU/GPU telemetry gate, HybridModelRouter, and RMSNorm fusion."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional

from infer_evolve import (
    GitRepoEvolutionTarget,
    HardwareSafetyGate,
    HybridModelRouter,
    RSIEngine,
    RunConfig,
    apply_multifile_patch,
    cli,
    parse_npu_smi_info,
    parse_nvidia_smi_csv,
)
from infer_evolve.core.types import MutatorArm
from infer_evolve.llm.client import LLMClient, RuleBasedDemoClient


class _MultiFileStubMutator(LLMClient):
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
            # Redline violation in second file: mutable module global
            return (
                "RATIONALE: Try mutable global cache in kernel.py (should be blocked by AST guard).\n"
                "=== FILE: kernel.py ===\n"
                "<<<<<<< SEARCH\n"
                "def run(xs):\n"
                "=======\n"
                "bad_cache = {}\ndef run(xs):\n"
                ">>>>>>> REPLACE\n"
            )
        return (
            "RATIONALE: Tune SCALE in config.py and fuse loop in kernel.py atomically.\n"
            "=== FILE: config.py ===\n"
            "<<<<<<< SEARCH\n"
            "SCALE = 1\n"
            "=======\n"
            "SCALE = 2\n"
            ">>>>>>> REPLACE\n"
            "=== FILE: kernel.py ===\n"
            "<<<<<<< SEARCH\n"
            "    return sum(x for x in xs) * SCALE\n"
            "=======\n"
            "    return sum(xs) * SCALE\n"
            ">>>>>>> REPLACE\n"
        )


class _FailingClient(LLMClient):
    def complete(self, system_prompt, user_prompt, *, temperature=0.7, max_tokens=2048, model=None):
        raise RuntimeError("simulated primary endpoint outage")


class TestV03Features(unittest.TestCase):
    def test_multifile_atomic_patch_and_git_worktree_evolution(self) -> None:
        base = {"a.py": "X = 1\n", "b.py": "Y = 2\n"}
        # Path traversal refused
        esc = apply_multifile_patch(base, "=== FILE: ../evil.py ===\n```python\nZ = 3\n```")
        self.assertFalse(esc.ok)

        # Partial failure rolls back atomically
        partial = apply_multifile_patch(
            base,
            "=== FILE: a.py ===\n<<<<<<< SEARCH\nX = 1\n=======\nX = 9\n>>>>>>> REPLACE\n"
            "=== FILE: b.py ===\n<<<<<<< SEARCH\nNO_MATCH\n=======\nY = 9\n>>>>>>> REPLACE\n",
        )
        self.assertFalse(partial.ok)
        self.assertEqual(partial.updated_files, {})

        # Real 2-file Git repo worktree evolution
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir) / "multi_repo"
            repo.mkdir()
            (repo / "config.py").write_text("SCALE = 1\n", encoding="utf-8")
            (repo / "kernel.py").write_text(
                "from config import SCALE\ndef run(xs):\n    return sum(x for x in xs) * SCALE\n",
                encoding="utf-8",
            )
            (repo / "bench.py").write_text(
                "import inspect\n"
                "from kernel import run\n"
                "val = run([1, 2, 3])\n"
                "score = 0.92 if (val == 12 and 'sum(xs)' in inspect.getsource(run)) else 0.35\n"
                "print(f'SCORE={score}')\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, stdout=subprocess.DEVNULL)

            out_dir = Path(tmpdir) / "out"
            target = GitRepoEvolutionTarget(
                repo_path=str(repo),
                target_relpaths=("config.py", "kernel.py"),
                eval_cmd=f"{sys.executable} bench.py",
            )
            cfg = RunConfig(target="git_repo", output_dir=str(out_dir), generations=1, children_per_gen=2)
            summary = RSIEngine(cfg, target=target, llm=_MultiFileStubMutator()).run(verbose=False)
            self.assertAlmostEqual(summary["seed_score"], 0.35, places=4)
            self.assertAlmostEqual(summary["archive"]["best_score"], 0.92, places=4)

            # Main tree untouched and combined multi-file diff applies cleanly
            st = subprocess.run(["git", "-C", str(repo), "status", "--short"], capture_output=True, text=True, check=True)
            self.assertEqual(st.stdout.strip(), "")
            patch_path = Path(summary["best_patch_path"])
            patch_txt = patch_path.read_text(encoding="utf-8")
            self.assertIn("a/config.py", patch_txt)
            self.assertIn("a/kernel.py", patch_txt)
            chk = subprocess.run(["git", "-C", str(repo), "apply", "--check", str(patch_path)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_ascend_and_nvidia_telemetry_and_safety_gate(self) -> None:
        npu_out = (
            "+------------------------------------------------------------------------------+\n"
            "| npu-smi 24.1.rc3                 Version: 24.1.rc3                           |\n"
            "+-------------------+---------------+------------------------------------------+\n"
            "| NPU   Name        | Health        | Power(W)   Temp(C)  Hugepages-Usage(page)|\n"
            "| Chip              | Bus-Id        | AICore(%)  Memory-Usage(MB)  HBM(MB)     |\n"
            "+===================+===============+==========================================+\n"
            "| 0     910_9391    | OK            | 92.1       48       0 / 0                |\n"
            "| 0     0           | 0000:C1:00.0  | 12         0 / 0    24000 / 65536        |\n"
            "| 0     1           | 0000:C2:00.0  | 5          0 / 0    24120 / 65536        |\n"
            "+===================+===============+==========================================+\n"
            "| 1     910 ProB    | OK            | 72.0       41       0 / 0                |\n"
            "| 1     0           | 0000:C3:00.0  | 0          0 / 0    1024 / 32768         |\n"
            "+===================+===============+==========================================+\n"
            "| 2     910B3       | Alarm         | 85.0       55       0 / 0                |\n"
            "| 2     0           | 0000:C4:00.0  | 0          0 / 0    512 / 65536          |\n"
            "+===================+===============+==========================================+\n"
            "| 3     910B3       | OK            | 310.0      89       0 / 0                |\n"
            "| 3     0           | 0000:C5:00.0  | 98         0 / 0    512 / 65536          |\n"
            "+===================+===============+==========================================+\n"
            "| NPU   Chip        | Process id    | Process name         | Process memory(MB)|\n"
            "+===================+===============+==========================================+\n"
            "| 0     NA          | 12345         | python3              | 48120             |\n"
            "+===================+===============+==========================================+\n"
        )
        devs = parse_npu_smi_info(npu_out)
        self.assertEqual([d.device_id for d in devs], ["0", "1", "2", "3"])
        self.assertEqual(devs[0].model_name, "910_9391")
        self.assertEqual(devs[0].hbm_used_mb, 48120)
        self.assertEqual(devs[0].process_mem_mb, 48120)
        self.assertEqual(devs[1].model_name, "910 ProB")

        # Card 1 is healthy, cool, and idle -> ready
        ok1 = HardwareSafetyGate(device_ids=("1",)).evaluate("ascend", devs)
        self.assertTrue(ok1.ready, ok1.reasons)
        # Card 0 is busy -> blocked
        busy0 = HardwareSafetyGate(device_ids=("0",)).evaluate("ascend", devs)
        self.assertFalse(busy0.ready)
        # Card 2 has Alarm health -> blocked
        alarm2 = HardwareSafetyGate(device_ids=("2",)).evaluate("ascend", devs)
        self.assertFalse(alarm2.ready)
        # Card 3 is overheated (89C > 82C) -> blocked
        hot3 = HardwareSafetyGate(device_ids=("3",), max_temp_c=82.0).evaluate("ascend", devs)
        self.assertFalse(hot3.ready)

        gpus = parse_nvidia_smi_csv("0, NVIDIA H200, 52, 180.5, 1024, 141312, 10\n")
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].model_name, "NVIDIA H200")
        self.assertTrue(HardwareSafetyGate(device_ids=("0",)).evaluate("cuda", gpus).ready)
        self.assertEqual(cli.main(["hardware-check"]), 0)

    def test_hybrid_model_router_failover_and_rmsnorm_fusion_evolution(self) -> None:
        demo = RuleBasedDemoClient()
        router = HybridModelRouter(
            {"fast": demo, "flaky_frontier": _FailingClient()},
            default_route="fast",
            fallback_order=("fast",),
        )
        arms = (
            MutatorArm("fast_arm", "minimal diff", temperature=0.5, model="fast"),
            MutatorArm("frontier_arm", "deep fusion", temperature=0.8, model="flaky_frontier"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RunConfig(
                target="vllm_ascend_rmsnorm_fusion",
                output_dir=tmpdir,
                generations=2,
                children_per_gen=3,
                max_workers=2,
            )
            summary = RSIEngine(cfg, llm=router, arms=arms).run(verbose=False)
            self.assertGreater(summary["archive"]["best_score"], summary["seed_score"])
            stats = router.stats()
            self.assertGreater(stats["flaky_frontier"]["failures"], 0)
            self.assertGreater(stats["fast"]["fallbacks"], 0)


if __name__ == "__main__":
    unittest.main()
