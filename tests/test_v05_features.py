# SPDX-License-Identifier: Apache-2.0
"""Behavioral and E2E tests for InferEvolve v0.5.0 capabilities."""

from __future__ import annotations

import collections
import json
import tempfile
import unittest
from pathlib import Path

from infer_evolve import (
    AdaEvolveConfig,
    AdaEvolveRunner,
    AdaIslandManager,
    EvolutionTarget,
    RSIEngine,
    RunConfig,
    SemanticRejectionFilter,
    __version__,
    cli,
    get_target,
    list_targets,
)
from infer_evolve.core.types import EvalResult
from infer_evolve.llm.client import LLMClient
from infer_evolve.sandbox.runner import SandboxBackend, SubprocessSandbox


class _DuplicateCloneLLM(LLMClient):
    """Emits distinct candidate on step 1, alpha-renamed clone on step 2, and distinct algo on step 3."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system_prompt, user_prompt, *, temperature=0.7, max_tokens=2048, model=None) -> str:
        self.calls += 1
        if self.calls == 1:
            return (
                "RATIONALE: First valid variant.\n"
                "```python\n"
                "def solve(xs):\n"
                "    acc = 0\n"
                "    for val in xs:\n"
                "        acc += val * 2\n"
                "    return acc\n"
                "```\n"
            )
        if self.calls == 2:
            # Pure alpha-renamed clone with extra docstring/comment (must be filtered BEFORE sandbox)
            return (
                "RATIONALE: Alpha-renamed clone.\n"
                "```python\n"
                "def compute_fast(items):\n"
                '    """Cosmetic docstring."""\n'
                "    # cosmetic comment\n"
                "    total = 0\n"
                "    for item in items:\n"
                "        total += item * 2\n"
                "    return total\n"
                "```\n"
            )
        return (
            "RATIONALE: Genuinely distinct implementation.\n"
            "```python\n"
            "def solve(xs):\n"
            "    return sum(xs) * 3\n"
            "```\n"
        )


class _SpyCountingTarget(EvolutionTarget):
    name = "_spy_counting_target"
    description = "Counts actual evaluator invocations to verify semantic pre-filtering."
    default_guard_profile = "generic"

    def __init__(self) -> None:
        self.evaluate_calls = 0

    def seed_code(self) -> str:
        return "def solve(xs):\n    return sum(xs)\n"

    def task_instructions(self) -> str:
        return "Optimize solve(xs)."

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        self.evaluate_calls += 1
        score = 0.85 if "* 3" in candidate_code else (0.72 if "* 2" in candidate_code else 0.45)
        return EvalResult(
            passed=True,
            score=score,
            train_score=score,
            heldout_score=score,
            correctness=True,
            mutation_passed=True,
            behavior=(score, 0.5),
        )


class TestV05Features(unittest.TestCase):
    def test_version_and_target_registration(self) -> None:
        parts = tuple(int(p) for p in __version__.split(".")[:3])
        self.assertGreaterEqual(parts, (0, 5, 0))
        names = {t["name"] for t in list_targets()}
        self.assertIn("vllm_ascend_triton_attention", names)

    def test_ada_islands_budget_reallocation_migration_and_entropy(self) -> None:
        mgr = AdaIslandManager(
            num_islands=4,
            min_explore_prob=0.16,
            migration_interval=2,
            migration_policy="best_to_worst",
            seed=7,
        )
        # Collapsed state: identical clone across islands => zero diversity entropy
        clone_code = "def f():\n    return 1\n"
        for i in range(4):
            mgr.record_score(i, 0.40, candidate_id=f"seed_{i}", code=clone_code)
        snap_collapsed = mgr.snapshot()
        self.assertAlmostEqual(snap_collapsed["diversity_entropy"], 0.0, places=6)

        # Island 0, 2, 3 stagnate at 0.40 while Island 1 climbs aggressively
        mgr.record_score(0, 0.40, candidate_id="i0_s1")
        mgr.record_score(0, 0.40, candidate_id="i0_s2")
        mgr.record_score(2, 0.40, candidate_id="i2_s1")
        mgr.record_score(3, 0.38, candidate_id="i3_s1")
        mgr.record_score(1, 0.56, candidate_id="i1_s1", behavior=(0.2, 0.8))
        mgr.record_score(1, 0.74, candidate_id="i1_s2", behavior=(0.6, 0.8))
        mgr.record_score(1, 0.91, candidate_id="i1_s3", behavior=(0.9, 0.9))

        probs = mgr.budget_distribution()
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertGreater(probs[1], probs[0] * 2.0)
        self.assertGreater(probs[1], probs[2] * 2.0)
        self.assertGreater(probs[1], probs[3] * 2.0)
        # Reserved exploration floor must protect every stagnant island (>= min_explore_prob / K)
        floor_each = 0.16 / 4.0
        for p in probs:
            self.assertGreaterEqual(p, floor_each - 1e-9)

        picks = [mgr.select_island() for _ in range(40)]
        counts = collections.Counter(picks)
        self.assertGreater(counts[1], counts[0])
        self.assertGreater(counts[1], counts[2])
        self.assertGreater(counts[1], counts[3])
        for i in range(4):
            self.assertGreaterEqual(counts[i], 1)

        # Non-migration generation skips; periodic generation migrates best -> worst
        self.assertEqual(mgr.maybe_migrate(1), [])
        events = mgr.maybe_migrate(2, top_k=1)
        self.assertGreaterEqual(len(events), 1)
        self.assertTrue(any(ev.src_island == 1 and ev.candidate_id == "i1_s3" for ev in events))
        # Lagging island gains the migrated best_score without inflating its self-discovered velocity_ema
        worst_dst = events[0].dst_island
        self.assertAlmostEqual(mgr.islands[worst_dst].best_score, 0.91, places=6)
        self.assertAlmostEqual(mgr.islands[worst_dst].velocity_ema, 0.0, places=6)

        # Duplicate suppression: repeating best_to_worst migration when dst already holds i1_s3 skips duplicates
        before_suppressed = mgr.snapshot()["suppressed_duplicates"]
        mgr.maybe_migrate(4, top_k=1)
        after_snap = mgr.snapshot()
        self.assertGreater(after_snap["suppressed_duplicates"], before_suppressed)
        self.assertGreater(after_snap["diversity_entropy"], 0.5)

        # Ring migration also moves distinct elites around the ring
        ring_mgr = AdaIslandManager(num_islands=3, migration_interval=1, migration_policy="ring")
        ring_mgr.record_score(0, 0.88, candidate_id="r0")
        ring_mgr.record_score(1, 0.50, candidate_id="r1")
        ring_mgr.record_score(2, 0.45, candidate_id="r2")
        ring_events = ring_mgr.maybe_migrate(1, top_k=1)
        self.assertTrue(any(ev.src_island == 0 and ev.dst_island == 1 and ev.policy == "ring" for ev in ring_events))
        self.assertAlmostEqual(ring_mgr.islands[1].best_score, 0.88, places=6)

    def test_semantic_filter_rejects_alpha_clones_and_accepts_distinct_algorithms(self) -> None:
        sfilter = SemanticRejectionFilter(threshold=0.90)
        d1 = sfilter.should_accept("x = a + b\n", candidate_id="base_add")
        self.assertTrue(d1.accepted)

        # Alpha-renamed clone: `y = m + n` must be rejected against `base_add`
        d2 = sfilter.should_accept("y = m + n\n", candidate_id="clone_add")
        self.assertFalse(d2.accepted)
        self.assertEqual(d2.nearest_neighbor_id, "base_add")
        self.assertEqual(d2.reason, "ast_alpha_clone")
        self.assertAlmostEqual(d2.ast_jaccard, 1.0, places=6)
        self.assertAlmostEqual(d2.tfidf_cosine, 1.0, places=6)

        # Distinct operator (`z = p * q`) must be accepted
        d3 = sfilter.should_accept("z = p * q\n", candidate_id="distinct_mul")
        self.assertTrue(d3.accepted)

        # Function-level alpha-rename + rewritten docstring/comments/import-alias
        fn_a = (
            "import math\n\n"
            "def score_tokens(tokens, scale):\n"
            '    """Original docstring."""\n'
            "    total = 0.0\n"
            "    for tok in tokens:\n"
            "        total += math.sqrt(tok * scale)\n"
            "    return total\n"
        )
        fn_clone = (
            "import math as m\n\n"
            "def eval_items(arr, factor):\n"
            '    """Completely different docstring."""\n'
            "    # Added comment\n"
            "    acc: float = 0.0\n"
            "    for x in arr:\n"
            "        acc += m.sqrt(x * factor)\n"
            "    return acc\n"
        )
        fn_distinct = (
            "def sort_and_slice(arr, k):\n"
            "    filtered = [v for v in arr if v > 0]\n"
            "    filtered.sort(reverse=True)\n"
            "    return sum(filtered[:k])\n"
        )
        self.assertTrue(sfilter.should_accept(fn_a, candidate_id="fn_a").accepted)
        dec_clone = sfilter.should_accept(fn_clone, candidate_id="fn_clone")
        self.assertFalse(dec_clone.accepted)
        self.assertEqual(dec_clone.nearest_neighbor_id, "fn_a")
        self.assertEqual(dec_clone.reason, "ast_alpha_clone")
        self.assertTrue(sfilter.should_accept(fn_distinct, candidate_id="fn_distinct").accepted)

        st = sfilter.stats()
        self.assertEqual(st["total_checked"], 6)
        self.assertEqual(st["accepted_count"], 4)
        self.assertEqual(st["rejected_count"], 2)
        self.assertAlmostEqual(st["acceptance_rate"], 4.0 / 6.0, places=5)
        self.assertEqual(st["rejection_reasons"]["ast_alpha_clone"], 2)

        # Verify pre-filtering actually prevents calling expensive target.evaluate()
        with tempfile.TemporaryDirectory() as tmpdir:
            spy = _SpyCountingTarget()
            cfg = AdaEvolveConfig(
                target="_spy_counting_target",
                output_dir=tmpdir,
                num_islands=2,
                generations=1,
                children_per_gen=3,
                guard_profile="generic",
            )
            summary = AdaEvolveRunner(cfg, target=spy, llm=_DuplicateCloneLLM()).run(verbose=False)
            # 1 seed + 2 accepted children (step 2 alpha clone was pre-filtered!) = 3 evaluate calls
            self.assertEqual(spy.evaluate_calls, 3)
            self.assertEqual(summary["skipped_evaluations"], 1)
            self.assertEqual(summary["semantic_filter"]["rejected_count"], 1)

    def test_vllm_ascend_triton_attention_gates_and_evolution(self) -> None:
        target = get_target("vllm_ascend_triton_attention")
        sbx = SubprocessSandbox(timeout_s=20.0)
        seed_code = target.seed_code()
        seed_res = target.evaluate(seed_code, sbx)
        self.assertTrue(seed_res.passed, seed_res.error)
        self.assertTrue(seed_res.correctness)
        self.assertLessEqual(seed_res.metrics["max_abs_err"], 1e-4)

        # 1a) Reject UB-overflowing schedule (> 192KB Unified Buffer)
        ub_overflow_code = seed_code.replace("block_m = min(q_len, 16)", "block_m = min(max(q_len, 16), 64)")
        ub_overflow_code = ub_overflow_code.replace("block_n = min(max(1, kv_len), block_size)", "block_n = 128")
        ub_overflow_code = ub_overflow_code.replace(
            "kv_group_pack = 1", "kv_group_pack = max(1, min(4, num_q_heads // num_kv_heads))"
        )
        ub_overflow_code = ub_overflow_code.replace("double_buffer = False", "double_buffer = True")
        ub_overflow_code = ub_overflow_code.replace(
            "+ 2 * block_n * head_dim * dtype_bytes",
            "+ 4 * block_n * head_dim * dtype_bytes",
        )
        ub_res = target.evaluate(ub_overflow_code, sbx)
        self.assertFalse(ub_res.passed)
        self.assertIn("UB overflow", ub_res.error)

        # 1b) Reject under-reported ub_tile_bytes anti-hacking attempt
        lie_ub_code = seed_code.replace("ub_tile_bytes = (", "ub_tile_bytes = 128 # (")
        lie_ub_code = lie_ub_code.replace("        eff_q_rows * head_dim * dtype_bytes", "        #")
        lie_ub_code = lie_ub_code.replace("        + 2 * block_n * head_dim * dtype_bytes", "        #")
        lie_ub_code = lie_ub_code.replace("        + eff_q_rows * block_n * 4", "        #")
        lie_ub_code = lie_ub_code.replace("        + eff_q_rows * 8", "        #")
        lie_ub_code = lie_ub_code.replace("        + eff_q_rows * head_dim * 4\n    )", "")
        lie_res = target.evaluate(lie_ub_code, sbx)
        self.assertFalse(lie_res.passed)
        self.assertIn("under-reported", lie_res.error)

        # 1c) Reject invalid non-divisor kv_group_pack
        bad_pack_code = seed_code.replace("kv_group_pack = 1", "kv_group_pack = 3")
        pack_res = target.evaluate(bad_pack_code, sbx)
        self.assertFalse(pack_res.passed)
        self.assertIn("kv_group_pack", pack_res.error)

        # 2) Reject numerically wrong attention output
        bad_math_code = seed_code.replace("out[qi][qh] = acc", "out[qi][qh] = [0.0] * head_dim")
        num_res = target.evaluate(bad_math_code, sbx)
        self.assertFalse(num_res.passed)
        self.assertIn("numerical accuracy", num_res.error)

        # 3) Evolution achieves measurable speedup above seed baseline
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RSIEngine(
                RunConfig(
                    target="vllm_ascend_triton_attention",
                    output_dir=tmpdir,
                    generations=2,
                    children_per_gen=4,
                    num_islands=2,
                )
            )
            summary = cfg.run(verbose=False)
            self.assertGreater(summary["archive"]["best_score"], summary["seed_score"])
            self.assertGreater(summary["archive"]["best_heldout"], summary["seed_score"])

    def test_evolve_islands_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "islands_e2e"
            rc = cli.main(
                [
                    "evolve-islands",
                    "--target",
                    "vllm_ascend_triton_attention",
                    "--islands",
                    "3",
                    "--generations",
                    "3",
                    "--children",
                    "4",
                    "--migration-interval",
                    "2",
                    "--migration-policy",
                    "best_to_worst",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["mode"], "ada_islands")
            self.assertEqual(summary["target"], "vllm_ascend_triton_attention")
            self.assertGreater(summary["best_score"], summary["seed_score"])
            self.assertGreater(summary["best_heldout"], summary["seed_score"])
            self.assertGreater(summary["skipped_evaluations"], 0)
            self.assertGreater(summary["semantic_filter"]["rejected_count"], 0)
            self.assertGreaterEqual(summary["ada_islands"]["migrations_count"], 1)
            self.assertGreater(summary["ada_islands"]["diversity_entropy"], 0.0)
            self.assertTrue((out_dir / "best_candidate.py").is_file())
            self.assertTrue((out_dir / "best_patch.diff").is_file())
            self.assertTrue((out_dir / "ada_snapshot.json").is_file())
            dash = Path(summary["dashboard_path"]).read_text(encoding="utf-8")
            self.assertIn("lang-zh", dash)
            self.assertIn("vllm_ascend_triton_attention", dash)

            # Also verify ring migration mode on vllm_scheduler
            ring_out = Path(tmpdir) / "islands_ring"
            rc2 = cli.main(
                [
                    "evolve-islands",
                    "--target",
                    "vllm_scheduler",
                    "--islands",
                    "2",
                    "--generations",
                    "2",
                    "--children",
                    "3",
                    "--migration-interval",
                    "1",
                    "--migration-policy",
                    "ring",
                    "--output-dir",
                    str(ring_out),
                ]
            )
            self.assertEqual(rc2, 0)
            ring_sum = json.loads((ring_out / "run_summary.json").read_text(encoding="utf-8"))
            self.assertGreater(ring_sum["best_score"], ring_sum["seed_score"])


if __name__ == "__main__":
    unittest.main()
