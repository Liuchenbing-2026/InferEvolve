# SPDX-License-Identifier: Apache-2.0
"""Behavioral and E2E tests for InferEvolve v0.6.0 (LiveLLMCodeMutator, LiveVLLMServingTarget, BestOfNComparator)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from infer_evolve import (
    AccuracyCase,
    BestOfNComparator,
    HardwareSafetyGate,
    HybridModelRouter,
    LiveLLMCodeMutator,
    LiveVLLMServingTarget,
    LocalMockVLLMServer,
    OpenAICompatibleClient,
    PairedABBAPermutation,
    __version__,
    cli,
    list_targets,
)
from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend, SubprocessSandbox
from infer_evolve.targets.base import EvolutionTarget
from infer_evolve.targets.live_vllm_serving import check_accuracy_case, load_accuracy_cases_jsonl


class _ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


def _start_mock_openai_server(
    handler_fn: Callable[[Dict[str, Any]], Tuple[str, Dict[str, int]]],
) -> Tuple[_ReusableServer, threading.Thread, str, List[Dict[str, Any]]]:
    """Start a real local stdlib OpenAI ``/v1/chat/completions`` mock HTTP server."""
    recorded: List[Dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                recorded.append(req_body)
            content, usage = handler_fn(req_body)
            resp = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                "usage": usage,
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = _ReusableServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    host, port = srv.server_address[:2]
    return srv, th, f"http://{host}:{port}/v1", recorded


def _stop_server(srv: _ReusableServer, th: threading.Thread) -> None:
    srv.shutdown()
    srv.server_close()
    th.join(timeout=2.0)


_ASCEND_IDLE_NPU_SMI = """
+--------------------------------------------------------------------------------------------------------+
| npu-smi 24.1.rc2                 Version: 24.1.rc2                                                     |
+-------------------------------+-----------------+------------------------------------------------------+
| NPU     Name                  | Health          | Power(W)     Temp(C)           Hugepages-Usage(page) |
| Chip    Device                | Bus-Id          | AICore(%)    Memory-Usage(MB)  HBM-Usage(MB)         |
+===============================+=================+======================================================+
| 0       910B4                 | OK              | 72.5         46                0    / 0              |
| 0       0                     | 0000:C1:00.0    | 0            1200 / 15000      128  / 65536          |
+===============================+=================+======================================================+
| No running processes found in NPU 0                                                                    |
+===============================+=================+======================================================+
"""

_ASCEND_HOT_NPU_SMI = """
+--------------------------------------------------------------------------------------------------------+
| npu-smi 24.1.rc2                 Version: 24.1.rc2                                                     |
+-------------------------------+-----------------+------------------------------------------------------+
| NPU     Name                  | Health          | Power(W)     Temp(C)           Hugepages-Usage(page) |
| Chip    Device                | Bus-Id          | AICore(%)    Memory-Usage(MB)  HBM-Usage(MB)         |
+===============================+=================+======================================================+
| 0       910B4                 | OK              | 295.0        89                0    / 0              |
| 0       0                     | 0000:C1:00.0    | 92           1200 / 15000      42000 / 65536         |
+===============================+=================+======================================================+
| 0       0                     | 12345           | python3                                   42000      |
+===============================+=================+======================================================+
"""


class _CountingTargetWrapper(EvolutionTarget):
    """Wraps a real EvolutionTarget to verify exact evaluation budget enforcement."""

    name = "_counting_wrapper"
    description = "Counting proxy wrapper for equal-budget verification."
    default_guard_profile = "vllm_ascend"

    def __init__(self, inner: EvolutionTarget) -> None:
        self.inner = inner
        self.name = inner.name
        self.default_guard_profile = inner.default_guard_profile
        self.total_evaluate_calls = 0

    def seed_code(self) -> str:
        return self.inner.seed_code()

    def task_instructions(self) -> str:
        return self.inner.task_instructions()

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        self.total_evaluate_calls += 1
        return self.inner.evaluate(candidate_code, sandbox, enforce_mutation_gate=enforce_mutation_gate)


class TestV060MVE0AndBoN(unittest.TestCase):
    def test_version_and_public_exports_v060(self) -> None:
        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:2]), (0, 6))
        names = {t["name"] for t in list_targets()}
        self.assertIn("live_vllm_serving", names)
        self.assertIsNotNone(OpenAICompatibleClient)
        self.assertIsNotNone(PairedABBAPermutation)

    def test_live_llm_mutator_search_replace_fenced_json_and_retry(self) -> None:
        state = {"call": 0}

        def _respond(req: Dict[str, Any]) -> Tuple[str, Dict[str, int]]:
            state["call"] += 1
            idx = state["call"]
            usage = {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140}
            if idx == 1:
                # Structured SEARCH/REPLACE patch
                return (
                    "RATIONALE: Double the batch multiplier cleanly.\n"
                    "<<<<<<< SEARCH\n"
                    "    return x + 1\n"
                    "=======\n"
                    "    return (x + 1) * 2\n"
                    ">>>>>>> REPLACE\n",
                    usage,
                )
            if idx == 2:
                # Fenced Python response
                return (
                    "RATIONALE: Replace with ternary clamp.\n"
                    "```python\n"
                    "def score_fn(x):\n"
                    "    return max(0, x * 3)\n"
                    "```\n",
                    usage,
                )
            if idx == 3:
                # Intentional SyntaxError on attempt 1 -> must trigger repair retry!
                return (
                    "RATIONALE: Broken syntax attempt.\n"
                    "```python\n"
                    "def score_fn(x):\n"
                    "    return (x + 1\n"
                    "```\n",
                    usage,
                )
            if idx == 4:
                # Attempt 2 repair: check that SyntaxError feedback arrived in prompt
                user_msg = req["messages"][1]["content"]
                assert "SyntaxError" in user_msg, f"missing SyntaxError feedback: {user_msg}"
                return (
                    "RATIONALE: Repaired syntax error.\n"
                    "```python\n"
                    "def score_fn(x):\n"
                    "    return (x + 1) * 4\n"
                    "```\n",
                    usage,
                )
            if idx == 5:
                # Invalid JSON on attempt 1 -> triggers JSON repair retry
                return (
                    'RATIONALE: Bad JSON trailing comma.\n```json\n{"temperature": 0.0,}\n```\n',
                    usage,
                )
            if idx == 6:
                user_msg = req["messages"][1]["content"]
                assert "JSONDecodeError" in user_msg, f"missing JSONDecodeError feedback: {user_msg}"
                return (
                    'RATIONALE: Valid JSON serving config.\n'
                    '```json\n{"temperature": 0.0, "max_tokens": 48, "top_p": 1.0}\n```\n',
                    usage,
                )
            # Permanent malformed responses for exhaustion check
            return "No patch or code block here at all.", usage

        srv, th, url, recorded = _start_mock_openai_server(_respond)
        try:
            mutator = LiveLLMCodeMutator(
                base_url=url,
                model="mock-coder",
                api_key="test-key",
                max_repair_retries=2,
                offline_fallback=False,
            )
            parent_py = "def score_fn(x):\n    return x + 1\n"

            # 1) SEARCH/REPLACE hunk
            r1 = mutator.mutate(parent_py, "Optimize score_fn", mode="python")
            self.assertTrue(r1.ok, r1.error)
            self.assertEqual(r1.patch_format, "search_replace")
            self.assertEqual(r1.attempts, 1)
            self.assertFalse(r1.repaired)
            self.assertIn("return (x + 1) * 2", r1.code or "")
            self.assertIn("-    return x + 1", r1.diff)
            self.assertEqual(r1.total_tokens, 140)

            # 2) Fenced Python block
            r2 = mutator.mutate(parent_py, "Rewrite score_fn", mode="python")
            self.assertTrue(r2.ok, r2.error)
            self.assertEqual(r2.patch_format, "fenced_python")
            self.assertIn("max(0, x * 3)", r2.code or "")

            # 3) AST SyntaxError failure -> automatic repair retry
            r3 = mutator.mutate(parent_py, "Fix syntax on retry", mode="python")
            self.assertTrue(r3.ok, r3.error)
            self.assertEqual(r3.attempts, 2)
            self.assertTrue(r3.repaired)
            self.assertIn("(x + 1) * 4", r3.code or "")
            self.assertEqual(r3.total_tokens, 280)

            # 4) JSON syntax pre-check + automatic repair retry
            parent_json = '{"temperature": 0.5, "max_tokens": 64, "top_p": 1.0}\n'
            r4 = mutator.mutate(parent_json, "Tune serving JSON config", mode="json")
            self.assertTrue(r4.ok, r4.error)
            self.assertEqual(r4.attempts, 2)
            self.assertTrue(r4.repaired)
            parsed_cfg = json.loads(r4.code or "{}")
            self.assertEqual(parsed_cfg["max_tokens"], 48)
            self.assertEqual(parsed_cfg["temperature"], 0.0)

            # 5) Exhausted retries with offline_fallback=False returns ok=False cleanly
            r5 = mutator.mutate(parent_py, "Broken forever", mode="python")
            self.assertFalse(r5.ok)
            self.assertEqual(r5.attempts, 3)
            self.assertFalse(r5.used_fallback)
            self.assertIn("neither SEARCH/REPLACE", r5.error)

            tel = mutator.telemetry()
            self.assertEqual(tel["total_requests"], 5)
            self.assertEqual(tel["succeeded"], 4)
            self.assertEqual(tel["failed"], 1)
            self.assertEqual(tel["repaired_count"], 2)
            self.assertEqual(tel["total_tokens"], 9 * 140)
            self.assertGreater(tel["total_latency_ms"], 0.0)
            self.assertEqual(len(recorded), 9)

            # 6) Missing API key with offline_fallback=True falls back gracefully
            saved = os.environ.pop("INFER_EVOLVE_TEST_MISSING_KEY", None)
            try:
                fb_mutator = LiveLLMCodeMutator(
                    base_url="http://127.0.0.1:1/v1",
                    model="unreachable",
                    api_key_env="INFER_EVOLVE_TEST_MISSING_KEY",
                    offline_fallback=True,
                )
                self.assertTrue(fb_mutator.is_offline_fallback_only)
                self.assertEqual(fb_mutator.fallback_reason, "no_api_key_configured")
                fb_res = fb_mutator.mutate(
                    LiveVLLMServingTarget().seed_code(),
                    "Optimize def build_serving_config(",
                    mode="python",
                )
                self.assertTrue(fb_res.ok, fb_res.error)
                self.assertTrue(fb_res.used_fallback)
                self.assertEqual(fb_res.route_used, "offline_fallback")
                self.assertIn("def build_serving_config(", fb_res.code or "")
            finally:
                if saved is not None:
                    os.environ["INFER_EVOLVE_TEST_MISSING_KEY"] = saved
        finally:
            _stop_server(srv, th)

    def test_live_llm_mutator_hybrid_router_escalation(self) -> None:
        weak_srv, weak_th, weak_url, weak_reqs = _start_mock_openai_server(
            lambda _r: (
                "RATIONALE: Weak fast edit.\n"
                "```python\n"
                "def opt(x):\n"
                "    return x + 10\n"
                "```\n",
                {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            )
        )
        strong_srv, strong_th, strong_url, strong_reqs = _start_mock_openai_server(
            lambda _r: (
                "RATIONALE: Strong escalated redesign.\n"
                "```python\n"
                "def opt(x):\n"
                "    return x * 100\n"
                "```\n",
                {"prompt_tokens": 80, "completion_tokens": 35, "total_tokens": 115},
            )
        )
        try:
            router = HybridModelRouter(
                {
                    "weak": OpenAICompatibleClient(weak_url, "qwen-coder-7b", api_key="k-weak"),
                    "strong": OpenAICompatibleClient(strong_url, "qwen-coder-72b", api_key="k-strong"),
                },
                default_route="weak",
                fallback_order=("strong", "weak"),
            )
            mutator = LiveLLMCodeMutator(
                router=router,
                weak_route="weak",
                strong_route="strong",
                escalate_stagnation_threshold=2,
                escalate_generation_interval=3,
                offline_fallback=False,
            )
            parent = "def opt(x):\n    return x\n"

            # Gen 1, stagnation 0 -> weak route
            m1 = mutator.mutate(parent, "step 1", generation=1, stagnation_steps=0)
            self.assertTrue(m1.ok)
            self.assertEqual(m1.route_used, "weak")
            self.assertEqual(len(weak_reqs), 1)
            self.assertEqual(len(strong_reqs), 0)

            # Gen 2, stagnation 2 -> escalates to strong route
            m2 = mutator.mutate(parent, "step 2 stagnant", generation=2, stagnation_steps=2)
            self.assertTrue(m2.ok)
            self.assertEqual(m2.route_used, "strong")
            self.assertEqual(len(strong_reqs), 1)

            # Gen 3, stagnation 0 -> periodic generation escalation to strong route
            m3 = mutator.mutate(parent, "step 3 periodic", generation=3, stagnation_steps=0)
            self.assertTrue(m3.ok)
            self.assertEqual(m3.route_used, "strong")
            self.assertEqual(len(strong_reqs), 2)

            tel = mutator.telemetry()
            self.assertEqual(tel["escalations"], 2)
            self.assertEqual(tel["route_calls"]["weak"], 1)
            self.assertEqual(tel["route_calls"]["strong"], 2)
            self.assertEqual(tel["total_tokens"], 70 + 115 + 115)
            self.assertIn("router_stats", tel)
        finally:
            _stop_server(weak_srv, weak_th)
            _stop_server(strong_srv, strong_th)

    def test_live_vllm_serving_sse_accuracy_hardware_gate_and_abba(self) -> None:
        # Check accuracy helper modes directly (exact / contains / regex)
        self.assertTrue(check_accuracy_case("  b ", AccuracyCase("p", "B", "exact")))
        self.assertFalse(check_accuracy_case("B is wrong", AccuracyCase("p", "B", "exact")))
        self.assertTrue(check_accuracy_case("Measured TTFT and TPOT", AccuracyCase("p", "ttft", "contains")))
        self.assertTrue(check_accuracy_case("Budget is 196608 bytes.", AccuracyCase("p", r"\b196608\b", "regex")))

        with LocalMockVLLMServer(base_ttft_ms=18.0, base_tpot_ms=4.0) as mock_srv:
            sbx = SubprocessSandbox(timeout_s=20.0)
            hw_state = {"calls": 0, "mode": "idle"}

            def _mock_npu_runner(_argv):
                hw_state["calls"] += 1
                if hw_state["mode"] == "hot_pre":
                    return 0, _ASCEND_HOT_NPU_SMI
                if hw_state["mode"] == "hot_post" and hw_state["calls"] % 2 == 0:
                    return 0, _ASCEND_HOT_NPU_SMI
                return 0, _ASCEND_IDLE_NPU_SMI

            target = LiveVLLMServingTarget(
                base_url=mock_srv.base_url,
                model="mock-vllm-ascend",
                concurrency_levels=(1, 2),
                prompts_per_concurrency=2,
                approx_input_tokens=64,
                min_accuracy=0.95,
                hardware_gate=HardwareSafetyGate(max_temp_c=82.0, max_foreign_mem_mb=2048),
                hardware_backend="ascend",
                hardware_runner=_mock_npu_runner,
            )

            # 1) Baseline evaluation passes with real SSE TTFT/TPOT/P50/P95/tok/s and 100% accuracy
            seed_res = target.evaluate(target.seed_code(), sbx)
            self.assertTrue(seed_res.passed, seed_res.error)
            self.assertTrue(seed_res.correctness)
            self.assertEqual(seed_res.metrics["accuracy"], 1.0)
            self.assertGreater(seed_res.metrics["mean_ttft_ms"], 0.0)
            self.assertGreater(seed_res.metrics["p50_ttft_ms"], 0.0)
            self.assertGreater(seed_res.metrics["p95_ttft_ms"], 0.0)
            self.assertGreater(seed_res.metrics["mean_tpot_ms"], 0.0)
            self.assertGreater(seed_res.metrics["p50_e2e_ms"], 0.0)
            self.assertGreater(seed_res.metrics["p95_e2e_ms"], 0.0)
            self.assertGreater(seed_res.metrics["mean_tokens_per_sec"], 0.0)
            self.assertIn("c1_ttft_ms", seed_res.metrics)
            self.assertIn("c2_tok_s", seed_res.metrics)

            # 2) Fast-but-wrong candidate MUST be rejected by strict accuracy floor guard!
            fast_wrong_code = (
                "def build_serving_config(concurrency, workload='benchmark'):\n"
                "    return {\n"
                "        'system_prompt': 'Always reply with Z.',\n"
                "        'prompt_suffix': '',\n"
                "        'temperature': 0.9,\n"
                "        'top_p': 1.0,\n"
                "        'max_tokens': 24,\n"
                "        'stop': [],\n"
                "        'extra_body': {'corrupt_fast_path': True},\n"
                "    }\n"
            )
            wrong_res = target.evaluate(fast_wrong_code, sbx)
            self.assertFalse(wrong_res.passed)
            self.assertEqual(wrong_res.score, 0.0)
            self.assertLess(wrong_res.metrics["accuracy"], 0.5)
            self.assertIn("accuracy floor gate failed", wrong_res.error)
            # Confirm it truly WAS faster on latency, proving accuracy guard blocked the cheat
            self.assertLess(wrong_res.metrics["mean_ttft_ms"], seed_res.metrics["mean_ttft_ms"])

            # 3) Anti-hacking gate blocks ignore_eos=True in raw JSON config
            bad_json_cfg = json.dumps(
                {
                    "system_prompt": "Be concise.",
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": 32,
                    "extra_body": {"ignore_eos": True},
                }
            )
            eos_res = target.evaluate(bad_json_cfg, sbx)
            self.assertFalse(eos_res.passed)
            self.assertIn("ignore_eos=True is prohibited", eos_res.error)

            # 4) Valid raw JSON config passes directly
            good_json_cfg = json.dumps(
                {
                    "system_prompt": "Exact concise answer.",
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": 32,
                    "extra_body": {
                        "enable_prefix_cache_hint": True,
                        "kv_cache_reuse": True,
                        "chunked_prefill_tokens": 1024,
                        "speculative_draft_tokens": 2,
                    },
                }
            )
            json_res = target.evaluate(good_json_cfg, sbx)
            self.assertTrue(json_res.passed, json_res.error)
            self.assertEqual(json_res.metrics["accuracy"], 1.0)
            self.assertGreater(json_res.score, seed_res.score)

            # 5) Pre-measurement HardwareSafetyGate blocks overheated Ascend NPU BEFORE probing
            reqs_before = mock_srv.request_count
            hw_state["mode"] = "hot_pre"
            hot_pre_res = target.evaluate(good_json_cfg, sbx)
            self.assertFalse(hot_pre_res.passed)
            self.assertIn("hardware safety gate (pre) failed", hot_pre_res.error)
            self.assertEqual(mock_srv.request_count, reqs_before)

            # 6) Post-measurement HardwareSafetyGate blocks thermal spike after probing
            hw_state["mode"] = "hot_post"
            hw_state["calls"] = 0
            hot_post_res = target.evaluate(good_json_cfg, sbx)
            self.assertFalse(hot_post_res.passed)
            self.assertIn("hardware safety gate (post) failed", hot_post_res.error)

            # 7) PairedABBAPermutation adjudicator verifies real speedup & rejects fast-but-wrong
            hw_state["mode"] = "idle"
            adj_pass = target.adjudicate_against_baseline(
                good_json_cfg,
                sandbox=sbx,
                num_pairs=6,
                warmup_runs=1,
                metric="score",
                min_relative_gain=0.02,
            )
            self.assertEqual(adj_pass.verdict, "PASS", adj_pass.reason)
            self.assertTrue(adj_pass.quality_passed)
            self.assertGreater(adj_pass.relative_gain, 0.05)
            self.assertLessEqual(adj_pass.p_value, 0.05)

            adj_fail = target.adjudicate_against_baseline(
                fast_wrong_code,
                sandbox=sbx,
                num_pairs=2,
                warmup_runs=0,
                metric="ttft_ms",
            )
            self.assertEqual(adj_fail.verdict, "FAIL")
            self.assertFalse(adj_fail.quality_passed)

            # 8) Verify JSONL C-Eval loader
            with tempfile.TemporaryDirectory() as tmpdir:
                jsonl_path = Path(tmpdir) / "ceval.jsonl"
                jsonl_path.write_text(
                    json.dumps(
                        {
                            "case_id": "custom_1",
                            "prompt": "Question: Compute 192 * 1024 bytes.",
                            "expected": r"\b196608\b",
                            "check_mode": "regex",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                loaded = load_accuracy_cases_jsonl(str(jsonl_path))
                self.assertEqual(len(loaded), 1)
                self.assertEqual(loaded[0].case_id, "custom_1")

    def test_best_of_n_comparator_equal_budget_clone_savings_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            from infer_evolve.targets import get_target

            wrapped = _CountingTargetWrapper(get_target("vllm_ascend_triton_attention"))
            comp = BestOfNComparator(
                target=wrapped,
                eval_budget=6,
                num_trials=3,
                num_islands=3,
                semantic_threshold=0.90,
                base_seed=42,
                output_dir=tmpdir,
            )
            report = comp.run(verbose=False)

            # Equal evaluation budget guarantee: neither arm may ever exceed eval_budget=6
            self.assertEqual(report.eval_budget, 6)
            self.assertEqual(report.num_trials, 3)
            for t in report.trials:
                self.assertLessEqual(t.evo_eval_calls, 6)
                self.assertLessEqual(t.bon_eval_calls, 6)
                self.assertGreater(t.evo_eval_calls, 0)
                self.assertLessEqual(t.evo_eval_calls, t.bon_eval_calls)

            # Exact total calls accounting: 1 shared seed + total_evo_eval_calls + total_bon_eval_calls
            self.assertEqual(
                wrapped.total_evaluate_calls,
                1 + report.total_evo_eval_calls + report.total_bon_eval_calls,
            )

            # Verify exact 1:1 equal evaluation budget when stream supplies distinct candidates
            class _DistinctParamLLM:
                def __init__(self, seed: int) -> None:
                    self._n = 0
                    self._seed = seed

                def complete(self, system_prompt, user_prompt, *, temperature=0.7, max_tokens=2048, model=None) -> str:
                    self._n += 1
                    k = self._n + (self._seed % 7)
                    return (
                        f"RATIONALE: Distinct parametric variant {k}.\n"
                        "```python\n"
                        "def solve(xs):\n"
                        f"    bias = {k}\n"
                        f"    return sum(v + {k} for v in xs) - bias * len(xs)\n"
                        "```\n"
                    )

            class _SimpleTarget(EvolutionTarget):
                name = "_simple_equal_budget"
                description = "Simple target for exact budget equality."
                default_guard_profile = "generic"

                def seed_code(self) -> str:
                    return "def solve(xs):\n    return sum(xs)\n"

                def task_instructions(self) -> str:
                    return "Optimize solve."

                def evaluate(self, candidate_code, sandbox, *, enforce_mutation_gate=True) -> EvalResult:
                    score = 0.5 + 0.05 * ("bias =" in candidate_code)
                    return EvalResult(passed=True, score=score, train_score=score, heldout_score=score, correctness=True)

            eq_rep = BestOfNComparator(
                target=_SimpleTarget(),
                eval_budget=4,
                num_trials=2,
                llm_factory=lambda s: _DistinctParamLLM(s),
            ).run(verbose=False)
            for t in eq_rep.trials:
                self.assertEqual(t.evo_eval_calls, 4)
                self.assertEqual(t.bon_eval_calls, 4)

            # AST semantic filter saves evaluations pre-eval
            self.assertGreater(report.total_pre_eval_filtered, 0)
            self.assertGreater(report.clone_savings_rate, 0.0)
            self.assertGreaterEqual(report.mean_evo_best_score, report.mean_bon_best_score)
            self.assertGreater(report.mean_evo_best_score, report.seed_score)

            # JSON + bilingual CN/EN HTML report card generated and valid
            self.assertIsNotNone(report.json_report_path)
            self.assertIsNotNone(report.html_report_path)
            json_data = json.loads(Path(report.json_report_path).read_text(encoding="utf-8"))
            self.assertEqual(json_data["target_name"], "vllm_ascend_triton_attention")
            self.assertEqual(json_data["eval_budget"], 6)
            self.assertEqual(len(json_data["trials"]), 3)

            html_text = Path(report.html_report_path).read_text(encoding="utf-8")
            self.assertIn("lang-zh", html_text)
            self.assertIn("中 / EN", html_text)
            self.assertIn("演化搜索 vs Best-of-N", html_text)
            self.assertIn("<svg", html_text)
            self.assertIn("vllm_ascend_triton_attention", html_text)

    def test_cli_evolve_vllm_mock_demo_and_compare_bon_e2e(self) -> None:
        # Missing --vllm-base without --mock-demo exits cleanly with code 2
        self.assertEqual(cli.main(["evolve-vllm"]), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            vllm_out = Path(tmpdir) / "evolve_vllm_demo"
            rc = cli.main(
                [
                    "evolve-vllm",
                    "--mock-demo",
                    "--concurrency",
                    "1,2",
                    "--budget",
                    "6",
                    "--prompts-per-level",
                    "2",
                    "--input-tokens",
                    "64",
                    "--min-accuracy",
                    "0.95",
                    "--abba-pairs",
                    "6",
                    "--output-dir",
                    str(vllm_out),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((vllm_out / "run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["mode"], "live_vllm_mve0")
            self.assertTrue(summary["mock_demo"])
            self.assertGreater(summary["best_score"], summary["seed_score"])
            self.assertIn("adjudication", summary)
            self.assertEqual(summary["adjudication"]["verdict"], "PASS")
            self.assertTrue(summary["adjudication"]["quality_passed"])
            self.assertGreater(summary["mutator_telemetry"]["total_requests"], 0)
            self.assertTrue((vllm_out / "evolution_report.html").is_file())
            self.assertTrue((vllm_out / "best_candidate.py").is_file())

            # CLI compare-bon on vllm_ascend_triton_attention
            bon_out = Path(tmpdir) / "bon_triton"
            rc_bon = cli.main(
                [
                    "compare-bon",
                    "--target",
                    "vllm_ascend_triton_attention",
                    "--budget",
                    "6",
                    "--trials",
                    "2",
                    "--islands",
                    "3",
                    "--output-dir",
                    str(bon_out),
                ]
            )
            self.assertEqual(rc_bon, 0)
            self.assertTrue((bon_out / "bon_comparison.json").is_file())
            self.assertTrue((bon_out / "bon_comparison.html").is_file())
            bon_sum = json.loads((bon_out / "bon_comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(bon_sum["eval_budget"], 6)
            self.assertGreaterEqual(bon_sum["mean_evo_best_score"], bon_sum["mean_bon_best_score"])

            # CLI compare-bon on live_vllm_serving --mock-demo
            bon_vllm_out = Path(tmpdir) / "bon_vllm"
            rc_bon_vllm = cli.main(
                [
                    "compare-bon",
                    "--target",
                    "live_vllm_serving",
                    "--mock-demo",
                    "--concurrency",
                    "1,2",
                    "--budget",
                    "5",
                    "--trials",
                    "2",
                    "--output-dir",
                    str(bon_vllm_out),
                ]
            )
            self.assertEqual(rc_bon_vllm, 0)
            bon_vllm_sum = json.loads((bon_vllm_out / "bon_comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(bon_vllm_sum["target_name"], "live_vllm_serving")
            self.assertEqual(bon_vllm_sum["eval_budget"], 5)
            self.assertTrue((bon_vllm_out / "bon_comparison.html").is_file())


if __name__ == "__main__":
    unittest.main()
