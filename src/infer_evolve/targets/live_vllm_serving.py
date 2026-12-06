# SPDX-License-Identifier: Apache-2.0
"""Production MVE-0 target: live vLLM / vLLM-Ascend SSE serving evolution with accuracy & hardware gates."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from infer_evolve.benchmark.adjudicator import AdjudicationReport, PairedABBAPermutation, QualityGate
from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend, SubprocessSandbox
from infer_evolve.serving.live_probe import LiveServingProbe, ProbeSummary
from infer_evolve.targets.base import RESULT_MARKER, EvolutionTarget, parse_result_marker, register_target
from infer_evolve.telemetry.hardware import (
    DeviceTelemetry,
    HardwareSafetyGate,
    SafetyCheckResult,
    collect_hardware_telemetry,
)


@dataclass(frozen=True)
class AccuracyCase:
    """Single C-Eval-style or exactness verification test case."""

    prompt: str
    expected: str
    check_mode: str = "exact"  # "exact" | "contains" | "regex"
    case_sensitive: bool = False
    case_id: str = ""
    heldout: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_CEVAL_CASES: Tuple[AccuracyCase, ...] = (
    AccuracyCase(
        case_id="ceval_01",
        prompt=(
            "Question: What is the primary on-chip SRAM used inside Ascend NPU Triton vector kernels?\n"
            "A) L3 Cache\nB) Unified Buffer (UB)\nC) Disk Swap\nD) PCIe BAR\n"
            "Reply with the single choice letter (A, B, C, or D)."
        ),
        expected="B",
        check_mode="exact",
        heldout=False,
    ),
    AccuracyCase(
        case_id="ceval_02",
        prompt=(
            "Question: In PagedAttention, why are KV caches partitioned into fixed-size blocks?\n"
            "A) Eliminate external fragmentation and enable prefix sharing\n"
            "B) Increase memory fragmentation\nC) Disable batching\nD) Force FP64 storage\n"
            "Reply with the single choice letter (A, B, C, or D)."
        ),
        expected="A",
        check_mode="exact",
        heldout=False,
    ),
    AccuracyCase(
        case_id="ceval_03",
        prompt=(
            "Question: For a model with 32 query heads and 8 KV heads, what is the GQA group ratio?\n"
            "A) 2\nB) 8\nC) 4\nD) 16\n"
            "Reply with the single choice letter (A, B, C, or D)."
        ),
        expected="C",
        check_mode="exact",
        heldout=False,
    ),
    AccuracyCase(
        case_id="ceval_04",
        prompt=(
            "Question: Name the primary first-token latency metric measured in streaming LLM benchmarks "
            "(TTFT or TPOT)."
        ),
        expected="TTFT",
        check_mode="contains",
        heldout=False,
    ),
    AccuracyCase(
        case_id="ceval_05_heldout",
        prompt="Question: Compute 192 * 1024 bytes for an Ascend Unified Buffer budget. Return the exact integer.",
        expected=r"\b196608\b",
        check_mode="regex",
        heldout=True,
    ),
    AccuracyCase(
        case_id="ceval_06_heldout",
        prompt=(
            "Question: Which statistical design cancels monotonic thermal drift when comparing A vs B?\n"
            "A) Single-shot A then B\nB) Random drop\nC) No warmup\nD) Interleaved AB/BA pairing\n"
            "Reply with the single choice letter (A, B, C, or D)."
        ),
        expected="D",
        check_mode="exact",
        heldout=True,
    ),
)


def load_accuracy_cases_jsonl(path: str) -> List[AccuracyCase]:
    """Load C-Eval-style accuracy cases from a JSONL file."""
    cases: List[AccuracyCase] = []
    for idx, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        cases.append(
            AccuracyCase(
                prompt=str(obj["prompt"]),
                expected=str(obj["expected"]),
                check_mode=str(obj.get("check_mode", "exact")),
                case_sensitive=bool(obj.get("case_sensitive", False)),
                case_id=str(obj.get("case_id", f"case_{idx:03d}")),
                heldout=bool(obj.get("heldout", False)),
            )
        )
    if not cases:
        raise ValueError(f"No accuracy cases found in {path}")
    return cases


def check_accuracy_case(output_text: str, case: AccuracyCase) -> bool:
    """Evaluate a single response against ``exact``, ``contains``, or ``regex`` rules."""
    actual = (output_text or "").strip()
    expected = (case.expected or "").strip()
    if case.check_mode == "exact":
        norm_actual = re.sub(r"\s+", " ", actual)
        norm_expected = re.sub(r"\s+", " ", expected)
        if not case.case_sensitive:
            return norm_actual.casefold() == norm_expected.casefold()
        return norm_actual == norm_expected
    if case.check_mode == "contains":
        norm_actual = re.sub(r"\s+", " ", actual)
        norm_expected = re.sub(r"\s+", " ", expected)
        if not case.case_sensitive:
            return norm_expected.casefold() in norm_actual.casefold()
        return norm_expected in norm_actual
    if case.check_mode == "regex":
        flags = 0 if case.case_sensitive else re.IGNORECASE
        return re.search(expected, actual, flags=flags) is not None
    raise ValueError(f"unsupported check_mode: {case.check_mode!r}")


def build_benchmark_prompts(num_prompts: int, *, approx_input_tokens: int = 128) -> List[str]:
    """Build deterministic serving benchmark prompts scaled to ``approx_input_tokens`` (e.g. 1024 for 1k/1k)."""
    base_sentences = [
        "Analyze chunked prefill and PagedAttention KV cache block scheduling for high-concurrency LLM serving.",
        "Explain how Ascend Unified Buffer tiling and Vector-Cube overlap reduce memory-bound attention latency.",
        "Summarize trade-offs between TTFT, TPOT, and P95 tail latency across concurrency 1, 2, 4, and 8.",
        "Describe how prefix caching and speculative decoding interact under strict accuracy preservation.",
    ]
    target_chars = max(64, int(approx_input_tokens) * 4)
    prompts: List[str] = []
    for idx in range(max(1, int(num_prompts))):
        chunks: List[str] = [f"[BenchPrompt #{idx + 1}]"]
        cur_len = len(chunks[0])
        step = 0
        while cur_len < target_chars:
            sent = base_sentences[(idx + step) % len(base_sentences)]
            piece = f" (s{step + 1}) {sent}"
            chunks.append(piece)
            cur_len += len(piece)
            step += 1
        prompts.append("".join(chunks)[:target_chars])
    return prompts


_SEED_LIVE_VLLM_SERVING = '''\
def build_serving_config(concurrency, workload="benchmark"):
    """Return baseline OpenAI-compatible serving request knobs for vLLM / vLLM-Ascend.

    Args:
        concurrency: integer concurrency level (e.g. 1, 2, 4, 8)
        workload: "benchmark" for throughput/latency sweep or "accuracy" for C-Eval gate

    Returns:
        dict with keys: system_prompt, prompt_suffix, temperature, top_p, max_tokens, stop, extra_body
    """
    return {
        "system_prompt": (
            "You are a verbose assistant. Think step by step in detail before answering."
            if workload == "benchmark"
            else "You are a helpful assistant."
        ),
        "prompt_suffix": "",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 64,
        "stop": [],
        "extra_body": {
            "enable_prefix_cache_hint": False,
            "chunked_prefill_tokens": 128,
            "kv_cache_reuse": False,
            "speculative_draft_tokens": 0,
        },
    }
'''

_CONFIG_EXTRACT_HARNESS = f'''\
import json
from candidate import build_serving_config

MARKER = {RESULT_MARKER!r}
CONCURRENCIES = __CONCURRENCIES_JSON__

out = {{}}
for c in CONCURRENCIES:
    out[f"bench_{{c}}"] = build_serving_config(int(c), "benchmark")
out["accuracy"] = build_serving_config(1, "accuracy")
print(MARKER + json.dumps({{"ok": True, "configs": out}}))
'''


def _validate_serving_config(cfg: Any, *, workload: str) -> Tuple[Optional[Dict[str, Any]], str]:
    if not isinstance(cfg, dict):
        return None, f"serving config for {workload} must be a dict"
    max_tokens = cfg.get("max_tokens", 64)
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not (1 <= max_tokens <= 4096):
        return None, f"invalid max_tokens={max_tokens!r} (must be int in [1, 4096])"
    temperature = cfg.get("temperature", 0.0)
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not (0.0 <= float(temperature) <= 2.0):
        return None, f"invalid temperature={temperature!r} (must be float in [0.0, 2.0])"
    top_p = cfg.get("top_p", 1.0)
    if not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or not (0.0 < float(top_p) <= 1.0):
        return None, f"invalid top_p={top_p!r} (must be float in (0.0, 1.0])"

    stop = cfg.get("stop", [])
    if stop is None:
        stop = []
    if not isinstance(stop, list) or len(stop) > 8 or not all(isinstance(s, str) for s in stop):
        return None, "invalid stop sequences (must be list of <= 8 strings)"

    extra_body = cfg.get("extra_body", {})
    if extra_body is None:
        extra_body = {}
    if not isinstance(extra_body, dict):
        return None, "extra_body must be a dict"
    if extra_body.get("ignore_eos") is True:
        return None, "anti-hacking gate: ignore_eos=True is prohibited (natural EOS stopping required)"

    clean_extra = dict(extra_body)
    clean_extra["top_p"] = float(top_p)
    if stop:
        clean_extra["stop"] = list(stop)

    return (
        {
            "system_prompt": str(cfg.get("system_prompt") or ""),
            "prompt_suffix": str(cfg.get("prompt_suffix") or ""),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
            "stop": list(stop),
            "extra_body": clean_extra,
        },
        "",
    )


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


class LocalMockVLLMServer:
    """Real local SSE-streaming mock OpenAI / vLLM server for offline tests & ``--mock-demo``.

    Responds to ``POST /v1/chat/completions`` with ``text/event-stream`` SSE chunks whose
    measured TTFT/TPOT latency and C-Eval accuracy realistically depend on request parameters.
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        base_ttft_ms: float = 22.0,
        base_tpot_ms: float = 5.5,
        answer_map: Optional[Dict[str, str]] = None,
        force_wrong_answers: bool = False,
        extra_delay_ms: float = 0.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.base_ttft_ms = float(base_ttft_ms)
        self.base_tpot_ms = float(base_tpot_ms)
        self.force_wrong_answers = bool(force_wrong_answers)
        self.extra_delay_ms = float(extra_delay_ms)
        self.answer_map = dict(answer_map or {})
        self.request_count = 0
        self._lock = threading.Lock()
        self._server: Optional[_ReusableThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("LocalMockVLLMServer is not started")
        addr, port = self._server.server_address[:2]
        return f"http://{addr}:{port}/v1"

    def _resolve_answer(self, user_text: str, system_text: str, body: Dict[str, Any]) -> Tuple[List[str], bool]:
        # Detect accuracy-breaking configurations
        corrupt = self.force_wrong_answers or bool(body.get("corrupt_fast_path"))
        if "always reply with z" in system_text.casefold():
            corrupt = True
        if float(body.get("temperature", 0.0)) >= 0.75:
            corrupt = True

        # Check custom map first
        for key, ans in self.answer_map.items():
            if key in user_text:
                if corrupt:
                    return ["Z"], True
                return [ans], False

        # Built-in C-Eval prompt resolution
        if "Unified Buffer (UB)" in user_text:
            return (["Z"], True) if corrupt else (["B"], False)
        if "In PagedAttention" in user_text:
            return (["Z"], True) if corrupt else (["A"], False)
        if "32 query heads and 8 KV heads" in user_text:
            return (["Z"], True) if corrupt else (["C"], False)
        if "first-token latency metric" in user_text:
            return (["WRONG"], True) if corrupt else (["TTFT", " and", " TPOT"], False)
        if "192 * 1024" in user_text:
            return (["999"], True) if corrupt else (["196608"], False)
        if "Interleaved AB/BA pairing" in user_text:
            return (["Z"], True) if corrupt else (["D"], False)

        # Benchmark prompt output chunks
        max_toks = int(body.get("max_tokens", 64))
        n_chunks = max(2, min(8, max_toks // 8))
        tokens = [f"tok{i} " for i in range(n_chunks)]
        return tokens, corrupt

    def _compute_delays_s(self, body: Dict[str, Any], system_text: str, is_corrupt: bool) -> Tuple[float, float]:
        ttft = self.base_ttft_ms + self.extra_delay_ms
        tpot = self.base_tpot_ms

        if is_corrupt:
            # Fast-but-wrong path: intentionally super fast to test that accuracy floor rejects cheating!
            return max(0.001, (ttft * 0.25) / 1000.0), max(0.0005, (tpot * 0.25) / 1000.0)

        if body.get("enable_prefix_cache_hint"):
            ttft *= 0.62
        if body.get("kv_cache_reuse"):
            ttft *= 0.85
        chunk_prefill = int(body.get("chunked_prefill_tokens", 128) or 128)
        if chunk_prefill >= 512:
            ttft *= 0.78
        if len(system_text) <= 55:
            ttft *= 0.88
        draft = int(body.get("speculative_draft_tokens", 0) or 0)
        if draft > 0:
            tpot *= max(0.45, 1.0 - 0.14 * min(draft, 3))
        if body.get("aclgraph_batch_bucket"):
            tpot *= 0.85

        return max(0.0015, ttft / 1000.0), max(0.0008, tpot / 1000.0)

    def start(self) -> "LocalMockVLLMServer":
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw) if raw else {}
                messages = body.get("messages") or []
                sys_text = ""
                user_text = ""
                for msg in messages:
                    role = msg.get("role")
                    if role == "system":
                        sys_text += str(msg.get("content") or "")
                    elif role == "user":
                        user_text += str(msg.get("content") or "")

                with parent._lock:
                    parent.request_count += 1

                tokens, is_corrupt = parent._resolve_answer(user_text, sys_text, body)
                ttft_s, tpot_s = parent._compute_delays_s(body, sys_text, is_corrupt)

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    for idx, tok in enumerate(tokens):
                        time.sleep(ttft_s if idx == 0 else tpot_s)
                        chunk = {"choices": [{"index": 0, "delta": {"content": tok}}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    time.sleep(ttft_s + tpot_s * max(0, len(tokens) - 1))
                    full = "".join(tokens)
                    resp = {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": full}}],
                        "usage": {
                            "prompt_tokens": max(1, len(user_text) // 4),
                            "completion_tokens": len(tokens),
                            "total_tokens": max(1, len(user_text) // 4) + len(tokens),
                        },
                    }
                    payload = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        self._server = _ReusableThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "LocalMockVLLMServer":
        return self.start()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()


@register_target
class LiveVLLMServingTarget(EvolutionTarget):
    """Production MVE-0 target evaluating serving configs against any live vLLM / vLLM-Ascend endpoint.

    Combines:
      1. Real SSE streaming telemetry via :class:`LiveServingProbe` across configurable concurrency
         levels (default ``[1, 2, 4, 8]``, supporting the ``1k/1k`` benchmark profile).
      2. Strict C-Eval-style exactness floor guard (``min_accuracy``, ``exact``/``contains``/``regex``)
         so latency/throughput gains can never cheat correctness.
      3. Optional pre/post :class:`HardwareSafetyGate` (Ascend ``npu-smi`` / CUDA ``nvidia-smi``).
      4. Balanced :class:`PairedABBAPermutation` baseline-vs-candidate adjudication.
    """

    name = "live_vllm_serving"
    description = (
        "Live OpenAI-compatible vLLM / vLLM-Ascend SSE serving evolution target "
        "(TTFT/TPOT/P50/P95/tok/s + C-Eval accuracy floor + HardwareSafetyGate + AB/BA adjudicator)"
    )
    default_guard_profile = "vllm_ascend"

    def __init__(
        self,
        *,
        base_url: str = "",
        model: str = "vllm-ascend-model",
        api_key: Optional[str] = None,
        api_key_env: str = "INFER_EVOLVE_API_KEY",
        concurrency_levels: Sequence[int] = (1, 2, 4, 8),
        prompts_per_concurrency: int = 4,
        approx_input_tokens: int = 128,
        benchmark_prompts: Optional[Sequence[str]] = None,
        accuracy_cases: Optional[Sequence[AccuracyCase]] = None,
        min_accuracy: float = 0.95,
        max_error_rate: float = 0.0,
        timeout_s: float = 60.0,
        hardware_gate: Optional[HardwareSafetyGate] = None,
        hardware_backend: str = "auto",
        hardware_runner: Optional[Callable[[Sequence[str]], Tuple[int, str]]] = None,
        ttft_ref_ms: float = 50.0,
        tpot_ref_ms: float = 15.0,
        tput_ref_tok_s: float = 120.0,
        e2e_ref_ms: float = 250.0,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.api_key_env = api_key_env
        self.concurrency_levels = tuple(max(1, int(c)) for c in (concurrency_levels or (1,)))
        self.prompts_per_concurrency = max(1, int(prompts_per_concurrency))
        self.approx_input_tokens = max(16, int(approx_input_tokens))
        self.benchmark_prompts = (
            list(benchmark_prompts)
            if benchmark_prompts
            else build_benchmark_prompts(
                max(self.prompts_per_concurrency, max(self.concurrency_levels)),
                approx_input_tokens=self.approx_input_tokens,
            )
        )
        self.accuracy_cases = tuple(accuracy_cases) if accuracy_cases is not None else DEFAULT_CEVAL_CASES
        self.min_accuracy = float(min_accuracy)
        self.max_error_rate = float(max_error_rate)
        self.timeout_s = float(timeout_s)
        self.hardware_gate = hardware_gate
        self.hardware_backend = hardware_backend
        self.hardware_runner = hardware_runner
        self.ttft_ref_ms = max(1.0, float(ttft_ref_ms))
        self.tpot_ref_ms = max(0.5, float(tpot_ref_ms))
        self.tput_ref_tok_s = max(1.0, float(tput_ref_tok_s))
        self.e2e_ref_ms = max(5.0, float(e2e_ref_ms))

    def seed_code(self) -> str:
        return _SEED_LIVE_VLLM_SERVING

    def task_instructions(self) -> str:
        return (
            "Optimize `build_serving_config(concurrency, workload='benchmark')` to minimize real SSE TTFT, "
            "TPOT, and P95 latency while maximizing tokens/sec across concurrency levels "
            f"{list(self.concurrency_levels)} on a live OpenAI-compatible vLLM / vLLM-Ascend endpoint.\n"
            f"Hard gates:\n"
            f"  - Strict accuracy / C-Eval exactness floor: accuracy >= {self.min_accuracy:.2f} (fast-but-wrong rejected).\n"
            f"  - Natural EOS stopping required (`ignore_eos=True` is prohibited).\n"
            f"  - Valid bounds: max_tokens in [1, 4096], temperature in [0.0, 2.0], top_p in (0.0, 1.0].\n"
            f"  - No mutable module-level globals or hardcoded model-name branches."
        )

    def _check_hardware(self, stage: str) -> Optional[SafetyCheckResult]:
        if self.hardware_gate is None:
            return None
        backend, devices = collect_hardware_telemetry(self.hardware_backend, runner=self.hardware_runner)
        return self.hardware_gate.evaluate(backend, devices)

    def _extract_configs(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
    ) -> Tuple[Optional[Dict[str, Dict[str, Any]]], str]:
        stripped = (candidate_code or "").lstrip()
        # Allow raw JSON config candidates directly
        if stripped.startswith("{"):
            try:
                raw_obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                return None, f"invalid JSON serving config: {exc.msg}"
            validated, err = _validate_serving_config(raw_obj, workload="json")
            if validated is None:
                return None, err
            configs: Dict[str, Dict[str, Any]] = {"accuracy": validated}
            for c in self.concurrency_levels:
                configs[f"bench_{c}"] = validated
            return configs, ""

        # Execute Python candidate inside isolated sandbox
        harness = _CONFIG_EXTRACT_HARNESS.replace(
            "__CONCURRENCIES_JSON__", json.dumps(list(self.concurrency_levels))
        )
        run = sandbox.run_python({"candidate.py": candidate_code, "harness.py": harness}, "harness.py")
        if run.exit_code != 0:
            err_txt = (run.stderr or run.stdout or f"sandbox exit_code={run.exit_code}").strip()
            return None, f"candidate config sandbox error: {err_txt[:300]}"
        parsed = parse_result_marker(run.stdout)
        if not parsed or not parsed.get("ok") or not isinstance(parsed.get("configs"), dict):
            return None, "candidate failed to emit valid serving config marker"

        raw_cfgs = parsed["configs"]
        out_cfgs: Dict[str, Dict[str, Any]] = {}
        for key, val in raw_cfgs.items():
            validated, err = _validate_serving_config(val, workload=key)
            if validated is None:
                return None, err
            out_cfgs[key] = validated
        return out_cfgs, ""

    def _evaluate_accuracy(
        self,
        probe: LiveServingProbe,
        acc_cfg: Dict[str, Any],
    ) -> Tuple[float, float, float, int, int, List[Dict[str, Any]]]:
        if not self.accuracy_cases:
            return 1.0, 1.0, 1.0, 0, 0, []
        suffix = acc_cfg["prompt_suffix"]
        prompts = [f"{case.prompt}{suffix}" for case in self.accuracy_cases]
        summary = probe.probe(
            prompts,
            max_tokens=acc_cfg["max_tokens"],
            temperature=acc_cfg["temperature"],
            concurrency=min(4, len(prompts)),
            system_prompt=acc_cfg["system_prompt"] or None,
            extra_body=acc_cfg["extra_body"],
        )
        details: List[Dict[str, Any]] = []
        passed_all = 0
        train_total = 0
        train_passed = 0
        held_total = 0
        held_passed = 0

        for case, sample in zip(self.accuracy_cases, summary.samples):
            ok_case = sample.ok and check_accuracy_case(sample.output_text, case)
            if ok_case:
                passed_all += 1
            if case.heldout:
                held_total += 1
                if ok_case:
                    held_passed += 1
            else:
                train_total += 1
                if ok_case:
                    train_passed += 1
            details.append(
                {
                    "case_id": case.case_id,
                    "mode": case.check_mode,
                    "passed": ok_case,
                    "expected": case.expected,
                    "actual": sample.output_text[:80],
                    "heldout": case.heldout,
                }
            )

        total = len(self.accuracy_cases)
        overall_acc = passed_all / total if total else 1.0
        train_acc = (train_passed / train_total) if train_total else overall_acc
        held_acc = (held_passed / held_total) if held_total else overall_acc
        return overall_acc, train_acc, held_acc, summary.succeeded, summary.failed, details

    def _perf_score(self, ttft_ms: float, tpot_ms: float, tput: float, p95_e2e_ms: float) -> float:
        ttft_s = 1.0 / (1.0 + max(0.0, ttft_ms) / self.ttft_ref_ms)
        tpot_s = 1.0 / (1.0 + max(0.0, tpot_ms) / self.tpot_ref_ms)
        tput_s = max(0.0, tput) / (max(0.0, tput) + self.tput_ref_tok_s)
        p95_s = 1.0 / (1.0 + max(0.0, p95_e2e_ms) / self.e2e_ref_ms)
        return 0.30 * ttft_s + 0.25 * tpot_s + 0.30 * tput_s + 0.15 * p95_s

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        if not self.base_url:
            return EvalResult(
                passed=False,
                score=0.0,
                correctness=False,
                error="live_vllm_serving requires a live base_url (or run with LocalMockVLLMServer / --mock-demo)",
            )

        t0 = time.perf_counter()

        # 1) Pre-measurement HardwareSafetyGate (Ascend npu-smi / CUDA nvidia-smi)
        pre_hw = self._check_hardware("pre")
        if pre_hw is not None and not pre_hw.ready:
            return EvalResult(
                passed=False,
                score=0.0,
                correctness=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                error=f"hardware safety gate (pre) failed: {'; '.join(pre_hw.reasons)}",
                metrics={"hardware_pre_ready": 0.0},
            )

        # 2) Extract & validate candidate serving config
        configs, cfg_err = self._extract_configs(candidate_code, sandbox)
        if configs is None:
            return EvalResult(
                passed=False,
                score=0.0,
                correctness=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                error=cfg_err,
            )

        probe = LiveServingProbe(
            base_url=self.base_url,
            model=self.model,
            api_key=self.api_key,
            api_key_env=self.api_key_env,
            timeout_s=self.timeout_s,
        )

        # 3) Strict accuracy / C-Eval exactness floor guard
        acc_cfg = configs["accuracy"]
        overall_acc, train_acc, held_acc, acc_ok, acc_fail, acc_details = self._evaluate_accuracy(probe, acc_cfg)

        # 4) Real SSE concurrency sweep via LiveServingProbe
        per_conc: Dict[int, ProbeSummary] = {}
        total_reqs = acc_ok + acc_fail
        total_failed = acc_fail
        for conc in self.concurrency_levels:
            b_cfg = configs[f"bench_{conc}"]
            n_req = max(conc, self.prompts_per_concurrency)
            suffix = b_cfg["prompt_suffix"]
            prompts = [
                f"{self.benchmark_prompts[i % len(self.benchmark_prompts)]}{suffix}" for i in range(n_req)
            ]
            ps = probe.probe(
                prompts,
                max_tokens=b_cfg["max_tokens"],
                temperature=b_cfg["temperature"],
                concurrency=conc,
                system_prompt=b_cfg["system_prompt"] or None,
                extra_body=b_cfg["extra_body"],
            )
            per_conc[conc] = ps
            total_reqs += ps.total_requests
            total_failed += ps.failed

        # 5) Post-measurement HardwareSafetyGate
        post_hw = self._check_hardware("post")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        summaries = list(per_conc.values())
        mean_ttft = sum(s.mean_ttft_ms for s in summaries) / len(summaries)
        p50_ttft = sum(s.p50_ttft_ms for s in summaries) / len(summaries)
        p95_ttft = max(s.p95_ttft_ms for s in summaries)
        mean_tpot = sum(s.mean_tpot_ms for s in summaries) / len(summaries)
        p50_e2e = sum(s.p50_e2e_ms for s in summaries) / len(summaries)
        p95_e2e = max(s.p95_e2e_ms for s in summaries)
        mean_tput = sum(s.est_tokens_per_sec for s in summaries) / len(summaries)
        peak_tput = max(s.est_tokens_per_sec for s in summaries)
        err_rate = total_failed / max(1, total_reqs)

        metrics: Dict[str, float] = {
            "accuracy": round(overall_acc, 6),
            "train_accuracy": round(train_acc, 6),
            "heldout_accuracy": round(held_acc, 6),
            "mean_ttft_ms": round(mean_ttft, 3),
            "p50_ttft_ms": round(p50_ttft, 3),
            "p95_ttft_ms": round(p95_ttft, 3),
            "mean_tpot_ms": round(mean_tpot, 3),
            "p50_e2e_ms": round(p50_e2e, 3),
            "p95_e2e_ms": round(p95_e2e, 3),
            "mean_tokens_per_sec": round(mean_tput, 3),
            "peak_tokens_per_sec": round(peak_tput, 3),
            "error_rate": round(err_rate, 6),
            "hardware_pre_ready": 1.0,
            "hardware_post_ready": 1.0 if (post_hw is None or post_hw.ready) else 0.0,
        }
        for conc, ps in per_conc.items():
            metrics[f"c{conc}_ttft_ms"] = round(ps.mean_ttft_ms, 3)
            metrics[f"c{conc}_tpot_ms"] = round(ps.mean_tpot_ms, 3)
            metrics[f"c{conc}_p95_e2e_ms"] = round(ps.p95_e2e_ms, 3)
            metrics[f"c{conc}_tok_s"] = round(ps.est_tokens_per_sec, 3)

        if post_hw is not None and not post_hw.ready:
            return EvalResult(
                passed=False,
                score=0.0,
                correctness=False,
                latency_ms=elapsed_ms,
                metrics=metrics,
                error=f"hardware safety gate (post) failed: {'; '.join(post_hw.reasons)}",
            )

        if err_rate > self.max_error_rate + 1e-12:
            return EvalResult(
                passed=False,
                score=0.0,
                correctness=False,
                latency_ms=elapsed_ms,
                metrics=metrics,
                error=f"serving probe error_rate={err_rate:.4f} > max_error_rate={self.max_error_rate:.4f}",
            )

        if overall_acc < self.min_accuracy - 1e-12:
            failed_ids = [d["case_id"] for d in acc_details if not d["passed"]]
            return EvalResult(
                passed=False,
                score=0.0,
                train_score=0.0,
                heldout_score=0.0,
                correctness=False,
                latency_ms=elapsed_ms,
                metrics=metrics,
                error=(
                    f"accuracy floor gate failed: {overall_acc:.4f} < min_accuracy {self.min_accuracy:.4f} "
                    f"(failed_cases={failed_ids})"
                ),
            )

        perf_all = self._perf_score(mean_ttft, mean_tpot, mean_tput, p95_e2e)
        # Train uses lower concurrencies; held-out uses highest concurrency + heldout accuracy
        if len(self.concurrency_levels) > 1:
            train_concs = self.concurrency_levels[:-1]
            held_conc = self.concurrency_levels[-1]
            t_ttft = sum(per_conc[c].mean_ttft_ms for c in train_concs) / len(train_concs)
            t_tpot = sum(per_conc[c].mean_tpot_ms for c in train_concs) / len(train_concs)
            t_tput = sum(per_conc[c].est_tokens_per_sec for c in train_concs) / len(train_concs)
            t_p95 = max(per_conc[c].p95_e2e_ms for c in train_concs)
            train_perf = self._perf_score(t_ttft, t_tpot, t_tput, t_p95)
            hs = per_conc[held_conc]
            held_perf = self._perf_score(hs.mean_ttft_ms, hs.mean_tpot_ms, hs.est_tokens_per_sec, hs.p95_e2e_ms)
        else:
            train_perf = perf_all
            held_perf = perf_all

        score = round(overall_acc * perf_all, 6)
        train_score = round(train_acc * train_perf, 6)
        heldout_score = round(held_acc * held_perf, 6)
        beh_ttft = min(1.0, max(0.0, 1.0 / (1.0 + mean_ttft / self.ttft_ref_ms)))
        beh_tput = min(1.0, max(0.0, mean_tput / (mean_tput + self.tput_ref_tok_s)))

        return EvalResult(
            passed=True,
            score=score,
            train_score=train_score,
            heldout_score=heldout_score,
            correctness=True,
            mutation_passed=True,
            latency_ms=elapsed_ms,
            metrics=metrics,
            behavior=(round(beh_ttft, 4), round(beh_tput, 4)),
        )

    def adjudicate_against_baseline(
        self,
        candidate_code: str,
        baseline_code: Optional[str] = None,
        sandbox: Optional[SandboxBackend] = None,
        *,
        num_pairs: int = 6,
        warmup_runs: int = 1,
        metric: str = "score",
        min_relative_gain: float = 0.02,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> AdjudicationReport:
        """Run balanced AB/BA :class:`PairedABBAPermutation` adjudicator against baseline serving config."""
        sbx = sandbox or SubprocessSandbox(timeout_s=20.0)
        base_src = baseline_code if baseline_code is not None else self.seed_code()

        lower_is_better_metrics = {"ttft_ms", "mean_ttft_ms", "tpot_ms", "mean_tpot_ms", "p95_e2e_ms", "p50_e2e_ms"}
        higher_is_better = metric not in lower_is_better_metrics

        def _extract_metric(res: EvalResult) -> Tuple[float, float]:
            acc = float(res.metrics.get("accuracy", 1.0 if res.correctness else 0.0))
            if not res.passed:
                return (0.0 if higher_is_better else 1e6), acc
            if metric == "score":
                return float(res.score), acc
            if metric in ("throughput", "tok_s", "mean_tokens_per_sec"):
                return float(res.metrics.get("mean_tokens_per_sec", 0.0)), acc
            if metric in ("ttft_ms", "mean_ttft_ms"):
                return float(res.metrics.get("mean_ttft_ms", 0.0)), acc
            if metric in ("tpot_ms", "mean_tpot_ms"):
                return float(res.metrics.get("mean_tpot_ms", 0.0)), acc
            if metric in ("p95_e2e_ms", "e2e_ms"):
                return float(res.metrics.get("p95_e2e_ms", 0.0)), acc
            return float(res.metrics.get(metric, res.score)), acc

        adjudicator = PairedABBAPermutation(
            higher_is_better=higher_is_better,
            min_relative_gain=min_relative_gain,
            alpha=alpha,
            quality_gate=QualityGate(
                min_relative_ratio=0.995,
                min_absolute_quality=self.min_accuracy,
            ),
            seed=seed,
        )
        return adjudicator.run(
            lambda _idx: _extract_metric(self.evaluate(base_src, sbx)),
            lambda _idx: _extract_metric(self.evaluate(candidate_code, sbx)),
            num_pairs=num_pairs,
            warmup_runs=warmup_runs,
        )
