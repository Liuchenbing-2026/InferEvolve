# SPDX-License-Identifier: Apache-2.0
"""Production OpenAI-compatible code/config mutator with routing, syntax validation & repair retries."""

from __future__ import annotations

import ast
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from infer_evolve.core.patcher import extract_rationale, unified_diff
from infer_evolve.llm.client import LLMClient, OpenAICompatibleClient, RuleBasedDemoClient
from infer_evolve.llm.router import HybridModelRouter

_SEARCH_REPLACE_RE = re.compile(
    r"<<<<<<<\s*SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>>\s*REPLACE",
    re.DOTALL,
)
_FENCED_PY_RE = re.compile(r"```(?:python|py)\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```json\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCED_ANY_RE = re.compile(r"```[a-zA-Z0-9_-]*\r?\n(.*?)```", re.DOTALL)

_DEFAULT_PYTHON_SYSTEM_PROMPT = (
    "You are an expert LLM inference-engine systems engineer specializing in vLLM, vLLM-Ascend, and SGLang.\n"
    "Output a one-line `RATIONALE: <hypothesis>` followed by either:\n"
    "  1) Surgical SEARCH/REPLACE hunks (`<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`), OR\n"
    "  2) A complete fenced ```python ... ``` replacement.\n"
    "Ensure valid Python syntax, preserve all correctness invariants, and avoid mutable module globals."
)

_DEFAULT_JSON_SYSTEM_PROMPT = (
    "You are an expert LLM inference-serving performance engineer.\n"
    "Output a one-line `RATIONALE: <hypothesis>` followed by either:\n"
    "  1) Surgical SEARCH/REPLACE hunks (`<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`), OR\n"
    "  2) A complete fenced ```json ... ``` configuration object.\n"
    "Ensure strictly valid JSON without comments or trailing commas."
)


@dataclass(frozen=True)
class MutationOutcome:
    """Structured result of a single :class:`LiveLLMCodeMutator` mutation call."""

    ok: bool
    code: Optional[str]
    diff: str
    rationale: str
    patch_format: str  # "search_replace" | "fenced_python" | "fenced_json" | "raw_json" | "fallback" | "error"
    route_used: str
    attempts: int
    repaired: bool
    used_fallback: bool
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    error: str = ""
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _detect_mode(parent_code: str, mode: str) -> str:
    if mode in ("python", "json"):
        return mode
    stripped = (parent_code or "").lstrip()
    if stripped.startswith(("{", "[")):
        try:
            json.loads(stripped)
            return "json"
        except json.JSONDecodeError:
            pass
    return "python"


def _parse_and_validate_candidate(
    parent_code: str,
    response_text: str,
    *,
    mode: str,
    require_change: bool = True,
) -> Tuple[Optional[str], str, str, str]:
    """Parse LLM response (SEARCH/REPLACE or fenced block) and run AST/JSON syntax validation.

    Returns ``(validated_code_or_none, unified_diff_text, patch_format, error_message)``.
    """
    text = response_text or ""
    candidate_code: Optional[str] = None
    patch_format = "error"

    blocks: List[Tuple[str, str]] = _SEARCH_REPLACE_RE.findall(text)
    if blocks:
        updated = parent_code
        for idx, (search_block, replace_block) in enumerate(blocks, start=1):
            if search_block not in updated:
                return None, "", "search_replace", f"SEARCH hunk #{idx} not found verbatim in parent source"
            updated = updated.replace(search_block, replace_block, 1)
        candidate_code = updated
        patch_format = "search_replace"
    elif mode == "json":
        fenced_json = _FENCED_JSON_RE.findall(text) or _FENCED_ANY_RE.findall(text)
        if fenced_json:
            candidate_code = max(fenced_json, key=len).strip() + "\n"
            patch_format = "fenced_json"
        else:
            stripped = text.strip()
            brace_start = stripped.find("{")
            brace_end = stripped.rfind("}")
            if brace_start >= 0 and brace_end > brace_start:
                candidate_code = stripped[brace_start : brace_end + 1] + "\n"
                patch_format = "raw_json"
            else:
                return None, "", "error", "response contained neither SEARCH/REPLACE blocks nor JSON block"
    else:
        fenced_py = _FENCED_PY_RE.findall(text) or _FENCED_ANY_RE.findall(text)
        if fenced_py:
            candidate_code = max(fenced_py, key=len).strip() + "\n"
            patch_format = "fenced_python"
        else:
            return None, "", "error", "response contained neither SEARCH/REPLACE blocks nor fenced Python code"

    assert candidate_code is not None
    if mode == "json":
        try:
            parsed_obj = json.loads(candidate_code)
        except json.JSONDecodeError as exc:
            return (
                None,
                "",
                patch_format,
                f"JSONDecodeError at line {exc.lineno} col {exc.colno}: {exc.msg}",
            )
        normalized = json.dumps(parsed_obj, ensure_ascii=False, indent=2) + "\n"
        if require_change:
            try:
                parent_obj = json.loads(parent_code)
                if parent_obj == parsed_obj:
                    return None, "", patch_format, "mutated JSON configuration is identical to parent"
            except json.JSONDecodeError:
                if normalized.strip() == parent_code.strip():
                    return None, "", patch_format, "mutated JSON configuration is identical to parent"
        return normalized, unified_diff(parent_code, normalized, filename="serving_config.json"), patch_format, ""

    # Python mode syntax pre-check via stdlib ast.parse
    try:
        ast.parse(candidate_code)
    except SyntaxError as exc:
        return None, "", patch_format, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    if require_change and candidate_code.strip() == parent_code.strip():
        return None, "", patch_format, "patch produced no changes relative to parent"

    if not candidate_code.endswith("\n"):
        candidate_code += "\n"
    return candidate_code, unified_diff(parent_code, candidate_code), patch_format, ""


def _extract_parent_from_prompt(user_prompt: str) -> Tuple[Optional[str], str]:
    """Extract parent source/config block from an InferEvolve prompt for ``LLMClient.complete``."""
    py_blocks = _FENCED_PY_RE.findall(user_prompt or "")
    if py_blocks:
        return py_blocks[-1].strip() + "\n", "python"
    json_blocks = _FENCED_JSON_RE.findall(user_prompt or "")
    if json_blocks:
        return json_blocks[-1].strip() + "\n", "json"
    return None, "python"


class LiveLLMCodeMutator(LLMClient):
    """Production OpenAI-compatible code/config mutator with routing, syntax pre-check, and repair retries.

    Features:
      - Routes weak vs. strong models through :class:`HybridModelRouter` based on stagnation/generation.
      - Parses structured ``<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`` hunks and fenced
        ````python`` / ````json`` blocks.
      - Pre-validates syntax via ``ast.parse`` (Python) or ``json.loads`` (JSON) before returning.
      - Automatically issues targeted repair retries on syntax/patch failures.
      - Tracks token usage, latency, route escalations, repair rate, and fallback rate.
      - Gracefully falls back to a deterministic local mutator when ``offline_fallback=True`` or
        when no API key is configured.
    """

    def __init__(
        self,
        *,
        client: Optional[LLMClient] = None,
        router: Optional[HybridModelRouter] = None,
        base_url: str = "",
        model: str = "",
        strong_base_url: str = "",
        strong_model: str = "",
        api_key: Optional[str] = None,
        api_key_env: str = "INFER_EVOLVE_API_KEY",
        strong_api_key: Optional[str] = None,
        strong_api_key_env: str = "",
        weak_route: str = "weak",
        strong_route: str = "strong",
        escalate_stagnation_threshold: int = 2,
        escalate_generation_interval: int = 3,
        max_repair_retries: int = 2,
        timeout_s: float = 120.0,
        offline_fallback: bool = True,
        fallback_client: Optional[LLMClient] = None,
        allow_empty_api_key: bool = False,
    ) -> None:
        self.weak_route = weak_route
        self.strong_route = strong_route
        self.escalate_stagnation_threshold = max(1, int(escalate_stagnation_threshold))
        self.escalate_generation_interval = max(0, int(escalate_generation_interval))
        self.max_repair_retries = max(0, int(max_repair_retries))
        self.offline_fallback = bool(offline_fallback)
        self.fallback_client: LLMClient = fallback_client or RuleBasedDemoClient()
        self.fallback_reason: str = ""

        self._router: Optional[HybridModelRouter] = None
        self._client: Optional[LLMClient] = None
        self._offline_only = False

        if router is not None:
            self._router = router
        elif client is not None:
            self._client = client
        elif base_url and model:
            resolved_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
            has_key = bool((resolved_key or "").strip())
            if not has_key and not allow_empty_api_key:
                if self.offline_fallback:
                    self._offline_only = True
                    self.fallback_reason = "no_api_key_configured"
                else:
                    raise ValueError(
                        f"API key missing (env {api_key_env!r}) and offline_fallback=False"
                    )
            else:
                weak_client = OpenAICompatibleClient(
                    base_url=base_url,
                    model=model,
                    api_key=resolved_key or "EMPTY",
                    timeout_s=timeout_s,
                )
                if strong_base_url or strong_model:
                    s_env = strong_api_key_env or api_key_env
                    s_key = (
                        strong_api_key
                        if strong_api_key is not None
                        else (resolved_key or os.environ.get(s_env, "") or "EMPTY")
                    )
                    strong_client = OpenAICompatibleClient(
                        base_url=strong_base_url or base_url,
                        model=strong_model or model,
                        api_key=s_key,
                        timeout_s=timeout_s,
                    )
                    self._router = HybridModelRouter(
                        {
                            self.weak_route: weak_client,
                            self.strong_route: strong_client,
                        },
                        default_route=self.weak_route,
                        fallback_order=(self.strong_route, self.weak_route),
                    )
                else:
                    self._client = weak_client
        else:
            if self.offline_fallback:
                self._offline_only = True
                self.fallback_reason = "no_live_endpoint_configured"
            else:
                raise ValueError("LiveLLMCodeMutator requires client, router, or base_url+model")

        self._lock = threading.Lock()
        self._generation_hint = 0
        self._stagnation_hint = 0
        self._total_requests = 0
        self._succeeded = 0
        self._failed = 0
        self._repaired_count = 0
        self._fallback_count = 0
        self._escalations = 0
        self._route_calls: Dict[str, int] = {}
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._total_latency_ms = 0.0

    @property
    def is_offline_fallback_only(self) -> bool:
        return self._offline_only

    def notify_eval(self, improved: bool, *, generation: Optional[int] = None) -> None:
        """Update internal stagnation/generation tracker when used via ``LLMClient.complete``."""
        with self._lock:
            if generation is not None:
                self._generation_hint = int(generation)
            if improved:
                self._stagnation_hint = 0
            else:
                self._stagnation_hint += 1

    def choose_route(
        self,
        *,
        generation: int = 0,
        stagnation_steps: int = 0,
        model_override: Optional[str] = None,
    ) -> Tuple[str, bool]:
        """Select weak vs. strong route based on stagnation/generation; returns ``(route_name, escalated)``."""
        if self._offline_only:
            return "offline_fallback", False
        if self._router is None:
            return (model_override or "direct"), False
        if model_override and self._router.has_route(model_override):
            return model_override, (model_override == self.strong_route)

        has_weak = self._router.has_route(self.weak_route)
        has_strong = self._router.has_route(self.strong_route)
        if has_weak and has_strong:
            should_escalate = stagnation_steps >= self.escalate_stagnation_threshold or (
                self.escalate_generation_interval > 0
                and generation > 0
                and (generation % self.escalate_generation_interval == 0)
            )
            if should_escalate:
                return self.strong_route, True
            return self.weak_route, False
        return self._router.default_route, False

    def _invoke_backend(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        route_or_model: Optional[str],
    ) -> Tuple[str, Dict[str, int], str]:
        if self._router is not None:
            text, usage, actual_route = self._router.complete_with_usage(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                model=route_or_model,
            )
            return text, usage, actual_route

        assert self._client is not None
        if hasattr(self._client, "complete_with_usage"):
            text, usage = self._client.complete_with_usage(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                model=None if route_or_model == "direct" else route_or_model,
            )
            return text, usage, (route_or_model or "direct")

        text = self._client.complete(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            model=None if route_or_model == "direct" else route_or_model,
        )
        return text, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, (route_or_model or "direct")

    def _fallback_mutate(
        self,
        parent_code: str,
        system_prompt: str,
        user_prompt: str,
        *,
        mode: str,
        temperature: float,
        max_tokens: int,
        t0: float,
        attempts: int,
        prompt_tokens: int,
        completion_tokens: int,
        prior_error: str = "",
    ) -> MutationOutcome:
        raw = self.fallback_client.complete(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        rationale = extract_rationale(raw)
        code, diff_txt, _fmt, parse_err = _parse_and_validate_candidate(
            parent_code,
            raw,
            mode=mode,
            require_change=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        p_tok = prompt_tokens + _estimate_tokens(system_prompt + user_prompt)
        c_tok = completion_tokens + _estimate_tokens(raw)
        tot_tok = p_tok + c_tok
        ok = code is not None
        err = "" if ok else (parse_err or prior_error or "offline fallback produced invalid output")

        with self._lock:
            self._total_requests += 1
            self._fallback_count += 1
            self._route_calls["offline_fallback"] = self._route_calls.get("offline_fallback", 0) + 1
            if ok:
                self._succeeded += 1
            else:
                self._failed += 1
            self._prompt_tokens += p_tok
            self._completion_tokens += c_tok
            self._total_tokens += tot_tok
            self._total_latency_ms += elapsed_ms

        return MutationOutcome(
            ok=ok,
            code=code,
            diff=diff_txt,
            rationale=rationale,
            patch_format="fallback" if ok else "error",
            route_used="offline_fallback",
            attempts=attempts + 1,
            repaired=False,
            used_fallback=True,
            latency_ms=round(elapsed_ms, 3),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=tot_tok,
            error=err,
            raw_response=raw,
        )

    def mutate(
        self,
        parent_code: str,
        instructions: str,
        *,
        mode: str = "auto",
        generation: int = 0,
        stagnation_steps: int = 0,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model_override: Optional[str] = None,
        system_prompt: Optional[str] = None,
        require_change: bool = True,
    ) -> MutationOutcome:
        """Generate, parse, syntax-validate, and (if needed) repair a code or JSON config mutation."""
        t0 = time.perf_counter()
        eff_mode = _detect_mode(parent_code, mode)
        sys_prompt = system_prompt or (
            _DEFAULT_JSON_SYSTEM_PROMPT if eff_mode == "json" else _DEFAULT_PYTHON_SYSTEM_PROMPT
        )
        fence = "json" if eff_mode == "json" else "python"
        base_user_prompt = (
            f"{instructions.rstrip()}\n\n"
            f"## Parent Source\n```{fence}\n{parent_code.rstrip()}\n```\n"
        )

        if self._offline_only:
            return self._fallback_mutate(
                parent_code,
                sys_prompt,
                base_user_prompt,
                mode=eff_mode,
                temperature=temperature,
                max_tokens=max_tokens,
                t0=t0,
                attempts=0,
                prompt_tokens=0,
                completion_tokens=0,
            )

        selected_route, escalated = self.choose_route(
            generation=generation,
            stagnation_steps=stagnation_steps,
            model_override=model_override,
        )

        current_prompt = base_user_prompt
        total_p_tok = 0
        total_c_tok = 0
        total_tok = 0
        last_error = ""
        last_raw = ""
        actual_route = selected_route
        max_attempts = 1 + self.max_repair_retries

        for attempt in range(1, max_attempts + 1):
            try:
                raw_reply, usage, actual_route = self._invoke_backend(
                    sys_prompt,
                    current_prompt,
                    temperature=temperature if attempt == 1 else max(0.1, temperature * 0.5),
                    max_tokens=max_tokens,
                    route_or_model=selected_route,
                )
            except Exception as exc:
                last_error = str(exc)
                if self.offline_fallback:
                    return self._fallback_mutate(
                        parent_code,
                        sys_prompt,
                        base_user_prompt,
                        mode=eff_mode,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        t0=t0,
                        attempts=attempt,
                        prompt_tokens=total_p_tok,
                        completion_tokens=total_c_tok,
                        prior_error=last_error,
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._total_requests += 1
                    self._failed += 1
                    self._total_latency_ms += elapsed_ms
                return MutationOutcome(
                    ok=False,
                    code=None,
                    diff="",
                    rationale="",
                    patch_format="error",
                    route_used=actual_route,
                    attempts=attempt,
                    repaired=False,
                    used_fallback=False,
                    latency_ms=round(elapsed_ms, 3),
                    prompt_tokens=total_p_tok,
                    completion_tokens=total_c_tok,
                    total_tokens=total_tok,
                    error=last_error,
                    raw_response=last_raw,
                )

            last_raw = raw_reply
            p_tok = int(usage.get("prompt_tokens", 0) or 0)
            c_tok = int(usage.get("completion_tokens", 0) or 0)
            t_tok = int(usage.get("total_tokens", 0) or 0)
            if p_tok == 0 and c_tok == 0:
                p_tok = _estimate_tokens(sys_prompt + current_prompt)
                c_tok = _estimate_tokens(raw_reply)
                t_tok = p_tok + c_tok
            elif t_tok == 0:
                t_tok = p_tok + c_tok
            total_p_tok += p_tok
            total_c_tok += c_tok
            total_tok += t_tok

            code, diff_txt, patch_fmt, parse_err = _parse_and_validate_candidate(
                parent_code,
                raw_reply,
                mode=eff_mode,
                require_change=require_change,
            )
            if code is not None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                repaired = attempt > 1
                with self._lock:
                    self._total_requests += 1
                    self._succeeded += 1
                    if repaired:
                        self._repaired_count += 1
                    if escalated:
                        self._escalations += 1
                    self._route_calls[actual_route] = self._route_calls.get(actual_route, 0) + 1
                    self._prompt_tokens += total_p_tok
                    self._completion_tokens += total_c_tok
                    self._total_tokens += total_tok
                    self._total_latency_ms += elapsed_ms

                return MutationOutcome(
                    ok=True,
                    code=code,
                    diff=diff_txt,
                    rationale=extract_rationale(raw_reply),
                    patch_format=patch_fmt,
                    route_used=actual_route,
                    attempts=attempt,
                    repaired=repaired,
                    used_fallback=False,
                    latency_ms=round(elapsed_ms, 3),
                    prompt_tokens=total_p_tok,
                    completion_tokens=total_c_tok,
                    total_tokens=total_tok,
                    error="",
                    raw_response=raw_reply,
                )

            last_error = parse_err
            if attempt < max_attempts:
                current_prompt = (
                    f"{base_user_prompt}\n"
                    f"## Previous Attempt Failed Validation (Attempt {attempt}/{max_attempts})\n"
                    f"Error: {parse_err}\n"
                    f"Previous output excerpt:\n{raw_reply[:600]}\n\n"
                    f"Please return a corrected RATIONALE line plus either exact verbatim "
                    f"<<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks or a complete syntactically valid "
                    f"```{fence} ... ``` replacement."
                )

        if self.offline_fallback:
            return self._fallback_mutate(
                parent_code,
                sys_prompt,
                base_user_prompt,
                mode=eff_mode,
                temperature=temperature,
                max_tokens=max_tokens,
                t0=t0,
                attempts=max_attempts,
                prompt_tokens=total_p_tok,
                completion_tokens=total_c_tok,
                prior_error=last_error,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._total_requests += 1
            self._failed += 1
            if escalated:
                self._escalations += 1
            self._route_calls[actual_route] = self._route_calls.get(actual_route, 0) + 1
            self._prompt_tokens += total_p_tok
            self._completion_tokens += total_c_tok
            self._total_tokens += total_tok
            self._total_latency_ms += elapsed_ms

        return MutationOutcome(
            ok=False,
            code=None,
            diff="",
            rationale=extract_rationale(last_raw),
            patch_format="error",
            route_used=actual_route,
            attempts=max_attempts,
            repaired=False,
            used_fallback=False,
            latency_ms=round(elapsed_ms, 3),
            prompt_tokens=total_p_tok,
            completion_tokens=total_c_tok,
            total_tokens=total_tok,
            error=last_error,
            raw_response=last_raw,
        )

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> str:
        """Drop-in ``LLMClient`` interface for ``RSIEngine`` and ``AdaEvolveRunner``."""
        parent_code, mode = _extract_parent_from_prompt(user_prompt)
        with self._lock:
            self._generation_hint += 1
            gen = self._generation_hint
            stag = self._stagnation_hint

        if parent_code is not None:
            outcome = self.mutate(
                parent_code,
                user_prompt,
                mode=mode,
                generation=gen,
                stagnation_steps=stag,
                temperature=temperature,
                max_tokens=max_tokens,
                model_override=model,
                system_prompt=system_prompt,
                require_change=False,
            )
            if outcome.ok and outcome.code is not None:
                fence = "json" if mode == "json" else "python"
                return f"RATIONALE: {outcome.rationale}\n```{fence}\n{outcome.code.rstrip()}\n```\n"
            return outcome.raw_response or f"RATIONALE: mutation failed ({outcome.error})\n"

        if self._offline_only:
            return self.fallback_client.complete(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model,
            )

        route, escalated = self.choose_route(generation=gen, stagnation_steps=stag, model_override=model)
        t0 = time.perf_counter()
        try:
            text, usage, actual_route = self._invoke_backend(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                route_or_model=route,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            p_tok = int(usage.get("prompt_tokens", 0) or _estimate_tokens(system_prompt + user_prompt))
            c_tok = int(usage.get("completion_tokens", 0) or _estimate_tokens(text))
            tot_tok = int(usage.get("total_tokens", 0) or (p_tok + c_tok))
            with self._lock:
                self._total_requests += 1
                self._succeeded += 1
                if escalated:
                    self._escalations += 1
                self._route_calls[actual_route] = self._route_calls.get(actual_route, 0) + 1
                self._prompt_tokens += p_tok
                self._completion_tokens += c_tok
                self._total_tokens += tot_tok
                self._total_latency_ms += elapsed_ms
            return text
        except Exception:
            if self.offline_fallback:
                with self._lock:
                    self._total_requests += 1
                    self._fallback_count += 1
                    self._route_calls["offline_fallback"] = self._route_calls.get("offline_fallback", 0) + 1
                return self.fallback_client.complete(
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    model=model,
                )
            raise

    def telemetry(self) -> Dict[str, Any]:
        """Return thread-safe snapshot of token usage, latency, repairs, routing, and fallbacks."""
        with self._lock:
            mean_ms = (self._total_latency_ms / self._total_requests) if self._total_requests else 0.0
            snap: Dict[str, Any] = {
                "total_requests": self._total_requests,
                "succeeded": self._succeeded,
                "failed": self._failed,
                "repaired_count": self._repaired_count,
                "fallback_count": self._fallback_count,
                "fallback_reason": self.fallback_reason,
                "escalations": self._escalations,
                "route_calls": dict(self._route_calls),
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "total_tokens": self._total_tokens,
                "total_latency_ms": round(self._total_latency_ms, 3),
                "mean_latency_ms": round(mean_ms, 3),
            }
            if self._router is not None:
                snap["router_stats"] = self._router.stats()
            return snap
