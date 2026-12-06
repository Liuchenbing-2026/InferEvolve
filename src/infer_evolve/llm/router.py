# SPDX-License-Identifier: Apache-2.0
"""Hybrid multi-model LLM router with per-route telemetry and automatic failover."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

from infer_evolve.llm.client import LLMClient, OpenAICompatClient


@dataclass
class _RouteCounter:
    calls: int = 0
    failures: int = 0
    fallbacks: int = 0
    total_latency_ms: float = 0.0

    def snapshot(self) -> Dict[str, float]:
        ok_calls = max(0, self.calls - self.failures)
        return {
            "calls": self.calls,
            "failures": self.failures,
            "fallbacks": self.fallbacks,
            "mean_latency_ms": round(self.total_latency_ms / ok_calls, 3) if ok_calls else 0.0,
        }


class HybridModelRouter(LLMClient):
    """Routes different UCB1 MutatorArms to distinct LLM endpoints with automatic failover.

    Example setup:
      - Fast local coder endpoint (e.g. Qwen3-Coder on port 8001) for ``surgical_diff``
      - Frontier reasoning endpoint (e.g. DeepSeek-R1 / Qwen3-72B on port 8002) for ``algorithmic_redesign``
    """

    def __init__(
        self,
        routes: Mapping[str, LLMClient],
        *,
        default_route: Optional[str] = None,
        fallback_order: Sequence[str] = (),
    ) -> None:
        if not routes:
            raise ValueError("HybridModelRouter requires at least one route")
        self._routes: Dict[str, LLMClient] = dict(routes)
        self.default_route = default_route or next(iter(self._routes))
        if self.default_route not in self._routes:
            raise ValueError(f"default_route {self.default_route!r} not in routes")
        self.fallback_order = tuple(r for r in fallback_order if r in self._routes)
        self._lock = threading.Lock()
        self._stats: Dict[str, _RouteCounter] = {name: _RouteCounter() for name in self._routes}

    @classmethod
    def from_endpoint_specs(
        cls,
        specs: Mapping[str, Mapping[str, str]],
        *,
        default_route: Optional[str] = None,
        fallback_order: Sequence[str] = (),
    ) -> "HybridModelRouter":
        """Build a router from JSON-friendly ``{route_name: {base_url, model, api_key_env?}}``."""
        routes: Dict[str, LLMClient] = {}
        for name, cfg in specs.items():
            routes[name] = OpenAICompatClient(
                base_url=str(cfg["base_url"]),
                model=str(cfg["model"]),
                api_key_env=str(cfg.get("api_key_env", "INFER_EVOLVE_API_KEY")),
            )
        return cls(routes, default_route=default_route, fallback_order=fallback_order)

    def complete_with_usage(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> Tuple[str, Dict[str, int], str]:
        """Complete via primary/fallback route and return ``(text, usage_dict, actual_route_name)``."""
        primary = model if (model and model in self._routes) else self.default_route
        candidates = [primary]
        for fb in self.fallback_order:
            if fb not in candidates:
                candidates.append(fb)
        if self.default_route not in candidates:
            candidates.append(self.default_route)

        last_exc: Optional[Exception] = None
        for idx, route_name in enumerate(candidates):
            client = self._routes[route_name]
            t0 = time.perf_counter()
            try:
                route_model = None if route_name in self._routes else model
                if hasattr(client, "complete_with_usage"):
                    out, usage = client.complete_with_usage(
                        system_prompt,
                        user_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        model=route_model,
                    )
                else:
                    out = client.complete(
                        system_prompt,
                        user_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        model=route_model,
                    )
                    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    cnt = self._stats[route_name]
                    cnt.calls += 1
                    cnt.total_latency_ms += elapsed_ms
                    if idx > 0:
                        cnt.fallbacks += 1
                return out, usage, route_name
            except Exception as exc:
                last_exc = exc
                with self._lock:
                    cnt = self._stats[route_name]
                    cnt.calls += 1
                    cnt.failures += 1
                continue

        raise RuntimeError(f"all HybridModelRouter endpoints failed; last error: {last_exc}") from last_exc

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> str:
        out, _usage, _route = self.complete_with_usage(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model,
        )
        return out

    def has_route(self, route_name: str) -> bool:
        return route_name in self._routes

    def stats(self) -> Dict[str, Dict[str, float]]:
        with self._lock:
            return {name: cnt.snapshot() for name, cnt in self._stats.items()}
