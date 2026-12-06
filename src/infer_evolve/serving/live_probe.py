# SPDX-License-Identifier: Apache-2.0
"""Live SSE profiler for vLLM-Ascend, vLLM, and SGLang with frozen-baseline accuracy locking."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infer_evolve.core.types import sha256_text


@dataclass(frozen=True)
class RequestSample:
    prompt_index: int
    prompt_sha256: str
    output_text: str
    output_sha256: str
    ttft_ms: float
    e2e_ms: float
    tpot_ms: float
    chunks: int
    ok: bool = True
    error: str = ""


@dataclass(frozen=True)
class ProbeSummary:
    base_url: str
    model: str
    total_requests: int
    succeeded: int
    failed: int
    concurrency: int
    mean_ttft_ms: float
    p95_ttft_ms: float
    mean_tpot_ms: float
    p95_e2e_ms: float
    est_tokens_per_sec: float
    baseline_match_rate: Optional[float] = None
    samples: Tuple[RequestSample, ...] = ()
    extra: Dict[str, Any] = field(default_factory=dict)
    p50_ttft_ms: float = 0.0
    p50_e2e_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


class LiveServingProbe:
    """Streams real requests against OpenAI-compatible ``/v1/chat/completions`` servers.

    Measures real TTFT, TPOT, P95 E2E latency, and throughput, and optionally locks
    greedy outputs against a saved baseline JSON receipt to detect silent accuracy drift
    after ACLGraph/kernel/quantization mutations.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: Optional[str] = None,
        api_key_env: str = "INFER_EVOLVE_API_KEY",
        timeout_s: float = 60.0,
    ) -> None:
        if not base_url or not model:
            raise ValueError("LiveServingProbe requires non-empty base_url and model")
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env, "EMPTY")
        self.timeout_s = float(timeout_s)

    def _stream_one(
        self,
        idx: int,
        prompt: str,
        max_tokens: int,
        temperature: float,
        *,
        system_prompt: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> RequestSample:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": str(system_prompt)})
        messages.append({"role": "user", "content": prompt})
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": True,
        }
        if extra_body:
            for k, v in extra_body.items():
                if k not in ("model", "messages", "stream"):
                    body[k] = v
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {self.api_key or 'EMPTY'}",
            "User-Agent": "infer-evolve/0.6",
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t_start = time.perf_counter()
        t_first: Optional[float] = None
        pieces: List[str] = []
        chunk_count = 0
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or choices[0].get("message") or {}
                    text_part = delta.get("content")
                    if text_part:
                        if t_first is None:
                            t_first = time.perf_counter()
                        pieces.append(str(text_part))
                        chunk_count += 1
            t_end = time.perf_counter()
            e2e_ms = (t_end - t_start) * 1000.0
            ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else e2e_ms
            decode_chunks = max(0, chunk_count - 1)
            tpot_ms = ((e2e_ms - ttft_ms) / decode_chunks) if decode_chunks > 0 else 0.0
            full_text = "".join(pieces)
            return RequestSample(
                prompt_index=idx,
                prompt_sha256=sha256_text(prompt),
                output_text=full_text,
                output_sha256=sha256_text(full_text),
                ttft_ms=round(ttft_ms, 3),
                e2e_ms=round(e2e_ms, 3),
                tpot_ms=round(tpot_ms, 3),
                chunks=chunk_count,
                ok=True,
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return RequestSample(
                prompt_index=idx,
                prompt_sha256=sha256_text(prompt),
                output_text="",
                output_sha256=sha256_text(""),
                ttft_ms=0.0,
                e2e_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                tpot_ms=0.0,
                chunks=0,
                ok=False,
                error=str(exc),
            )

    def probe(
        self,
        prompts: Sequence[str],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        concurrency: int = 2,
        system_prompt: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        baseline_receipt_path: Optional[str] = None,
        save_receipt_path: Optional[str] = None,
    ) -> ProbeSummary:
        if not prompts:
            raise ValueError("prompts must be non-empty")
        t0 = time.perf_counter()
        workers = max(1, min(int(concurrency), len(prompts)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    self._stream_one,
                    idx,
                    prompt,
                    max_tokens,
                    temperature,
                    system_prompt=system_prompt,
                    extra_body=extra_body,
                )
                for idx, prompt in enumerate(prompts)
            ]
            samples = [f.result() for f in futures]
        wall_s = max(1e-6, time.perf_counter() - t0)

        ok_samples = [s for s in samples if s.ok]
        ttfts = [s.ttft_ms for s in ok_samples]
        tpots = [s.tpot_ms for s in ok_samples if s.chunks > 1]
        e2es = [s.e2e_ms for s in ok_samples]
        total_chunks = sum(s.chunks for s in ok_samples)

        match_rate: Optional[float] = None
        if baseline_receipt_path and Path(baseline_receipt_path).is_file():
            base_doc = json.loads(Path(baseline_receipt_path).read_text(encoding="utf-8"))
            base_map = {
                item["prompt_sha256"]: item["output_sha256"]
                for item in base_doc.get("samples", [])
                if item.get("ok")
            }
            compared = 0
            matched = 0
            for s in ok_samples:
                if s.prompt_sha256 in base_map:
                    compared += 1
                    if s.output_sha256 == base_map[s.prompt_sha256]:
                        matched += 1
            match_rate = round(matched / compared, 6) if compared else 0.0

        summary = ProbeSummary(
            base_url=self.base_url,
            model=self.model,
            total_requests=len(samples),
            succeeded=len(ok_samples),
            failed=len(samples) - len(ok_samples),
            concurrency=workers,
            mean_ttft_ms=round(sum(ttfts) / len(ttfts), 3) if ttfts else 0.0,
            p95_ttft_ms=round(_percentile(ttfts, 0.95), 3),
            mean_tpot_ms=round(sum(tpots) / len(tpots), 3) if tpots else 0.0,
            p95_e2e_ms=round(_percentile(e2es, 0.95), 3),
            est_tokens_per_sec=round(total_chunks / wall_s, 3),
            baseline_match_rate=match_rate,
            samples=tuple(samples),
            extra={
                "p50_tpot_ms": round(_percentile(tpots, 0.50), 3),
                "p95_tpot_ms": round(_percentile(tpots, 0.95), 3),
                "wall_s": round(wall_s, 4),
            },
            p50_ttft_ms=round(_percentile(ttfts, 0.50), 3),
            p50_e2e_ms=round(_percentile(e2es, 0.50), 3),
        )
        if save_receipt_path:
            dest = Path(save_receipt_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return summary
