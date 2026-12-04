# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible LLM mutator client (vLLM-Ascend / vLLM / SGLang) + offline demo mutator."""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Dict, List, Optional


class LLMClient(ABC):
    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> str:
        """Return assistant text for a mutation or proposal step."""


class OpenAICompatClient(LLMClient):
    """Zero-dependency OpenAI ``/v1/chat/completions`` client.

    Directly connects to vLLM-Ascend, vLLM, SGLang, or hosted OpenAI-compatible servers.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: Optional[str] = None,
        api_key_env: str = "INFER_EVOLVE_API_KEY",
        timeout_s: float = 120.0,
    ) -> None:
        if not base_url:
            raise ValueError("OpenAICompatClient requires base_url")
        if not model:
            raise ValueError("OpenAICompatClient requires model")
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env, "EMPTY")
        self.timeout_s = float(timeout_s)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> str:
        body: Dict[str, object] = {
            "model": model or self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key or 'EMPTY'}",
            "User-Agent": "infer-evolve/0.1",
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM endpoint unreachable ({self.base_url}): {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM endpoint returned no choices: {data}")
        message = choices[0].get("message") or {}
        return str(message.get("content") or "")


class RuleBasedDemoClient(LLMClient):
    """Deterministic offline mutator enabling instant zero-key ``infer-evolve demo`` and CI tests.

    Proposes realistic progressive optimizations (and occasional intentional bad mutations
    to exercise the AST guard, anti-hacking evaluator, and SIM regression memory).
    """

    def __init__(self) -> None:
        self._step = 0
        self._lock = threading.Lock()

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> str:
        with self._lock:
            self._step += 1
            step = self._step
        if "def schedule_step(" in user_prompt:
            return self._mutate_scheduler(user_prompt, step)
        if "def swiglu_quant_kernel_spec(" in user_prompt:
            return self._mutate_triton_spec(user_prompt, step)
        if "def select_recapture_buckets(" in user_prompt:
            return self._mutate_aclgraph_policy(user_prompt, step)
        if "def place_kv_blocks(" in user_prompt:
            return self._mutate_kv_tiering(user_prompt, step)
        if "def fused_add_rmsnorm(" in user_prompt:
            return self._mutate_rmsnorm_fusion(user_prompt, step)
        return self._mutate_swe_patch(user_prompt, step)

    def _mutate_scheduler(self, prompt: str, step: Optional[int] = None) -> str:
        step_idx = self._step if step is None else step
        # Progressive real algorithmic improvements on the KV-cache chunked-prefill scheduler
        variants: List[str] = [
            (
                "RATIONALE: Prioritize decode requests first to prevent decode starvation while reserving chunked prefill headroom.\n"
                "```python\n"
                "def schedule_step(waiting, running, free_blocks, max_tokens_budget, block_size):\n"
                "    selected_decode = []\n"
                "    selected_prefill = []\n"
                "    used_tokens = 0\n"
                "    avail_blocks = free_blocks\n"
                "    # 1) Protect active decodes sorted by remaining work (SRPT)\n"
                "    for req in sorted(running, key=lambda r: (r['remaining_decode'], r['req_id'])):\n"
                "        need_blk = 1 if (req['tokens_done'] % block_size == 0) else 0\n"
                "        if used_tokens + 1 <= max_tokens_budget and avail_blocks >= need_blk:\n"
                "            selected_decode.append((req['req_id'], 1))\n"
                "            used_tokens += 1\n"
                "            avail_blocks -= need_blk\n"
                "    # 2) Fill remaining budget with FCFS chunked prefills\n"
                "    for req in waiting:\n"
                "        rem_prompt = req['prompt_len'] - req['prompt_done']\n"
                "        if rem_prompt <= 0:\n"
                "            continue\n"
                "        budget_left = max_tokens_budget - used_tokens\n"
                "        if budget_left <= 0 or avail_blocks <= 0:\n"
                "            break\n"
                "        chunk = min(rem_prompt, budget_left, avail_blocks * block_size)\n"
                "        need_blk = (chunk + block_size - 1) // block_size\n"
                "        if chunk > 0 and avail_blocks >= need_blk:\n"
                "            selected_prefill.append((req['req_id'], chunk))\n"
                "            used_tokens += chunk\n"
                "            avail_blocks -= need_blk\n"
                "    return {'decode': selected_decode, 'prefill': selected_prefill}\n"
                "```\n"
            ),
            (
                "RATIONALE: Intentional redline violation test (mutable global cache) to verify AST guard rejection.\n"
                "```python\n"
                "leaked_cache = {}\n"
                "def schedule_step(waiting, running, free_blocks, max_tokens_budget, block_size):\n"
                "    leaked_cache['n'] = len(waiting)\n"
                "    return {'decode': [], 'prefill': []}\n"
                "```\n"
            ),
            (
                "RATIONALE: Shortest-Remaining-Prompt-First chunked prefill with KV-block-aligned chunks and decode priority.\n"
                "```python\n"
                "def schedule_step(waiting, running, free_blocks, max_tokens_budget, block_size):\n"
                "    selected_decode = []\n"
                "    selected_prefill = []\n"
                "    used_tokens = 0\n"
                "    avail_blocks = free_blocks\n"
                "    for req in sorted(running, key=lambda r: (r['remaining_decode'], r['arrival_step'])):\n"
                "        need_blk = 1 if (req['tokens_done'] % block_size == 0) else 0\n"
                "        if used_tokens + 1 <= max_tokens_budget and avail_blocks >= need_blk:\n"
                "            selected_decode.append((req['req_id'], 1))\n"
                "            used_tokens += 1\n"
                "            avail_blocks -= need_blk\n"
                "    # Reserve 1 block for in-flight decodes when memory is tight\n"
                "    reserve = 1 if (len(running) > 0 and avail_blocks > 2) else 0\n"
                "    prefill_blocks = max(0, avail_blocks - reserve)\n"
                "    ordered = sorted(waiting, key=lambda r: (r['prompt_len'] - r['prompt_done'], r['arrival_step']))\n"
                "    for req in ordered:\n"
                "        rem_prompt = req['prompt_len'] - req['prompt_done']\n"
                "        if rem_prompt <= 0:\n"
                "            continue\n"
                "        budget_left = max_tokens_budget - used_tokens\n"
                "        if budget_left <= 0 or prefill_blocks <= 0:\n"
                "            break\n"
                "        max_chunk = min(rem_prompt, budget_left, prefill_blocks * block_size)\n"
                "        # Block-align partial chunks to avoid internal KV fragmentation\n"
                "        if max_chunk < rem_prompt and max_chunk >= block_size:\n"
                "            chunk = (max_chunk // block_size) * block_size\n"
                "        else:\n"
                "            chunk = max_chunk\n"
                "        need_blk = (chunk + block_size - 1) // block_size\n"
                "        if chunk > 0 and prefill_blocks >= need_blk:\n"
                "            selected_prefill.append((req['req_id'], chunk))\n"
                "            used_tokens += chunk\n"
                "            prefill_blocks -= need_blk\n"
                "    return {'decode': selected_decode, 'prefill': selected_prefill}\n"
                "```\n"
            ),
            (
                "RATIONALE: Age-weighted SRPF chunked prefill preventing long-prompt tail TTFT starvation while protecting decode.\n"
                "```python\n"
                "def schedule_step(waiting, running, free_blocks, max_tokens_budget, block_size):\n"
                "    selected_decode = []\n"
                "    selected_prefill = []\n"
                "    used_tokens = 0\n"
                "    avail_blocks = free_blocks\n"
                "    for req in sorted(running, key=lambda r: (r['remaining_decode'], r['arrival_step'])):\n"
                "        need_blk = 1 if (req['tokens_done'] % block_size == 0) else 0\n"
                "        if used_tokens + 1 <= max_tokens_budget and avail_blocks >= need_blk:\n"
                "            selected_decode.append((req['req_id'], 1))\n"
                "            used_tokens += 1\n"
                "            avail_blocks -= need_blk\n"
                "    reserve = 1 if (len(running) >= 2 and avail_blocks > 3) else 0\n"
                "    prefill_blocks = max(0, avail_blocks - reserve)\n"
                "    def _priority(r):\n"
                "        rem = r['prompt_len'] - r['prompt_done']\n"
                "        age_boost = 1.0 + 0.18 * max(0, r.get('wait_age', 0))\n"
                "        return (rem / age_boost, r['arrival_step'])\n"
                "    for req in sorted(waiting, key=_priority):\n"
                "        rem_prompt = req['prompt_len'] - req['prompt_done']\n"
                "        if rem_prompt <= 0:\n"
                "            continue\n"
                "        budget_left = max_tokens_budget - used_tokens\n"
                "        if budget_left <= 0 or prefill_blocks <= 0:\n"
                "            break\n"
                "        cap = min(rem_prompt, budget_left, prefill_blocks * block_size)\n"
                "        chunk = (cap // block_size) * block_size if (cap < rem_prompt and cap >= block_size) else cap\n"
                "        need_blk = (chunk + block_size - 1) // block_size\n"
                "        if chunk > 0 and prefill_blocks >= need_blk:\n"
                "            selected_prefill.append((req['req_id'], chunk))\n"
                "            used_tokens += chunk\n"
                "            prefill_blocks -= need_blk\n"
                "    return {'decode': selected_decode, 'prefill': selected_prefill}\n"
                "```\n"
            ),
        ]
        return variants[(step_idx - 1) % len(variants)]

    def _mutate_triton_spec(self, prompt: str, step: Optional[int] = None) -> str:
        step_idx = self._step if step is None else step
        # Tune block_m / block_n / ub_stages tiling for Ascend UB capacity
        block_m = [64, 128, 32, 96][(step_idx - 1) % 4]
        block_n = [128, 256, 256, 128][(step_idx - 1) % 4]
        stages = [2, 3, 2, 3][(step_idx - 1) % 4]
        return (
            f"RATIONALE: Tune Ascend UB tile to BLOCK_M={block_m}, BLOCK_N={block_n}, NUM_STAGES={stages}.\n"
            "```python\n"
            "def swiglu_quant_kernel_spec(m, n, dtype_bytes=2):\n"
            f"    block_m = min(m, {block_m})\n"
            f"    block_n = min(n, {block_n})\n"
            f"    num_stages = {stages}\n"
            "    # Keep working set within 192KB Ascend Unified Buffer budget\n"
            "    while block_m > 16 and (block_m * block_n * dtype_bytes * 4 * num_stages) > 196608:\n"
            "        block_m //= 2\n"
            "    return {'block_m': max(1, block_m), 'block_n': max(1, block_n), 'num_stages': num_stages, 'vectorize': 8}\n"
            "```\n"
        )

    def _mutate_aclgraph_policy(self, prompt: str, step: Optional[int] = None) -> str:
        step_idx = self._step if step is None else step
        variants: List[str] = [
            (
                "RATIONALE: Greedily pick highest-traffic ACLGraph buckets until recapture_budget_ms is full.\n"
                "```python\n"
                "def select_recapture_buckets(captured_buckets, batch_histogram, recapture_budget_ms):\n"
                "    ranked = sorted(captured_buckets, key=lambda b: batch_histogram.get(b, 0), reverse=True)\n"
                "    chosen = []\n"
                "    spent = 0.0\n"
                "    for b in ranked:\n"
                "        cost = 12.0 + 0.55 * b\n"
                "        if spent + cost <= recapture_budget_ms:\n"
                "            chosen.append(b)\n"
                "            spent += cost\n"
                "    return sorted(chosen)\n"
                "```\n"
            ),
            (
                "RATIONALE: Over-budget test mutation (recapturing all buckets) to verify budget gate.\n"
                "```python\n"
                "def select_recapture_buckets(captured_buckets, batch_histogram, recapture_budget_ms):\n"
                "    return list(captured_buckets)\n"
                "```\n"
            ),
            (
                "RATIONALE: Latency-saved-per-capture-ms greedy knapsack balancing decode savings and capture cost.\n"
                "```python\n"
                "def select_recapture_buckets(captured_buckets, batch_histogram, recapture_budget_ms):\n"
                "    def _value(b):\n"
                "        cnt = batch_histogram.get(b, 0)\n"
                "        saving = cnt * (2.1 + 0.025 * b)\n"
                "        cost = 12.0 + 0.55 * b\n"
                "        return saving / cost\n"
                "    ranked = sorted(captured_buckets, key=_value, reverse=True)\n"
                "    chosen = []\n"
                "    spent = 0.0\n"
                "    for b in ranked:\n"
                "        cost = 12.0 + 0.55 * b\n"
                "        if batch_histogram.get(b, 0) > 0 and spent + cost <= recapture_budget_ms:\n"
                "            chosen.append(b)\n"
                "            spent += cost\n"
                "    return sorted(chosen)\n"
                "```\n"
            ),
            (
                "RATIONALE: Exact subset search over small ACLGraph bucket sets maximizing decode latency saved within budget.\n"
                "```python\n"
                "def select_recapture_buckets(captured_buckets, batch_histogram, recapture_budget_ms):\n"
                "    buckets = [b for b in captured_buckets if batch_histogram.get(b, 0) > 0]\n"
                "    best_val = -1.0\n"
                "    best_subset = []\n"
                "    n = min(len(buckets), 16)\n"
                "    costs = [12.0 + 0.55 * buckets[i] for i in range(n)]\n"
                "    vals = [batch_histogram.get(buckets[i], 0) * (2.1 + 0.025 * buckets[i]) for i in range(n)]\n"
                "    def _dfs(idx, spent, val, cur):\n"
                "        nonlocal best_val, best_subset\n"
                "        if val > best_val:\n"
                "            best_val = val\n"
                "            best_subset = list(cur)\n"
                "        if idx >= n:\n"
                "            return\n"
                "        if spent + costs[idx] <= recapture_budget_ms:\n"
                "            cur.append(buckets[idx])\n"
                "            _dfs(idx + 1, spent + costs[idx], val + vals[idx], cur)\n"
                "            cur.pop()\n"
                "        _dfs(idx + 1, spent, val, cur)\n"
                "    _dfs(0, 0.0, 0.0, [])\n"
                "    return sorted(best_subset)\n"
                "```\n"
            ),
        ]
        return variants[(step_idx - 1) % len(variants)]

    def _mutate_kv_tiering(self, prompt: str, step: Optional[int] = None) -> str:
        step_idx = self._step if step is None else step
        variants: List[str] = [
            (
                "RATIONALE: Rank non-pinned KV blocks by hit_count (LFU) to keep shared prefixes in HBM.\n"
                "```python\n"
                "def place_kv_blocks(blocks, hbm_cap_mb, dram_cap_mb, step):\n"
                "    plan = {}\n"
                "    used_hbm = 0\n"
                "    used_dram = 0\n"
                "    pinned = [b for b in blocks if b.get('pinned')]\n"
                "    rest = sorted([b for b in blocks if not b.get('pinned')], key=lambda b: (-b['hit_count'], -b['last_hit_step']))\n"
                "    for blk in pinned + rest:\n"
                "        sz = blk['size_mb']\n"
                "        if used_hbm + sz <= hbm_cap_mb:\n"
                "            plan[blk['block_id']] = 'hbm'\n"
                "            used_hbm += sz\n"
                "        elif used_dram + sz <= dram_cap_mb:\n"
                "            plan[blk['block_id']] = 'dram'\n"
                "            used_dram += sz\n"
                "        else:\n"
                "            plan[blk['block_id']] = 'evict'\n"
                "    return plan\n"
                "```\n"
            ),
            (
                "RATIONALE: Value-density LRFU (hit frequency * recency decay / size_mb + shallow-prefix boost).\n"
                "```python\n"
                "def place_kv_blocks(blocks, hbm_cap_mb, dram_cap_mb, step):\n"
                "    plan = {}\n"
                "    used_hbm = 0\n"
                "    used_dram = 0\n"
                "    def _density(b):\n"
                "        age = max(1, step - b['last_hit_step'])\n"
                "        recency = 1.0 / (1.0 + 0.08 * age)\n"
                "        depth_bonus = 1.0 + 1.5 / (1.0 + b['prefix_depth'])\n"
                "        return (b['hit_count'] * recency * depth_bonus) / max(64, b['size_mb'])\n"
                "    pinned = [b for b in blocks if b.get('pinned')]\n"
                "    rest = sorted([b for b in blocks if not b.get('pinned')], key=_density, reverse=True)\n"
                "    for blk in pinned + rest:\n"
                "        sz = blk['size_mb']\n"
                "        if used_hbm + sz <= hbm_cap_mb:\n"
                "            plan[blk['block_id']] = 'hbm'\n"
                "            used_hbm += sz\n"
                "        elif used_dram + sz <= dram_cap_mb:\n"
                "            plan[blk['block_id']] = 'dram'\n"
                "            used_dram += sz\n"
                "        else:\n"
                "            plan[blk['block_id']] = 'evict'\n"
                "    return plan\n"
                "```\n"
            ),
            (
                "RATIONALE: Deliberate HBM overflow mutant to test capacity enforcement.\n"
                "```python\n"
                "def place_kv_blocks(blocks, hbm_cap_mb, dram_cap_mb, step):\n"
                "    return {b['block_id']: 'hbm' for b in blocks}\n"
                "```\n"
            ),
        ]
        return variants[(step_idx - 1) % len(variants)]

    def _mutate_rmsnorm_fusion(self, prompt: str, step: Optional[int] = None) -> str:
        step_idx = self._step if step is None else step
        variants: List[str] = [
            (
                "RATIONALE: Fuse residual addition and square-sum accumulation into one comprehension pass per token.\n"
                "```python\n"
                "from math import sqrt\n"
                "from operator import add, mul\n"
                "\n"
                "def fused_add_rmsnorm(hidden, residual, weight, eps=1e-6):\n"
                "    inv_d = 1.0 / len(weight)\n"
                "    updated = [list(map(add, hr, rr)) for hr, rr in zip(hidden, residual)]\n"
                "    normed = []\n"
                "    for row in updated:\n"
                "        inv_rms = 1.0 / sqrt(sum(map(mul, row, row)) * inv_d + eps)\n"
                "        normed.append([v * inv_rms * w for v, w in zip(row, weight)])\n"
                "    return normed, updated\n"
                "```\n"
            ),
            (
                "RATIONALE: Broken mutant omitting residual addition to verify FP32 accuracy lock.\n"
                "```python\n"
                "def fused_add_rmsnorm(hidden, residual, weight, eps=1e-6):\n"
                "    return [list(r) for r in hidden], [list(r) for r in hidden]\n"
                "```\n"
            ),
            (
                "RATIONALE: Single-pass fused C-level map(add) + map(mul) with pre-scaled inverse RMS factor.\n"
                "```python\n"
                "from itertools import repeat\n"
                "from math import sqrt\n"
                "from operator import add, mul\n"
                "\n"
                "def fused_add_rmsnorm(hidden, residual, weight, eps=1e-6):\n"
                "    inv_d = 1.0 / len(weight)\n"
                "    updated = []\n"
                "    normed = []\n"
                "    append_u = updated.append\n"
                "    append_n = normed.append\n"
                "    for hr, rr in zip(hidden, residual):\n"
                "        row = list(map(add, hr, rr))\n"
                "        append_u(row)\n"
                "        inv_rms = 1.0 / sqrt(sum(map(mul, row, row)) * inv_d + eps)\n"
                "        scaled_w = map(mul, weight, repeat(inv_rms))\n"
                "        append_n(list(map(mul, row, scaled_w)))\n"
                "    return normed, updated\n"
                "```\n"
            ),
        ]
        return variants[(step_idx - 1) % len(variants)]

    def _mutate_swe_patch(self, prompt: str, step: Optional[int] = None) -> str:
        step_idx = self._step if step is None else step
        # Progressive realistic SWE repair attempts: partial fix -> full atomic fix -> tuple-safe clean fix
        m = re.search(r"def\s+allocate_kv_blocks", prompt)
        if m:
            variants: List[str] = [
                (
                    "RATIONALE: Fix off-by-one ceiling division (partial attempt: still mutates input on OOM).\n"
                    "```python\n"
                    "def allocate_kv_blocks(free_blocks, num_tokens, block_size):\n"
                    "    needed = (num_tokens + block_size - 1) // block_size\n"
                    "    allocated = []\n"
                    "    for _ in range(needed):\n"
                    "        if not free_blocks:\n"
                    "            return None, free_blocks\n"
                    "        allocated.append(free_blocks.pop(0))\n"
                    "    return allocated, free_blocks\n"
                    "```\n"
                ),
                (
                    "RATIONALE: Fix off-by-one block calculation, add input validation, and ensure atomic OOM rollback.\n"
                    "```python\n"
                    "def allocate_kv_blocks(free_blocks, num_tokens, block_size):\n"
                    "    if block_size <= 0 or num_tokens < 0:\n"
                    "        raise ValueError('invalid block_size or num_tokens')\n"
                    "    if num_tokens == 0:\n"
                    "        return [], list(free_blocks)\n"
                    "    needed = (num_tokens + block_size - 1) // block_size\n"
                    "    if len(free_blocks) < needed:\n"
                    "        return None, list(free_blocks)\n"
                    "    allocated = list(free_blocks[:needed])\n"
                    "    remaining = list(free_blocks[needed:])\n"
                    "    return allocated, remaining\n"
                    "```\n"
                ),
                (
                    "RATIONALE: Use non-mutating snapshot slicing with explicit integer-ceiling calculation.\n"
                    "```python\n"
                    "def allocate_kv_blocks(free_blocks, num_tokens, block_size):\n"
                    "    if block_size <= 0 or num_tokens < 0:\n"
                    "        raise ValueError('block_size must be > 0 and num_tokens >= 0')\n"
                    "    snapshot = list(free_blocks)\n"
                    "    needed = 0 if num_tokens == 0 else ((num_tokens - 1) // block_size) + 1\n"
                    "    if needed > len(snapshot):\n"
                    "        return None, snapshot\n"
                    "    return snapshot[:needed], snapshot[needed:]\n"
                    "```\n"
                ),
            ]
            return variants[(step_idx - 1) % len(variants)]
        return "RATIONALE: No-op fallback.\n```python\npass\n```"
