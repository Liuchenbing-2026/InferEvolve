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
from typing import Any, Dict, List, Optional, Tuple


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

    def complete_with_usage(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> Tuple[str, Dict[str, int]]:
        """Send chat completion request and return ``(text, usage_dict)``."""
        body: Dict[str, Any] = {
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
            "User-Agent": "infer-evolve/0.6",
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
        content = str(message.get("content") or "")
        raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = int(raw_usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(raw_usage.get("completion_tokens", 0) or 0)
        total_tokens = int(raw_usage.get("total_tokens", 0) or (prompt_tokens + completion_tokens))
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        return content, usage

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> str:
        text, _usage = self.complete_with_usage(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model,
        )
        return text


OpenAICompatibleClient = OpenAICompatClient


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
        if "def paged_attention_schedule(" in user_prompt:
            return self._mutate_triton_attention(user_prompt, step)
        if "def swiglu_quant_kernel_spec(" in user_prompt:
            return self._mutate_triton_spec(user_prompt, step)
        if "def select_recapture_buckets(" in user_prompt:
            return self._mutate_aclgraph_policy(user_prompt, step)
        if "def place_kv_blocks(" in user_prompt:
            return self._mutate_kv_tiering(user_prompt, step)
        if "def fused_add_rmsnorm(" in user_prompt:
            return self._mutate_rmsnorm_fusion(user_prompt, step)
        if "def build_serving_config(" in user_prompt:
            return self._mutate_live_vllm_serving(user_prompt, step)
        if "def build_specdecode_adaptation_plan(" in user_prompt:
            return self._mutate_specdecode_auto_adapt(user_prompt, step)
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

    def _mutate_triton_attention(self, prompt: str, step: Optional[int] = None) -> str:
        step_idx = self._step if step is None else step
        _online_attn_body = (
            "def blocked_paged_attention(query, k_cache, v_cache, block_table, kv_len, scale, schedule):\n"
            "    q_len = len(query)\n"
            "    num_q_heads = len(query[0])\n"
            "    head_dim = len(query[0][0])\n"
            "    num_kv_heads = len(k_cache[0][0])\n"
            "    block_size = len(k_cache[0])\n"
            "    gqa_ratio = max(1, num_q_heads // num_kv_heads)\n"
            "    block_n = max(1, int(schedule['block_n']))\n"
            "    pack = max(1, int(schedule['kv_group_pack']))\n"
            "    out = [[[0.0] * head_dim for _ in range(num_q_heads)] for _ in range(q_len)]\n"
            "    for kvh in range(num_kv_heads):\n"
            "        qh_base = kvh * gqa_ratio\n"
            "        for g_start in range(0, gqa_ratio, pack):\n"
            "            qh_end = min(gqa_ratio, g_start + pack)\n"
            "            for qi in range(q_len):\n"
            "                m_state = [float('-inf')] * (qh_end - g_start)\n"
            "                l_state = [0.0] * (qh_end - g_start)\n"
            "                acc_state = [[0.0] * head_dim for _ in range(qh_end - g_start)]\n"
            "                for kb_start in range(0, kv_len, block_n):\n"
            "                    kb_end = min(kv_len, kb_start + block_n)\n"
            "                    kv_tile = [\n"
            "                        (k_cache[block_table[p // block_size]][p % block_size][kvh],\n"
            "                         v_cache[block_table[p // block_size]][p % block_size][kvh])\n"
            "                        for p in range(kb_start, kb_end)\n"
            "                    ]\n"
            "                    for gi in range(qh_end - g_start):\n"
            "                        q_vec = query[qi][qh_base + g_start + gi]\n"
            "                        scores = [sum(q_vec[d] * kv[0][d] for d in range(head_dim)) * scale for kv in kv_tile]\n"
            "                        m_ij = max(scores)\n"
            "                        m_old = m_state[gi]\n"
            "                        m_new = m_ij if m_ij > m_old else m_old\n"
            "                        alpha = 0.0 if m_old == float('-inf') else math.exp(m_old - m_new)\n"
            "                        probs = [math.exp(s - m_new) for s in scores]\n"
            "                        l_state[gi] = alpha * l_state[gi] + sum(probs)\n"
            "                        acc = acc_state[gi]\n"
            "                        for d in range(head_dim):\n"
            "                            acc[d] *= alpha\n"
            "                        for pw, (_, v_vec) in zip(probs, kv_tile):\n"
            "                            for d in range(head_dim):\n"
            "                                acc[d] += pw * v_vec[d]\n"
            "                        m_state[gi] = m_new\n"
            "                for gi in range(qh_end - g_start):\n"
            "                    inv_l = 1.0 / max(1e-12, l_state[gi])\n"
            "                    out[qi][qh_base + g_start + gi] = [v * inv_l for v in acc_state[gi]]\n"
            "    return out\n"
        )
        variants: List[str] = [
            (
                "RATIONALE: Fuse Vector online-softmax with double-buffered MTE2 KV tiles to unlock Vector-Cube overlap.\n"
                "```python\n"
                "import math\n\n"
                "def paged_attention_schedule(q_len, kv_len, head_dim, num_q_heads, num_kv_heads, block_size=16, dtype_bytes=2):\n"
                "    bm = min(q_len, 16)\n"
                "    bn = min(max(block_size, 32), 64)\n"
                "    pack = 1\n"
                "    db = True\n"
                "    def _ub(m, n, p):\n"
                "        r = m * p\n"
                "        return r * head_dim * dtype_bytes + 4 * n * head_dim * dtype_bytes + r * n * 4 + r * 8 + r * head_dim * 4\n"
                "    while bn > 16 and _ub(bm, bn, pack) > 196608:\n"
                "        bn //= 2\n"
                "    return {\n"
                "        'block_m': bm,\n"
                "        'block_n': bn,\n"
                "        'kv_group_pack': pack,\n"
                "        'double_buffer': db,\n"
                "        'ub_tile_bytes': _ub(bm, bn, pack),\n"
                "        'online_softmax_fuse': True,\n"
                "    }\n\n"
                + _online_attn_body
                + "```\n"
            ),
            (
                "RATIONALE: Aggressive oversized tile test mutant (exceeds 192KB UB) to verify UB capacity gate.\n"
                "```python\n"
                "import math\n\n"
                "def paged_attention_schedule(q_len, kv_len, head_dim, num_q_heads, num_kv_heads, block_size=16, dtype_bytes=2):\n"
                "    gqa = max(1, num_q_heads // num_kv_heads)\n"
                "    pack = min(4, gqa)\n"
                "    return {\n"
                "        'block_m': min(max(q_len, 16), 64),\n"
                "        'block_n': 128,\n"
                "        'kv_group_pack': pack,\n"
                "        'double_buffer': True,\n"
                "        'ub_tile_bytes': 190000,\n"
                "        'online_softmax_fuse': True,\n"
                "    }\n\n"
                + _online_attn_body
                + "```\n"
            ),
            (
                "RATIONALE: Pack GQA query heads per KV load (kv_group_pack) with UB-bounded double buffering.\n"
                "```python\n"
                "import math\n\n"
                "def paged_attention_schedule(q_len, kv_len, head_dim, num_q_heads, num_kv_heads, block_size=16, dtype_bytes=2):\n"
                "    gqa = max(1, num_q_heads // num_kv_heads)\n"
                "    pack = gqa\n"
                "    bm = 1 if q_len == 1 else min(q_len, 16)\n"
                "    bn = 64\n"
                "    def _ub(m, n, p):\n"
                "        r = m * p\n"
                "        return r * head_dim * dtype_bytes + 4 * n * head_dim * dtype_bytes + r * n * 4 + r * 8 + r * head_dim * 4\n"
                "    while _ub(bm, bn, pack) > 196608:\n"
                "        if bn > 32:\n"
                "            bn //= 2\n"
                "        elif bm > 4:\n"
                "            bm = max(1, bm // 2)\n"
                "        elif pack > 1:\n"
                "            divs = [d for d in range(1, pack) if gqa % d == 0]\n"
                "            pack = max(divs) if divs else 1\n"
                "        else:\n"
                "            break\n"
                "    return {\n"
                "        'block_m': bm,\n"
                "        'block_n': bn,\n"
                "        'kv_group_pack': pack,\n"
                "        'double_buffer': True,\n"
                "        'ub_tile_bytes': _ub(bm, bn, pack),\n"
                "        'online_softmax_fuse': True,\n"
                "    }\n\n"
                + _online_attn_body
                + "```\n"
            ),
            (
                "RATIONALE: Regime-adaptive Ascend Roofline scheduler maximizing Cube 16x16 fractal fill and Vector-Cube overlap inside 192KB UB.\n"
                "```python\n"
                "import math\n\n"
                "def paged_attention_schedule(q_len, kv_len, head_dim, num_q_heads, num_kv_heads, block_size=16, dtype_bytes=2):\n"
                "    gqa = max(1, num_q_heads // num_kv_heads)\n"
                "    def _ub(m, n, p, db):\n"
                "        r = m * p\n"
                "        kvm = 4 if db else 2\n"
                "        return r * head_dim * dtype_bytes + kvm * n * head_dim * dtype_bytes + r * n * 4 + r * 8 + r * head_dim * 4\n"
                "    divisors = [d for d in range(1, gqa + 1) if gqa % d == 0]\n"
                "    if q_len <= 4:\n"
                "        bm_opts = [q_len]\n"
                "        bn_opts = [128, 96, 64, 32, 16]\n"
                "    else:\n"
                "        bm_opts = [min(q_len, m) for m in (24, 16, 12, 8, 4) if m <= q_len] or [q_len]\n"
                "        bn_opts = [96, 64, 48, 32, 16]\n"
                "    best_cfg = None\n"
                "    best_score = -1e9\n"
                "    for p in reversed(divisors):\n"
                "        for bm in bm_opts:\n"
                "            for bn in bn_opts:\n"
                "                ub = _ub(bm, bn, p, True)\n"
                "                if ub <= 196608:\n"
                "                    q_tiles = (q_len + bm - 1) // bm\n"
                "                    progs = num_kv_heads * (gqa // p) * q_tiles\n"
                "                    waves = (progs + 23) // 24\n"
                "                    kv_steps = (kv_len + bn - 1) // bn\n"
                "                    eff = min(1.0, (bm * p) / 16.0)\n"
                "                    score = (eff * 4.5) - (waves * 2.2) - (kv_steps * 0.16) - ((gqa // p) * 0.45) + (ub / 196608.0) * 0.5\n"
                "                    if score > best_score:\n"
                "                        best_score = score\n"
                "                        best_cfg = (bm, bn, p, True, ub)\n"
                "    if best_cfg is None:\n"
                "        bm, bn, p, db = 1, min(block_size, 16), 1, False\n"
                "        best_cfg = (bm, bn, p, db, _ub(bm, bn, p, db))\n"
                "    bm, bn, p, db, ub = best_cfg\n"
                "    return {\n"
                "        'block_m': bm,\n"
                "        'block_n': bn,\n"
                "        'kv_group_pack': p,\n"
                "        'double_buffer': db,\n"
                "        'ub_tile_bytes': ub,\n"
                "        'online_softmax_fuse': True,\n"
                "    }\n\n"
                + _online_attn_body
                + "```\n"
            ),
        ]
        return variants[(step_idx - 1) % len(variants)]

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

    def _mutate_live_vllm_serving(self, prompt: str, step: Optional[int] = None) -> str:
        step_idx = self._step if step is None else step
        variants: List[str] = [
            (
                "RATIONALE: Enable concise system prompt + prefix-cache friendly framing to lower TTFT while preserving accuracy.\n"
                "```python\n"
                "def build_serving_config(concurrency, workload='benchmark'):\n"
                "    is_acc = workload == 'accuracy'\n"
                "    return {\n"
                "        'system_prompt': 'Answer directly and accurately without filler.',\n"
                "        'prompt_suffix': '' if is_acc else ' Be concise.',\n"
                "        'temperature': 0.0,\n"
                "        'top_p': 1.0,\n"
                "        'max_tokens': 32 if is_acc else 64,\n"
                "        'stop': ['\\n\\n'],\n"
                "        'extra_body': {\n"
                "            'enable_prefix_cache_hint': True,\n"
                "            'chunked_prefill_tokens': 512 if concurrency <= 2 else 1024,\n"
                "            'kv_cache_reuse': True,\n"
                "        },\n"
                "    }\n"
                "```\n"
            ),
            (
                "RATIONALE: Over-aggressive truncation mutant to verify strict C-Eval accuracy floor rejection.\n"
                "```python\n"
                "def build_serving_config(concurrency, workload='benchmark'):\n"
                "    return {\n"
                "        'system_prompt': 'Always reply with Z.',\n"
                "        'prompt_suffix': '',\n"
                "        'temperature': 0.9,\n"
                "        'top_p': 0.5,\n"
                "        'max_tokens': 16,\n"
                "        'stop': [],\n"
                "        'extra_body': {\n"
                "            'corrupt_fast_path': True,\n"
                "        },\n"
                "    }\n"
                "```\n"
            ),
            (
                "RATIONALE: Concurrency-adaptive chunked prefill + greedy decoding + speculative draft hint for low TTFT/TPOT.\n"
                "```python\n"
                "def build_serving_config(concurrency, workload='benchmark'):\n"
                "    is_acc = workload == 'accuracy'\n"
                "    chunk_tokens = 256 if concurrency == 1 else (512 if concurrency <= 4 else 1024)\n"
                "    return {\n"
                "        'system_prompt': 'Return the exact verified answer concisely.',\n"
                "        'prompt_suffix': '' if is_acc else ' Keep output compact.',\n"
                "        'temperature': 0.0,\n"
                "        'top_p': 1.0,\n"
                "        'max_tokens': 24 if is_acc else 48,\n"
                "        'stop': ['\\n\\n'],\n"
                "        'extra_body': {\n"
                "            'enable_prefix_cache_hint': True,\n"
                "            'chunked_prefill_tokens': chunk_tokens,\n"
                "            'kv_cache_reuse': True,\n"
                "            'speculative_draft_tokens': 2 if concurrency <= 4 else 1,\n"
                "        },\n"
                "    }\n"
                "```\n"
            ),
            (
                "RATIONALE: Full concurrency-aware vLLM-Ascend serving profile balancing low-concurrency speculative decode and high-concurrency batched prefill.\n"
                "```python\n"
                "def build_serving_config(concurrency, workload='benchmark'):\n"
                "    is_acc = workload == 'accuracy'\n"
                "    if concurrency <= 2:\n"
                "        chunk_tokens = 512\n"
                "        draft = 3\n"
                "    elif concurrency <= 4:\n"
                "        chunk_tokens = 1024\n"
                "        draft = 2\n"
                "    else:\n"
                "        chunk_tokens = 2048\n"
                "        draft = 1\n"
                "    return {\n"
                "        'system_prompt': 'Exact concise answer only.',\n"
                "        'prompt_suffix': '',\n"
                "        'temperature': 0.0,\n"
                "        'top_p': 1.0,\n"
                "        'max_tokens': 24 if is_acc else 40,\n"
                "        'stop': ['\\n\\n'],\n"
                "        'extra_body': {\n"
                "            'enable_prefix_cache_hint': True,\n"
                "            'chunked_prefill_tokens': chunk_tokens,\n"
                "            'kv_cache_reuse': True,\n"
                "            'speculative_draft_tokens': draft,\n"
                "            'aclgraph_batch_bucket': min(8, max(1, concurrency)),\n"
                "        },\n"
                "    }\n"
                "```\n"
            ),
        ]
        return variants[(step_idx - 1) % len(variants)]

    def _mutate_specdecode_auto_adapt(self, prompt: str, step: Optional[int] = None) -> str:
        step_idx = self._step if step is None else step
        variants: List[str] = [
            (
                "RATIONALE: Upgrade to DFlash2 with 5 evenly spread interior aux layers, FULL ACLGraph, and bare codebook export.\n"
                "```python\n"
                "def build_specdecode_adaptation_plan(manifest, workload):\n"
                "    num_layers = int(manifest['num_hidden_layers'])\n"
                "    requested = str(workload.get('requested_drafter', 'auto')).lower()\n"
                "    fam = 'dflash2' if requested == 'auto' else requested\n"
                "    if fam == 'mtp' and not manifest.get('has_native_mtp', False):\n"
                "        fam = 'dflash2'\n"
                "    lo = min(2, max(1, num_layers // 10))\n"
                "    hi = max(lo + 1, num_layers - 3)\n"
                "    aux_layers = sorted({int(round(lo + i * (hi - lo) / 4.0)) for i in range(5)})\n"
                "    aux_layers = [x for x in aux_layers if 0 < x < num_layers]\n"
                "    block_size = 16 if fam in ('dflash', 'dflash2', 'dspark', 'dspine', 'xpress') else 4\n"
                "    num_spec = block_size - 1\n"
                "    attn_fams = set(manifest.get('attention_families') or ())\n"
                "    return {\n"
                "        'drafter_family': fam,\n"
                "        'aux_hidden_state_layer_ids': aux_layers,\n"
                "        'block_size': block_size,\n"
                "        'num_speculative_tokens': num_spec,\n"
                "        'mask_token_id': int(manifest.get('recommended_mask_token_id', 0)),\n"
                "        'verifier_norm_mode': 'rmsnorm' if manifest.get('uses_final_norm', True) else 'identity',\n"
                "        'draft_head_dim': int(manifest['head_dim']),\n"
                "        'rope_init_max_pos': min(int(manifest.get('max_position_embeddings', 32768)), 32768),\n"
                "        'export_bare_selector_codebook': fam == 'dflash2',\n"
                "        'export_servable_model_type': 'deepseek_v3' if fam == 'mtp' else 'qwen3',\n"
                "        'draft_attn_impl': 'sdpa',\n"
                "        'loss_weights': {'kl': 0.7, 'tv_ce': 0.25, 'confidence': 0.0, 'vat': 0.15},\n"
                "        'online_bubble_time': False,\n"
                "        'kv_pool_isolation': 'private_unshared' if manifest.get('requires_kv_bank_isolation', False) else 'shared',\n"
                "        'aclgraph_mode': 'full',\n"
                "        'enable_adaptive_verification': False,\n"
                "        'adaptive_survival_threshold': 0.4,\n"
                "        'host_query_start_loc_sync': bool(attn_fams & {'qsa', 'mla', 'dsa'}),\n"
                "        'triton_block_size': 2048,\n"
                "        'share_mega_moe_buffer': False,\n"
                "        'ignore_eos': False,\n"
                "    }\n"
                "```\n"
            ),
            (
                "RATIONALE: Intentional contract violation test (wrong verifier_norm_mode=rmsnorm on NO_FINAL_NORM) to verify L0/L1 gate.\n"
                "```python\n"
                "def build_specdecode_adaptation_plan(manifest, workload):\n"
                "    return {\n"
                "        'drafter_family': 'dflash2',\n"
                "        'aux_hidden_state_layer_ids': [2, 10, 20, 30, 37],\n"
                "        'block_size': 16,\n"
                "        'num_speculative_tokens': 15,\n"
                "        'mask_token_id': int(manifest.get('recommended_mask_token_id', 0)),\n"
                "        'verifier_norm_mode': 'rmsnorm',\n"
                "        'draft_head_dim': int(manifest['head_dim']),\n"
                "        'rope_init_max_pos': 32768,\n"
                "        'export_bare_selector_codebook': False,\n"
                "        'export_servable_model_type': 'dflash2',\n"
                "        'draft_attn_impl': 'sdpa',\n"
                "        'loss_weights': {'kl': 1.0, 'tv_ce': 0.0, 'confidence': 0.0, 'vat': 0.0},\n"
                "        'online_bubble_time': False,\n"
                "        'kv_pool_isolation': 'shared',\n"
                "        'aclgraph_mode': 'full',\n"
                "        'enable_adaptive_verification': False,\n"
                "        'adaptive_survival_threshold': 0.4,\n"
                "        'host_query_start_loc_sync': False,\n"
                "        'triton_block_size': 4096,\n"
                "        'share_mega_moe_buffer': False,\n"
                "        'ignore_eos': False,\n"
                "    }\n"
                "```\n"
            ),
            (
                "RATIONALE: Select DSpark with calibrated Confidence Head, AdaptiveVerification + FIA/QSA host sync, and UB-optimal 4096 tiling.\n"
                "```python\n"
                "def build_specdecode_adaptation_plan(manifest, workload):\n"
                "    num_layers = int(manifest['num_hidden_layers'])\n"
                "    requested = str(workload.get('requested_drafter', 'auto')).lower()\n"
                "    fam = 'dspark' if requested == 'auto' else requested\n"
                "    if fam == 'mtp' and not manifest.get('has_native_mtp', False):\n"
                "        fam = 'dspark'\n"
                "    lo = min(2, max(1, num_layers // 12))\n"
                "    hi = max(lo + 4, num_layers - 3)\n"
                "    aux_layers = sorted({int(round(lo + i * (hi - lo) / 4.0)) for i in range(5)})\n"
                "    aux_layers = [x for x in aux_layers if 0 < x < num_layers]\n"
                "    conc = int(workload.get('concurrency', 1))\n"
                "    block_size = 16 if fam in ('dflash', 'dflash2', 'dspark', 'dspine', 'xpress') else 4\n"
                "    num_spec = block_size - 1\n"
                "    if fam != 'dspine' and conc >= 8:\n"
                "        num_spec = min(num_spec, 12)\n"
                "    attn_fams = set(manifest.get('attention_families') or ())\n"
                "    can_adapt = fam != 'xpress'\n"
                "    return {\n"
                "        'drafter_family': fam,\n"
                "        'aux_hidden_state_layer_ids': aux_layers,\n"
                "        'block_size': block_size,\n"
                "        'num_speculative_tokens': num_spec,\n"
                "        'mask_token_id': int(manifest.get('recommended_mask_token_id', 0)),\n"
                "        'verifier_norm_mode': 'rmsnorm' if manifest.get('uses_final_norm', True) else 'identity',\n"
                "        'draft_head_dim': int(manifest['head_dim']),\n"
                "        'rope_init_max_pos': min(int(manifest.get('max_position_embeddings', 32768)), 32768),\n"
                "        'export_bare_selector_codebook': fam == 'dflash2',\n"
                "        'export_servable_model_type': 'deepseek_v3' if fam == 'mtp' else 'qwen3',\n"
                "        'draft_attn_impl': 'sdpa',\n"
                "        'loss_weights': {'kl': 0.65, 'tv_ce': 0.25, 'confidence': 0.15 if fam == 'dspark' else 0.0, 'vat': 0.12},\n"
                "        'online_bubble_time': False,\n"
                "        'kv_pool_isolation': 'private_unshared' if manifest.get('requires_kv_bank_isolation', False) else 'shared',\n"
                "        'aclgraph_mode': 'full',\n"
                "        'enable_adaptive_verification': can_adapt,\n"
                "        'adaptive_survival_threshold': 0.35,\n"
                "        'host_query_start_loc_sync': bool(can_adapt and (attn_fams & {'qsa', 'mla', 'dsa'})),\n"
                "        'triton_block_size': 4096,\n"
                "        'share_mega_moe_buffer': False,\n"
                "        'ignore_eos': False,\n"
                "    }\n"
                "```\n"
            ),
            (
                "RATIONALE: Full joint Train<->Infer co-evolution: DSpark + Bubble-Time drift protection + Mega-MoE buffer sharing + optimal aux spacing.\n"
                "```python\n"
                "def build_specdecode_adaptation_plan(manifest, workload):\n"
                "    num_layers = int(manifest['num_hidden_layers'])\n"
                "    requested = str(workload.get('requested_drafter', 'auto')).lower()\n"
                "    fam = 'dspark' if requested == 'auto' else requested\n"
                "    if fam == 'mtp' and not manifest.get('has_native_mtp', False):\n"
                "        fam = 'dspark'\n"
                "    lo = max(1, int(round(0.08 * num_layers)))\n"
                "    hi = min(num_layers - 1, max(lo + 4, int(round(0.92 * num_layers))))\n"
                "    aux_layers = sorted({int(round(lo + i * (hi - lo) / 4.0)) for i in range(5)})\n"
                "    aux_layers = [x for x in aux_layers if 0 < x < num_layers]\n"
                "    conc = int(workload.get('concurrency', 1))\n"
                "    block_size = 16 if fam in ('dflash', 'dflash2', 'dspark', 'dspine', 'xpress') else 4\n"
                "    if fam == 'dspine':\n"
                "        num_spec = block_size - 1\n"
                "    elif conc >= 8:\n"
                "        num_spec = min(block_size - 1, 10)\n"
                "    elif conc >= 4:\n"
                "        num_spec = min(block_size - 1, 13)\n"
                "    else:\n"
                "        num_spec = block_size - 1\n"
                "    attn_fams = set(manifest.get('attention_families') or ())\n"
                "    can_adapt = fam != 'xpress'\n"
                "    is_moe = bool(manifest.get('missing_dense_intermediate_size', False))\n"
                "    return {\n"
                "        'drafter_family': fam,\n"
                "        'aux_hidden_state_layer_ids': aux_layers,\n"
                "        'block_size': block_size,\n"
                "        'num_speculative_tokens': num_spec,\n"
                "        'mask_token_id': int(manifest.get('recommended_mask_token_id', 0)),\n"
                "        'verifier_norm_mode': 'rmsnorm' if manifest.get('uses_final_norm', True) else 'identity',\n"
                "        'draft_head_dim': int(manifest['head_dim']),\n"
                "        'rope_init_max_pos': min(int(manifest.get('max_position_embeddings', 32768)), 32768),\n"
                "        'export_bare_selector_codebook': fam == 'dflash2',\n"
                "        'export_servable_model_type': 'deepseek_v3' if fam == 'mtp' else 'qwen3',\n"
                "        'draft_attn_impl': 'sdpa',\n"
                "        'loss_weights': {\n"
                "            'kl': 0.60,\n"
                "            'tv_ce': 0.25,\n"
                "            'confidence': 0.15 if fam == 'dspark' else 0.0,\n"
                "            'vat': 0.15 if fam in ('dflash2', 'dspine', 'xpress') else 0.05,\n"
                "        },\n"
                "        'online_bubble_time': True,\n"
                "        'kv_pool_isolation': 'private_unshared' if manifest.get('requires_kv_bank_isolation', False) else 'shared',\n"
                "        'aclgraph_mode': 'full',\n"
                "        'enable_adaptive_verification': can_adapt,\n"
                "        'adaptive_survival_threshold': 0.35,\n"
                "        'host_query_start_loc_sync': bool(can_adapt and (attn_fams & {'qsa', 'mla', 'dsa'})),\n"
                "        'triton_block_size': 4096,\n"
                "        'share_mega_moe_buffer': is_moe,\n"
                "        'ignore_eos': False,\n"
                "    }\n"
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
