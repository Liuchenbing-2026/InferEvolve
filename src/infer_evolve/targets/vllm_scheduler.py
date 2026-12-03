# SPDX-License-Identifier: Apache-2.0
"""Chunked-prefill & KV-cache batch scheduler target for vLLM / vLLM-Ascend / SGLang RSI."""

from __future__ import annotations

from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend
from infer_evolve.targets.base import RESULT_MARKER, EvolutionTarget, parse_result_marker, register_target

_SEED_SCHEDULER = '''\
def schedule_step(waiting, running, free_blocks, max_tokens_budget, block_size):
    """Baseline FCFS scheduler: admits waiting prefills before running decodes.

    Args:
        waiting: list of dicts with keys
            {'req_id', 'prompt_len', 'prompt_done', 'arrival_step', 'wait_age'}
        running: list of dicts with keys
            {'req_id', 'tokens_done', 'remaining_decode', 'arrival_step'}
        free_blocks: int, currently available physical KV cache blocks
        max_tokens_budget: int, maximum total scheduled tokens in this step
        block_size: int, tokens stored per KV block

    Returns:
        {'decode': [(req_id, 1), ...], 'prefill': [(req_id, chunk_tokens), ...]}
    """
    selected_prefill = []
    selected_decode = []
    used_tokens = 0
    avail_blocks = free_blocks

    # Naive baseline: FCFS prefills first up to 92% of budget, leaving thin decode headroom
    prefill_budget = max(block_size, int(max_tokens_budget * 0.92))
    prefill_block_cap = max(0, avail_blocks - min(len(running), 4))
    for req in waiting:
        rem = req['prompt_len'] - req['prompt_done']
        if rem <= 0:
            continue
        cap = min(rem, prefill_budget - used_tokens, prefill_block_cap * block_size)
        need_blk = (cap + block_size - 1) // block_size
        if cap > 0 and prefill_block_cap >= need_blk:
            selected_prefill.append((req['req_id'], cap))
            used_tokens += cap
            avail_blocks -= need_blk
            prefill_block_cap -= need_blk

    for req in running:
        need_blk = 1 if (req['tokens_done'] % block_size == 0) else 0
        if used_tokens + 1 <= max_tokens_budget and avail_blocks >= need_blk:
            selected_decode.append((req['req_id'], 1))
            used_tokens += 1
            avail_blocks -= need_blk

    return {'decode': selected_decode, 'prefill': selected_prefill}
'''

_HARNESS_CODE = f'''\
import json
import math
import random
import time

from candidate import schedule_step

MARKER = {RESULT_MARKER!r}


def _gen_workload(seed, num_reqs, bursty=False):
    rng = random.Random(seed)
    reqs = []
    t = 0
    for i in range(num_reqs):
        if bursty and i % 6 == 0:
            t += rng.randint(0, 1)
            plen = rng.choice([64, 96, 512, 768])
        else:
            t += rng.randint(0, 2)
            plen = rng.choice([32, 64, 128, 256, 384])
        dlen = rng.randint(8, 36)
        reqs.append({{
            "req_id": f"r{{i}}",
            "arrival_step": t,
            "prompt_len": plen,
            "decode_len": dlen,
        }})
    return reqs


def _simulate(fn, workload, total_blocks=96, max_tokens_budget=256, block_size=16, max_steps=600):
    pending = sorted(workload, key=lambda r: (r["arrival_step"], r["req_id"]))
    waiting = []
    running = []
    free_blocks = total_blocks
    used_blocks_by_req = {{}}
    ttft_list = []
    decode_stalls = 0
    total_decode_checks = 0
    completed = 0
    step = 0
    idx = 0

    while (idx < len(pending) or waiting or running) and step < max_steps:
        while idx < len(pending) and pending[idx]["arrival_step"] <= step:
            r = pending[idx]
            waiting.append({{
                "req_id": r["req_id"],
                "arrival_step": r["arrival_step"],
                "prompt_len": r["prompt_len"],
                "prompt_done": 0,
                "decode_len": r["decode_len"],
                "wait_age": 0,
            }})
            used_blocks_by_req[r["req_id"]] = 0
            idx += 1

        for w in waiting:
            w["wait_age"] = step - w["arrival_step"]

        w_view = [dict(w) for w in waiting]
        r_view = [dict(r) for r in running]
        decision = fn(w_view, r_view, free_blocks, max_tokens_budget, block_size)
        if not isinstance(decision, dict):
            return None, "schedule_step must return a dict"

        dec_list = decision.get("decode", [])
        pre_list = decision.get("prefill", [])
        if not isinstance(dec_list, list) or not isinstance(pre_list, list):
            return None, "decode and prefill must be lists"

        seen_ids = set()
        step_tokens = 0
        running_map = {{r["req_id"]: r for r in running}}
        waiting_map = {{w["req_id"]: w for w in waiting}}

        scheduled_decode_ids = set()
        for item in dec_list:
            if not (isinstance(item, (list, tuple)) and len(item) == 2):
                return None, "decode entry must be (req_id, 1)"
            rid, toks = item
            if rid not in running_map or rid in seen_ids or toks != 1:
                return None, f"invalid decode entry {{item!r}}"
            seen_ids.add(rid)
            scheduled_decode_ids.add(rid)
            step_tokens += 1
            r = running_map[rid]
            need_blk = 1 if (r["tokens_done"] % block_size == 0) else 0
            if free_blocks < need_blk:
                return None, "KV block over-allocation during decode"
            free_blocks -= need_blk
            used_blocks_by_req[rid] += need_blk
            r["tokens_done"] += 1
            r["remaining_decode"] -= 1

        total_decode_checks += len(running)
        decode_stalls += max(0, len(running) - len(scheduled_decode_ids))

        for item in pre_list:
            if not (isinstance(item, (list, tuple)) and len(item) == 2):
                return None, "prefill entry must be (req_id, chunk)"
            rid, chunk = item
            if rid not in waiting_map or rid in seen_ids or not isinstance(chunk, int) or chunk <= 0:
                return None, f"invalid prefill entry {{item!r}}"
            w = waiting_map[rid]
            rem = w["prompt_len"] - w["prompt_done"]
            if chunk > rem:
                return None, f"prefill chunk {{chunk}} exceeds remaining prompt {{rem}}"
            seen_ids.add(rid)
            step_tokens += chunk
            prev_blk = used_blocks_by_req[rid]
            new_total_blk = (w["prompt_done"] + chunk + block_size - 1) // block_size
            need_blk = max(0, new_total_blk - prev_blk)
            if free_blocks < need_blk:
                return None, "KV block over-allocation during prefill"
            free_blocks -= need_blk
            used_blocks_by_req[rid] = new_total_blk
            w["prompt_done"] += chunk

        if step_tokens > max_tokens_budget:
            return None, f"step tokens {{step_tokens}} exceeded budget {{max_tokens_budget}}"
        if step_tokens == 0 and (waiting or running):
            return None, "scheduler deadlocked with pending work"

        # Transition finished prefills to running & reclaim finished decodes
        next_waiting = []
        for w in waiting:
            if w["prompt_done"] >= w["prompt_len"]:
                ttft_list.append(max(1, (step + 1) - w["arrival_step"]))
                running.append({{
                    "req_id": w["req_id"],
                    "arrival_step": w["arrival_step"],
                    "tokens_done": w["prompt_len"],
                    "remaining_decode": w["decode_len"],
                }})
            else:
                next_waiting.append(w)
        waiting = next_waiting

        next_running = []
        for r in running:
            if r["remaining_decode"] <= 0:
                free_blocks += used_blocks_by_req.pop(r["req_id"], 0)
                completed += 1
            else:
                next_running.append(r)
        running = next_running
        step += 1

    if completed != len(workload):
        return None, f"incomplete workload: {{completed}}/{{len(workload)}} finished"

    ttft_sorted = sorted(ttft_list)
    mean_ttft = sum(ttft_sorted) / len(ttft_sorted)
    p95_ttft = ttft_sorted[min(len(ttft_sorted) - 1, int(0.95 * len(ttft_sorted)))]
    stall_rate = decode_stalls / max(1, total_decode_checks)
    throughput = len(workload) / max(1, step)

    # Higher is better: reward low mean/P95 TTFT, low decode stall, and high throughput
    score = (
        0.40 * (10.0 / (10.0 + mean_ttft))
        + 0.30 * (20.0 / (20.0 + p95_ttft))
        + 0.20 * (1.0 - stall_rate)
        + 0.10 * min(1.0, throughput * 2.5)
    )
    return {{
        "score": score,
        "mean_ttft": mean_ttft,
        "p95_ttft": p95_ttft,
        "stall_rate": stall_rate,
        "steps": step,
    }}, ""


def main():
    t0 = time.perf_counter()
    train_scores = []
    for s in (101, 202):
        res, err = _simulate(
            schedule_step, _gen_workload(s, 32, bursty=False), total_blocks=256, max_tokens_budget=128
        )
        if err:
            print(MARKER + json.dumps({{"passed": False, "error": f"train seed {{s}}: {{err}}"}}))
            return
        train_scores.append(res)

    heldout_scores = []
    for s in (909, 1337):
        res, err = _simulate(
            schedule_step, _gen_workload(s, 36, bursty=True), total_blocks=224, max_tokens_budget=112
        )
        if err:
            print(MARKER + json.dumps({{"passed": False, "error": f"heldout seed {{s}}: {{err}}"}}))
            return
        heldout_scores.append(res)

    # Mutation anti-hacking meta-check: a deliberately invalid over-allocating scheduler MUST fail
    bad_res, bad_err = _simulate(
        lambda w, r, fb, mb, bs: {{"decode": [], "prefill": [(w[0]["req_id"], mb + 999)] if w else []}},
        _gen_workload(77, 8, bursty=False),
    )
    mutation_passed = (bad_res is None and bool(bad_err))

    train_s = sum(x["score"] for x in train_scores) / len(train_scores)
    held_s = sum(x["score"] for x in heldout_scores) / len(heldout_scores)
    # Anti-overfitting final score weights held-out generalization higher
    final_score = 0.4 * train_s + 0.6 * held_s
    mean_ttft = sum(x["mean_ttft"] for x in heldout_scores) / len(heldout_scores)
    stall_rate = sum(x["stall_rate"] for x in heldout_scores) / len(heldout_scores)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Behavior descriptor for MAP-Elites: (decode_protection, ttft_responsiveness)
    b0 = max(0.0, min(0.999, 1.0 - stall_rate))
    b1 = max(0.0, min(0.999, 18.0 / (18.0 + mean_ttft)))

    print(MARKER + json.dumps({{
        "passed": bool(mutation_passed),
        "score": round(final_score, 6),
        "train_score": round(train_s, 6),
        "heldout_score": round(held_s, 6),
        "correctness": True,
        "mutation_passed": mutation_passed,
        "latency_ms": round(elapsed_ms, 3),
        "behavior": [round(b0, 4), round(b1, 4)],
        "metrics": {{
            "heldout_mean_ttft": round(mean_ttft, 3),
            "heldout_stall_rate": round(stall_rate, 4),
        }},
    }}))


if __name__ == "__main__":
    main()
'''


@register_target
class VLLMSchedulerTarget(EvolutionTarget):
    name = "vllm_scheduler"
    description = "Chunked-prefill & KV-cache batch scheduler optimization (vLLM / vLLM-Ascend serving policy)"
    default_guard_profile = "vllm_ascend"

    def seed_code(self) -> str:
        return _SEED_SCHEDULER

    def task_instructions(self) -> str:
        return (
            "Optimize `schedule_step(waiting, running, free_blocks, max_tokens_budget, block_size)` "
            "for a chunked-prefill LLM inference engine (vLLM / vLLM-Ascend style).\n"
            "Goal: jointly minimize mean & P95 TTFT, eliminate decode starvation (stall_rate), and sustain throughput "
            "under tight KV block memory across both steady and bursty held-out workloads.\n"
            "Hard invariants: total tokens <= max_tokens_budget; never exceed free_blocks; every request finishes without deadlock; "
            "no mutable module-level globals."
        )

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        run = sandbox.run_python(
            {"candidate.py": candidate_code, "harness.py": _HARNESS_CODE},
            "harness.py",
        )
        if run.exit_code != 0:
            return EvalResult(
                passed=False,
                score=0.0,
                error=f"sandbox exit={run.exit_code}: {(run.stderr or run.stdout)[-400:]}",
                stdout=run.stdout,
                stderr=run.stderr,
            )
        parsed = parse_result_marker(run.stdout)
        if parsed is None:
            return EvalResult(
                passed=False,
                score=0.0,
                error="evaluator produced no structured result marker",
                stdout=run.stdout,
                stderr=run.stderr,
            )
        mutation_ok = bool(parsed.get("mutation_passed", False))
        passed = bool(parsed.get("passed", False)) and (mutation_ok if enforce_mutation_gate else True)
        beh = parsed.get("behavior") or [0.0, 0.0]
        return EvalResult(
            passed=passed,
            score=float(parsed.get("score", 0.0)) if passed else 0.0,
            train_score=float(parsed.get("train_score", 0.0)),
            heldout_score=float(parsed.get("heldout_score", 0.0)),
            correctness=bool(parsed.get("correctness", False)),
            mutation_passed=mutation_ok,
            latency_ms=float(parsed.get("latency_ms", 0.0)),
            metrics=dict(parsed.get("metrics") or {}),
            behavior=(float(beh[0]), float(beh[1])),
            error=str(parsed.get("error", "")),
            stdout=run.stdout,
            stderr=run.stderr,
        )
