# SPDX-License-Identifier: Apache-2.0
"""vLLM-Ascend ACLGraph selective-recapture & zero-restart hot-swap RSI target."""

from __future__ import annotations

from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend
from infer_evolve.targets.base import RESULT_MARKER, EvolutionTarget, parse_result_marker, register_target

_SEED_ACLGRAPH_POLICY = '''\
def select_recapture_buckets(captured_buckets, batch_histogram, recapture_budget_ms):
    """Choose which ACLGraph decode buckets to recapture during a zero-restart hot-swap.

    Args:
        captured_buckets: sorted list of available graph bucket sizes (e.g. [1, 2, 4, 8, 16, 32, 64])
        batch_histogram: dict[int, int] mapping bucket_size -> observed request count
        recapture_budget_ms: float, max pause time allowed for selective graph recapture

    Returns:
        list[int] subset of captured_buckets to recapture (omitted buckets fall back to eager)
    """
    # Naive baseline: recapture only the smallest bucket, leaving hot medium/large buckets in eager
    return [captured_buckets[0]] if captured_buckets else []
'''

_ACLGRAPH_HARNESS = f'''\
import json
import time

from candidate import select_recapture_buckets

MARKER = {RESULT_MARKER!r}


def _bucket_capture_ms(bucket):
    # Larger ACLGraph batch buckets take slightly longer to capture on Ascend NPU
    return 12.0 + 0.55 * bucket


def _eval_workload(fn, buckets, hist, budget_ms):
    chosen = fn(list(buckets), dict(hist), float(budget_ms))
    if not isinstance(chosen, list):
        return None, "must return a list of bucket sizes"
    allowed = set(buckets)
    if len(set(chosen)) != len(chosen):
        return None, "duplicate bucket sizes returned"
    if any((not isinstance(b, int) or isinstance(b, bool) or b not in allowed) for b in chosen):
        return None, f"invalid bucket outside captured_buckets: {{chosen!r}}"

    capture_ms = sum(_bucket_capture_ms(b) for b in chosen)
    if capture_ms > budget_ms + 1e-9:
        return None, f"recapture pause {{capture_ms:.1f}}ms exceeded budget {{budget_ms:.1f}}ms"

    chosen_set = set(chosen)
    total_reqs = max(1, sum(hist.values()))
    covered_reqs = sum(cnt for b, cnt in hist.items() if b in chosen_set)
    # Graph replay saves ~42% step latency vs eager on covered buckets; pause amortizes over 400 steps
    graph_latency = 0.0
    eager_baseline = 0.0
    for b, cnt in hist.items():
        eager_step = 4.2 + 0.08 * b
        graph_step = 2.1 + 0.055 * b
        eager_baseline += cnt * eager_step
        graph_latency += cnt * (graph_step if b in chosen_set else eager_step)

    amortized_total = graph_latency + capture_ms * 0.25
    speedup = eager_baseline / max(1e-6, amortized_total)
    coverage = covered_reqs / total_reqs
    budget_headroom = 1.0 - (capture_ms / max(1.0, budget_ms))
    score = 0.55 * min(1.0, (speedup - 1.0) / 0.85) + 0.35 * coverage + 0.10 * max(0.0, budget_headroom)
    return {{
        "score": max(0.0, score),
        "coverage": coverage,
        "capture_ms": capture_ms,
        "speedup": speedup,
    }}, ""


def main():
    t0 = time.perf_counter()
    buckets = [1, 2, 4, 8, 16, 32, 64]
    train_cases = [
        ({{1: 30, 2: 45, 4: 110, 8: 140, 16: 90, 32: 20, 64: 5}}, 75.0),
        ({{1: 80, 2: 95, 4: 60, 8: 40, 16: 25, 32: 15, 64: 10}}, 65.0),
    ]
    heldout_cases = [
        ({{1: 15, 2: 25, 4: 80, 8: 160, 16: 180, 32: 95, 64: 12}}, 85.0),
        ({{1: 120, 2: 40, 4: 30, 8: 25, 16: 110, 32: 140, 64: 45}}, 90.0),
    ]

    tr_res = []
    for hist, bud in train_cases:
        r, err = _eval_workload(select_recapture_buckets, buckets, hist, bud)
        if err:
            print(MARKER + json.dumps({{"passed": False, "error": f"train: {{err}}"}}))
            return
        tr_res.append(r)

    ho_res = []
    for hist, bud in heldout_cases:
        r, err = _eval_workload(select_recapture_buckets, buckets, hist, bud)
        if err:
            print(MARKER + json.dumps({{"passed": False, "error": f"heldout: {{err}}"}}))
            return
        ho_res.append(r)

    # Mutation anti-hacking gate: over-budget all-bucket recapture MUST be rejected
    bad_r, bad_err = _eval_workload(lambda bs, h, bud: list(bs), buckets, heldout_cases[0][0], 50.0)
    mutation_passed = (bad_r is None and "exceeded budget" in bad_err)

    tr_s = sum(x["score"] for x in tr_res) / len(tr_res)
    ho_s = sum(x["score"] for x in ho_res) / len(ho_res)
    final_s = 0.4 * tr_s + 0.6 * ho_s
    ho_cov = sum(x["coverage"] for x in ho_res) / len(ho_res)
    ho_spd = sum(x["speedup"] for x in ho_res) / len(ho_res)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(MARKER + json.dumps({{
        "passed": bool(mutation_passed),
        "score": round(final_s, 6),
        "train_score": round(tr_s, 6),
        "heldout_score": round(ho_s, 6),
        "correctness": True,
        "mutation_passed": mutation_passed,
        "latency_ms": round(elapsed_ms, 3),
        "behavior": [round(min(0.999, ho_cov), 4), round(min(0.999, (ho_spd - 1.0) / 0.8), 4)],
        "metrics": {{
            "heldout_graph_coverage": round(ho_cov, 4),
            "heldout_effective_speedup": round(ho_spd, 4),
        }},
    }}))


if __name__ == "__main__":
    main()
'''


@register_target
class VLLMAscendACLGraphTarget(EvolutionTarget):
    name = "vllm_ascend_aclgraph_hotswap"
    description = "vLLM-Ascend ACLGraph selective bucket recapture & zero-restart hot-swap policy"
    default_guard_profile = "vllm_ascend"

    def seed_code(self) -> str:
        return _SEED_ACLGRAPH_POLICY

    def task_instructions(self) -> str:
        return (
            "Optimize `select_recapture_buckets(captured_buckets, batch_histogram, recapture_budget_ms)` "
            "for zero-restart vLLM-Ascend ACLGraph hot-swaps.\n"
            "Goal: maximize covered decode traffic & effective speedup while strictly keeping "
            "total recapture pause `sum(12.0 + 0.55 * b) <= recapture_budget_ms` across train and held-out histograms.\n"
            "Hard invariants: return a list of unique integers from `captured_buckets`; no mutable module globals."
        )

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        run = sandbox.run_python(
            {"candidate.py": candidate_code, "harness.py": _ACLGRAPH_HARNESS},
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
                error="aclgraph evaluator emitted no structured result marker",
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
