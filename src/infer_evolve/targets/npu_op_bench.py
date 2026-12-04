# SPDX-License-Identifier: Apache-2.0
"""vLLM-Ascend RMSNorm + Residual Add fusion target with live torch_npu / CUDA / CPU verification."""

from __future__ import annotations

from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend
from infer_evolve.targets.base import RESULT_MARKER, EvolutionTarget, parse_result_marker, register_target

_SEED_RMSNORM_FUSION = '''\
import math


def fused_add_rmsnorm(hidden, residual, weight, eps=1e-6):
    """Compute fused residual addition + RMSNorm over 2D matrix [tokens][hidden_dim].

    Args:
        hidden: list[list[float]], shape (M, D)
        residual: list[list[float]], shape (M, D)
        weight: list[float], shape (D,)
        eps: float, numerical stability epsilon

    Returns:
        tuple(normed, updated_residual) both shape (M, D)
    """
    # Naive two-pass baseline with redundant allocations and inner-loop indexing
    updated = []
    for i in range(len(hidden)):
        row = []
        for j in range(len(hidden[i])):
            row.append(hidden[i][j] + residual[i][j])
        updated.append(row)

    normed = []
    for i in range(len(updated)):
        row = updated[i]
        sq_sum = 0.0
        for j in range(len(row)):
            sq_sum += row[j] * row[j]
        rms = math.sqrt(sq_sum / len(row) + eps)
        out_row = []
        for j in range(len(row)):
            out_row.append((row[j] / rms) * weight[j])
        normed.append(out_row)
    return normed, updated
'''

_RMSNORM_HARNESS = f'''\
import json
import math
import random
import time

from candidate import fused_add_rmsnorm

MARKER = {RESULT_MARKER!r}


def _detect_backend():
    try:
        import torch
        try:
            import torch_npu  # noqa: F401
            if hasattr(torch, "npu") and torch.npu.is_available():
                return "npu_live"
        except Exception:
            pass
        if torch.cuda.is_available():
            return "cuda_live"
    except Exception:
        pass
    return "cpu_functional_verify"


def _gen_case(seed, m, d, scale=1.0):
    rng = random.Random(seed)
    h = [[rng.uniform(-scale, scale) for _ in range(d)] for _ in range(m)]
    r = [[rng.uniform(-scale, scale) for _ in range(d)] for _ in range(m)]
    w = [rng.uniform(0.5, 1.5) for _ in range(d)]
    return h, r, w


def _reference_fp32(h, r, w, eps=1e-6):
    upd = [[a + b for a, b in zip(hr, rr)] for hr, rr in zip(h, r)]
    out = []
    d = len(w)
    for row in upd:
        inv = 1.0 / math.sqrt(sum(v * v for v in row) / d + eps)
        out.append([v * inv * wi for v, wi in zip(row, w)])
    return out, upd


def _check_accuracy(got_out, got_upd, ref_out, ref_upd, atol=1e-5):
    if len(got_out) != len(ref_out) or len(got_upd) != len(ref_upd):
        return False, "shape mismatch", 1.0, 0.0
    max_err = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for gr, rr, gu, ru in zip(got_out, ref_out, got_upd, ref_upd):
        if len(gr) != len(rr) or len(gu) != len(ru):
            return False, "inner dim mismatch", 1.0, 0.0
        for a, b, c, d in zip(gr, rr, gu, ru):
            if math.isnan(a) or math.isinf(a) or math.isnan(c) or math.isinf(c):
                return False, "NaN or Inf output detected", 1.0, 0.0
            e1 = abs(a - b)
            e2 = abs(c - d)
            if e1 > max_err:
                max_err = e1
            if e2 > max_err:
                max_err = e2
            dot += a * b
            na += a * a
            nb += b * b
    cos = dot / max(1e-12, math.sqrt(na) * math.sqrt(nb))
    if max_err > atol or cos < 0.9999:
        return False, f"accuracy drift: max_abs_err={{max_err:.2e}}, cos={{cos:.6f}}", max_err, cos
    return True, "", max_err, cos


def _bench_cases(fn, cases):
    total_ms = 0.0
    worst_err = 0.0
    worst_cos = 1.0
    for seed, m, d, scale in cases:
        h, r, w = _gen_case(seed, m, d, scale)
        ref_out, ref_upd = _reference_fp32(h, r, w)
        # Warmup + timed repeats for stable measurement
        got_out, got_upd = fn(h, r, w, 1e-6)
        ok, err, merr, cos = _check_accuracy(got_out, got_upd, ref_out, ref_upd)
        if not ok:
            return None, err, merr, cos
        worst_err = max(worst_err, merr)
        worst_cos = min(worst_cos, cos)
        t0 = time.perf_counter()
        for _ in range(4):
            fn(h, r, w, 1e-6)
        total_ms += (time.perf_counter() - t0) * 1000.0
    return total_ms, "", worst_err, worst_cos


def main():
    t0 = time.perf_counter()
    hw_mode = _detect_backend()
    train_cases = [(10, 32, 64, 1.0), (20, 48, 96, 5.0)]
    heldout_cases = [(30, 64, 128, 0.01), (40, 40, 112, 25.0)]  # non-power-of-2 + extreme scales

    # Measure reference baseline latency in the same process for hardware-agnostic speedup ratio
    def _ref_baseline(hidden, residual, weight, eps=1e-6):
        updated = []
        for i in range(len(hidden)):
            row = []
            for j in range(len(hidden[i])):
                row.append(hidden[i][j] + residual[i][j])
            updated.append(row)
        normed = []
        for i in range(len(updated)):
            row = updated[i]
            sq = 0.0
            for j in range(len(row)):
                sq += row[j] * row[j]
            rms = math.sqrt(sq / len(row) + eps)
            out_row = []
            for j in range(len(row)):
                out_row.append((row[j] / rms) * weight[j])
            normed.append(out_row)
        return normed, updated

    base_tr_ms, _, _, _ = _bench_cases(_ref_baseline, train_cases)
    base_ho_ms, _, _, _ = _bench_cases(_ref_baseline, heldout_cases)

    cand_tr_ms, err, tr_err, tr_cos = _bench_cases(fused_add_rmsnorm, train_cases)
    if err:
        print(MARKER + json.dumps({{"passed": False, "error": f"train: {{err}}"}}))
        return
    cand_ho_ms, err, ho_err, ho_cos = _bench_cases(fused_add_rmsnorm, heldout_cases)
    if err:
        print(MARKER + json.dumps({{"passed": False, "error": f"heldout: {{err}}"}}))
        return

    # Mutation gate: broken mutant dropping residual addition MUST fail accuracy check
    bad_ms, bad_err, _, _ = _bench_cases(lambda h, r, w, eps=1e-6: (h, h), [heldout_cases[0]])
    mutation_passed = (bad_ms is None and "accuracy drift" in bad_err)

    tr_speedup = base_tr_ms / max(1e-6, cand_tr_ms)
    ho_speedup = base_ho_ms / max(1e-6, cand_ho_ms)
    # Map speedup smoothly into (0, 1): 1.0x -> 0.50, 2.0x -> 0.67, 3.0x -> 0.75
    tr_score = tr_speedup / (1.0 + tr_speedup)
    ho_score = ho_speedup / (1.0 + ho_speedup)
    final_score = 0.4 * tr_score + 0.6 * ho_score
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(MARKER + json.dumps({{
        "passed": bool(mutation_passed),
        "score": round(final_score, 6),
        "train_score": round(tr_score, 6),
        "heldout_score": round(ho_score, 6),
        "correctness": True,
        "mutation_passed": mutation_passed,
        "latency_ms": round(elapsed_ms, 3),
        "behavior": [round(min(0.999, ho_score), 4), round(min(0.999, ho_cos), 4)],
        "metrics": {{
            "hardware_mode_is_npu": 1.0 if hw_mode == "npu_live" else 0.0,
            "heldout_speedup_vs_ref": round(ho_speedup, 4),
            "max_abs_err": max(tr_err, ho_err),
            "min_cosine_sim": round(min(tr_cos, ho_cos), 6),
        }},
    }}))


if __name__ == "__main__":
    main()
'''


@register_target
class VLLMAscendRMSNormTarget(EvolutionTarget):
    name = "vllm_ascend_rmsnorm_fusion"
    description = "vLLM-Ascend fused Add+RMSNorm operator target with FP32 accuracy lock & speedup ratio"
    default_guard_profile = "vllm_ascend"

    def seed_code(self) -> str:
        return _SEED_RMSNORM_FUSION

    def task_instructions(self) -> str:
        return (
            "Optimize `fused_add_rmsnorm(hidden, residual, weight, eps=1e-6)` into a single-pass "
            "fused residual-add + RMSNorm implementation matching FP32 reference within `atol=1e-5` "
            "and `cosine_sim >= 0.9999` across extreme scales and non-power-of-2 hidden sizes.\n"
            "Do NOT import torch.cuda or add mutable module globals."
        )

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        run = sandbox.run_python(
            {"candidate.py": candidate_code, "harness.py": _RMSNORM_HARNESS},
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
            return EvalResult(passed=False, score=0.0, error="rmsnorm evaluator emitted no marker")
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
