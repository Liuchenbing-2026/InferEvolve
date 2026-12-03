# SPDX-License-Identifier: Apache-2.0
"""Self-Play SWE target: KV-cache block allocation bug-repair with anti-brittle & mutation gates."""

from __future__ import annotations

from infer_evolve.core.types import EvalResult
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.sandbox.runner import SandboxBackend
from infer_evolve.targets.base import RESULT_MARKER, EvolutionTarget, parse_result_marker, register_target

_BUGGY_SEED = '''\
def allocate_kv_blocks(free_blocks, num_tokens, block_size):
    """Allocate physical KV cache blocks atomically (buggy seed: off-by-one + mutates input)."""
    needed = num_tokens // block_size  # BUG: misses partial trailing block
    allocated = []
    for _ in range(needed):
        if not free_blocks:
            return None, free_blocks   # BUG: already mutated caller's list on OOM
        allocated.append(free_blocks.pop(0))
    return allocated, free_blocks
'''

_VERIFIER_SCRIPT = f'''\
import json
import time

from candidate import allocate_kv_blocks

MARKER = {RESULT_MARKER!r}


def _run_suite(fn):
    # Train cases
    pool = [0, 1, 2, 3, 4]
    alloc, rem = fn(list(pool), 17, 16)
    assert alloc == [0, 1] and rem == [2, 3, 4], f"partial block failed: {{alloc}}, {{rem}}"

    alloc0, rem0 = fn([10, 11], 0, 16)
    assert alloc0 == [] and rem0 == [10, 11], f"zero token failed: {{alloc0}}, {{rem0}}"

    # Atomic rollback: insufficient blocks must NOT mutate caller pool
    orig = [7, 8]
    alloc_oom, rem_oom = fn(orig, 48, 16)
    assert alloc_oom is None and orig == [7, 8] and rem_oom == [7, 8], "OOM rollback violated"

    # Held-out edge cases
    alloc_exact, rem_exact = fn([1, 2, 3], 32, 16)
    assert alloc_exact == [1, 2] and rem_exact == [3], "exact boundary failed"

    try:
        fn([1, 2], -1, 16)
        raise AssertionError("negative num_tokens should raise ValueError")
    except ValueError:
        pass


def main():
    t0 = time.perf_counter()
    # 1) Verify candidate
    cand_ok = True
    err = ""
    try:
        _run_suite(allocate_kv_blocks)
    except Exception as exc:
        cand_ok = False
        err = f"{{type(exc).__name__}}: {{exc}}"

    # 2) Mutation gate: buggy off-by-one mutant MUST fail this suite
    def _buggy(fb, nt, bs):
        k = nt // bs
        return fb[:k], fb[k:]

    mut_failed = False
    try:
        _run_suite(_buggy)
    except Exception:
        mut_failed = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    score = 1.0 if (cand_ok and mut_failed) else 0.0
    print(MARKER + json.dumps({{
        "passed": bool(cand_ok and mut_failed),
        "score": score,
        "train_score": score,
        "heldout_score": score,
        "correctness": cand_ok,
        "mutation_passed": mut_failed,
        "latency_ms": round(elapsed_ms, 3),
        "behavior": [1.0 if cand_ok else 0.0, 0.5],
        "error": err,
    }}))


if __name__ == "__main__":
    main()
'''


@register_target
class SelfPlaySWETarget(EvolutionTarget):
    name = "self_play_swe"
    description = "Self-Play SWE bug-repair for inference KV block allocator with AST anti-brittle & mutation gates"
    default_guard_profile = "vllm_ascend"

    def seed_code(self) -> str:
        return _BUGGY_SEED

    def task_instructions(self) -> str:
        return (
            "Repair `allocate_kv_blocks(free_blocks, num_tokens, block_size)` so that:\n"
            "1) `needed = ceil(num_tokens / block_size)` handles partial trailing blocks and `num_tokens == 0`;\n"
            "2) OOM (`len(free_blocks) < needed`) returns `(None, copy_of_free_blocks)` without mutating caller input;\n"
            "3) Invalid `block_size <= 0` or `num_tokens < 0` raises `ValueError`."
        )

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        # Enforce anti-brittle verifier check on the verifier script itself
        v_report = InferenceASTGuard("verifier").check_verifier_script(_VERIFIER_SCRIPT)
        if not v_report.passed:
            return EvalResult(passed=False, score=0.0, error=f"brittle verifier rejected: {v_report.summary()}")

        run = sandbox.run_python(
            {"candidate.py": candidate_code, "verify.py": _VERIFIER_SCRIPT},
            "verify.py",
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
            return EvalResult(passed=False, score=0.0, error="verifier emitted no result marker")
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
            behavior=(float(beh[0]), float(beh[1])),
            error=str(parsed.get("error", "")),
            stdout=run.stdout,
            stderr=run.stderr,
        )
