# SPDX-License-Identifier: Apache-2.0
"""Minimal example: register a custom inference-engine RSI target in ~35 lines.

Run with:
    PYTHONPATH=src python3 examples/custom_target_example.py
"""

from __future__ import annotations

import json
import tempfile

from infer_evolve import EvolutionTarget, RSIEngine, RunConfig, register_target
from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend
from infer_evolve.targets.base import RESULT_MARKER, parse_result_marker

_SEED_POLICY = """\
def select_kv_offload_tier(seq_len, idle_steps, hbm_pressure):
    \"\"\"Return 'hbm', 'dram', or 'ssd' for prefix-cache KV tiering.\"\"\"
    return 'hbm'
"""

_EVAL_HARNESS = f"""\
import json
from candidate import select_kv_offload_tier

MARKER = {RESULT_MARKER!r}
CASES = [
    (512, 0, 0.30, 'hbm'),
    (4096, 12, 0.85, 'dram'),
    (16384, 60, 0.95, 'ssd'),
    (1024, 2, 0.70, 'hbm'),
]

hits = sum(1 for s, i, p, exp in CASES if select_kv_offload_tier(s, i, p) == exp)
score = hits / len(CASES)
print(MARKER + json.dumps({{
    "passed": True,
    "score": score,
    "train_score": score,
    "heldout_score": score,
    "correctness": True,
    "mutation_passed": True,
    "behavior": [score, 0.5],
}}))
"""


@register_target
class KVOffloadTierTarget(EvolutionTarget):
    name = "custom_kv_offload"
    description = "Example custom target: prefix-cache KV offload tiering policy"
    default_guard_profile = "vllm_ascend"

    def seed_code(self) -> str:
        return _SEED_POLICY

    def task_instructions(self) -> str:
        return (
            "Implement `select_kv_offload_tier(seq_len, idle_steps, hbm_pressure)` returning "
            "'hbm', 'dram', or 'ssd' to keep hot short prefixes in HBM while offloading cold long prefixes."
        )

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        run = sandbox.run_python({"candidate.py": candidate_code, "eval.py": _EVAL_HARNESS}, "eval.py")
        parsed = parse_result_marker(run.stdout) if run.exit_code == 0 else None
        if not parsed:
            return EvalResult(passed=False, score=0.0, error=run.stderr or "evaluation failed")
        beh = parsed.get("behavior") or [0.0, 0.0]
        return EvalResult(
            passed=bool(parsed.get("passed")),
            score=float(parsed.get("score", 0.0)),
            train_score=float(parsed.get("train_score", 0.0)),
            heldout_score=float(parsed.get("heldout_score", 0.0)),
            correctness=bool(parsed.get("correctness")),
            mutation_passed=bool(parsed.get("mutation_passed", True)),
            behavior=(float(beh[0]), float(beh[1])),
        )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="infer-evolve-custom-") as tmpdir:
        cfg = RunConfig(
            target="custom_kv_offload",
            output_dir=tmpdir,
            generations=1,
            children_per_gen=1,
        )
        summary = RSIEngine(cfg).run(verbose=True)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
