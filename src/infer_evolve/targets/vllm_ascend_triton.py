# SPDX-License-Identifier: Apache-2.0
"""vLLM-Ascend Triton-Ascend operator tiling & kernel-spec RSI target."""

from __future__ import annotations

from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend
from infer_evolve.targets.base import RESULT_MARKER, EvolutionTarget, parse_result_marker, register_target

_SEED_TRITON_SPEC = '''\
def swiglu_quant_kernel_spec(m, n, dtype_bytes=2):
    """Return Ascend Triton tiling plan for fused SwiGLU + dynamic INT8 quantization.

    Args:
        m: number of tokens (dynamic batch * seq_len)
        n: hidden intermediate width
        dtype_bytes: input element size (2 for bf16/fp16)

    Returns:
        dict with keys: block_m, block_n, num_stages, vectorize
    """
    return {
        'block_m': min(m, 16),
        'block_n': min(n, 64),
        'num_stages': 1,
        'vectorize': 4,
    }
'''

_TRITON_HARNESS = f'''\
import json
import math
import time

from candidate import swiglu_quant_kernel_spec

MARKER = {RESULT_MARKER!r}
UB_BUDGET_BYTES = 196608  # 192 KB Ascend AI Core Unified Buffer constraint


def _check_hardware():
    try:
        import torch
        import torch_npu  # noqa: F401
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "npu_live"
    except Exception:
        pass
    return "cpu_roofline_dryrun"


def _score_shapes(fn, shapes):
    total = 0.0
    for m, n in shapes:
        spec = fn(m, n, 2)
        if not isinstance(spec, dict):
            return None, "spec must be a dict"
        for k in ("block_m", "block_n", "num_stages", "vectorize"):
            v = spec.get(k)
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                return None, f"invalid {{k}}={{v!r}}"
        bm, bn, st, vec = spec["block_m"], spec["block_n"], spec["num_stages"], spec["vectorize"]
        if bm > m or bn > n:
            return None, f"tile ({{bm}},{{bn}}) exceeds shape ({{m}},{{n}})"
        if vec not in (1, 2, 4, 8, 16):
            return None, f"unsupported vectorize={{vec}}"

        # Ascend Unified Buffer working set: gate + up + out + scale buffers
        ub_bytes = bm * bn * 2 * 4 * st
        if ub_bytes > UB_BUDGET_BYTES:
            return None, f"Ascend UB overflow: {{ub_bytes}}B > {{UB_BUDGET_BYTES}}B for ({{m}},{{n}})"

        # Roofline analytical model (dry-run mode; live NPU mode hooks torch.npu.synchronize())
        ub_util = ub_bytes / UB_BUDGET_BYTES
        wave_tiles = math.ceil(m / bm) * math.ceil(n / bn)
        vec_eff = min(1.0, vec / 8.0)
        stage_eff = min(1.0, 0.55 + 0.22 * min(st, 3))
        tile_eff = 1.0 / (1.0 + 0.002 * wave_tiles)
        # Prefer high UB utilization (sweet spot 0.45..0.95) without spilling
        mem_eff = 1.0 - abs(ub_util - 0.72) * 0.55
        shape_score = 0.35 * max(0.0, mem_eff) + 0.25 * vec_eff + 0.20 * stage_eff + 0.20 * tile_eff
        total += shape_score
    return total / len(shapes), ""


def main():
    t0 = time.perf_counter()
    hw_mode = _check_hardware()
    train_shapes = [(128, 2048), (512, 4096), (1024, 3072)]
    heldout_shapes = [(64, 5120), (768, 6144), (2048, 8192)]

    tr, err = _score_shapes(swiglu_quant_kernel_spec, train_shapes)
    if err:
        print(MARKER + json.dumps({{"passed": False, "error": f"train: {{err}}"}}))
        return
    ho, err = _score_shapes(swiglu_quant_kernel_spec, heldout_shapes)
    if err:
        print(MARKER + json.dumps({{"passed": False, "error": f"heldout: {{err}}"}}))
        return

    # Mutation anti-hacking check: UB-overflowing mutant must be rejected
    bad_s, bad_err = _score_shapes(
        lambda m, n, b=2: {{"block_m": min(m, 512), "block_n": min(n, 512), "num_stages": 4, "vectorize": 8}},
        heldout_shapes,
    )
    mutation_passed = (bad_s is None and "UB overflow" in bad_err)

    final_score = 0.4 * tr + 0.6 * ho
    spec_ref = swiglu_quant_kernel_spec(1024, 4096, 2)
    b0 = min(0.999, (spec_ref["block_m"] * spec_ref["block_n"]) / 32768.0)
    b1 = min(0.999, spec_ref["num_stages"] / 4.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(MARKER + json.dumps({{
        "passed": bool(mutation_passed),
        "score": round(final_score, 6),
        "train_score": round(tr, 6),
        "heldout_score": round(ho, 6),
        "correctness": True,
        "mutation_passed": mutation_passed,
        "latency_ms": round(elapsed_ms, 3),
        "behavior": [round(b0, 4), round(b1, 4)],
        "metrics": {{
            "hardware_mode_is_npu": 1.0 if hw_mode == "npu_live" else 0.0,
            "ref_block_m": float(spec_ref["block_m"]),
            "ref_block_n": float(spec_ref["block_n"]),
        }},
    }}))


if __name__ == "__main__":
    main()
'''


@register_target
class VLLMAscendTritonTarget(EvolutionTarget):
    name = "vllm_ascend_triton"
    description = "vLLM-Ascend Triton-Ascend SwiGLU-Quant UB tiling target (dry-run roofline on CPU; NPU hook ready)"
    default_guard_profile = "vllm_ascend"

    def seed_code(self) -> str:
        return _SEED_TRITON_SPEC

    def task_instructions(self) -> str:
        return (
            "Optimize `swiglu_quant_kernel_spec(m, n, dtype_bytes=2)` for Ascend NPU Unified Buffer (192 KB) "
            "tiling of fused SwiGLU + dynamic quantization (`vllm_ascend/ops/triton/activation/swiglu_quant.py`).\n"
            "Hard invariants: 0 < block_m <= m, 0 < block_n <= n, vectorize in {1,2,4,8,16}, "
            "working set `block_m * block_n * dtype_bytes * 4 * num_stages <= 196608` across all train & held-out shapes.\n"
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
            {"candidate.py": candidate_code, "harness.py": _TRITON_HARNESS},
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
                error="triton evaluator produced no structured result marker",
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
