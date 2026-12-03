# Contributing to InferEvolve

Thank you for your interest in contributing to **InferEvolve**!

## Development Principles

1. **Zero-bloat core**: Keep `src/infer_evolve/` runnable on Python >= 3.9 standard library without mandatory heavy runtime dependencies. Hardware-specific adapters (`torch_npu`, Triton, vLLM-Ascend, SGLang) should degrade cleanly or run behind `RemoteHTTPSandbox`.
2. **Evidence honesty**: Clearly distinguish local CPU analytical/dry-run results from live NPU/GPU hardware measurements.
3. **Engineering redlines**: New targets and mutators should respect `InferenceASTGuard` (no mutable module globals, no hardcoded model-name branches, no raw `torch.cuda` leaks under the `vllm_ascend` profile, and no brittle exact-bytes/exact-source verifier assertions).
4. **DCO Sign-off**: Sign off all commits with `git commit -s`.

## Running Tests Locally

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/custom_target_example.py
```

## Adding a New Inference-Engine Target

Subclass `EvolutionTarget`, decorate it with `@register_target`, implement `seed_code()`, `task_instructions()`, and `evaluate()`, and include:
- Both **train** and **held-out** workloads (to prevent overfitting);
- A **mutation anti-hacking gate** verifying that a deliberately buggy/overflowing mutant is rejected;
- A 2D behavior descriptor `(b0, b1)` in `[0, 1]` for MAP-Elites diversity.

See [examples/custom_target_example.py](examples/custom_target_example.py) for a minimal 35-line template.
