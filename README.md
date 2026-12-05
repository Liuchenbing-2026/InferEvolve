# InferEvolve

**True Recursive Self-Improvement (RSI) Engine for LLM Inference Frameworks (`vLLM-Ascend`, `vLLM`, `SGLang`)**

[English](README.md) | [中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-green.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/Version-0.5.0-blue.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

**InferEvolve** unifies **true Recursive Self-Improvement (RSI) closed loops**, **adaptive multi-island evolutionary search**, and **production LLM inference engineering** — running on pure Python >= 3.9 standard library:

1. **AdaEvolve Adaptive Multi-Island Engine + Semantic Pre-Filter (`infer-evolve evolve-islands`)** — `AdaIslandManager` reallocates evaluation budgets dynamically via per-island improvement-velocity EMA + UCB1/softmax with reserved exploration floors, periodic ring/best-to-worst elite migration with duplicate suppression, and Shannon diversity entropy (`snapshot()`). Paired with ShinkaEvolve-style `SemanticRejectionFilter` (AST alpha-renaming + structural AST n-gram Jaccard + TF-IDF trigram cosine) to reject syntactic clones *before* expensive sandbox execution.
2. **Darwin / HGM Recursive Meta-Self-Improvement (`infer-evolve self-improve`)** — `MetaRSIEvolver` mutates, AST-audits, and benchmarks **InferEvolve's own search & selection meta-policy** across real train + held-out inference targets, enforcing strict monotonic promotion (`meta_g00 -> meta_g01 -> meta_g02`) and logging the full self-modification lineage (`meta_lineage.jsonl`).
3. **Challenger ⇄ Solver Self-Play Co-Evolution (`infer-evolve self-play`)** — `SelfPlayCoevolver` (AZR / R-Zero / Twinkle paradigm) co-evolves an adversarial **Challenger** (synthesizing Oracle-verified workloads rewarded in the learnability sweet spot × TF-IDF novelty) against a **Solver** protected by **frozen held-out anchors**, exporting dual `challenger_rlvr.jsonl` + `solver_rlvr.jsonl`.
4. **Weight-Closed-Loop RSI Coordinator (`infer-evolve rsi-loop`)** — Orchestrates `Rollout -> Dead-Group RLVR Filter -> TrainerHook (ms-swift OPSD / verl GRPO / twinkle) -> Live LoRA Hot-Reload (/v1/load_lora_adapter) -> Frozen-Anchor AB/BA Adjudicator`, automatically **rolling back** live serving weights whenever a checkpoint fails quality or regression gates.
5. **Ascend NPU Kernel & Production Inference Toolkit** — Includes `vllm_ascend_triton_attention` (Ascend 910B / Atlas A3 blocked PagedAttention + Vector-Cube overlap + 192 KB UB gate + `1e-4` online-softmax accuracy lock), multi-file atomic `git worktree` repo evolution (`evolve-repo` emitting `git apply`-ready `best_patch.diff`), zero-restart `LiveHotSwapRuntime` + `GraphEpochGuard` (`StaleGraphError`), `HybridModelRouter`, Ascend `npu-smi` & `nvidia-smi` `HardwareSafetyGate`, live SSE `probe-server`, decoupled `sandbox-server`, and offline bilingual EN/中文 HTML dashboards.

---

## Architecture

```mermaid
flowchart LR
    META["Loop 1: MetaRSIEvolver\nDarwin / HGM Self-Modification\n(meta_g00 -> meta_g01 -> meta_g02)"] --> CORE
    SP["Loop 2: SelfPlayCoevolver\nChallenger <-> Solver\nOracle + Frozen Anchors"] --> CORE
    CORE["InferEvolve Core\nAdaIslandManager (Velocity EMA + UCB1)\n+ MAP-Elites + CMP + SemanticRejectionFilter\n+ HybridModelRouter + Multi-File Patcher"] --> GATES["3-Gate Verification\nAST Alpha-Clone Pre-Filter +\nPer-File AST Redlines + HardwareSafetyGate +\nGit Worktree / LiveHotSwap / HTTP Sandbox"]
    GATES --> ADJ["AB/BA Statistical Adjudicator\nBootstrap 95% CI + QualityGate\nPASS / FAIL / INCONCLUSIVE"]
    ADJ --> WLOOP["Loop 3: WeightClosedLoopCoordinator\nRLVR Filter -> ms-swift/verl Trainer\n-> Live LoRA Reload + Auto Rollback"]
    WLOOP --> CORE
```

---

## Quickstart (Zero Core Dependencies, 5 Seconds)

```bash
git clone <YOUR_REPO_URL> infer-evolve
cd infer-evolve

# 1) AdaEvolve adaptive multi-island + AST semantic pre-filter on Ascend PagedAttention
PYTHONPATH=src python3 -m infer_evolve.cli evolve-islands \
  --target vllm_ascend_triton_attention --islands 3 --generations 3 --children 4 \
  --output-dir outputs/ada_triton_attn

# 2) Darwin/HGM recursive meta-self-improvement (evolves InferEvolve's own policy)
PYTHONPATH=src python3 -m infer_evolve.cli self-improve \
  --meta-generations 2 --candidates 2 --output-dir outputs/meta_rsi

# 3) Challenger <-> Solver self-play co-evolution (dual RLVR datasets + rsi_report.html)
PYTHONPATH=src python3 -m infer_evolve.cli self-play \
  --rounds 2 --tasks-per-round 3 --children 3 --output-dir outputs/self_play

# 4) Weight-closed-loop RSI (rollout -> RLVR -> train hook -> live LoRA reload -> AB/BA gate)
PYTHONPATH=src python3 -m infer_evolve.cli rsi-loop \
  --target vllm_scheduler --rounds 2 --output-dir outputs/weight_rsi

# 5) Multi-file real Git repository evolution on vLLM-Ascend / vLLM / SGLang
PYTHONPATH=src python3 -m infer_evolve.cli evolve-repo \
  --repo /path/to/vllm-ascend \
  --file vllm_ascend/ops/triton/activation/swiglu_quant.py \
  --file vllm_ascend/worker/model_runner_v1.py \
  --eval-cmd "python3 bench_train.py" \
  --heldout-cmd "python3 bench_heldout.py" \
  --base-url http://<VLLM_ASCEND_HOST>:8000/v1 --model <MODEL_NAME>
```

---

## Verified v0.5.0 Benchmarks (Live CPU Baseline)

Measured locally on Python 3.9.6 (`39 / 39` unit & E2E tests PASS). Live NPU targets automatically detect `torch_npu` (`npu_live`) on Ascend hosts and label CPU runs transparently (`cpu_roofline_dryrun` / `cpu_functional_verify`).

| Mode / Target | Seed | Evolved / Final | Key Verified Signal |
| --- | ---: | ---: | --- |
| `evolve-islands` (`vllm_ascend_triton_attention`) | `0.5000` | `0.7224` (`+44.5%`) | Held-out `0.7533` (`3.05x` Vector-Cube roofline speedup); 192 KB UB cap + `max_abs_err <= 1.94e-16 <= 1e-4`; pre-filters `7/11` duplicate evals (`div_H=0.656`) |
| `self-improve` (`MetaRSIEvolver`) | `0.4380` | `0.4980` (`2 promotions`) | Recursive lineage `meta_g00 -> meta_g01 -> meta_g02`; AST guard blocks mutable-global meta-policy |
| `self-play` (`SelfPlayCoevolver`) | `0.6558` | `0.6907` (frozen anchor) | Admits `5/6` Oracle-verified tasks; emits dual `challenger_rlvr.jsonl` + `solver_rlvr.jsonl` |
| `rsi-loop` (`WeightClosedLoop`) | `ckpt_theta_0` | `ckpt_theta_1` | Live `/v1/load_lora_adapter` promotion (`+12.9%`, `p=0.0156`) + auto-rollback on quality collapse |
| `vllm_ascend_aclgraph_hotswap` | `0.1732` | `0.7127` (`+311.6%`) | Held-out `0.7041`; selective recapture budget & mutation gate |
| `vllm_ascend_kv_tiering` | `0.2998` | `0.9281` (`+209.6%`) | Held-out `0.9166`; pinned block protection & HBM overflow gate |
| `vllm_ascend_triton` | `0.5545` | `0.9090` (`+63.9%`) | Ascend 192 KB UB cap (`cpu_roofline_dryrun`; `npu_live` hook ready) |
| `vllm_ascend_rmsnorm_fusion` | `0.4988` | `0.7105` (`+42.4%`) | Held-out `0.7209` (~2.58x timed speedup); FP32 `atol <= 1e-5` & `cos >= 0.9999` |
| `vllm_scheduler` | `0.5349` | `0.6040` (`+12.9%`) | Held-out `0.4589 -> 0.5449`; decode stall `8.9% -> 0.0%` |
| `self_play_swe` | `0.0000` | `1.0000` (PASS) | Repairs KV allocator off-by-one + atomic OOM rollback |
| `evolve-repo` (`git_repo`) | repo-defined | repo-defined | Multi-file detached `git worktree` + combined `git apply --check`-verified `best_patch.diff` |

---

## CLI Command Reference

| Command | Purpose |
| --- | --- |
| `infer-evolve evolve-islands` | AdaEvolve velocity-EMA/UCB1 multi-island allocator + AST semantic clone pre-filter |
| `infer-evolve self-improve` | Darwin/HGM recursive meta-self-improvement on InferEvolve's own policy |
| `infer-evolve self-play` | Challenger ⇄ Solver co-evolution with Oracle & frozen held-out anchors |
| `infer-evolve rsi-loop` | Outer-round weight-closed-loop RSI with trainer hook, LoRA reload & auto-rollback |
| `infer-evolve evolve-repo` | Single- or multi-file evolution inside any real Git checkout via `git worktree` |
| `infer-evolve demo` / `run` | Parallel (`--workers`) & crash-safe resumable (`--resume`) evolutionary optimization |
| `infer-evolve probe-server` | Live OpenAI-compatible SSE TTFT/TPOT/P95 & accuracy-lock probe |
| `infer-evolve hardware-check` | Ascend `npu-smi` & NVIDIA `nvidia-smi` health, thermal, and busy-memory safety gate |
| `infer-evolve guard` | Standalone `vllm_ascend` AST redline & anti-brittle verifier linter |
| `infer-evolve sandbox-server` | Decoupled HTTP sandbox worker for `RemoteHTTPSandbox` |

---

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/custom_target_example.py
```

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
