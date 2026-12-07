# InferEvolve

**True Recursive Self-Improvement (RSI) Engine for LLM Inference Frameworks (`vLLM-Ascend`, `vLLM`, `SGLang`)**

[English](README.md) | [中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-green.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/Version-0.7.0-blue.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

**InferEvolve** unifies **true Recursive Self-Improvement (RSI) closed loops**, **production live LLM + vLLM-Ascend MVE-0 harnesses**, **equal-budget Evolution vs Best-of-N benchmarking**, and **adaptive multi-island evolutionary search** — running on pure Python >= 3.9 standard library:

1. **SpecDecode Joint Train ⇄ Infer Auto-Adaptation RSI (`infer-evolve inspect-specdecode` / `adapt-specdecode`)** — Three-layer closed-loop auto-adaptation for new LLM models across **DSpark / DFlash2 / DFlash / DSpine / XPress / EAGLE-3 / MTP** spanning training (`verl-SpeCo` / `Speculators`) and inference (`vLLM` / `vLLM-Ascend`): (a) **Layer-1 `ModelFingerprintInspector`** scans `config.json` + safetensors index/headers (pure stdlib, zero weight load) to catch `NO_FINAL_NORM` + decoy norm keys, nested `text_config`, non-default `head_dim`, 1M-context RoPE pre-allocation OOM, hybrid KV banks (`QSA/GDN/PLE/MLA/DSA`), and non-standard Ascend quant indexes; (b) **Layer-2 `TrainInferContractVerifier`** enforces 14 L0 train↔infer contracts (bare DFlash2 selector codebooks, servable cold-start `model_type`, hybrid KV private-bank isolation, FIA/QSA host `query_start_loc` sync, `triton-ascend` FP64/`log1p`/192 KiB UB redlines, dual-baseline `vllm_version_is`) plus a **real pure-stdlib 2-layer L1 synthetic forward → train → export → `AutoWeightsLoader` round-trip** with counterfactual anti-fake-green checks; (c) **Layer-3 `SpecDecodeAutoAdaptTarget`** co-evolves aux-layer selection, drafter family, loss weights, Bubble-Time drift protection, AdaptiveVerification, and ACLGraph/UB policies via `AdaEvolve` + `PairedABBAPermutation` AB/BA adjudication, emitting ready-to-run `verl-SpeCo` + `vLLM-Ascend` recipes and an offline bilingual CN/EN HTML report.
2. **Production MVE-0 Live LLM + vLLM-Ascend Harness (`infer-evolve evolve-vllm`)** — `LiveLLMCodeMutator` connects to any OpenAI-compatible `/v1/chat/completions` endpoint with `HybridModelRouter` weak/strong escalation on stagnation or generation interval, `SEARCH/REPLACE` + fenced Python/JSON parsing, `ast.parse`/`json.loads` pre-checks with automatic repair retries, token/latency telemetry, and deterministic offline fallback. Paired with `LiveVLLMServingTarget` streaming real SSE TTFT/TPOT/P50/P95/tok/s across configurable concurrency sweeps (`1,2,4,8` supporting the `1k/1k` profile), enforcing a strict C-Eval exactness floor (`exact`/`contains`/`regex`, rejecting fast-but-wrong outputs & `ignore_eos=True`), pre/post `HardwareSafetyGate`, and `PairedABBAPermutation` baseline-vs-candidate adjudication.
2. **Equal-Budget Evolution vs Best-of-N Comparator (`infer-evolve compare-bon`)** — `BestOfNComparator` runs controlled paired-seed trials pitting **Evolution (AdaEvolve multi-island + HGM CMP + AST `SemanticRejectionFilter`)** against **Best-of-N independent sampling** under an identical evaluation call cap, reporting paired win rate, score delta, pre-eval clone savings, wall-clock & per-eval efficiency, and exporting JSON + standalone bilingual CN/EN HTML report cards.
3. **AdaEvolve Adaptive Multi-Island Engine + Semantic Pre-Filter (`infer-evolve evolve-islands`)** — `AdaIslandManager` reallocates evaluation budgets dynamically via per-island improvement-velocity EMA + UCB1/softmax with reserved exploration floors, periodic ring/best-to-worst elite migration with duplicate suppression, and Shannon diversity entropy (`snapshot()`). Paired with ShinkaEvolve-style `SemanticRejectionFilter` (AST alpha-renaming + structural AST n-gram Jaccard + TF-IDF trigram cosine) to reject syntactic clones *before* expensive sandbox execution.
4. **Darwin / HGM Recursive Meta-Self-Improvement (`infer-evolve self-improve`)** — `MetaRSIEvolver` mutates, AST-audits, and benchmarks **InferEvolve's own search & selection meta-policy** across real train + held-out inference targets, enforcing strict monotonic promotion (`meta_g00 -> meta_g01 -> meta_g02`) and logging the full self-modification lineage (`meta_lineage.jsonl`).
5. **Challenger ⇄ Solver Self-Play Co-Evolution (`infer-evolve self-play`)** — `SelfPlayCoevolver` (AZR / R-Zero / Twinkle paradigm) co-evolves an adversarial **Challenger** (synthesizing Oracle-verified workloads rewarded in the learnability sweet spot × TF-IDF novelty) against a **Solver** protected by **frozen held-out anchors**, exporting dual `challenger_rlvr.jsonl` + `solver_rlvr.jsonl`.
6. **Weight-Closed-Loop RSI Coordinator (`infer-evolve rsi-loop`)** — Orchestrates `Rollout -> Dead-Group RLVR Filter -> TrainerHook (ms-swift OPSD / verl GRPO / twinkle) -> Live LoRA Hot-Reload (/v1/load_lora_adapter) -> Frozen-Anchor AB/BA Adjudicator`, automatically **rolling back** live serving weights whenever a checkpoint fails quality or regression gates.
7. **Ascend NPU Kernel & Production Inference Toolkit** — Includes `vllm_ascend_triton_attention` (Ascend 910B / Atlas A3 blocked PagedAttention + Vector-Cube overlap + 192 KB UB gate + `1e-4` online-softmax accuracy lock), multi-file atomic `git worktree` repo evolution (`evolve-repo` emitting `git apply`-ready `best_patch.diff`), zero-restart `LiveHotSwapRuntime` + `GraphEpochGuard` (`StaleGraphError`), `HybridModelRouter`, Ascend `npu-smi` & `nvidia-smi` `HardwareSafetyGate`, live SSE `probe-server`, decoupled `sandbox-server`, and offline bilingual EN/中文 HTML dashboards.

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

# 0) SpecDecode Auto-Adaptation: Layer-1/2 model fingerprint + contract audit & Layer-3 RSI loop
PYTHONPATH=src python3 -m infer_evolve.cli inspect-specdecode \
  --profile qwen4_35b_a3b --drafter dflash2
PYTHONPATH=src python3 -m infer_evolve.cli adapt-specdecode \
  --profile qwen4_35b_a3b --drafter auto --concurrency 1,2,4,8 --budget 8 --islands 3 \
  --output-dir outputs/specdecode_qwen4

#    Or inspect & adapt any local Hugging Face model directory directly:
# PYTHONPATH=src python3 -m infer_evolve.cli adapt-specdecode \
#   --model-dir <TARGET_MODEL_DIR> --drafter auto --output-dir outputs/specdecode_custom

# 1) MVE-0 Live vLLM/vLLM-Ascend serving evolution (offline --mock-demo OR point at live server)
PYTHONPATH=src python3 -m infer_evolve.cli evolve-vllm \
  --mock-demo --concurrency 1,2,4,8 --budget 6 --min-accuracy 0.95 \
  --output-dir outputs/mve0_vllm

#    Or target a live Ascend vLLM-Ascend endpoint directly (1k/1k × c=1,2,4,8):
# PYTHONPATH=src python3 -m infer_evolve.cli evolve-vllm \
#   --vllm-base http://<SERVER_HOST>:8000/v1 --vllm-model <MODEL_NAME> \
#   --llm-base http://<LLM_HOST>:8001/v1 --llm-model <CODER_MODEL> \
#   --concurrency 1,2,4,8 --input-tokens 1024 --budget 12 --min-accuracy 0.95

# 2) Equal-budget Evolution vs Best-of-N benchmark (writes JSON + bilingual CN/EN HTML card)
PYTHONPATH=src python3 -m infer_evolve.cli compare-bon \
  --target vllm_ascend_triton_attention --budget 8 --trials 3 --islands 3 \
  --output-dir outputs/bon_compare

# 3) AdaEvolve adaptive multi-island + AST semantic pre-filter on Ascend PagedAttention
PYTHONPATH=src python3 -m infer_evolve.cli evolve-islands \
  --target vllm_ascend_triton_attention --islands 3 --generations 3 --children 4 \
  --output-dir outputs/ada_triton_attn

# 4) Darwin/HGM recursive meta-self-improvement (evolves InferEvolve's own policy)
PYTHONPATH=src python3 -m infer_evolve.cli self-improve \
  --meta-generations 2 --candidates 2 --output-dir outputs/meta_rsi

# 5) Challenger <-> Solver self-play co-evolution (dual RLVR datasets + rsi_report.html)
PYTHONPATH=src python3 -m infer_evolve.cli self-play \
  --rounds 2 --tasks-per-round 3 --children 3 --output-dir outputs/self_play

# 6) Weight-closed-loop RSI (rollout -> RLVR -> train hook -> live LoRA reload -> AB/BA gate)
PYTHONPATH=src python3 -m infer_evolve.cli rsi-loop \
  --target vllm_scheduler --rounds 2 --output-dir outputs/weight_rsi

# 7) Multi-file real Git repository evolution on vLLM-Ascend / vLLM / SGLang
PYTHONPATH=src python3 -m infer_evolve.cli evolve-repo \
  --repo /path/to/vllm-ascend \
  --file vllm_ascend/ops/triton/activation/swiglu_quant.py \
  --file vllm_ascend/worker/model_runner_v1.py \
  --eval-cmd "python3 bench_train.py" \
  --heldout-cmd "python3 bench_heldout.py" \
  --base-url http://<SERVER_HOST>:8000/v1 --model <MODEL_NAME>
```

---

## Verified v0.7.0 Benchmarks (Local CPU + Local SSE Mock Baseline)

Measured locally on BOTH Python 3.9.6 and Python 3.12 (`51 / 51` unit & E2E tests PASS, 0 failures, 0 warnings). Live physical Ascend NPU verification awaits an authorized Ascend server; live NPU targets automatically detect `torch_npu` / `npu-smi` on Ascend hosts and label CPU/dry-run/mock executions transparently.

| Mode / Target | Seed | Evolved / Final | Key Verified Signal |
| --- | ---: | ---: | --- |
| `adapt-specdecode` (`specdecode_auto_adapt`) | `0.3205` | `0.8744` (`+172.8%`) | Train (`Qwen4-35B-A3B`/`DS-V4.1`/`Qwen3-8B`): `3.81x` speedup, `AL=5.62`; Unseen held-out (`GLM-5-DSA`/`Gemma4-27B`): `0.7399` (`3.20x`); `5/5` L0+L1 contracts (`max_logit_err=0.0`, counterfactual norm err `18.86`); `PairedABBAPermutation` `PASS`; BoN `2W/1T/0L` (`1.56x` eval efficiency, `73.6%` clone savings) |
| `evolve-vllm --mock-demo` (`live_vllm_serving`) | `0.8012` | `0.8907` (`+11.2%`) | Concurrency `1,2,4,8`; held-out `0.8952`; C-Eval floor `1.00 >= 0.95`; `PairedABBAPermutation` `PASS` (`+11.05%`, `CI95=[+10.88%, +11.23%]`, `p=0.0156`) |
| `compare-bon` (`vllm_ascend_triton_attention`) | `0.5000` | `0.7224` vs BoN `0.6637` | Equal budget (`8` evals × `3` paired trials): `100%` win rate (`3/3`), delta `+0.0587`, pre-eval clone savings `77/96` (`80.2%`), eval efficiency `2.17x` (`0.61s` vs `0.69s`) |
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
| `infer-evolve inspect-specdecode` | Layer-1/2 target model fingerprint (`config.json` + safetensors) & bidirectional Train⇄Infer contract audit |
| `infer-evolve adapt-specdecode` | End-to-end Layer-1/2/3 SpecDecode Train⇄Infer RSI auto-adaptation with recipes, blueprint & bilingual HTML report |
| `infer-evolve evolve-vllm` | MVE-0 live OpenAI-compatible vLLM / vLLM-Ascend SSE serving evolution with C-Eval guard & AB/BA adjudication |
| `infer-evolve compare-bon` | Equal-budget Evolution (AdaEvolve + HGM CMP + AST filter) vs Best-of-N comparator with JSON & bilingual HTML report |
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
