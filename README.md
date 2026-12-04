# InferEvolve

**Evolutionary Search + Zero-Restart Hot-Swap + Real Git Worktree Evolution + AB/BA Adjudication + Weight-Level RLVR Engine for LLM Inference Frameworks (`vLLM-Ascend`, `vLLM`, `SGLang`)**

[English](README.md) | [中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-green.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/Version-0.2.0-blue.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

**InferEvolve** closes the full **two-way Recursive Self-Improvement (RSI) flywheel** for LLM inference engines without heavy runtime dependencies:

1. **Real Git Repo Worktree Evolution (`evolve-repo`)** — Point `InferEvolve` at any local `vLLM-Ascend`, `vLLM`, or `SGLang` checkout; every candidate runs inside an ephemeral isolated `git worktree` (never dirtying your main tree) and exports a `git apply`-ready `best_patch.diff`.
2. **Quality-Diversity Evolutionary Search (Parallel + Crash-Safe Resume)** — Multi-island **2D MAP-Elites** + **HGM Clade-Metaproductivity (CMP)** + virtual-loss **UCB1 bandit** + pure-Python sublinear **TF-IDF / Union-Find novelty** + persistent **SIM ledger**, with `ThreadPoolExecutor` concurrency (`--workers`) and atomic `fsync` checkpoint/resume (`--resume`).
3. **Zero-Restart Transactional Hot-Swap (`LiveHotSwapRuntime`)** — Atomic code swaps with instant rollback, `vllm_ascend` AST engineering redlines, and monotonic **`GraphEpochGuard`** blocking stale ACLGraph / CUDA Graph replays (`StaleGraphError`).
4. **Drift-Resistant AB/BA Adjudicator & Live SSE Serving Probe** — Balanced AB/BA paired trials with bootstrap 95% CI, exact randomization p-values, lossy quality tolerance gates (`PASS` / `FAIL` / `INCONCLUSIVE`), plus `infer-evolve probe-server` streaming real TTFT / TPOT / P95 / tok/s with frozen-baseline output locking.
5. **Decoupled Remote Sandbox, Offline Bilingual Dashboard & Weight-Level RLVR Bridge** — Runnable `infer-evolve sandbox-server`, interactive EN/中文 SVG dashboard (`evolution_report.html` with fitness curve, 2D MAP-Elites heatmap, and unified diff), and filtered GRPO / OPSD / RLSD export (`rlvr_trajectories.jsonl` + `recipes/verl_grpo.sh` & `recipes/ms_swift_opsd.sh`).

---

## Architecture

```mermaid
flowchart LR
    A["IslandArchive\nMAP-Elites 2D + HGM CMP"] --> B["UCB1MutatorBandit\nVirtual-Loss Routing"]
    M["SIMLedger + Checkpoint\nAtomic Resume"] --> B
    B --> C["Parallel Worker Pool\nLLMClient (vLLM-Ascend / vLLM / SGLang)"]
    C --> D["Search/Replace Patcher\n+ best_patch.diff"]
    D --> E["Gate 1: InferenceASTGuard\nvLLM-Ascend Redlines +\nAnti-Brittle Verifier AST"]
    E --> F["Gate 2 & 3: Git Worktree /\nLiveHotSwapRuntime / RemoteHTTP Sandbox\n+ AB/BA Adjudicator + SSE Probe"]
    F --> G["NoveltyScorer\nTF-IDF + Union-Find Spread"]
    G --> A
    G --> M
    A --> H["RLVRDatasetExporter\nverl GRPO / ms-swift OPSD\n+ Bilingual HTML Dashboard"]
```

---

## Quickstart (Zero Core Dependencies, 5 Seconds)

```bash
git clone <YOUR_REPO_URL> infer-evolve
cd infer-evolve

# Inspect environment & built-in targets
PYTHONPATH=src python3 -m infer_evolve.cli doctor
PYTHONPATH=src python3 -m infer_evolve.cli list-targets

# Parallel offline evolution with atomic checkpointing & bilingual SVG dashboard
PYTHONPATH=src python3 -m infer_evolve.cli demo \
  --target vllm_ascend_kv_tiering \
  --generations 3 \
  --children 3 \
  --workers 3 \
  --output-dir outputs/demo_kv
```

Every run writes:
- `best_candidate.py` & `best_patch.diff` (`git apply`-ready patch from seed to best)
- `evolution_report.html` (standalone offline EN/中文 dashboard with fitness curve, 2D MAP-Elites heatmap, and best diff)
- `checkpoint.json` (atomic crash-safe resume state for `--resume`)
- `sim_ledger.jsonl` (continual Self-Improvement Memory trace)
- `rlvr_trajectories.jsonl` (dead-group-filtered GRPO / OPSD / RLSD trajectories with privileged `teacher_prompt`)
- `run_summary.json`

---

## Evolving a Real `vLLM-Ascend` / `vLLM` / `SGLang` Git Repository

```bash
PYTHONPATH=src python3 -m infer_evolve.cli evolve-repo \
  --repo /path/to/vllm-ascend \
  --file vllm_ascend/ops/triton/activation/swiglu_quant.py \
  --eval-cmd "python3 bench_train.py" \
  --heldout-cmd "python3 bench_heldout.py" \
  --base-url http://<VLLM_ASCEND_HOST>:8000/v1 \
  --model <MODEL_NAME> \
  --workers 2 \
  --output-dir outputs/vllm_ascend_evolve
```

All candidate patches execute inside ephemeral detached `git worktree`s that are automatically removed after evaluation; your main checkout stays 100% clean.

---

## Live SSE Serving Probe & AB/BA Statistical Adjudication

```bash
# 1) Record a frozen baseline receipt (TTFT / TPOT / P95 / tok/s + output SHA-256 hashes)
PYTHONPATH=src python3 -m infer_evolve.cli probe-server \
  --base-url http://<VLLM_ASCEND_HOST>:8000/v1 \
  --model <MODEL_NAME> \
  --save-receipt outputs/baseline_receipt.json

# 2) Verify candidate server against frozen baseline outputs
PYTHONPATH=src python3 -m infer_evolve.cli probe-server \
  --base-url http://<VLLM_ASCEND_HOST>:8000/v1 \
  --model <MODEL_NAME> \
  --baseline-receipt outputs/baseline_receipt.json
```

```python
from infer_evolve import ABBAInterleavedAdjudicator, QualityGate

adj = ABBAInterleavedAdjudicator(
    higher_is_better=False,  # lower latency_ms is better
    min_relative_gain=0.05,
    quality_gate=QualityGate(min_relative_ratio=0.995),
)
report = adj.run(measure_baseline, measure_candidate, num_pairs=6, warmup_runs=1)
print(report.verdict, report.reason)  # PASS | FAIL | INCONCLUSIVE
```

---

## Built-In Targets (Live CPU Dry-Run Baseline, v0.2.0)

Measured locally on Python 3.9.6 (`3 generations x 3 children`, offline deterministic mutator). `vllm_ascend_triton` automatically detects `torch_npu` (`npu_live`) on Ascend NPU hosts and labels CPU-only runs transparently as `cpu_roofline_dryrun`.

| Target | Mode | Seed Score | Best Evolved | Key Verification Signal |
| --- | --- | ---: | ---: | --- |
| `vllm_ascend_aclgraph_hotswap` | Selective ACLGraph bucket recapture | `0.1732` | `0.7127` (`+311.6%`) | Held-out `0.7041`; enforces recapture pause budget & mutation gate |
| `vllm_ascend_kv_tiering` | HBM / Host DRAM / Evict KV prefix tiering | `0.2998` | `0.9281` (`+209.6%`) | Held-out `0.9166`; protects pinned blocks & blocks HBM overflow |
| `vllm_ascend_triton` | `cpu_roofline_dryrun` (`npu_live` hook ready) | `0.5545` | `0.9090` (`+63.9%`) | Strictly obeys Ascend 192 KB UB cap across train + held-out shapes |
| `vllm_scheduler` | Deterministic chunked-prefill KV sim | `0.5349` | `0.6040` (`+12.9%`) | Held-out `0.4589 -> 0.5449`; decode stall `8.9% -> 0.0%`; AST blocks global cache |
| `self_play_swe` | Isolated SWE verifier | `0.0000` | `1.0000` (PASS) | Repairs KV allocator off-by-one + atomic OOM rollback; anti-brittle AST gate |
| `git_repo` (`evolve-repo`) | Real `git worktree` isolation | repo-defined | repo-defined | Emits `git apply --check`-verified `best_patch.diff` without touching main checkout |

---

## Decoupled Remote Sandbox & Weight-Level RLVR Loop

```bash
# Start decoupled HTTP sandbox worker on your container/NPU host
PYTHONPATH=src python3 -m infer_evolve.cli sandbox-server --host 0.0.0.0 --port 9100 --api-key "<TOKEN>"
```

Feed `rlvr_trajectories.jsonl` back into weight post-training using [recipes/ms_swift_opsd.sh](recipes/ms_swift_opsd.sh) or [recipes/verl_grpo.sh](recipes/verl_grpo.sh).

---

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/custom_target_example.py
```

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
