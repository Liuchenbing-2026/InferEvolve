# InferEvolve

**Multi-File Git Worktree Evolution + Zero-Restart Hot-Swap + Hybrid Multi-Model Routing + NPU/GPU Thermal Guard + AB/BA Adjudication + Weight-Level RLVR Engine for LLM Inference Frameworks (`vLLM-Ascend`, `vLLM`, `SGLang`)**

[English](README.md) | [中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-green.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/Version-0.3.0-blue.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

**InferEvolve** closes the complete **two-way Recursive Self-Improvement (RSI) flywheel** for LLM inference engines using only Python >= 3.9 standard library:

1. **Multi-File Atomic Git Worktree Evolution (`evolve-repo`)** — Point `InferEvolve` at one or multiple related files (`--file a.py --file b.py`) in any local `vLLM-Ascend`, `vLLM`, or `SGLang` checkout. Every candidate executes in an isolated detached `git worktree` (0 pollution to your main tree), audits every `.py` file with `InferenceASTGuard`, and exports a combined `git apply`-ready `best_patch.diff`.
2. **Quality-Diversity Evolution + Hybrid Multi-Model Routing** — Multi-island **2D MAP-Elites** + **HGM CMP** + virtual-loss **UCB1 bandit** + pure-Python **TF-IDF / Union-Find novelty** + persistent **SIM ledger**, paired with **`HybridModelRouter`** (routing different mutator arms to fast local coder models vs. frontier reasoning models with automatic failover), `ThreadPoolExecutor` concurrency (`--workers`), and atomic `fsync` checkpoint/resume (`--resume`).
3. **Zero-Restart Transactional Hot-Swap (`LiveHotSwapRuntime`)** — Atomic code swaps with instant rollback and monotonic **`GraphEpochGuard`** blocking stale ACLGraph / CUDA Graph replays (`StaleGraphError`).
4. **Hardware Telemetry Safety Gate + AB/BA Adjudicator + Live SSE Probe** — `infer-evolve hardware-check` parses real Ascend `npu-smi info` (A3 `910_9391` dual-die, `910B*`, `910 ProB`, Atlas 300I DUO, process memory) and `nvidia-smi` to block `Alarm`, overheated, or busy cards; `ABBAInterleavedAdjudicator` delivers drift-free bootstrap 95% CI + exact permutation p-values + lossy `QualityGate` (`PASS`/`FAIL`/`INCONCLUSIVE`); `probe-server` measures live SSE TTFT / TPOT / P95 / tok/s with frozen-baseline output SHA-256 locking.
5. **Decoupled Remote Sandbox, Offline Bilingual Dashboard & Weight-Level RLVR Bridge** — Runnable `infer-evolve sandbox-server`, interactive EN/中文 SVG dashboard (`evolution_report.html` with fitness curve, 2D MAP-Elites heatmap, and best diff), and dead-group-filtered GRPO / OPSD / RLSD export (`rlvr_trajectories.jsonl` + `recipes/verl_grpo.sh` & `recipes/ms_swift_opsd.sh`).

---

## Architecture

```mermaid
flowchart LR
    A["IslandArchive\nMAP-Elites 2D + HGM CMP"] --> B["UCB1MutatorBandit\nVirtual-Loss Arm Routing"]
    M["SIMLedger + Checkpoint\nAtomic Resume"] --> B
    B --> C["HybridModelRouter\nFast Coder + Frontier Reasoner\nwith Auto-Failover"]
    C --> D["Multi-File Atomic Patcher\n+ Combined best_patch.diff"]
    D --> E["Gate 1: InferenceASTGuard\nPer-File vLLM-Ascend Redlines +\nAnti-Brittle Verifier AST"]
    E --> F["Gate 2 & 3: HardwareSafetyGate +\nGit Worktree / LiveHotSwap / HTTP Sandbox\n+ AB/BA Adjudicator + SSE Probe"]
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

# Check runtime, hardware readiness, and built-in targets
PYTHONPATH=src python3 -m infer_evolve.cli doctor
PYTHONPATH=src python3 -m infer_evolve.cli hardware-check
PYTHONPATH=src python3 -m infer_evolve.cli list-targets

# Run parallel offline evolution (emits best_patch.diff, checkpoint.json, evolution_report.html)
PYTHONPATH=src python3 -m infer_evolve.cli demo \
  --target vllm_ascend_rmsnorm_fusion \
  --generations 3 \
  --children 3 \
  --workers 3 \
  --output-dir outputs/demo_rmsnorm
```

---

## Multi-File Git Repository Evolution (`vLLM-Ascend` / `vLLM` / `SGLang`)

```bash
PYTHONPATH=src python3 -m infer_evolve.cli evolve-repo \
  --repo /path/to/vllm-ascend \
  --file vllm_ascend/ops/triton/activation/swiglu_quant.py \
  --file vllm_ascend/worker/model_runner_v1.py \
  --eval-cmd "python3 bench_train.py" \
  --heldout-cmd "python3 bench_heldout.py" \
  --base-url http://<VLLM_ASCEND_HOST>:8000/v1 \
  --model <MODEL_NAME> \
  --workers 2 \
  --output-dir outputs/vllm_ascend_multifile
```

All candidate evaluations run inside ephemeral detached `git worktree`s and emit a combined `git apply`-verified `best_patch.diff` without touching your working tree.

---

## Built-In Targets (Live CPU Verification Baseline, v0.3.0)

Measured locally on Python 3.9.6 (`3 generations x 3 children`, offline deterministic mutator). Live NPU targets automatically detect `torch_npu` (`npu_live`) on Ascend nodes and clearly label CPU-only runs (`cpu_roofline_dryrun` / `cpu_functional_verify`).

| Target | Mode | Seed Score | Best Evolved | Key Verification Signal |
| --- | --- | ---: | ---: | --- |
| `vllm_ascend_aclgraph_hotswap` | Selective ACLGraph bucket recapture | `0.1732` | `0.7127` (`+311.6%`) | Held-out `0.7041`; enforces recapture pause budget & mutation gate |
| `vllm_ascend_kv_tiering` | HBM / Host DRAM / Evict KV prefix tiering | `0.2998` | `0.9281` (`+209.6%`) | Held-out `0.9166`; protects pinned blocks & blocks HBM overflow |
| `vllm_ascend_triton` | `cpu_roofline_dryrun` (`npu_live` hook ready) | `0.5545` | `0.9090` (`+63.9%`) | Strictly obeys Ascend 192 KB UB cap across train + held-out shapes |
| `vllm_ascend_rmsnorm_fusion` | `cpu_functional_verify` (`npu_live`/`cuda_live` ready) | `0.4988` | `0.7105` (`+42.4%`) | Held-out `0.7209` (~2.58x timed speedup); FP32 `atol <= 1e-5` & `cos >= 0.9999` lock |
| `vllm_scheduler` | Deterministic chunked-prefill KV sim | `0.5349` | `0.6040` (`+12.9%`) | Held-out `0.4589 -> 0.5449`; decode stall `8.9% -> 0.0%`; AST blocks global cache |
| `self_play_swe` | Isolated SWE verifier | `0.0000` | `1.0000` (PASS) | Repairs KV allocator off-by-one + atomic OOM rollback; anti-brittle AST gate |
| `git_repo` (`evolve-repo`) | Single & multi-file `git worktree` isolation | repo-defined | repo-defined | Emits combined `git apply --check`-verified `best_patch.diff` with clean main tree |

---

## Hybrid Multi-Model Routing, Hardware Safety Gate & AB/BA Adjudication

```python
from infer_evolve import (
    ABBAInterleavedAdjudicator,
    HardwareSafetyGate,
    HybridModelRouter,
    QualityGate,
    collect_hardware_telemetry,
)

# 1) Pre-benchmark Ascend NPU / GPU safety gate (blocks Alarm, >82C, or busy cards)
backend, devices = collect_hardware_telemetry("auto")
check = HardwareSafetyGate(max_temp_c=82.0, max_foreign_mem_mb=2048).evaluate(backend, devices)
assert check.ready, check.reasons

# 2) Hybrid multi-model routing with automatic failover
router = HybridModelRouter.from_endpoint_specs(
    {
        "fast_coder": {"base_url": "http://<CODER_HOST>:8001/v1", "model": "<CODER_MODEL>"},
        "frontier": {"base_url": "http://<REASONER_HOST>:8002/v1", "model": "<REASONER_MODEL>"},
    },
    default_route="fast_coder",
    fallback_order=("fast_coder",),
)

# 3) Drift-resistant AB/BA statistical adjudication with lossy quality gate
adj = ABBAInterleavedAdjudicator(
    higher_is_better=False,
    min_relative_gain=0.05,
    quality_gate=QualityGate(min_relative_ratio=0.995),
)
```

---

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/custom_target_example.py
```

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
