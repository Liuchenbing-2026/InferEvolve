# InferEvolve

**Evolutionary Search + Zero-Restart Hot-Swap + Weight-Level RLVR Engine for LLM Inference Frameworks (`vLLM-Ascend`, `vLLM`, `SGLang`)**

[English](README.md) | [中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-green.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

**InferEvolve** closes the full **two-way Recursive Self-Improvement (RSI) flywheel** for LLM inference engines:

1. **Evolutionary Code & Policy Discovery** — Multi-island **2D MAP-Elites** + **HGM Clade-Metaproductivity (CMP)** + parallel virtual-loss **UCB1 bandit** + pure-Python sublinear **TF-IDF / Union-Find novelty** + persistent **Self-Improvement Memory (SIM)**.
2. **Zero-Restart Transactional Hot-Swap (`LiveHotSwapRuntime`)** — Atomic code swaps with instant rollback, `vllm_ascend` AST engineering redlines, and monotonic **`GraphEpochGuard`** blocking stale ACLGraph / CUDA Graph replays without multi-minute weight reloads.
3. **Decoupled Remote Sandbox + Weight-Level RLVR Bridge** — Ships a runnable `infer-evolve sandbox-server` HTTP worker, an offline bilingual HTML evolution dashboard (`evolution_report.html`), and filtered GRPO / OPSD / RLSD trajectory export (`rlvr_trajectories.jsonl` + `recipes/verl_grpo.sh` & `recipes/ms_swift_opsd.sh`).

---

## Architecture

```mermaid
flowchart LR
    A["IslandArchive\nMAP-Elites 2D + HGM CMP"] --> B["UCB1MutatorBandit\nVirtual-Loss Strategy Routing"]
    M["SIMLedger\nContinual Memory & Failures"] --> B
    B --> C["LLMClient\nvLLM-Ascend / vLLM / SGLang\nor Offline Demo Mutator"]
    C --> D["Search/Replace Patcher\nUnified Diff"]
    D --> E["Gate 1: InferenceASTGuard\nvLLM-Ascend Redlines +\nAnti-Brittle Verifier AST"]
    E --> F["Gate 2 & 3: LiveHotSwapRuntime /\nSubprocess or RemoteHTTP Sandbox\nTrain + Held-Out + Mutation Gate"]
    F --> G["NoveltyScorer\nTF-IDF + Union-Find Spread"]
    G --> A
    G --> M
    A --> H["RLVRDatasetExporter\nverl GRPO / ms-swift OPSD\n+ Bilingual HTML Dashboard"]
```

---

## Quickstart (Zero Core Dependencies, 5 Seconds)

Core `InferEvolve` runs on Python >= 3.9 standard library alone:

```bash
git clone <YOUR_REPO_URL> infer-evolve
cd infer-evolve

# Check environment & built-in targets
PYTHONPATH=src python3 -m infer_evolve.cli doctor
PYTHONPATH=src python3 -m infer_evolve.cli list-targets

# Run an end-to-end offline evolution demo (also emits evolution_report.html)
PYTHONPATH=src python3 -m infer_evolve.cli demo \
  --target vllm_ascend_aclgraph_hotswap \
  --generations 3 \
  --children 3 \
  --output-dir outputs/demo_aclgraph
```

Or install as an editable package:

```bash
pip install -e .
infer-evolve demo --target vllm_scheduler --generations 3 --children 3
```

Every run writes:
- `best_candidate.py` — highest-scoring verified candidate passing AST, held-out, and mutation gates
- `evolution_report.html` — standalone offline EN/中文 interactive SVG dashboard
- `sim_ledger.jsonl` — continual Self-Improvement Memory trace
- `rlvr_trajectories.jsonl` — non-dead-group GRPO / OPSD / RLSD dataset with privileged `teacher_prompt`
- `run_summary.json` — structured metrics for CI and downstream pipelines

---

## Built-In Targets (Live CPU Dry-Run Baseline)

Measured on Python 3.9.6 (`3 generations x 3 children`, offline deterministic mutator). `vllm_ascend_triton` automatically detects `torch_npu` (`npu_live`) on Ascend NPU hosts and labels CPU runs transparently as `cpu_roofline_dryrun`.

| Target | Mode | Seed Score | Best Evolved | Key Verification Signal |
| --- | --- | ---: | ---: | --- |
| `vllm_ascend_aclgraph_hotswap` | Selective ACLGraph bucket recapture | `0.1732` | `0.7127` (`+311.6%`) | Held-out `0.7041`; enforces recapture pause budget & mutation gate |
| `vllm_ascend_triton` | `cpu_roofline_dryrun` (`npu_live` hook ready) | `0.5545` | `0.9090` (`+63.9%`) | Strictly obeys Ascend 192 KB UB cap across train + held-out shapes |
| `vllm_scheduler` | Deterministic chunked-prefill KV sim | `0.5349` | `0.6040` (`+12.9%`) | Held-out `0.4589 -> 0.5449`; decode stall `8.9% -> 0.0%`; AST blocks global cache |
| `self_play_swe` | Isolated SWE verifier | `0.0000` | `1.0000` (PASS) | Repairs KV allocator off-by-one + atomic OOM rollback; anti-brittle AST gate |

---

## Zero-Restart Transactional Hot-Swap API

```python
from infer_evolve import LiveHotSwapRuntime, StaleGraphError

rt = LiveHotSwapRuntime(
    "policy",
    "def policy(x):\n    return x + 1\n",
    initial_buckets=(1, 4, 8),
)

receipt = rt.apply_transaction(
    "def policy(x):\n    return x + 5\n",
    recapture_buckets=(1, 4),  # bucket 8 routes to eager automatically
    verify_fn=lambda fn, g: (fn(10) == 15 and g.verify_replay(4) == "graph", ""),
)
assert receipt.committed and receipt.eager_buckets == (8,)
```

---

## Decoupled Remote Sandbox & Live `vLLM-Ascend` / `vLLM` / `SGLang` Serving

1. Start an isolated sandbox worker on your container/NPU host:

```bash
PYTHONPATH=src python3 -m infer_evolve.cli sandbox-server --host 0.0.0.0 --port 9100 --api-key "<TOKEN>"
```

2. Point `infer-evolve run` at your OpenAI-compatible serving server + remote sandbox:

```bash
export INFER_EVOLVE_API_KEY="<OPTIONAL_TOKEN>"
PYTHONPATH=src python3 -m infer_evolve.cli run \
  --config configs/vllm_ascend_triton.json \
  --base-url http://<VLLM_ASCEND_HOST>:8000/v1 \
  --model <MODEL_NAME>
```

3. Feed exported `rlvr_trajectories.jsonl` back into weight post-training via [recipes/ms_swift_opsd.sh](recipes/ms_swift_opsd.sh) or [recipes/verl_grpo.sh](recipes/verl_grpo.sh).

---

## Running Tests & Custom Targets

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/custom_target_example.py
```

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
