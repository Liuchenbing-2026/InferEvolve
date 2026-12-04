# InferEvolve

**面向大模型推理框架（`vLLM-Ascend` / `vLLM` / `SGLang`）的「多文件 Git Worktree 演化 + 免重启热替换 + 混合多模型路由 + NPU/GPU 温控安全门禁 + AB/BA 统计裁决 + 权重级 RLVR」递归自进化引擎**

[English](README.md) | [中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-green.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/Version-0.3.0-blue.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

**InferEvolve** 基于纯 Python >= 3.9 标准库打通 LLM 推理框架完整双向递归自进化（RSI）闭环：

1. **多文件原子 Git Worktree 演化（`evolve-repo`）**：支持单次演化同时修改多个关联源码文件（`--file a.py --file b.py`），每次候选都在独立 detached `git worktree` 中隔离评测（主工作区 0 污染），逐文件执行 `InferenceASTGuard` 红线检查，并导出可直接 `git apply` 的合并 `best_patch.diff`。
2. **并行质量-多样性演化 + 混合多模型路由（`HybridModelRouter`）**：多岛 **2D MAP-Elites** + **HGM CMP** + 并行虚拟损失 **UCB1** + 纯 Python **TF-IDF / Union-Find 新颖性** + **SIM 账本**，配合多模型路由器（将微创 Diff 与深度重构分别路由到小代码模型与前沿推理模型并支持故障自动降级）、`ThreadPoolExecutor` 并发（`--workers`）与每代 `fsync` 原子断点续跑（`--resume`）。
3. **免重启原子热替换（`LiveHotSwapRuntime`）**：事务式代码替换、失败秒级回滚，以及单调递增的 **`GraphEpochGuard`** 严防热更新后静默回放陈旧 ACLGraph / CUDA Graph（抛出 `StaleGraphError`）。
4. **NPU/GPU 硬件遥测门禁 + AB/BA 抗漂移裁决 + 在线 SSE 探针**：`infer-evolve hardware-check` 完整解析昇腾 `npu-smi info`（兼容 A3 `910_9391` 双 Die、`910B*`、`910 ProB`、Atlas 300I DUO 与进程表）与 `nvidia-smi`，自动拦截 `Alarm`、过温降频与外源进程抢占；`ABBAInterleavedAdjudicator` 输出带 Bootstrap 95% CI、精确置换 p-value 与有损质量容差的 `PASS / FAIL / INCONCLUSIVE` 三态裁决；`probe-server` 实测流式 TTFT / TPOT / P95 / tok/s 并用 SHA-256 锁定冻结基线输出。
5. **解耦远端 HTTP 沙箱 + 离线双语仪表盘 + 权重级 RLVR 闭环**：内置 `infer-evolve sandbox-server`、自动生成含进化曲线 / 2D MAP-Elites 热力图 / 最优 Diff 的离线中英双语 `evolution_report.html`，并导出带特权 `teacher_prompt` 的 `rlvr_trajectories.jsonl` 与 `recipes/verl_grpo.sh` / `recipes/ms_swift_opsd.sh`。

---

## 核心架构

```mermaid
flowchart LR
    A["IslandArchive\n多岛 MAP-Elites + HGM CMP"] --> B["UCB1MutatorBandit\n并行虚拟损失臂路由"]
    M["SIMLedger + Checkpoint\n原子断点续跑"] --> B
    B --> C["HybridModelRouter\n快代码模型 + 强推理模型\n故障自动降级"]
    C --> D["多文件原子 Patcher\n+ 合并 best_patch.diff"]
    D --> E["门禁 1: InferenceASTGuard\n逐文件 vLLM-Ascend 红线 +\n防脆弱 Verifier AST"]
    E --> F["门禁 2 & 3: HardwareSafetyGate +\nGit Worktree / LiveHotSwap / HTTP 沙箱\n+ AB/BA 裁决 + SSE 探针"]
    F --> G["NoveltyScorer\nTF-IDF + Union-Find 分量散布"]
    G --> A
    G --> M
    A --> H["RLVRDatasetExporter\nverl GRPO / ms-swift OPSD\n+ 离线双语 HTML 仪表盘"]
```

---

## 5 秒快速上手（零额外依赖）

```bash
git clone <YOUR_REPO_URL> infer-evolve
cd infer-evolve

# 环境、硬件健康与内置靶场检查
PYTHONPATH=src python3 -m infer_evolve.cli doctor
PYTHONPATH=src python3 -m infer_evolve.cli hardware-check
PYTHONPATH=src python3 -m infer_evolve.cli list-targets

# 3 并发离线演化演示（自动生成 best_patch.diff、checkpoint.json 与双语 evolution_report.html）
PYTHONPATH=src python3 -m infer_evolve.cli demo \
  --target vllm_ascend_rmsnorm_fusion \
  --generations 3 \
  --children 3 \
  --workers 3 \
  --output-dir outputs/demo_rmsnorm
```

---

## 多文件真实 Git 仓库联合演化（`vLLM-Ascend` / `vLLM` / `SGLang`）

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

---

## 内置靶场实测基线（CPU 离线验证，v0.3.0）

以下数据在 Python 3.9.6 离线确定性变异器下实跑测得（`3 代 x 3 子代`）。真机算子靶场在昇腾 NPU 宿主机自动探测 `torch_npu` 切至 `npu_live`，在无卡主机诚实标注为 `cpu_roofline_dryrun` / `cpu_functional_verify`。

| 内置靶场 | 运行模式 | 初始种子分 | 演化最高分 | 核心验证信号 |
| --- | --- | ---: | ---: | --- |
| `vllm_ascend_aclgraph_hotswap` | ACLGraph 选择性桶重捕热更新 | `0.1732` | `0.7127`（`+311.6%`） | 留出集 `0.7041`；严格守住重捕停顿预算与超预算变异门禁 |
| `vllm_ascend_kv_tiering` | HBM / Host DRAM / Evict 前缀 KV 分级 | `0.2998` | `0.9281`（`+209.6%`） | 留出集 `0.9166`；守住 pinned 块与 HBM 溢出反证门禁 |
| `vllm_ascend_triton` | `cpu_roofline_dryrun`（已预留 `npu_live` 钩子） | `0.5545` | `0.9090`（`+63.9%`） | 严格遵守昇腾 192 KB UB 容量约束与溢出反证门禁 |
| `vllm_ascend_rmsnorm_fusion` | `cpu_functional_verify`（支持 `npu_live`/`cuda_live`） | `0.4988` | `0.7105`（`+42.4%`） | 留出集 `0.7209`（约 2.58x 实测加速）；FP32 `atol <= 1e-5` 与 `cos >= 0.9999` 精度锁 |
| `vllm_scheduler` | 确定性 Chunked-Prefill KV 仿真 | `0.5349` | `0.6040`（`+12.9%`） | 留出集 `0.4589 -> 0.5449`；Decode 阻塞 `8.9% -> 0.0%`；AST 拦截全局缓存 |
| `self_play_swe` | 隔离 SWE 验证器 | `0.0000` | `1.0000`（PASS） | 自动修复 KV 块分配 off-by-one 与 OOM 原地修改，通过防脆弱 AST 门禁 |
| `git_repo`（`evolve-repo`） | 单/多文件 `git worktree` 隔离 | 仓库自定义 | 仓库自定义 | 自动产出通过 `git apply --check` 的合并 `best_patch.diff`，主工作区 0 污染 |

---

## 自动化测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/custom_target_example.py
```

---

## 开源协议

基于 Apache License 2.0 协议开源，详见 [LICENSE](LICENSE)。
