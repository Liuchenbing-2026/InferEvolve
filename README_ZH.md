# InferEvolve

**面向大模型推理框架（`vLLM-Ascend` / `vLLM` / `SGLang`）的「演化搜索 + 免重启热替换 + 真实 Git Worktree 演化 + AB/BA 统计裁决 + 权重级 RLVR」递归自进化引擎**

[English](README.md) | [中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-green.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/Version-0.2.0-blue.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

**InferEvolve** 以零重型核心依赖打通 LLM 推理框架完整双向递归自进化（RSI）闭环：

1. **真实 Git 仓库 Worktree 演化（`evolve-repo`）**：直接指向本地 `vLLM-Ascend` / `vLLM` / `SGLang` 仓任意源码文件，每个候选版本都在独立临时 `git worktree` 中隔离评测（绝不污染主工作区），并自动导出可直接 `git apply` 的 `best_patch.diff`。
2. **并行质量-多样性演化 + 原子断点续跑**：多岛 **2D MAP-Elites** + **HGM CMP 谱系选择** + 并行虚拟损失 **UCB1** + 纯 Python 子线性 **TF-IDF / Union-Find 新颖性** + **SIM 记忆账本**，支持 `ThreadPoolExecutor` 多并发（`--workers`）与每代 `fsync` 原子断点续跑（`--resume`）。
3. **免重启原子热替换（`LiveHotSwapRuntime`）**：事务式代码替换、失败秒级回滚、`vllm_ascend` AST 工程红线拦截，以及单调递增的 **`GraphEpochGuard`** 严防热更新后静默回放陈旧 ACLGraph / CUDA Graph（抛出 `StaleGraphError`）。
4. **AB/BA 抗漂移统计裁决器 + 在线 SSE 推理探针**：成对 AB/BA 交错评测消除 NPU 温控与碎片漂移，提供纯 Python 成对 Bootstrap 95% 置信区间、精确置换检验 p-value、有损优化相对质量容差门禁（输出严格 `PASS / FAIL / INCONCLUSIVE`）；`infer-evolve probe-server` 直连 OpenAI 兼容流式接口实测 TTFT / TPOT / P95 / 吞吐并校验冻结基线输出一致性。
5. **解耦远端 HTTP 沙箱 + 离线双语仪表盘 + 权重级 RLVR 桥接**：内置 `infer-evolve sandbox-server`、每次运行自动产出含适应度曲线 / 2D MAP-Elites 热力图 / 最优 Diff 的离线中英双语 `evolution_report.html`，并导出带特权 `teacher_prompt` 的 `rlvr_trajectories.jsonl` 与 `recipes/verl_grpo.sh` / `recipes/ms_swift_opsd.sh`。

---

## 核心架构

```mermaid
flowchart LR
    A["IslandArchive\n多岛 MAP-Elites + HGM CMP"] --> B["UCB1MutatorBandit\n并行虚拟损失路由"]
    M["SIMLedger + Checkpoint\n原子断点续跑"] --> B
    B --> C["并行 Worker 池\nLLMClient (vLLM-Ascend / vLLM / SGLang)"]
    C --> D["Search/Replace Patcher\n+ best_patch.diff"]
    D --> E["门禁 1: InferenceASTGuard\nvLLM-Ascend 工程红线 +\n防脆弱 Verifier AST"]
    E --> F["门禁 2 & 3: Git Worktree /\nLiveHotSwapRuntime / RemoteHTTP 沙箱\n+ AB/BA 统计裁决 + SSE 探针"]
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

# 环境与内置靶场检查
PYTHONPATH=src python3 -m infer_evolve.cli doctor
PYTHONPATH=src python3 -m infer_evolve.cli list-targets

# 3 并发离线演化演示（自动产出 checkpoint.json、best_patch.diff 与双语 evolution_report.html）
PYTHONPATH=src python3 -m infer_evolve.cli demo \
  --target vllm_ascend_kv_tiering \
  --generations 3 \
  --children 3 \
  --workers 3 \
  --output-dir outputs/demo_kv
```

每次运行自动产出：
- `best_candidate.py` 与 `best_patch.diff`（可直接 `git apply`）
- `evolution_report.html`（独立离线中英双语交互式 SVG 仪表盘：进化曲线 + MAP-Elites 热力图 + 最优 Diff）
- `checkpoint.json`（原子持久化断点，支持 `--resume` 无损续跑）
- `sim_ledger.jsonl`（跨代自改进经验账本）
- `rlvr_trajectories.jsonl`（过滤零梯度死组，含 `teacher_prompt` 对接 `verl` / `ms-swift` / `twinkle`）
- `run_summary.json`

---

## 直接演化真实 `vLLM-Ascend` / `vLLM` / `SGLang` Git 仓库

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

每个候选补丁均在独立 detached `git worktree` 中评测并自动清理，主仓工作区始终保持 100% 干净。

---

## 在线流式探针与 AB/BA 统计裁决

```bash
# 1) 采集并冻结基线服务收据（TTFT / TPOT / P95 / tok/s + 输出 SHA-256 锁定）
PYTHONPATH=src python3 -m infer_evolve.cli probe-server \
  --base-url http://<VLLM_ASCEND_HOST>:8000/v1 \
  --model <MODEL_NAME> \
  --save-receipt outputs/baseline_receipt.json

# 2) 校验候选服务与冻结基线的输出一致性与时延指标
PYTHONPATH=src python3 -m infer_evolve.cli probe-server \
  --base-url http://<VLLM_ASCEND_HOST>:8000/v1 \
  --model <MODEL_NAME> \
  --baseline-receipt outputs/baseline_receipt.json
```

---

## 内置靶场实测基线（CPU 离线干跑验证，v0.2.0）

以下数据在 Python 3.9.6 离线确定性变异器下实跑测得（`3 代 x 3 子代`）。`vllm_ascend_triton` 在昇腾 NPU 宿主机自动探测 `torch_npu` 切至 `npu_live`，在无卡主机诚实标注为 `cpu_roofline_dryrun`。

| 内置靶场 | 运行模式 | 初始种子分 | 演化最高分 | 核心验证信号 |
| --- | --- | ---: | ---: | --- |
| `vllm_ascend_aclgraph_hotswap` | ACLGraph 选择性桶重捕热更新 | `0.1732` | `0.7127`（`+311.6%`） | 留出集 `0.7041`；严格守住重捕停顿预算与超预算变异门禁 |
| `vllm_ascend_kv_tiering` | HBM / Host DRAM / Evict 前缀 KV 分级 | `0.2998` | `0.9281`（`+209.6%`） | 留出集 `0.9166`；守住 pinned 块与 HBM 溢出反证门禁 |
| `vllm_ascend_triton` | `cpu_roofline_dryrun`（已预留 `npu_live` 钩子） | `0.5545` | `0.9090`（`+63.9%`） | 严格遵守昇腾 192 KB UB 容量约束与溢出反证门禁 |
| `vllm_scheduler` | 确定性 Chunked-Prefill KV 仿真 | `0.5349` | `0.6040`（`+12.9%`） | 留出集 `0.4589 -> 0.5449`；Decode 阻塞 `8.9% -> 0.0%`；AST 拦截全局缓存 |
| `self_play_swe` | 隔离 SWE 验证器 | `0.0000` | `1.0000`（PASS） | 自动修复 KV 块分配 off-by-one 与 OOM 原地修改，通过防脆弱 AST 门禁 |
| `git_repo`（`evolve-repo`） | 真实 `git worktree` 隔离 | 仓库自定义 | 仓库自定义 | 自动产出通过 `git apply --check` 的 `best_patch.diff`，主工作区 0 污染 |

---

## 解耦 HTTP 沙箱与权重级 RLVR 后训练闭环

```bash
# 在容器或 NPU 节点启动解耦 HTTP 沙箱 Worker
PYTHONPATH=src python3 -m infer_evolve.cli sandbox-server --host 0.0.0.0 --port 9100 --api-key "<TOKEN>"
```

使用 [recipes/ms_swift_opsd.sh](recipes/ms_swift_opsd.sh) 或 [recipes/verl_grpo.sh](recipes/verl_grpo.sh) 将 `rlvr_trajectories.jsonl` 反哺模型权重训练。

---

## 自动化测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/custom_target_example.py
```

---

## 开源协议

基于 Apache License 2.0 协议开源，详见 [LICENSE](LICENSE)。
