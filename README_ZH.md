# InferEvolve

**面向大模型推理框架（`vLLM-Ascend` / `vLLM` / `SGLang`）的真递归自进化（RSI）开源引擎**

[English](README.md) | [中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-green.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/Version-0.4.0-blue.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

**InferEvolve** 基于纯 Python >= 3.9 标准库，将**三大真正意义上的递归自进化（RSI）闭环**与推理框架工程基建融为一体：

1. **Darwin / HGM 真递归元自改进（`infer-evolve self-improve`）**：`MetaRSIEvolver` 对 **InferEvolve 自身的搜索与选择元策略代码**实施演化、AST 红线审计与多靶场实测（含独立留出靶场），严格执行单调晋级（`meta_g00 -> meta_g01 -> meta_g02`）并持久化完整谱系账本（`meta_lineage.jsonl`）。
2. **Challenger ⇄ Solver 自博弈协同进化（`infer-evolve self-play`）**：`SelfPlayCoevolver`（AZR / R-Zero / Twinkle 范式）让对抗式 **Challenger**（带 Oracle 可解性验证、可学区奖励 × TF-IDF 新颖性）与受**冻结留出锚点**保护的 **Solver** 持续对抗升级，并双路导出 `challenger_rlvr.jsonl` 与 `solver_rlvr.jsonl`。
3. **权重级闭环自进化编排器（`infer-evolve rsi-loop`）**：打通 `Rollout -> 去死组 RLVR 过滤 -> TrainerHook (ms-swift OPSD / verl GRPO / twinkle) -> Live LoRA 热加载 (/v1/load_lora_adapter) -> 冻结锚点 AB/BA 统计裁决`，质量或性能不达标时自动将线上推理权重**热回滚**到上一安全版本。
4. **全套推理框架生产基建**：多文件原子 `git worktree` 仓库演化（`evolve-repo`，产出可直接 `git apply` 的合并 `best_patch.diff`）、免重启 `LiveHotSwapRuntime` + `GraphEpochGuard`（`StaleGraphError`）、故障降级 `HybridModelRouter`、昇腾 `npu-smi`（A3 `910_9391` / 910B / 910 ProB）与 `nvidia-smi` 温控防抢占门禁（`hardware-check`）、流式 SSE 探针（`probe-server`）、解耦 HTTP 沙箱节点（`sandbox-server`）及离线中英双语 HTML 报告。

---

## 整体架构

```mermaid
flowchart LR
    META["闭环 1: MetaRSIEvolver\nDarwin / HGM 元策略递归自改进\n(meta_g00 -> meta_g01 -> meta_g02)"] --> CORE
    SP["闭环 2: SelfPlayCoevolver\nChallenger <-> Solver 自博弈\nOracle 可解性 + 冻结锚点"] --> CORE
    CORE["InferEvolve 核心演化器\nMAP-Elites + CMP + 虚拟损失 UCB1\n+ HybridModelRouter + 多文件补丁"] --> GATES["三道验证门禁\n逐文件 AST 红线 +\nHardwareSafetyGate +\nGit Worktree / LiveHotSwap / HTTP 沙箱"]
    GATES --> ADJ["AB/BA 统计裁决器\nBootstrap 95% CI + QualityGate\nPASS / FAIL / INCONCLUSIVE"]
    ADJ --> WLOOP["闭环 3: WeightClosedLoopCoordinator\nRLVR 过滤 -> ms-swift/verl 训练\n-> LoRA 热加载 + 失败自动回滚"]
    WLOOP --> CORE
```

---

## 5 秒快速体验三大 RSI 闭环（零额外依赖）

```bash
git clone <YOUR_REPO_URL> infer-evolve
cd infer-evolve

# 1) Darwin/HGM 真递归元自改进（优化框架自身策略）
PYTHONPATH=src python3 -m infer_evolve.cli self-improve \
  --meta-generations 2 --candidates 2 --output-dir outputs/meta_rsi

# 2) Challenger <-> Solver 自博弈协同进化（导出双路 RLVR + rsi_report.html）
PYTHONPATH=src python3 -m infer_evolve.cli self-play \
  --rounds 2 --tasks-per-round 3 --children 3 --output-dir outputs/self_play

# 3) 权重级闭环自进化（Rollout -> RLVR -> 训练钩子 -> LoRA 热重载 -> AB/BA 门禁）
PYTHONPATH=src python3 -m infer_evolve.cli rsi-loop \
  --target vllm_scheduler --rounds 2 --output-dir outputs/weight_rsi

# 4) 多文件直接演化真实 vLLM-Ascend / vLLM / SGLang 仓库
PYTHONPATH=src python3 -m infer_evolve.cli evolve-repo \
  --repo /path/to/vllm-ascend \
  --file vllm_ascend/ops/triton/activation/swiglu_quant.py \
  --file vllm_ascend/worker/model_runner_v1.py \
  --eval-cmd "python3 bench_train.py" \
  --heldout-cmd "python3 bench_heldout.py" \
  --base-url http://<VLLM_ASCEND_HOST>:8000/v1 --model <MODEL_NAME>
```

---

## v0.4.0 实跑验证总表（本机 Python 3.9.6，`34 / 34` 测试全绿）

真机算子靶场在昇腾宿主机自动检测 `torch_npu` 切 `npu_live`，无卡主机诚实标注 `cpu_roofline_dryrun` / `cpu_functional_verify`。

| RSI 闭环 / 内置靶场 | 初始基线 | 演化后结果 | 实测验证信号 |
| --- | ---: | ---: | --- |
| `self-improve`（`MetaRSIEvolver`） | `0.4380` | `0.4980`（2 次递归晋级） | `meta_g00 -> meta_g01 -> meta_g02` 谱系晋级；元 AST 拦截全局缓存违规 |
| `self-play`（`SelfPlayCoevolver`） | `0.6558` | `0.6907`（冻结锚点分） | 采纳 `5/6` Oracle 可解对抗负载；双路导出 `challenger_rlvr` + `solver_rlvr` |
| `rsi-loop`（`WeightClosedLoop`） | `ckpt_theta_0` | `ckpt_theta_1` | 实测 `/v1/load_lora_adapter` 晋级（`+12.9%`, `p=0.0156`）及质量跌落自动热回滚 |
| `vllm_ascend_aclgraph_hotswap` | `0.1732` | `0.7127`（`+311.6%`） | 留出集 `0.7041`；严格守住重捕停顿预算与变异门禁 |
| `vllm_ascend_kv_tiering` | `0.2998` | `0.9281`（`+209.6%`） | 留出集 `0.9166`；pinned 块保护与 HBM 溢出反证门禁 |
| `vllm_ascend_triton` | `0.5545` | `0.9090`（`+63.9%`） | 192 KB UB 容量约束（`cpu_roofline_dryrun`；预留 `npu_live` 钩子） |
| `vllm_ascend_rmsnorm_fusion` | `0.4988` | `0.7105`（`+42.4%`） | 留出集 `0.7209`（约 2.58x 实测加速）；FP32 `atol <= 1e-5` & `cos >= 0.9999` |
| `vllm_scheduler` | `0.5349` | `0.6040`（`+12.9%`） | 留出集 `0.4589 -> 0.5449`；Decode 阻塞率 `8.9% -> 0.0%` |
| `self_play_swe` | `0.0000` | `1.0000`（PASS） | 修复 KV 块分配 off-by-one 与 OOM 原地修改缺陷 |
| `evolve-repo`（`git_repo`） | 仓内自定 | 仓内自定 | 多文件独立 `git worktree` 评测 + 通过 `git apply --check` 的合并 `best_patch.diff` |

---

## 自动化测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/custom_target_example.py
```

---

## 开源协议

基于 Apache License 2.0 协议开源，详见 [LICENSE](LICENSE)。
