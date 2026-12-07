# InferEvolve

**面向大模型推理框架（`vLLM-Ascend` / `vLLM` / `SGLang`）的真递归自进化（RSI）开源引擎**

[English](README.md) | [中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-green.svg)](pyproject.toml)
[![Version](https://img.shields.io/badge/Version-0.7.0-blue.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

**InferEvolve** 基于纯 Python >= 3.9 标准库，将**真正意义上的递归自进化（RSI）闭环**、**生产级在线 LLM + vLLM-Ascend MVE-0 验证框架**、**等预算演化 vs Best-of-N 对照评测**与**自适应多岛屿演化调度**融为一体：

1. **投机推理训推一体自动进化适配（`infer-evolve inspect-specdecode` / `adapt-specdecode`）**：面向新大模型 × **DSpark / DFlash2 / DFlash / DSpine / XPress / EAGLE-3 / MTP** 的三层 RSI 闭环，横跨训练端（`verl-SpeCo` / `Speculators`）与推理端（`vLLM` / `vLLM-Ascend`）：① **Layer-1 `ModelFingerprintInspector`** 零权重加载扫描 `config.json` + safetensors 索引/文件头，自动识别 `NO_FINAL_NORM` + 诱饵 norm 键、嵌套 `text_config`、非默认 `head_dim`、1M 上下文 RoPE 预分配 OOM、混合 KV 隔离（`QSA/GDN/PLE/MLA/DSA`）与昇腾非标准量化索引；② **Layer-2 `TrainInferContractVerifier`** 执行 14 条 L0 训推契约校验（含 `DFlash2` 裸 codebook 键、冷启动可服务化 `model_type`、混合 KV 隔离、FIA/QSA host `query_start_loc` 同步、`triton-ascend` FP64/`log1p`/192 KB UB 红线、双基线 `vllm_version_is`）与 **纯 stdlib 两层 L1 合成权重前向→单步训练→导出→`AutoWeightsLoader` 重载闭环**（含反事实防假绿证明）；③ **Layer-3 `SpecDecodeAutoAdaptTarget`** 通过 `AdaEvolve` + `PairedABBAPermutation` AB/BA 裁决协同进化抽层策略、草稿家族、损失权重、Bubble-Time 漂移防护与 AdaptiveVerification/ACLGraph 参数，自动生成 `verl-SpeCo` + `vLLM-Ascend` 脚本与离线双语 HTML 报告。
2. **生产级 MVE-0 在线 LLM + vLLM-Ascend 演化框架（`infer-evolve evolve-vllm`）**：`LiveLLMCodeMutator` 对接任意 OpenAI 兼容 `/v1/chat/completions` 接口，结合 `HybridModelRouter` 按停滞步数/代数在弱/强模型间动态升级，支持 `SEARCH/REPLACE` 与围栏 Python/JSON 解析、`ast.parse`/`json.loads` 语法预检与自动修复重试、Token/时延遥测及无 Key 离线平滑降级；配套 `LiveVLLMServingTarget` 复用 `LiveServingProbe` 采集多并发（`1,2,4,8`，支持 `1k/1k` 基准）真实 SSE TTFT/TPOT/P50/P95/吞吐，强制执行 C-Eval 风格精度底线（`exact`/`contains`/`regex`，拦截“快但答错”与 `ignore_eos=True` 作弊）、测量前后 `HardwareSafetyGate` 及 `PairedABBAPermutation` 基线-候选配对裁决。
2. **等预算演化 vs Best-of-N 对照评测（`infer-evolve compare-bon`）**：`BestOfNComparator` 在严格相同的评测调用预算下进行配对随机种子对照实验（AdaEvolve 多岛屿 + HGM CMP + AST 语义排重 vs 独立随机采样 Best-of-N），输出配对胜率、最优分增益、评测前克隆拦截率、耗时与单次评测增益比，并导出 JSON 与独立中英双语 HTML 报告卡。
3. **AdaEvolve 自适应多岛屿引擎 + 语义排重门禁（`infer-evolve evolve-islands`）**：`AdaIslandManager` 基于各岛屿适应度轨迹、改进速率 EMA（`velocity_ema`）与 UCB1/Softmax 动态重分配评测预算并保留最低探索配额，支持带重复抑制的 `ring` / `best_to_worst` 精英迁移与岛屿多样性熵监控（`snapshot()`）；配套 ShinkaEvolve 风格 `SemanticRejectionFilter`（AST Alpha 重命名 + 文档字符串/注释剥离 + AST 结构 n-gram Jaccard + TF-IDF 三元组余弦）在昂贵沙箱评测**之前**拦截语法克隆与近重复候选。
4. **Darwin / HGM 真递归元自改进（`infer-evolve self-improve`）**：`MetaRSIEvolver` 对 **InferEvolve 自身的搜索与选择元策略代码**实施演化、AST 红线审计与多靶场实测（含独立留出靶场），严格执行单调晋级（`meta_g00 -> meta_g01 -> meta_g02`）并持久化完整谱系账本（`meta_lineage.jsonl`）。
5. **Challenger ⇄ Solver 自博弈协同进化（`infer-evolve self-play`）**：`SelfPlayCoevolver`（AZR / R-Zero / Twinkle 范式）让对抗式 **Challenger**（带 Oracle 可解性验证、可学区奖励 × TF-IDF 新颖性）与受**冻结留出锚点**保护的 **Solver** 持续对抗升级，并双路导出 `challenger_rlvr.jsonl` 与 `solver_rlvr.jsonl`。
6. **权重级闭环自进化编排器（`infer-evolve rsi-loop`）**：打通 `Rollout -> 去死组 RLVR 过滤 -> TrainerHook (ms-swift OPSD / verl GRPO / twinkle) -> Live LoRA 热加载 (/v1/load_lora_adapter) -> 冻结锚点 AB/BA 统计裁决`，质量或性能不达标时自动将线上推理权重**热回滚**到上一安全版本。
7. **昇腾 NPU 算子靶场与生产推理基建**：包含 `vllm_ascend_triton_attention`（昇腾 910B / Atlas A3 分块 PagedAttention 调度、192 KB UB 容量硬门禁、在线 Softmax 数值精度锁 `<= 1e-4` 及 Vector-Cube 流水重叠 Roofline 模型）、多文件原子 `git worktree` 仓库演化（`evolve-repo`）、免重启 `LiveHotSwapRuntime` + `GraphEpochGuard`、故障降级 `HybridModelRouter`、昇腾 `npu-smi` 与 `nvidia-smi` 温控防抢占门禁（`hardware-check`）、流式 SSE 探针（`probe-server`）、解耦 HTTP 沙箱节点（`sandbox-server`）及离线中英双语 HTML 报告。

---

## 整体架构

```mermaid
flowchart LR
    META["闭环 1: MetaRSIEvolver\nDarwin / HGM 元策略递归自改进\n(meta_g00 -> meta_g01 -> meta_g02)"] --> CORE
    SP["闭环 2: SelfPlayCoevolver\nChallenger <-> Solver 自博弈\nOracle 可解性 + 冻结锚点"] --> CORE
    CORE["InferEvolve 核心演化器\nAdaIslandManager (速率 EMA + UCB1)\n+ MAP-Elites + CMP + SemanticRejectionFilter\n+ HybridModelRouter + 多文件补丁"] --> GATES["三道验证门禁\nAST Alpha 克隆预过滤 +\n逐文件 AST 红线 + HardwareSafetyGate +\nGit Worktree / LiveHotSwap / HTTP 沙箱"]
    GATES --> ADJ["AB/BA 统计裁决器\nBootstrap 95% CI + QualityGate\nPASS / FAIL / INCONCLUSIVE"]
    ADJ --> WLOOP["闭环 3: WeightClosedLoopCoordinator\nRLVR 过滤 -> ms-swift/verl 训练\n-> LoRA 热加载 + 失败自动回滚"]
    WLOOP --> CORE
```

---

## 5 秒快速体验（零额外依赖）

```bash
git clone <YOUR_REPO_URL> infer-evolve
cd infer-evolve

# 0) 投机推理训推一体自动进化适配（Layer-1/2 模型指纹与契约体检 + Layer-3 RSI 闭环 + 双语报告）
PYTHONPATH=src python3 -m infer_evolve.cli inspect-specdecode \
  --profile qwen4_35b_a3b --drafter dflash2
PYTHONPATH=src python3 -m infer_evolve.cli adapt-specdecode \
  --profile qwen4_35b_a3b --drafter auto --concurrency 1,2,4,8 --budget 8 --islands 3 \
  --output-dir outputs/specdecode_qwen4

# 1) MVE-0 在线 vLLM / vLLM-Ascend 服务配置演化（本地 --mock-demo 一键体验或直连线上端口）
PYTHONPATH=src python3 -m infer_evolve.cli evolve-vllm \
  --mock-demo --concurrency 1,2,4,8 --budget 6 --min-accuracy 0.95 \
  --output-dir outputs/mve0_vllm

# 2) 等预算演化 vs Best-of-N 对照实验（生成 JSON 与中英双语 HTML 报告卡）
PYTHONPATH=src python3 -m infer_evolve.cli compare-bon \
  --target vllm_ascend_triton_attention --budget 8 --trials 3 --islands 3 \
  --output-dir outputs/bon_compare

# 3) AdaEvolve 自适应多岛屿 + AST 语义预过滤演化昇腾 PagedAttention 调度
PYTHONPATH=src python3 -m infer_evolve.cli evolve-islands \
  --target vllm_ascend_triton_attention --islands 3 --generations 3 --children 4 \
  --output-dir outputs/ada_triton_attn

# 4) Darwin/HGM 真递归元自改进（优化框架自身策略）
PYTHONPATH=src python3 -m infer_evolve.cli self-improve \
  --meta-generations 2 --candidates 2 --output-dir outputs/meta_rsi

# 5) Challenger <-> Solver 自博弈协同进化（导出双路 RLVR + rsi_report.html）
PYTHONPATH=src python3 -m infer_evolve.cli self-play \
  --rounds 2 --tasks-per-round 3 --children 3 --output-dir outputs/self_play

# 6) 权重级闭环自进化（Rollout -> RLVR -> 训练钩子 -> LoRA 热重载 -> AB/BA 门禁）
PYTHONPATH=src python3 -m infer_evolve.cli rsi-loop \
  --target vllm_scheduler --rounds 2 --output-dir outputs/weight_rsi

# 7) 多文件直接演化真实 vLLM-Ascend / vLLM / SGLang 仓库
PYTHONPATH=src python3 -m infer_evolve.cli evolve-repo \
  --repo /path/to/vllm-ascend \
  --file vllm_ascend/ops/triton/activation/swiglu_quant.py \
  --file vllm_ascend/worker/model_runner_v1.py \
  --eval-cmd "python3 bench_train.py" \
  --heldout-cmd "python3 bench_heldout.py" \
  --base-url http://<SERVER_HOST>:8000/v1 --model <MODEL_NAME>
```

---

## v0.7.0 实跑验证总表（本机 Python 3.9.6 & Python 3.12，`51 / 51` 测试全绿）

实机昇腾 NPU 验证待授权昇腾服务器执行；真机算子、投机推理与服务靶场在昇腾宿主机自动检测 `torch_npu` / `npu-smi`，无卡主机诚实标注 CPU / 物理建模 / 本地 SSE 模拟运行结果。

| RSI 闭环 / 内置靶场 | 初始基线 | 演化后结果 | 实测验证信号 |
| --- | ---: | ---: | --- |
| `adapt-specdecode`（`specdecode_auto_adapt`） | `0.3205` | `0.8744`（`+172.8%`） | 训练集（`Qwen4-35B-A3B`/`DS-V4.1`/`Qwen3-8B`）平均 `3.81x`、`AL=5.62`；未见模型留出（`GLM-5-DSA`/`Gemma4-27B`）`0.7399`（`3.20x`）；`5/5` L0+L1 双向契约全过（`max_logit_err=0.0`，反事实 norm 误差 `18.86`）；`PairedABBAPermutation` `PASS`；BoN 对照 `2W/1T/0L`（评测效率 `1.56x`，克隆拦截 `73.6%`） |
| `evolve-vllm --mock-demo`（`live_vllm_serving`） | `0.8012` | `0.8907`（`+11.2%`） | 并发 `1,2,4,8`；留出 `0.8952`；C-Eval 精度 `1.00 >= 0.95`；`PairedABBAPermutation` `PASS`（`+11.05%`, `CI95=[+10.88%, +11.23%]`, `p=0.0156`） |
| `compare-bon`（`vllm_ascend_triton_attention`） | `0.5000` | `0.7224` vs BoN `0.6637` | 等预算（`8` 次评测 × `3` 组配对）：`100%` 胜率（`3/3`）、分差 `+0.0587`、评测前克隆拦截 `77/96`（`80.2%`）、评测效率 `2.17x`（`0.61s` vs `0.69s`） |
| `evolve-islands`（`vllm_ascend_triton_attention`） | `0.5000` | `0.7224`（`+44.5%`） | 留出集 `0.7533`（Vector-Cube Roofline 约 `3.05x` 加速）；192 KB UB 硬门禁 + `max_abs_err <= 1.94e-16 <= 1e-4`；预过滤拦截 `7/11` 重复评测（`div_H=0.656`） |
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
