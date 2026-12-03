# InferEvolve

**面向大模型推理框架（`vLLM-Ascend` / `vLLM` / `SGLang`）的「演化搜索 + 免重启热替换 + 权重级 RLVR」递归自进化引擎**

[English](README.md) | [中文](README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.9-green.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

**InferEvolve** 围绕 LLM 推理引擎打通**完整双向递归自进化（RSI）飞轮**：

1. **质量-多样性演化搜索**：内置多岛 **2D MAP-Elites**、**HGM Clade-Metaproductivity（CMP）谱系选择**、并行虚拟损失 **UCB1 多臂老虎机**、纯 Python 子线性 **TF-IDF / Union-Find 新颖性防塌缩**与持久化 **自改进记忆账本（SIM）**。
2. **免重启原子热替换（`LiveHotSwapRuntime`）**：面向 live 推理进程的事务式代码替换、失败秒级回滚、`vllm_ascend` AST 工程红线拦截，以及单调递增的 **`GraphEpochGuard`**（彻底杜绝热更新后静默回放陈旧 ACLGraph / CUDA Graph），避免每次微小改动重启服务重载数十 GB 权重。
3. **解耦远端沙箱 + 权重级 RLVR 闭环**：内置可一键启动的 `infer-evolve sandbox-server` HTTP 隔离评测节点、自动生成的离线中英双语可视化报告（`evolution_report.html`），以及去死组过滤后的 GRPO / OPSD / RLSD 轨迹导出（`rlvr_trajectories.jsonl` + `recipes/verl_grpo.sh` & `recipes/ms_swift_opsd.sh`）。

---

## 核心架构

```mermaid
flowchart LR
    A["IslandArchive\n多岛 MAP-Elites + HGM CMP"] --> B["UCB1MutatorBandit\n并行虚拟损失策略路由"]
    M["SIMLedger\n跨代经验与失败记忆账本"] --> B
    B --> C["LLMClient\nvLLM-Ascend / vLLM / SGLang\n或离线演示变异器"]
    C --> D["Search/Replace Patcher\n精准补丁与 Unified Diff"]
    D --> E["门禁 1: InferenceASTGuard\nvLLM-Ascend 工程红线 +\n防脆弱 Verifier AST 检查"]
    E --> F["门禁 2 & 3: LiveHotSwapRuntime /\n子进程或 RemoteHTTP 沙箱\n训练集 + 留出集 + 变异防作弊"]
    F --> G["NoveltyScorer\n子线性 TF-IDF +\nUnion-Find 分量散布度"]
    G --> A
    G --> M
    A --> H["RLVRDatasetExporter\nverl GRPO / ms-swift OPSD\n+ 离线双语 HTML 报告"]
```

---

## 5 秒快速上手（零核心三方依赖）

核心包仅依赖 Python >= 3.9 标准库：

```bash
git clone <YOUR_REPO_URL> infer-evolve
cd infer-evolve

# 环境与内置靶场检查
PYTHONPATH=src python3 -m infer_evolve.cli doctor
PYTHONPATH=src python3 -m infer_evolve.cli list-targets

# 在 vLLM-Ascend ACLGraph 选择性重捕靶场上运行离线演化（自动生成 evolution_report.html）
PYTHONPATH=src python3 -m infer_evolve.cli demo \
  --target vllm_ascend_aclgraph_hotswap \
  --generations 3 \
  --children 3 \
  --output-dir outputs/demo_aclgraph
```

也可直接可编辑安装 CLI：

```bash
pip install -e .
infer-evolve demo --target vllm_scheduler --generations 3 --children 3
```

每次运行自动产出：
- `best_candidate.py`：通过 AST、留出集与变异防作弊门禁的最高分演化代码
- `evolution_report.html`：独立离线中英双语交互式 SVG 演化仪表盘
- `sim_ledger.jsonl`：跨代演化的自改进记忆账本
- `rlvr_trajectories.jsonl`：带特权参考视图（`teacher_prompt`）的 GRPO / OPSD / RLSD 过滤训练轨迹
- `run_summary.json`：结构化指标摘要

---

## 4 大内置推理框架靶场实测基线（CPU 离线干跑验证）

以下指标在 Python 3.9.6 离线确定性变异器下实跑测得（`3 代 x 3 子代`）。其中 `vllm_ascend_triton` 在昇腾 NPU 节点上自动检测 `torch_npu` 切换为 `npu_live`，在无卡宿主机上诚实标注为 `cpu_roofline_dryrun`。

| 内置靶场 | 运行模式 | 初始种子分 | 演化最高分 | 核心验证信号 |
| --- | --- | ---: | ---: | --- |
| `vllm_ascend_aclgraph_hotswap` | ACLGraph 选择性桶重捕热更新 | `0.1732` | `0.7127`（`+311.6%`） | 留出集 `0.7041`；严格守住重捕停顿预算与超预算变异门禁 |
| `vllm_ascend_triton` | `cpu_roofline_dryrun`（已预留 `npu_live` 钩子） | `0.5545` | `0.9090`（`+63.9%`） | 严格遵守昇腾 192 KB UB 容量约束与溢出反证门禁 |
| `vllm_scheduler` | 确定性 Chunked-Prefill KV 仿真 | `0.5349` | `0.6040`（`+12.9%`） | 留出集 `0.4589 -> 0.5449`；Decode 阻塞率 `8.9% -> 0.0%`；AST 拦截全局缓存违规 |
| `self_play_swe` | 隔离 SWE 验证器 | `0.0000` | `1.0000`（PASS） | 自动修复 KV 块分配器 off-by-one 与 OOM 原地修改缺陷，通过防脆弱 AST 门禁 |

---

## 免重启原子热替换（`LiveHotSwapRuntime`）用法

```python
from infer_evolve import LiveHotSwapRuntime, StaleGraphError

rt = LiveHotSwapRuntime(
    "policy",
    "def policy(x):\n    return x + 1\n",
    initial_buckets=(1, 4, 8),
)

receipt = rt.apply_transaction(
    "def policy(x):\n    return x + 5\n",
    recapture_buckets=(1, 4),  # 桶 8 自动降级到 eager，绝不静默回放旧图
    verify_fn=lambda fn, g: (fn(10) == 15 and g.verify_replay(4) == "graph", ""),
)
assert receipt.committed and receipt.eager_buckets == (8,)
```

---

## 启动解耦 HTTP 沙箱 + 接入真实 `vLLM-Ascend` / `vLLM` / `SGLang` 与权重闭环

1. 在独立容器/NPU 节点拉起解耦 HTTP 沙箱 Worker：

```bash
PYTHONPATH=src python3 -m infer_evolve.cli sandbox-server --host 0.0.0.0 --port 9100 --api-key "<TOKEN>"
```

2. 通过 `infer-evolve run` 连接在线 OpenAI 兼容推理服务与远端沙箱：

```bash
export INFER_EVOLVE_API_KEY="<OPTIONAL_TOKEN>"
PYTHONPATH=src python3 -m infer_evolve.cli run \
  --config configs/vllm_ascend_triton.json \
  --base-url http://<VLLM_ASCEND_HOST>:8000/v1 \
  --model <MODEL_NAME>
```

3. 使用 [recipes/ms_swift_opsd.sh](recipes/ms_swift_opsd.sh) 或 [recipes/verl_grpo.sh](recipes/verl_grpo.sh) 将高价值演化轨迹反哺模型权重后训练。

---

## 自动化测试与扩展自定义靶场

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/custom_target_example.py
```

---

## 开源协议

基于 Apache License 2.0 开源，详见 [LICENSE](LICENSE)。
