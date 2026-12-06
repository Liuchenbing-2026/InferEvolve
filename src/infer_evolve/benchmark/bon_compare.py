# SPDX-License-Identifier: Apache-2.0
"""Equal-budget controlled comparator: Evolution (AdaEvolve + HGM CMP + AST filter) vs Best-of-N."""

from __future__ import annotations

import ast
import html
import json
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from infer_evolve.core.ada_islands import AdaIslandManager
from infer_evolve.core.memory import SIMLedger
from infer_evolve.core.patcher import apply_llm_patch, extract_rationale
from infer_evolve.core.semantic_filter import SemanticRejectionFilter
from infer_evolve.core.types import Candidate, EvalResult, MemoryEntry, MutatorArm
from infer_evolve.evolution.archive import IslandArchive
from infer_evolve.evolution.bandit import UCB1MutatorBandit
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.llm.client import LLMClient, RuleBasedDemoClient
from infer_evolve.sandbox.runner import SandboxBackend, SubprocessSandbox
from infer_evolve.targets.base import EvolutionTarget, get_target

_ARMS: Sequence[MutatorArm] = (
    MutatorArm(
        name="surgical_diff",
        strategy="Make targeted SEARCH/REPLACE optimizations improving hot paths.",
        temperature=0.5,
    ),
    MutatorArm(
        name="algorithmic_redesign",
        strategy="Explore a stronger scheduling/tiling/serving strategy while preserving invariants.",
        temperature=0.85,
    ),
    MutatorArm(
        name="tail_latency_guard",
        strategy="Focus on held-out workloads, tail latency, memory limits, and accuracy floors.",
        temperature=0.7,
    ),
)

_COMPARE_SYSTEM_PROMPT = (
    "You are an expert LLM inference-engine systems engineer.\n"
    "Output a one-line `RATIONALE: <hypothesis>` followed by a fenced ```python ... ``` candidate "
    "or SEARCH/REPLACE hunks preserving all correctness invariants."
)


@dataclass(frozen=True)
class TrialComparison:
    """Paired equal-budget outcome for a single seed trial."""

    trial_index: int
    seed: int
    seed_score: float
    evo_best_score: float
    evo_best_heldout: float
    evo_eval_calls: int
    evo_proposals: int
    evo_pre_eval_filtered: int
    evo_guard_rejected: int
    evo_migrations: int
    evo_diversity_entropy: float
    evo_wall_time_s: float
    evo_curve: Tuple[float, ...]
    bon_best_score: float
    bon_best_heldout: float
    bon_eval_calls: int
    bon_proposals: int
    bon_duplicate_evals: int
    bon_guard_rejected: int
    bon_wall_time_s: float
    bon_curve: Tuple[float, ...]
    best_score_delta: float
    heldout_score_delta: float
    winner: str  # "evolution" | "bon" | "tie"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoNComparisonReport:
    """Aggregate report comparing Evolution vs Best-of-N under identical evaluation budget."""

    target_name: str
    eval_budget: int
    num_trials: int
    num_islands: int
    semantic_threshold: float
    seed_score: float
    wins: int
    ties: int
    losses: int
    paired_win_rate: float
    mean_evo_best_score: float
    mean_bon_best_score: float
    mean_best_score_delta: float
    mean_evo_best_heldout: float
    mean_bon_best_heldout: float
    mean_heldout_delta: float
    total_evo_eval_calls: int
    total_bon_eval_calls: int
    total_evo_proposals: int
    total_pre_eval_filtered: int
    clone_savings_rate: float
    total_bon_duplicate_evals: int
    bon_duplicate_waste_rate: float
    mean_evo_wall_time_s: float
    mean_bon_wall_time_s: float
    evo_eval_efficiency: float
    bon_eval_efficiency: float
    eval_efficiency_ratio: float
    trials: Tuple[TrialComparison, ...] = ()
    json_report_path: Optional[str] = None
    html_report_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class _BudgetedTargetProxy:
    """Enforces an exact hard cap on actual ``target.evaluate()`` invocations."""

    def __init__(self, target: EvolutionTarget, max_evals: int) -> None:
        self._target = target
        self.max_evals = max(1, int(max_evals))
        self.eval_calls = 0

    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        if self.eval_calls >= self.max_evals:
            raise RuntimeError(f"evaluation budget exhausted ({self.eval_calls}/{self.max_evals})")
        self.eval_calls += 1
        return self._target.evaluate(
            candidate_code,
            sandbox,
            enforce_mutation_gate=enforce_mutation_gate,
        )


def _alpha_clone_python(source: str, variant_idx: int) -> str:
    """Produce a syntactically valid alpha-renamed cosmetic clone of ``source``."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return f"# cosmetic clone {variant_idx}\n{source}"

    # Safely add a cosmetic docstring/comment + rename internal local variables if simple
    lines = source.rstrip().splitlines()
    out_lines: List[str] = [f"# cosmetic rewrite variant {variant_idx}"]
    inserted_doc = False
    for line in lines:
        out_lines.append(line)
        if not inserted_doc and line.lstrip().startswith("def ") and line.rstrip().endswith(":"):
            indent = " " * (len(line) - len(line.lstrip()) + 4)
            out_lines.append(f'{indent}"""Cosmetic clone #{variant_idx} with identical AST semantics."""')
            inserted_doc = True
    # Also alpha-rename a safe private local identifier when present
    rendered = "\n".join(out_lines) + "\n"
    if "selected_decode" in rendered:
        rendered = rendered.replace("selected_decode", f"dec_batch_{variant_idx}")
    elif "eff_q_rows" in rendered:
        rendered = rendered.replace("eff_q_rows", f"q_rows_{variant_idx}")
    elif "chunk_tokens" in rendered:
        rendered = rendered.replace("chunk_tokens", f"chunk_sz_{variant_idx}")
    elif "block_m" in rendered and "def paged_attention_schedule" in rendered:
        rendered = rendered.replace("def _ub(", f"def _ub_calc_{variant_idx}(").replace("_ub(", f"_ub_calc_{variant_idx}(")
    try:
        ast.parse(rendered)
        return rendered
    except SyntaxError:
        return "\n".join(out_lines) + "\n"


def _extract_prompt_code(user_prompt: str) -> str:
    marker = "```python\n"
    pos = user_prompt.rfind(marker)
    if pos < 0:
        return ""
    rest = user_prompt[pos + len(marker) :]
    end = rest.find("```")
    return rest[:end].strip() + "\n" if end >= 0 else rest.strip() + "\n"


class PromptConditionedOfflineMutator(LLMClient):
    """Fair prompt-conditioned offline mutator shared identically by Evolution and Best-of-N.

    Inspects ONLY the parent source present in ``user_prompt`` and draws stochastically from
    ``random.Random(seed)`` to emit either:
      - a cosmetic alpha-renamed clone of the parent (~30%),
      - a defective mutant exercising AST/UB/accuracy gates (~18%),
      - a single-step algorithmic refinement above the parent's current stage (~42%), or
      - a lucky multi-step jump (~10%).

    Because both Evolution and Best-of-N use this identical mutator distribution, any performance
    separation comes strictly from algorithmic structure (parent chaining via AdaEvolve + HGM CMP,
    SIM feedback, and pre-eval AST clone rejection).
    """

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._demo = RuleBasedDemoClient()
        self._clone_seq = 0

    def _collect_target_variants(self, prompt: str) -> Tuple[List[str], List[str]]:
        """Return ``(ordered_good_variants, bad_variants)`` extracted from RuleBasedDemoClient."""
        if "def paged_attention_schedule(" in prompt:
            raw = [self._demo._mutate_triton_attention(prompt, i) for i in range(1, 5)]
            return [raw[0], raw[2], raw[3]], [raw[1]]
        if "def build_serving_config(" in prompt:
            raw = [self._demo._mutate_live_vllm_serving(prompt, i) for i in range(1, 5)]
            return [raw[0], raw[2], raw[3]], [raw[1]]
        if "def schedule_step(" in prompt:
            raw = [self._demo._mutate_scheduler(prompt, i) for i in range(1, 5)]
            return [raw[0], raw[2], raw[3]], [raw[1]]
        if "def select_recapture_buckets(" in prompt:
            raw = [self._demo._mutate_aclgraph_policy(prompt, i) for i in range(1, 5)]
            return [raw[0], raw[2], raw[3]], [raw[1]]
        if "def place_kv_blocks(" in prompt:
            raw = [self._demo._mutate_kv_tiering(prompt, i) for i in range(1, 4)]
            return [raw[0], raw[1]], [raw[2]]
        if "def fused_add_rmsnorm(" in prompt:
            raw = [self._demo._mutate_rmsnorm_fusion(prompt, i) for i in range(1, 4)]
            return [raw[0], raw[2]], [raw[1]]
        if "def swiglu_quant_kernel_spec(" in prompt:
            raw = [self._demo._mutate_triton_spec(prompt, i) for i in range(1, 5)]
            return raw, []
        return [self._demo.complete("", prompt)], []

    def _detect_stage(self, parent_code: str, good_variants: Sequence[str]) -> int:
        if not parent_code:
            return 0
        # Check from highest stage down for signature tokens of each optimization level
        if "best_cfg = None" in parent_code or "aclgraph_batch_bucket" in parent_code or "age_boost" in parent_code:
            return len(good_variants)
        if "kv_group_pack" in parent_code and "divisors" not in parent_code and "pack = gqa" in parent_code:
            return min(2, len(good_variants))
        if "speculative_draft_tokens" in parent_code and "aclgraph_batch_bucket" not in parent_code:
            return min(2, len(good_variants))
        if "prefill_blocks" in parent_code and "age_boost" not in parent_code:
            return min(2, len(good_variants))
        if (
            "online_softmax_fuse': True" in parent_code
            or "enable_prefix_cache_hint': True" in parent_code
            or "selected_decode" in parent_code
        ):
            return 1
        return 0

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> str:
        parent_code = _extract_prompt_code(user_prompt)
        good_variants, bad_variants = self._collect_target_variants(user_prompt)
        if not good_variants:
            return self._demo.complete(system_prompt, user_prompt, temperature=temperature, max_tokens=max_tokens)

        stage = self._detect_stage(parent_code, good_variants)
        draw = self._rng.random()

        # 30%: cosmetic alpha-renamed clone of parent (caught pre-eval by SemanticRejectionFilter!)
        if parent_code and draw < 0.30:
            self._clone_seq += 1
            cloned = _alpha_clone_python(parent_code, self._clone_seq)
            return f"RATIONALE: Cosmetic variable rename / docstring refactor.\n```python\n{cloned.rstrip()}\n```\n"

        # 18%: defective / redline-violating mutant
        if bad_variants and draw < 0.48:
            return self._rng.choice(bad_variants)

        # 42%: 1-step progression from parent stage (requires parent chaining to reach top stage cleanly)
        if draw < 0.90:
            next_idx = min(len(good_variants) - 1, stage)
            return good_variants[next_idx]

        # 10%: lucky jump of +2 stages
        jump_idx = min(len(good_variants) - 1, stage + 1)
        return good_variants[jump_idx]


def _svg_bon_comparison_chart(
    evo_mean_curve: Sequence[float],
    bon_mean_curve: Sequence[float],
    seed_score: float,
) -> str:
    width, height, pad = 680, 230, 38
    n_pts = max(len(evo_mean_curve), len(bon_mean_curve), 1)
    all_vals = list(evo_mean_curve) + list(bon_mean_curve) + [seed_score]
    y_min = max(0.0, min(all_vals) - 0.05)
    y_max = min(1.05, max(all_vals) + 0.05)
    if y_max - y_min < 1e-4:
        y_max = y_min + 0.1

    def _xy(idx: int, val: float) -> Tuple[float, float]:
        denom = max(1, n_pts - 1)
        x = pad + (idx / denom) * (width - 2 * pad)
        y = height - pad - ((val - y_min) / (y_max - y_min)) * (height - 2 * pad)
        return x, y

    evo_pts = " ".join(f"{_xy(i, v)[0]:.1f},{_xy(i, v)[1]:.1f}" for i, v in enumerate(evo_mean_curve))
    bon_pts = " ".join(f"{_xy(i, v)[0]:.1f},{_xy(i, v)[1]:.1f}" for i, v in enumerate(bon_mean_curve))
    seed_y = _xy(0, seed_score)[1]

    evo_dots = "".join(
        f'<circle cx="{_xy(i, v)[0]:.1f}" cy="{_xy(i, v)[1]:.1f}" r="3.5" fill="#0ea5e9">'
        f"<title>Eval {i + 1}: Evolution={v:.4f}</title></circle>"
        for i, v in enumerate(evo_mean_curve)
    )
    bon_dots = "".join(
        f'<circle cx="{_xy(i, v)[0]:.1f}" cy="{_xy(i, v)[1]:.1f}" r="3.5" fill="#f59e0b">'
        f"<title>Eval {i + 1}: Best-of-N={v:.4f}</title></circle>"
        for i, v in enumerate(bon_mean_curve)
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Evolution vs Best-of-N Curve">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0f172a"/>'
        f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#334155"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#334155"/>'
        f'<line x1="{pad}" y1="{seed_y:.1f}" x2="{width - pad}" y2="{seed_y:.1f}" stroke="#64748b" stroke-dasharray="3,4"/>'
        f'<polyline fill="none" stroke="#0ea5e9" stroke-width="3" points="{evo_pts}"/>'
        f'<polyline fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="6,4" points="{bon_pts}"/>'
        f"{evo_dots}{bon_dots}"
        f'<text x="{pad + 8}" y="22" fill="#e2e8f0" font-size="12">'
        f"Evolution (solid cyan) vs Best-of-N (dashed amber) | Seed ({seed_score:.4f} dotted)</text>"
        f'<text x="{width - pad - 64}" y="{pad + 8}" fill="#94a3b8" font-size="11">max {y_max:.2f}</text>'
        f'<text x="{width - pad - 64}" y="{height - pad - 4}" fill="#94a3b8" font-size="11">min {y_min:.2f}</text>'
        f'<text x="{width / 2:.1f}" y="{height - 10}" text-anchor="middle" fill="#94a3b8" font-size="11">'
        f"Equal Evaluation Call Budget (1 .. {n_pts})</text>"
        "</svg>"
    )


def render_bon_report(report: BoNComparisonReport, out_path: str) -> str:
    """Write a standalone bilingual (EN / 中文) HTML report card comparing Evolution vs Best-of-N."""
    budget = max(1, report.eval_budget)
    evo_mean_curve: List[float] = []
    bon_mean_curve: List[float] = []
    for step in range(budget):
        evo_vals = [
            t.evo_curve[min(step, len(t.evo_curve) - 1)] if t.evo_curve else t.seed_score
            for t in report.trials
        ]
        bon_vals = [
            t.bon_curve[min(step, len(t.bon_curve) - 1)] if t.bon_curve else t.seed_score
            for t in report.trials
        ]
        evo_mean_curve.append(sum(evo_vals) / max(1, len(evo_vals)))
        bon_mean_curve.append(sum(bon_vals) / max(1, len(bon_vals)))

    svg_chart = _svg_bon_comparison_chart(evo_mean_curve, bon_mean_curve, report.seed_score)
    rows_html = "".join(
        f"<tr><td>#{t.trial_index + 1} (seed={t.seed})</td>"
        f"<td><strong>{t.evo_best_score:.4f}</strong> ({t.evo_best_heldout:.4f})</td>"
        f"<td>{t.bon_best_score:.4f} ({t.bon_best_heldout:.4f})</td>"
        f"<td>{t.best_score_delta:+.4f}</td>"
        f"<td>{t.evo_eval_calls} / {t.bon_eval_calls}</td>"
        f"<td>{t.evo_pre_eval_filtered} / {t.evo_proposals}</td>"
        f"<td>{t.bon_duplicate_evals}</td>"
        f"<td>{t.evo_wall_time_s:.2f}s / {t.bon_wall_time_s:.2f}s</td>"
        f"<td><code>{html.escape(t.winner.upper())}</code></td></tr>"
        for t in report.trials
    )
    target = html.escape(report.target_name)
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>InferEvolve v0.6 — Evolution vs Best-of-N ({target})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#020617; color:#e2e8f0; margin:0; padding:24px; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:20px; }}
  h1 {{ margin:0; font-size:22px; }}
  button {{ background:#0ea5e9; color:#020617; border:none; border-radius:8px; padding:8px 14px; font-weight:600; cursor:pointer; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
  .label {{ color:#94a3b8; font-size:12px; text-transform:uppercase; }}
  .val {{ font-size:22px; font-weight:700; margin-top:4px; color:#38bdf8; }}
  .sub {{ color:#94a3b8; font-size:12px; margin-top:4px; }}
  .panel {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:16px; margin-bottom:18px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:8px; border-bottom:1px solid #1e293b; }}
  th {{ color:#94a3b8; }}
  code {{ background:#1e293b; padding:2px 6px; border-radius:4px; color:#f8fafc; }}
  .zh {{ display:none; }}
  body.lang-zh .en {{ display:none; }}
  body.lang-zh .zh {{ display:inline; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>InferEvolve v0.6 — <span class="en">Evolution vs Best-of-N</span><span class="zh">演化搜索 vs Best-of-N 等预算对照</span> <code>{target}</code></h1>
      <div style="color:#94a3b8;font-size:13px;">
        <span class="en">AdaEvolve Multi-Island + HGM CMP + AST Semantic Rejection Filter vs Independent Sampling (budget={report.eval_budget} evals × {report.num_trials} trials)</span>
        <span class="zh">AdaEvolve 多岛屿 + HGM 谱系元生产力 + AST 语义排重 vs 独立随机采样（等评测预算={report.eval_budget} 次 × {report.num_trials} 组配对实验）</span>
      </div>
    </div>
    <button onclick="document.body.classList.toggle('lang-zh')">中 / EN</button>
  </header>

  <div class="cards">
    <div class="card">
      <div class="label"><span class="en">Paired Win Rate</span><span class="zh">配对胜率</span></div>
      <div class="val">{report.paired_win_rate:.1%}</div>
      <div class="sub">W={report.wins} / T={report.ties} / L={report.losses}</div>
    </div>
    <div class="card">
      <div class="label"><span class="en">Mean Score Delta</span><span class="zh">平均最优分提升</span></div>
      <div class="val">{report.mean_best_score_delta:+.4f}</div>
      <div class="sub">Evo {report.mean_evo_best_score:.4f} vs BoN {report.mean_bon_best_score:.4f}</div>
    </div>
    <div class="card">
      <div class="label"><span class="en">Pre-Eval Clone Savings</span><span class="zh">评测前克隆拦截率</span></div>
      <div class="val">{report.clone_savings_rate:.1%}</div>
      <div class="sub">{report.total_pre_eval_filtered} / {report.total_evo_proposals} filtered</div>
    </div>
    <div class="card">
      <div class="label"><span class="en">Eval Efficiency Ratio</span><span class="zh">单次评测增益比</span></div>
      <div class="val">{report.eval_efficiency_ratio:.2f}x</div>
      <div class="sub">Evo {report.evo_eval_efficiency:.4f} vs BoN {report.bon_eval_efficiency:.4f}/eval</div>
    </div>
    <div class="card">
      <div class="label"><span class="en">Mean Wall-Clock</span><span class="zh">平均耗时</span></div>
      <div class="val">{report.mean_evo_wall_time_s:.2f}s</div>
      <div class="sub">BoN {report.mean_bon_wall_time_s:.2f}s | BoN dup waste {report.bon_duplicate_waste_rate:.1%}</div>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0;font-size:16px;">
      <span class="en">Best Score Progression Under Equal Evaluation Budget</span>
      <span class="zh">等评测预算下最优适应度收敛对比曲线</span>
    </h2>
    {svg_chart}
  </div>

  <div class="panel">
    <h2 style="margin-top:0;font-size:16px;">
      <span class="en">Paired Trial Breakdown</span>
      <span class="zh">逐组配对实验明细</span>
    </h2>
    <table>
      <thead>
        <tr>
          <th>Trial</th>
          <th>Evo Best (Heldout)</th>
          <th>BoN Best (Heldout)</th>
          <th>Delta</th>
          <th>Evals (Evo/BoN)</th>
          <th>Pre-Eval Filtered</th>
          <th>BoN Dup Evals</th>
          <th>Wall (Evo/BoN)</th>
          <th>Winner</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(doc, encoding="utf-8")
    return str(dest)


class BestOfNComparator:
    """Equal-budget controlled benchmark harness: Evolution vs Best-of-N independent sampling."""

    def __init__(
        self,
        *,
        target: Optional[EvolutionTarget] = None,
        target_name: str = "vllm_ascend_triton_attention",
        target_kwargs: Optional[Dict[str, Any]] = None,
        eval_budget: int = 8,
        num_trials: int = 3,
        num_islands: int = 3,
        migration_interval: int = 2,
        cmp_weight: float = 0.35,
        semantic_threshold: float = 0.90,
        max_proposal_multiplier: int = 4,
        guard_profile: Optional[str] = None,
        enforce_mutation_gate: bool = True,
        base_seed: int = 42,
        llm_factory: Optional[Callable[[int], LLMClient]] = None,
        sandbox: Optional[SandboxBackend] = None,
        output_dir: Optional[str] = None,
    ) -> None:
        if eval_budget < 1:
            raise ValueError("eval_budget must be >= 1")
        if num_trials < 1:
            raise ValueError("num_trials must be >= 1")
        self.target = target or get_target(target_name, **(target_kwargs or {}))
        self.eval_budget = int(eval_budget)
        self.num_trials = int(num_trials)
        self.num_islands = max(1, int(num_islands))
        self.migration_interval = max(1, int(migration_interval))
        self.cmp_weight = float(cmp_weight)
        self.semantic_threshold = float(semantic_threshold)
        self.max_proposal_multiplier = max(1, int(max_proposal_multiplier))
        self.guard_profile = guard_profile or self.target.default_guard_profile
        self.enforce_mutation_gate = bool(enforce_mutation_gate)
        self.base_seed = int(base_seed)
        self.llm_factory = llm_factory or (lambda s: PromptConditionedOfflineMutator(seed=s))
        self.sandbox = sandbox or SubprocessSandbox(timeout_s=30.0)
        self.output_dir = Path(output_dir) if output_dir else None

    def _build_prompt(
        self,
        parent: Candidate,
        arm: Optional[MutatorArm],
        reflection: str = "",
        island_id: Optional[int] = None,
    ) -> str:
        p_score = parent.eval_result.score if parent.eval_result else 0.0
        p_held = parent.eval_result.heldout_score if parent.eval_result else 0.0
        header = f"## Target: {self.target.name}" + (f" (Island {island_id})" if island_id is not None else "")
        parts = [header, self.target.task_instructions()]
        if arm is not None:
            parts.append(f"\n## Mutation Strategy ({arm.name})\n{arm.strategy}")
        parts.append(
            f"\n## Parent Candidate ({parent.candidate_id})\n"
            f"score={p_score:.4f}, heldout={p_held:.4f}\n"
            f"```python\n{parent.code.rstrip()}\n```"
        )
        if reflection:
            parts.append(f"\n## Self-Improvement Memory (SIM)\n{reflection}")
        return "\n".join(parts)

    def _run_evolution_trial(
        self,
        trial_seed: int,
        seed_cand: Candidate,
        seed_score: float,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        llm = self.llm_factory(trial_seed)
        guard = InferenceASTGuard(profile=self.guard_profile)
        proxy = _BudgetedTargetProxy(self.target, self.eval_budget)
        islands = AdaIslandManager(
            num_islands=self.num_islands,
            migration_interval=self.migration_interval,
            migration_policy="best_to_worst",
            seed=trial_seed,
        )
        cmp_archive = IslandArchive(
            num_islands=self.num_islands,
            cmp_weight=self.cmp_weight,
            seed=trial_seed,
        )
        sem_filter = SemanticRejectionFilter(threshold=self.semantic_threshold, auto_register=True)
        bandit = UCB1MutatorBandit(arms=_ARMS)
        memory = SIMLedger(None)

        seed_sig = sem_filter.register(seed_cand.candidate_id, seed_cand.code)
        seeded = Candidate(
            candidate_id=seed_cand.candidate_id,
            parent_id=None,
            generation=0,
            island_id=0,
            code=seed_cand.code,
            rationale=seed_cand.rationale,
            mutator_arm="seed",
            guard=seed_cand.guard,
            eval_result=seed_cand.eval_result,
            novelty=1.0,
            combined_fitness=seed_score,
            metadata={"semantic_sig": seed_sig},
        )
        islands.seed_baseline(seeded)
        cmp_archive.add(seeded)

        proposals = 0
        pre_eval_filtered = 0
        guard_rejected = 0
        best_score = seed_score
        best_heldout = seed_cand.eval_result.heldout_score if (seed_cand.eval_result and seed_cand.eval_result.passed) else 0.0
        curve: List[float] = []
        max_proposals = self.eval_budget * self.max_proposal_multiplier
        eval_step = 0

        while proxy.eval_calls < self.eval_budget and proposals < max_proposals:
            proposals += 1
            island_id = islands.select_island()
            # Combine AdaEvolve island selection with HGM CMP parent selection
            isl_elites = list(islands.islands[island_id].elites)
            if isl_elites:
                scores = [
                    cmp_archive.selection_score(c.candidate_id)
                    if c.candidate_id in cmp_archive._by_id
                    else float(c.combined_fitness)
                    for c in isl_elites
                ]
                lo = min(scores)
                weights = [max(0.05, (s - lo) + 0.15) for s in scores]
                parent = islands.rng.choices(isl_elites, weights=weights, k=1)[0]
            else:
                parent = islands.select_parent(island_id)

            arm = bandit.select()
            prompt = self._build_prompt(parent, arm, memory.format_reflection_context(), island_id=island_id)
            raw_reply = llm.complete(_COMPARE_SYSTEM_PROMPT, prompt, temperature=arm.temperature, model=arm.model)
            rationale = extract_rationale(raw_reply)
            new_code, diff_txt, patch_err = apply_llm_patch(parent.code, raw_reply)
            if new_code is None:
                islands.release_pending(island_id)
                bandit.update(arm.name, 0.0)
                continue

            guard_rep = guard.check_candidate(new_code)
            if not guard_rep.passed:
                guard_rejected += 1
                islands.release_pending(island_id)
                bandit.update(arm.name, 0.0)
                continue

            cand_id = f"evo_p{proposals:04d}"
            decision = sem_filter.should_accept(new_code, candidate_id=cand_id)
            if not decision.accepted:
                pre_eval_filtered += 1
                islands.release_pending(island_id)
                bandit.update(arm.name, 0.0)
                continue

            eval_step += 1
            eval_res = proxy.evaluate(
                new_code,
                self.sandbox,
                enforce_mutation_gate=self.enforce_mutation_gate,
            )
            p_score = parent.eval_result.score if (parent.eval_result and parent.eval_result.passed) else 0.0
            score = eval_res.score if eval_res.passed else 0.0
            cand = Candidate(
                candidate_id=cand_id,
                parent_id=parent.candidate_id,
                generation=eval_step,
                island_id=island_id,
                code=new_code,
                diff=diff_txt,
                rationale=rationale,
                mutator_arm=arm.name,
                guard=guard_rep,
                eval_result=eval_res,
                novelty=max(0.0, 1.0 - decision.similarity),
                combined_fitness=(
                    score * (0.85 + 0.15 * max(0.0, 1.0 - decision.similarity)) if eval_res.passed else 0.0
                ),
                metadata={"semantic_sig": decision.normalized_sha256},
            )
            islands.record(island_id, cand, semantic_sig=decision.normalized_sha256)
            cmp_archive.add(cand)
            delta = score - p_score
            bandit.update(arm.name, max(0.0, score + max(0.0, delta)) if eval_res.passed else 0.0)
            memory.record(
                MemoryEntry(
                    candidate_id=cand_id,
                    parent_id=parent.candidate_id,
                    generation=eval_step,
                    mutator_arm=arm.name,
                    rationale=rationale,
                    passed=eval_res.passed,
                    parent_score=p_score,
                    score=score,
                    heldout_score=eval_res.heldout_score if eval_res.passed else 0.0,
                    delta_score=delta,
                    error=eval_res.error,
                )
            )
            if eval_res.passed and score > best_score:
                best_score = score
                best_heldout = eval_res.heldout_score
            curve.append(round(best_score, 6))
            if eval_step % max(1, self.num_islands) == 0:
                islands.maybe_migrate(eval_step // max(1, self.num_islands))

        snap = islands.snapshot()
        return {
            "best_score": round(best_score, 6),
            "best_heldout": round(best_heldout, 6),
            "eval_calls": proxy.eval_calls,
            "proposals": proposals,
            "pre_eval_filtered": pre_eval_filtered,
            "guard_rejected": guard_rejected,
            "migrations": int(snap["migrations_count"]),
            "diversity_entropy": float(snap["diversity_entropy"]),
            "wall_time_s": round(time.perf_counter() - t0, 4),
            "curve": tuple(curve) if curve else (round(seed_score, 6),),
        }

    def _run_bon_trial(
        self,
        trial_seed: int,
        seed_cand: Candidate,
        seed_score: float,
    ) -> Dict[str, Any]:
        """Independent Best-of-N sampling from seed only (no parent chaining, no clone pre-filter)."""
        t0 = time.perf_counter()
        llm = self.llm_factory(trial_seed)
        guard = InferenceASTGuard(profile=self.guard_profile)
        proxy = _BudgetedTargetProxy(self.target, self.eval_budget)
        # Passive post-hoc detector solely to measure how many BoN evals were spent on clones
        passive_dup_detector = SemanticRejectionFilter(threshold=self.semantic_threshold, auto_register=True)
        passive_dup_detector.register(seed_cand.candidate_id, seed_cand.code)

        proposals = 0
        duplicate_evals = 0
        guard_rejected = 0
        best_score = seed_score
        best_heldout = seed_cand.eval_result.heldout_score if (seed_cand.eval_result and seed_cand.eval_result.passed) else 0.0
        curve: List[float] = []
        max_proposals = self.eval_budget * self.max_proposal_multiplier
        seed_prompt = self._build_prompt(seed_cand, arm=None, reflection="")

        while proxy.eval_calls < self.eval_budget and proposals < max_proposals:
            proposals += 1
            raw_reply = llm.complete(_COMPARE_SYSTEM_PROMPT, seed_prompt, temperature=0.8)
            new_code, _diff, _err = apply_llm_patch(seed_cand.code, raw_reply)
            if new_code is None:
                continue
            guard_rep = guard.check_candidate(new_code)
            if not guard_rep.passed:
                guard_rejected += 1
                continue

            dup_check = passive_dup_detector.should_accept(new_code, candidate_id=f"bon_p{proposals:04d}")
            if not dup_check.accepted:
                duplicate_evals += 1

            eval_res = proxy.evaluate(
                new_code,
                self.sandbox,
                enforce_mutation_gate=self.enforce_mutation_gate,
            )
            if eval_res.passed and eval_res.score > best_score:
                best_score = eval_res.score
                best_heldout = eval_res.heldout_score
            curve.append(round(best_score, 6))

        return {
            "best_score": round(best_score, 6),
            "best_heldout": round(best_heldout, 6),
            "eval_calls": proxy.eval_calls,
            "proposals": proposals,
            "duplicate_evals": duplicate_evals,
            "guard_rejected": guard_rejected,
            "wall_time_s": round(time.perf_counter() - t0, 4),
            "curve": tuple(curve) if curve else (round(seed_score, 6),),
        }

    def run(self, *, verbose: bool = False) -> BoNComparisonReport:
        """Execute paired equal-budget trials and optionally persist JSON + bilingual HTML report."""
        seed_code = self.target.seed_code()
        guard = InferenceASTGuard(profile=self.guard_profile)
        seed_guard = guard.check_candidate(seed_code)
        seed_eval = self.target.evaluate(
            seed_code,
            self.sandbox,
            enforce_mutation_gate=self.enforce_mutation_gate,
        )
        seed_score = seed_eval.score if seed_eval.passed else 0.0
        seed_cand = Candidate(
            candidate_id="g00_seed",
            parent_id=None,
            generation=0,
            island_id=0,
            code=seed_code,
            rationale="shared baseline seed",
            mutator_arm="seed",
            guard=seed_guard,
            eval_result=seed_eval,
            novelty=1.0,
            combined_fitness=seed_score,
        )

        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        trials: List[TrialComparison] = []
        wins = 0
        ties = 0
        losses = 0

        for idx in range(self.num_trials):
            t_seed = self.base_seed + idx * 101
            evo = self._run_evolution_trial(t_seed, seed_cand, seed_score)
            bon = self._run_bon_trial(t_seed, seed_cand, seed_score)
            delta = round(evo["best_score"] - bon["best_score"], 6)
            held_delta = round(evo["best_heldout"] - bon["best_heldout"], 6)
            if delta > 1e-6:
                winner = "evolution"
                wins += 1
            elif delta < -1e-6:
                winner = "bon"
                losses += 1
            else:
                winner = "tie"
                ties += 1
            trial = TrialComparison(
                trial_index=idx,
                seed=t_seed,
                seed_score=round(seed_score, 6),
                evo_best_score=evo["best_score"],
                evo_best_heldout=evo["best_heldout"],
                evo_eval_calls=evo["eval_calls"],
                evo_proposals=evo["proposals"],
                evo_pre_eval_filtered=evo["pre_eval_filtered"],
                evo_guard_rejected=evo["guard_rejected"],
                evo_migrations=evo["migrations"],
                evo_diversity_entropy=evo["diversity_entropy"],
                evo_wall_time_s=evo["wall_time_s"],
                evo_curve=evo["curve"],
                bon_best_score=bon["best_score"],
                bon_best_heldout=bon["best_heldout"],
                bon_eval_calls=bon["eval_calls"],
                bon_proposals=bon["proposals"],
                bon_duplicate_evals=bon["duplicate_evals"],
                bon_guard_rejected=bon["guard_rejected"],
                bon_wall_time_s=bon["wall_time_s"],
                bon_curve=bon["curve"],
                best_score_delta=delta,
                heldout_score_delta=held_delta,
                winner=winner,
            )
            trials.append(trial)
            if verbose:
                print(
                    f"[BoN Trial {idx + 1}/{self.num_trials}] "
                    f"evo={trial.evo_best_score:.4f} (evals={trial.evo_eval_calls}, filtered={trial.evo_pre_eval_filtered}) "
                    f"vs bon={trial.bon_best_score:.4f} (evals={trial.bon_eval_calls}, dup_evals={trial.bon_duplicate_evals}) "
                    f"delta={trial.best_score_delta:+.4f} [{winner.upper()}]"
                )

        n = len(trials)
        mean_evo = sum(t.evo_best_score for t in trials) / n
        mean_bon = sum(t.bon_best_score for t in trials) / n
        mean_evo_held = sum(t.evo_best_heldout for t in trials) / n
        mean_bon_held = sum(t.bon_best_heldout for t in trials) / n
        tot_evo_evals = sum(t.evo_eval_calls for t in trials)
        tot_bon_evals = sum(t.bon_eval_calls for t in trials)
        tot_evo_props = sum(t.evo_proposals for t in trials)
        tot_filtered = sum(t.evo_pre_eval_filtered for t in trials)
        tot_bon_dups = sum(t.bon_duplicate_evals for t in trials)
        mean_evo_wall = sum(t.evo_wall_time_s for t in trials) / n
        mean_bon_wall = sum(t.bon_wall_time_s for t in trials) / n

        evo_gain = max(0.0, mean_evo - seed_score)
        bon_gain = max(0.0, mean_bon - seed_score)
        mean_evo_evals = max(1.0, tot_evo_evals / n)
        mean_bon_evals = max(1.0, tot_bon_evals / n)
        evo_eff = evo_gain / mean_evo_evals
        bon_eff = bon_gain / mean_bon_evals
        eff_ratio = (evo_eff / bon_eff) if bon_eff > 1e-9 else (1.0 if evo_eff <= 1e-9 else round(evo_eff / 1e-4, 3))

        report = BoNComparisonReport(
            target_name=self.target.name,
            eval_budget=self.eval_budget,
            num_trials=n,
            num_islands=self.num_islands,
            semantic_threshold=self.semantic_threshold,
            seed_score=round(seed_score, 6),
            wins=wins,
            ties=ties,
            losses=losses,
            paired_win_rate=round(wins / n, 6),
            mean_evo_best_score=round(mean_evo, 6),
            mean_bon_best_score=round(mean_bon, 6),
            mean_best_score_delta=round(mean_evo - mean_bon, 6),
            mean_evo_best_heldout=round(mean_evo_held, 6),
            mean_bon_best_heldout=round(mean_bon_held, 6),
            mean_heldout_delta=round(mean_evo_held - mean_bon_held, 6),
            total_evo_eval_calls=tot_evo_evals,
            total_bon_eval_calls=tot_bon_evals,
            total_evo_proposals=tot_evo_props,
            total_pre_eval_filtered=tot_filtered,
            clone_savings_rate=round(tot_filtered / max(1, tot_evo_props), 6),
            total_bon_duplicate_evals=tot_bon_dups,
            bon_duplicate_waste_rate=round(tot_bon_dups / max(1, tot_bon_evals), 6),
            mean_evo_wall_time_s=round(mean_evo_wall, 4),
            mean_bon_wall_time_s=round(mean_bon_wall, 4),
            evo_eval_efficiency=round(evo_eff, 6),
            bon_eval_efficiency=round(bon_eff, 6),
            eval_efficiency_ratio=round(eff_ratio, 4),
            trials=tuple(trials),
        )

        if self.output_dir is not None:
            json_path = self.output_dir / "bon_comparison.json"
            html_path = self.output_dir / "bon_comparison.html"
            report_with_paths = replace(
                report,
                json_report_path=str(json_path),
                html_report_path=str(html_path),
            )
            render_bon_report(report_with_paths, str(html_path))
            json_path.write_text(
                json.dumps(report_with_paths.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return report_with_paths

        return report
