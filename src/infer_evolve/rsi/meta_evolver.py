# SPDX-License-Identifier: Apache-2.0
"""Darwin / HGM Recursive Meta-Self-Improvement Engine (MetaRSIEvolver).

Evolves InferEvolve's OWN search & hyperparameter meta-policy (``meta_policy.py``),
verifying every self-modification by running actual inner-loop inference evolution
trials across train AND held-out targets, enforcing AST safety redlines and strict
monotonic held-out promotion before recursively advancing to the next meta-generation.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infer_evolve.core.engine import DEFAULT_MUTATOR_ARMS, RSIEngine
from infer_evolve.core.patcher import apply_llm_patch, extract_rationale, unified_diff
from infer_evolve.core.types import MutatorArm, RunConfig, sha256_text
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.llm.client import LLMClient, OpenAICompatClient
from infer_evolve.sandbox.runner import SandboxBackend, SubprocessSandbox
from infer_evolve.viz.rsi_dashboard import render_rsi_report

_SEED_META_POLICY = '''\
def build_meta_plan(target_name, inner_generations):
    """Return InferEvolve's own inner-loop search policy configuration.

    Returns a dict with bounded keys:
      - cmp_weight: float in [0.0, 0.8] (HGM clade-metaproductivity weight)
      - novelty_floor: float in [0.5, 0.98]
      - num_islands: int in [1, 4]
      - migration_interval: int in [1, 4]
      - arm_temps: list[float] of 3 temperatures in [0.2, 1.1] for the 3 mutator arms
    """
    # Conservative naive meta-baseline: single island, zero CMP lineage weight, high temperature
    return {
        "cmp_weight": 0.0,
        "novelty_floor": 0.95,
        "num_islands": 1,
        "migration_interval": 4,
        "arm_temps": [0.9, 0.9, 0.9],
    }
'''


class _OfflineMetaMutator(LLMClient):
    """Deterministic offline meta-mutator proposing progressive self-modifications of meta_policy.py."""

    def __init__(self) -> None:
        self._step = 0

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        model: Optional[str] = None,
    ) -> str:
        self._step += 1
        variants = [
            (
                "RATIONALE: Enable 2-island MAP-Elites with HGM CMP=0.35 and calibrated novelty floor 0.75.\n"
                "```python\n"
                "def build_meta_plan(target_name, inner_generations):\n"
                "    return {\n"
                "        'cmp_weight': 0.35,\n"
                "        'novelty_floor': 0.75,\n"
                "        'num_islands': 2,\n"
                "        'migration_interval': 2,\n"
                "        'arm_temps': [0.45, 0.80, 0.65],\n"
                "    }\n"
                "```\n"
            ),
            (
                "RATIONALE: Deliberate unsafe meta-policy using mutable global to verify meta-AST guard.\n"
                "```python\n"
                "meta_cache = {}\n"
                "def build_meta_plan(target_name, inner_generations):\n"
                "    meta_cache[target_name] = inner_generations\n"
                "    return {'cmp_weight': 0.3, 'novelty_floor': 0.8, 'num_islands': 2, 'migration_interval': 2, 'arm_temps': [0.5, 0.8, 0.7]}\n"
                "```\n"
            ),
            (
                "RATIONALE: Target-aware adaptive meta-policy tuning island migration and HGM CMP for kernel vs scheduler targets.\n"
                "```python\n"
                "def build_meta_plan(target_name, inner_generations):\n"
                "    is_kernel = ('triton' in target_name) or ('rmsnorm' in target_name) or ('aclgraph' in target_name)\n"
                "    return {\n"
                "        'cmp_weight': 0.45 if is_kernel else 0.35,\n"
                "        'novelty_floor': 0.72 if is_kernel else 0.78,\n"
                "        'num_islands': 2,\n"
                "        'migration_interval': 1 if inner_generations <= 2 else 2,\n"
                "        'arm_temps': [0.40, 0.85, 0.60],\n"
                "    }\n"
                "```\n"
            ),
        ]
        return variants[(self._step - 1) % len(variants)]


@dataclass(frozen=True)
class MetaEvalResult:
    passed: bool
    meta_score: float
    train_uplift: float
    heldout_uplift: float
    pass_rate: float
    diversity_cells: int
    per_target: Dict[str, Dict[str, float]] = field(default_factory=dict)
    error: str = ""


@dataclass(frozen=True)
class MetaPolicyCandidate:
    meta_id: str
    parent_meta_id: Optional[str]
    meta_generation: int
    code: str
    code_sha256: str
    rationale: str
    eval_result: MetaEvalResult
    promoted: bool = False


def _validate_and_load_meta_plan(code: str, target_name: str, inner_gens: int) -> Tuple[Optional[Dict[str, Any]], str]:
    ns: Dict[str, Any] = {}
    try:
        exec(compile(code, "<meta_policy>", "exec"), ns)
    except Exception as exc:
        return None, f"compile/exec failed: {exc}"
    fn = ns.get("build_meta_plan")
    if not callable(fn):
        return None, "meta_policy must define callable build_meta_plan(target_name, inner_generations)"
    try:
        plan = fn(target_name, inner_gens)
    except Exception as exc:
        return None, f"build_meta_plan raised: {exc}"
    if not isinstance(plan, dict):
        return None, "build_meta_plan must return dict"

    try:
        cmp_w = float(plan["cmp_weight"])
        nov_f = float(plan["novelty_floor"])
        islands = int(plan["num_islands"])
        mig = int(plan["migration_interval"])
        temps = [float(t) for t in plan["arm_temps"]]
    except Exception as exc:
        return None, f"invalid meta plan fields: {exc}"

    if not (0.0 <= cmp_w <= 0.8):
        return None, f"cmp_weight {cmp_w} out of [0.0, 0.8]"
    if not (0.5 <= nov_f <= 0.98):
        return None, f"novelty_floor {nov_f} out of [0.5, 0.98]"
    if not (1 <= islands <= 4):
        return None, f"num_islands {islands} out of [1, 4]"
    if not (1 <= mig <= 4):
        return None, f"migration_interval {mig} out of [1, 4]"
    if len(temps) != 3 or any(not (0.2 <= t <= 1.1) for t in temps):
        return None, f"arm_temps must be 3 floats in [0.2, 1.1], got {temps}"

    return {
        "cmp_weight": cmp_w,
        "novelty_floor": nov_f,
        "num_islands": islands,
        "migration_interval": mig,
        "arm_temps": temps,
    }, ""


class MetaRSIEvolver:
    """Recursively improves InferEvolve's own meta-policy across real inner-loop targets."""

    def __init__(
        self,
        *,
        output_dir: str = "outputs/infer_evolve_meta_rsi",
        meta_generations: int = 2,
        candidates_per_meta_gen: int = 2,
        train_targets: Sequence[str] = ("vllm_scheduler",),
        heldout_targets: Sequence[str] = ("vllm_ascend_aclgraph_hotswap",),
        inner_generations: int = 2,
        inner_children: int = 2,
        llm: Optional[LLMClient] = None,
        inner_llm: Optional[LLMClient] = None,
        sandbox: Optional[SandboxBackend] = None,
        llm_base_url: str = "",
        llm_model: str = "",
    ) -> None:
        self.out_dir = Path(output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.meta_generations = int(meta_generations)
        self.candidates_per_meta_gen = int(candidates_per_meta_gen)
        self.train_targets = tuple(train_targets)
        self.heldout_targets = tuple(heldout_targets)
        self.inner_generations = int(inner_generations)
        self.inner_children = int(inner_children)

        if llm is not None:
            self.meta_llm = llm
        elif llm_base_url and llm_model:
            self.meta_llm = OpenAICompatClient(llm_base_url, llm_model)
        else:
            self.meta_llm = _OfflineMetaMutator()
        self.inner_llm = inner_llm
        self.sandbox = sandbox or SubprocessSandbox(timeout_s=20.0)
        self.guard = InferenceASTGuard("vllm_ascend")
        self._lineage: List[MetaPolicyCandidate] = []
        self._seq = 0

    def _evaluate_meta_policy(self, meta_id: str, code: str) -> MetaEvalResult:
        grep = self.guard.check_candidate(code)
        if not grep.passed:
            return MetaEvalResult(False, 0.0, 0.0, 0.0, 0.0, 0, error=f"meta_ast_guard: {grep.summary()}")

        per_target: Dict[str, Dict[str, float]] = {}
        train_uplifts: List[float] = []
        held_uplifts: List[float] = []
        pass_rates: List[float] = []
        total_cells = 0

        for split_name, target_list in (("train", self.train_targets), ("heldout", self.heldout_targets)):
            for t_name in target_list:
                plan, err = _validate_and_load_meta_plan(code, t_name, self.inner_generations)
                if plan is None:
                    return MetaEvalResult(False, 0.0, 0.0, 0.0, 0.0, 0, error=err)

                arms = tuple(
                    MutatorArm(base.name, base.strategy, temperature=temp, model=base.model)
                    for base, temp in zip(DEFAULT_MUTATOR_ARMS, plan["arm_temps"])
                )
                run_dir = self.out_dir / "trials" / f"{meta_id}_{t_name}"
                cfg = RunConfig(
                    target=t_name,
                    output_dir=str(run_dir),
                    generations=self.inner_generations,
                    children_per_gen=self.inner_children,
                    num_islands=plan["num_islands"],
                    migration_interval=plan["migration_interval"],
                    cmp_weight=plan["cmp_weight"],
                    novelty_floor=plan["novelty_floor"],
                    export_rlvr=False,
                )
                engine = RSIEngine(cfg, llm=self.inner_llm, sandbox=self.sandbox, arms=arms)
                summary = engine.run(verbose=False)
                seed_s = float(summary["seed_score"])
                best_s = float(summary["archive"]["best_score"])
                best_h = float(summary["archive"]["best_heldout"])
                uplift = max(0.0, best_s - seed_s)
                cells = sum(int(x) for x in summary["archive"]["island_cells_filled"])
                tot_c = max(1, int(summary["archive"]["total_candidates"]))
                pass_c = int(summary["archive"]["passing_candidates"])
                pr = pass_c / tot_c

                per_target[t_name] = {
                    "split": 0.0 if split_name == "train" else 1.0,
                    "seed_score": round(seed_s, 6),
                    "best_score": round(best_s, 6),
                    "best_heldout": round(best_h, 6),
                    "uplift": round(uplift, 6),
                    "cells": float(cells),
                }
                if split_name == "train":
                    train_uplifts.append(uplift)
                else:
                    held_uplifts.append(uplift)
                pass_rates.append(pr)
                total_cells += cells

        tr_up = sum(train_uplifts) / max(1, len(train_uplifts))
        ho_up = sum(held_uplifts) / max(1, len(held_uplifts))
        mean_pr = sum(pass_rates) / max(1, len(pass_rates))
        # Reward held-out downstream uplift, MAP-Elites diversity coverage, and sample validity
        div_bonus = min(1.0, total_cells / max(1.0, 4.0 * (len(self.train_targets) + len(self.heldout_targets))))
        meta_score = 0.55 * ho_up + 0.25 * tr_up + 0.12 * div_bonus + 0.08 * mean_pr

        return MetaEvalResult(
            passed=True,
            meta_score=round(meta_score, 6),
            train_uplift=round(tr_up, 6),
            heldout_uplift=round(ho_up, 6),
            pass_rate=round(mean_pr, 6),
            diversity_cells=total_cells,
            per_target=per_target,
        )

    def run(self, *, verbose: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        seed_eval = self._evaluate_meta_policy("meta_g00_seed", _SEED_META_POLICY)
        active = MetaPolicyCandidate(
            meta_id="meta_g00_seed",
            parent_meta_id=None,
            meta_generation=0,
            code=_SEED_META_POLICY,
            code_sha256=sha256_text(_SEED_META_POLICY),
            rationale="initial baseline meta-policy",
            eval_result=seed_eval,
            promoted=True,
        )
        self._lineage.append(active)
        if verbose:
            print(
                f"[MetaRSI G00] seed_meta_score={seed_eval.meta_score:.4f} "
                f"(heldout_uplift={seed_eval.heldout_uplift:.4f}, cells={seed_eval.diversity_cells})"
            )

        promotions = 0
        for mgen in range(1, self.meta_generations + 1):
            gen_best: Optional[MetaPolicyCandidate] = None
            for _ in range(self.candidates_per_meta_gen):
                self._seq += 1
                mid = f"meta_g{mgen:02d}_c{self._seq:03d}"
                prompt = (
                    f"## Meta-RSI Generation {mgen}\n"
                    f"Improve InferEvolve's own `build_meta_plan(target_name, inner_generations)` to maximize "
                    f"downstream held-out uplift and MAP-Elites cell diversity.\n"
                    f"Current active meta-policy ({active.meta_id}, score={active.eval_result.meta_score:.4f}):\n"
                    f"```python\n{active.code.rstrip()}\n```"
                )
                reply = self.meta_llm.complete(
                    "You are a meta-optimizer performing safe recursive self-improvement on InferEvolve.",
                    prompt,
                )
                rationale = extract_rationale(reply)
                new_code, _diff, err = apply_llm_patch(active.code, reply)
                if new_code is None:
                    cand = MetaPolicyCandidate(
                        meta_id=mid,
                        parent_meta_id=active.meta_id,
                        meta_generation=mgen,
                        code=active.code,
                        code_sha256=active.code_sha256,
                        rationale=rationale,
                        eval_result=MetaEvalResult(False, 0.0, 0.0, 0.0, 0.0, 0, error=f"patch: {err}"),
                        promoted=False,
                    )
                    self._lineage.append(cand)
                    continue

                ev = self._evaluate_meta_policy(mid, new_code)
                cand = MetaPolicyCandidate(
                    meta_id=mid,
                    parent_meta_id=active.meta_id,
                    meta_generation=mgen,
                    code=new_code,
                    code_sha256=sha256_text(new_code),
                    rationale=rationale,
                    eval_result=ev,
                    promoted=False,
                )
                self._lineage.append(cand)
                if ev.passed and (gen_best is None or ev.meta_score > gen_best.eval_result.meta_score):
                    gen_best = cand

            # Monotonic self-modification promotion gate: only promote if strictly better
            if gen_best is not None and gen_best.eval_result.meta_score > active.eval_result.meta_score + 1e-6:
                promoted_cand = MetaPolicyCandidate(
                    meta_id=gen_best.meta_id,
                    parent_meta_id=gen_best.parent_meta_id,
                    meta_generation=gen_best.meta_generation,
                    code=gen_best.code,
                    code_sha256=gen_best.code_sha256,
                    rationale=gen_best.rationale,
                    eval_result=gen_best.eval_result,
                    promoted=True,
                )
                self._lineage[-1] = promoted_cand if self._lineage[-1].meta_id == gen_best.meta_id else self._lineage[-1]
                for i, item in enumerate(self._lineage):
                    if item.meta_id == gen_best.meta_id:
                        self._lineage[i] = promoted_cand
                        break
                active = promoted_cand
                promotions += 1

            if verbose:
                print(
                    f"[MetaRSI G{mgen:02d}/{self.meta_generations:02d}] "
                    f"active={active.meta_id} meta_score={active.eval_result.meta_score:.4f} "
                    f"heldout_uplift={active.eval_result.heldout_uplift:.4f} promotions={promotions}"
                )

        # Persist best self-modified meta-policy & lineage ledger
        best_meta_path = self.out_dir / "meta_policy_best.py"
        best_meta_path.write_text(active.code, encoding="utf-8")
        diff_path = self.out_dir / "meta_policy_best.diff"
        diff_path.write_text(unified_diff(_SEED_META_POLICY, active.code, filename="meta_policy.py"), encoding="utf-8")
        lineage_path = self.out_dir / "meta_lineage.jsonl"
        with open(lineage_path, "w", encoding="utf-8") as handle:
            for item in self._lineage:
                handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

        summary: Dict[str, Any] = {
            "mode": "recursive_meta_self_improvement",
            "seed_meta_score": seed_eval.meta_score,
            "best_meta_score": active.eval_result.meta_score,
            "active_meta_id": active.meta_id,
            "promotions": promotions,
            "total_meta_candidates": len(self._lineage),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "best_meta_policy_path": str(best_meta_path),
            "best_meta_diff_path": str(diff_path),
            "lineage_path": str(lineage_path),
            "lineage": [
                {
                    "meta_id": x.meta_id,
                    "parent_meta_id": x.parent_meta_id,
                    "meta_generation": x.meta_generation,
                    "passed": x.eval_result.passed,
                    "meta_score": x.eval_result.meta_score,
                    "heldout_uplift": x.eval_result.heldout_uplift,
                    "diversity_cells": x.eval_result.diversity_cells,
                    "promoted": x.promoted,
                    "rationale": x.rationale,
                    "error": x.eval_result.error,
                }
                for x in self._lineage
            ],
        }
        summary["report_path"] = render_rsi_report(summary, str(self.out_dir / "rsi_report.html"))
        (self.out_dir / "meta_rsi_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary
