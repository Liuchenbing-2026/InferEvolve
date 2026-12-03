# SPDX-License-Identifier: Apache-2.0
"""RSIEngine: end-to-end recursive self-improvement orchestrator for inference frameworks."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from infer_evolve.core.memory import SIMLedger
from infer_evolve.core.patcher import apply_llm_patch, extract_rationale
from infer_evolve.core.types import Candidate, MemoryEntry, MutatorArm, RunConfig
from infer_evolve.evolution.archive import IslandArchive
from infer_evolve.evolution.bandit import UCB1MutatorBandit
from infer_evolve.evolution.novelty import NoveltyScorer, novelty_factor
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.llm.client import LLMClient, OpenAICompatClient, RuleBasedDemoClient
from infer_evolve.rlvr.exporter import RLVRDatasetExporter
from infer_evolve.sandbox.runner import RemoteHTTPSandbox, SandboxBackend, SubprocessSandbox
from infer_evolve.targets import EvolutionTarget, get_target
from infer_evolve.viz.dashboard import render_evolution_dashboard

DEFAULT_MUTATOR_ARMS: Sequence[MutatorArm] = (
    MutatorArm(
        name="surgical_diff",
        strategy="Make minimal targeted SEARCH/REPLACE optimizations improving hot paths.",
        temperature=0.5,
    ),
    MutatorArm(
        name="algorithmic_redesign",
        strategy="Explore a stronger scheduling/tiling algorithm while preserving all invariants.",
        temperature=0.85,
    ),
    MutatorArm(
        name="tail_latency_guard",
        strategy="Focus specifically on worst-case held-out workloads, starvation, and memory bounds.",
        temperature=0.7,
    ),
)

_SYSTEM_PROMPT = (
    "You are an expert LLM inference-engine systems engineer specializing in vLLM, vLLM-Ascend, and SGLang.\n"
    "Output a one-line `RATIONALE: <hypothesis>` followed by either:\n"
    "  1) Surgical SEARCH/REPLACE hunks (`<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`), OR\n"
    "  2) A complete fenced ```python ... ``` replacement.\n"
    "Respect all correctness invariants, avoid mutable module globals, and optimize for held-out generalization."
)


class RSIEngine:
    """Runs multi-island MAP-Elites + CMP + TF-IDF novelty + SIM RSI loops."""

    def __init__(
        self,
        config: RunConfig,
        *,
        target: Optional[EvolutionTarget] = None,
        llm: Optional[LLMClient] = None,
        sandbox: Optional[SandboxBackend] = None,
        arms: Sequence[MutatorArm] = DEFAULT_MUTATOR_ARMS,
    ) -> None:
        self.config = config
        self.target = target or get_target(config.target, **config.target_kwargs)
        self.out_dir = Path(config.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        if llm is not None:
            self.llm = llm
        elif config.llm_base_url and config.llm_model:
            self.llm = OpenAICompatClient(
                base_url=config.llm_base_url,
                model=config.llm_model,
                api_key_env=config.llm_api_key_env,
            )
        else:
            self.llm = RuleBasedDemoClient()

        if sandbox is not None:
            self.sandbox = sandbox
        elif config.sandbox_mode == "remote_http":
            self.sandbox = RemoteHTTPSandbox(
                url=config.sandbox_url,
                timeout_s=config.sandbox_timeout_s,
            )
        else:
            self.sandbox = SubprocessSandbox(
                timeout_s=config.sandbox_timeout_s,
                memory_limit_mb=config.sandbox_memory_mb,
            )

        self.guard = InferenceASTGuard(profile=config.guard_profile or self.target.default_guard_profile)
        self.archive = IslandArchive(
            num_islands=config.num_islands,
            grid_bins=config.grid_bins,
            cmp_weight=config.cmp_weight,
            seed=config.seed,
        )
        self.bandit = UCB1MutatorBandit(arms=arms)
        self.memory = SIMLedger(str(self.out_dir / "sim_ledger.jsonl"))
        self.exporter = RLVRDatasetExporter()
        self._sibling_code_groups: List[List[str]] = []
        self._seq = 0

    def _next_id(self, gen: int) -> str:
        self._seq += 1
        return f"g{gen:02d}_c{self._seq:04d}"

    def _build_prompt(self, parent: Candidate, arm: MutatorArm) -> str:
        reflection = self.memory.format_reflection_context()
        parent_score = parent.eval_result.score if parent.eval_result else 0.0
        parent_held = parent.eval_result.heldout_score if parent.eval_result else 0.0
        parent_metrics = parent.eval_result.metrics if parent.eval_result else {}
        parts = [
            f"## Target: {self.target.name}",
            self.target.task_instructions(),
            f"\n## Mutation Strategy ({arm.name})\n{arm.strategy}",
            (
                f"\n## Parent Candidate ({parent.candidate_id})\n"
                f"score={parent_score:.4f}, heldout={parent_held:.4f}, metrics={parent_metrics}\n"
                f"```python\n{parent.code.rstrip()}\n```"
            ),
        ]
        if reflection:
            parts.append(f"\n## Self-Improvement Memory (SIM)\n{reflection}")
        return "\n".join(parts)

    def _seed_archive(self) -> Candidate:
        seed_code = self.target.seed_code()
        guard_report = self.guard.check_candidate(seed_code)
        eval_res = self.target.evaluate(
            seed_code,
            self.sandbox,
            enforce_mutation_gate=self.config.enforce_mutation_gate,
        )
        seed_cand = Candidate(
            candidate_id="g00_seed",
            parent_id=None,
            generation=0,
            island_id=0,
            code=seed_code,
            rationale="initial baseline seed",
            mutator_arm="seed",
            guard=guard_report,
            eval_result=eval_res,
            novelty=1.0,
            combined_fitness=eval_res.score if eval_res.passed else 0.0,
        )
        self.archive.add(seed_cand)
        return seed_cand

    def run(self, *, verbose: bool = True) -> Dict[str, Any]:
        seed_cand = self._seed_archive()
        seed_score = seed_cand.eval_result.score if seed_cand.eval_result else 0.0
        if verbose:
            print(
                f"[InferEvolve] target={self.target.name} guard={self.guard.profile} "
                f"seed_passed={bool(seed_cand.eval_result and seed_cand.eval_result.passed)} "
                f"seed_score={seed_score:.4f}"
            )

        for gen in range(1, self.config.generations + 1):
            gen_candidates: List[Candidate] = []
            gen_codes: List[str] = []

            for child_idx in range(self.config.children_per_gen):
                island_id = (gen + child_idx) % self.config.num_islands
                parent = self.archive.select_parent(island_id)
                parent_score = parent.eval_result.score if (parent.eval_result and parent.eval_result.passed) else 0.0
                arm = self.bandit.select()

                raw_reply = self.llm.complete(
                    _SYSTEM_PROMPT,
                    self._build_prompt(parent, arm),
                    temperature=arm.temperature,
                    model=arm.model,
                )
                rationale = extract_rationale(raw_reply)
                new_code, diff_txt, patch_err = apply_llm_patch(parent.code, raw_reply)

                cand_id = self._next_id(gen)
                if new_code is None:
                    cand = Candidate(
                        candidate_id=cand_id,
                        parent_id=parent.candidate_id,
                        generation=gen,
                        island_id=island_id,
                        code=parent.code,
                        rationale=rationale,
                        mutator_arm=arm.name,
                    )
                    self.bandit.update(arm.name, 0.0)
                    self.memory.record(
                        MemoryEntry(
                            candidate_id=cand_id,
                            parent_id=parent.candidate_id,
                            generation=gen,
                            mutator_arm=arm.name,
                            rationale=rationale,
                            passed=False,
                            parent_score=parent_score,
                            score=0.0,
                            heldout_score=0.0,
                            delta_score=-parent_score,
                            error=f"patch_error: {patch_err}",
                        )
                    )
                    continue

                guard_report = self.guard.check_candidate(new_code)
                if not guard_report.passed:
                    cand = Candidate(
                        candidate_id=cand_id,
                        parent_id=parent.candidate_id,
                        generation=gen,
                        island_id=island_id,
                        code=new_code,
                        diff=diff_txt,
                        rationale=rationale,
                        mutator_arm=arm.name,
                        guard=guard_report,
                    )
                    self.bandit.update(arm.name, 0.0)
                    self.memory.record(
                        MemoryEntry(
                            candidate_id=cand_id,
                            parent_id=parent.candidate_id,
                            generation=gen,
                            mutator_arm=arm.name,
                            rationale=rationale,
                            passed=False,
                            parent_score=parent_score,
                            score=0.0,
                            heldout_score=0.0,
                            delta_score=-parent_score,
                            error=f"ast_guard: {guard_report.summary()}",
                            diff_excerpt=diff_txt[:400],
                        )
                    )
                    gen_candidates.append(cand)
                    continue

                eval_res = self.target.evaluate(
                    new_code,
                    self.sandbox,
                    enforce_mutation_gate=self.config.enforce_mutation_gate,
                )
                cand = Candidate(
                    candidate_id=cand_id,
                    parent_id=parent.candidate_id,
                    generation=gen,
                    island_id=island_id,
                    code=new_code,
                    diff=diff_txt,
                    rationale=rationale,
                    mutator_arm=arm.name,
                    guard=guard_report,
                    eval_result=eval_res,
                )
                gen_candidates.append(cand)
                gen_codes.append(new_code)

            # Compute TF-IDF + Union-Find novelty across this generation against archive history
            scored_cands = [c for c in gen_candidates if c.eval_result is not None]
            if scored_cands:
                history_codes = [c.code for c in self.archive.all_candidates()]
                batch_codes = [c.code for c in scored_cands]
                scorer = NoveltyScorer(
                    history_codes + batch_codes,
                    cluster_quantile=self.config.novelty_quantile,
                    calibration_groups=self._sibling_code_groups + [batch_codes],
                )
                novelties = scorer.score(batch_codes)
                self._sibling_code_groups.append(batch_codes)
                for cand, nov in zip(scored_cands, novelties):
                    assert cand.eval_result is not None
                    cand.novelty = nov
                    if cand.eval_result.passed:
                        cand.combined_fitness = cand.eval_result.score * novelty_factor(
                            nov, self.config.novelty_floor
                        )
                    else:
                        cand.combined_fitness = 0.0

            # Admit candidates into MAP-Elites archive, update UCB1 bandit & SIM ledger
            for cand in gen_candidates:
                parent_cand = self.archive._by_id.get(cand.parent_id or "")
                p_score = (
                    parent_cand.eval_result.score
                    if (parent_cand and parent_cand.eval_result and parent_cand.eval_result.passed)
                    else 0.0
                )
                if cand.eval_result is None:
                    self.archive.add(cand)
                    continue
                self.archive.add(cand)
                score = cand.eval_result.score if cand.eval_result.passed else 0.0
                delta = score - p_score
                bandit_reward = max(0.0, score + max(0.0, delta)) if cand.eval_result.passed else 0.0
                self.bandit.update(cand.mutator_arm, bandit_reward)
                self.memory.record(
                    MemoryEntry(
                        candidate_id=cand.candidate_id,
                        parent_id=cand.parent_id,
                        generation=cand.generation,
                        mutator_arm=cand.mutator_arm,
                        rationale=cand.rationale,
                        passed=cand.eval_result.passed,
                        parent_score=p_score,
                        score=score,
                        heldout_score=cand.eval_result.heldout_score,
                        delta_score=delta,
                        error=cand.eval_result.error,
                        diff_excerpt=cand.diff[:400],
                    )
                )

            if self.config.migration_interval > 0 and gen % self.config.migration_interval == 0:
                self.archive.migrate_ring(top_k=1)

            if verbose:
                best_now = self.archive.best()
                best_s = best_now.eval_result.score if (best_now and best_now.eval_result) else 0.0
                best_h = best_now.eval_result.heldout_score if (best_now and best_now.eval_result) else 0.0
                print(
                    f"[Gen {gen:02d}/{self.config.generations:02d}] "
                    f"best={best_s:.4f} (heldout={best_h:.4f}) "
                    f"cells={self.archive.summary()['island_cells_filled']} "
                    f"sim_improved={self.memory.stats()['improved']}"
                )

        # Persist best evolved code & run summary
        best = self.archive.best()
        best_path = self.out_dir / "best_candidate.py"
        if best is not None:
            best_path.write_text(best.code, encoding="utf-8")

        rlvr_stats: Dict[str, int] = {}
        if self.config.export_rlvr:
            rlvr_stats = self.exporter.export(
                self.archive.all_candidates(),
                str(self.out_dir / "rlvr_trajectories.jsonl"),
                target_name=self.target.name,
            )

        summary: Dict[str, Any] = {
            "target": self.target.name,
            "seed_score": round(seed_score, 6),
            "archive": self.archive.summary(),
            "bandit": self.bandit.stats(),
            "sim_memory": self.memory.stats(),
            "rlvr_export": rlvr_stats,
            "best_candidate_path": str(best_path) if best else None,
        }
        dashboard_path = render_evolution_dashboard(
            summary,
            self.archive.all_candidates(),
            self.memory.entries,
            str(self.out_dir / "evolution_report.html"),
        )
        summary["dashboard_path"] = dashboard_path
        (self.out_dir / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary
