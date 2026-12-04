# SPDX-License-Identifier: Apache-2.0
"""RSIEngine: parallel, checkpoint-resumable evolutionary orchestrator for inference frameworks."""

from __future__ import annotations

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infer_evolve.core.memory import SIMLedger
from infer_evolve.core.multipatch import (
    apply_multifile_patch,
    is_multifile_bundle,
    multifile_unified_diff,
    pack_multifile_bundle,
    unpack_multifile_bundle,
)
from infer_evolve.core.patcher import apply_llm_patch, extract_rationale, unified_diff
from infer_evolve.core.types import (
    Candidate,
    EvalResult,
    GuardReport,
    GuardViolation,
    MemoryEntry,
    MutatorArm,
    RunConfig,
)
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


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".ckpt_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _candidate_to_dict(cand: Candidate) -> Dict[str, Any]:
    raw = asdict(cand)
    if cand.eval_result is not None:
        raw["eval_result"]["stdout"] = ""
        raw["eval_result"]["stderr"] = ""
    return raw


def _candidate_from_dict(raw: Dict[str, Any]) -> Candidate:
    guard_raw = raw.get("guard")
    guard: Optional[GuardReport] = None
    if isinstance(guard_raw, dict):
        guard = GuardReport(
            passed=bool(guard_raw.get("passed", False)),
            violations=[GuardViolation(**v) for v in guard_raw.get("violations", [])],
            warnings=[GuardViolation(**w) for w in guard_raw.get("warnings", [])],
        )
    eval_raw = raw.get("eval_result")
    eval_res: Optional[EvalResult] = None
    if isinstance(eval_raw, dict):
        er = dict(eval_raw)
        beh = er.get("behavior") or (0.0, 0.0)
        er["behavior"] = (float(beh[0]), float(beh[1]))
        eval_res = EvalResult(**er)
    return Candidate(
        candidate_id=str(raw["candidate_id"]),
        parent_id=raw.get("parent_id"),
        generation=int(raw["generation"]),
        island_id=int(raw["island_id"]),
        code=str(raw["code"]),
        diff=str(raw.get("diff", "")),
        rationale=str(raw.get("rationale", "")),
        mutator_arm=str(raw.get("mutator_arm", "seed")),
        code_sha256=str(raw.get("code_sha256", "")),
        guard=guard,
        eval_result=eval_res,
        novelty=float(raw.get("novelty", 1.0)),
        combined_fitness=float(raw.get("combined_fitness", 0.0)),
        created_at=float(raw.get("created_at", 0.0)),
        metadata=dict(raw.get("metadata") or {}),
    )


class RSIEngine:
    """Runs multi-island MAP-Elites + CMP + TF-IDF novelty + SIM RSI loops.

    Supports concurrent worker evaluation (``config.max_workers``) and crash-safe
    atomic checkpointing / resume (``config.resume`` via ``checkpoint.json``).
    """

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
        self.checkpoint_path = self.out_dir / "checkpoint.json"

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

    def _check_source_guard(self, code: str) -> GuardReport:
        if not is_multifile_bundle(code):
            return self.guard.check_candidate(code)
        all_violations: List[GuardViolation] = []
        all_warnings: List[GuardViolation] = []
        for rel, content in unpack_multifile_bundle(code).items():
            if not rel.endswith(".py"):
                continue
            rep = self.guard.check_candidate(content)
            for v in rep.violations:
                all_violations.append(
                    GuardViolation(v.rule, f"{rel}: {v.message}", line=v.line, severity=v.severity)
                )
            for w in rep.warnings:
                all_warnings.append(
                    GuardViolation(w.rule, f"{rel}: {w.message}", line=w.line, severity=w.severity)
                )
        return GuardReport(passed=not all_violations, violations=all_violations, warnings=all_warnings)

    def _seed_archive(self) -> Candidate:
        seed_code = self.target.seed_code()
        guard_report = self._check_source_guard(seed_code)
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

    def _save_checkpoint(self, completed_gen: int, seed_score: float) -> None:
        payload: Dict[str, Any] = {
            "version": 2,
            "target": self.target.name,
            "completed_generation": int(completed_gen),
            "seed_score": float(seed_score),
            "seq": int(self._seq),
            "candidates": [_candidate_to_dict(c) for c in self.archive.all_candidates()],
            "grids": self.archive.grid_snapshot(),
            "bandit": self.bandit.export_state(),
            "sibling_groups": self._sibling_code_groups[-12:],
        }
        _atomic_write_json(self.checkpoint_path, payload)

    def _try_resume(self) -> Optional[Tuple[int, float]]:
        if not self.config.resume or not self.checkpoint_path.is_file():
            return None
        raw = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        if raw.get("target") != self.target.name:
            return None
        for item in raw.get("candidates", []):
            self.archive.add(_candidate_from_dict(item))
        if isinstance(raw.get("grids"), list):
            self.archive.restore_grids(raw["grids"])
        if isinstance(raw.get("bandit"), dict):
            self.bandit.restore_state(raw["bandit"])
        self._seq = int(raw.get("seq", len(self.archive)))
        self._sibling_code_groups = list(raw.get("sibling_groups") or [])
        return int(raw.get("completed_generation", 0)), float(raw.get("seed_score", 0.0))

    def _propose_and_evaluate(
        self,
        cand_id: str,
        gen: int,
        island_id: int,
        parent: Candidate,
        parent_score: float,
        arm: MutatorArm,
        prompt: str,
    ) -> Tuple[str, Candidate, Optional[str]]:
        """Worker-safe propose -> patch -> AST guard -> sandbox evaluation pipeline."""
        raw_reply = self.llm.complete(
            _SYSTEM_PROMPT,
            prompt,
            temperature=arm.temperature,
            model=arm.model,
        )
        rationale = extract_rationale(raw_reply)
        if is_multifile_bundle(parent.code):
            mf = apply_multifile_patch(unpack_multifile_bundle(parent.code), raw_reply)
            if not mf.ok:
                new_code, diff_txt, patch_err = None, "", mf.error
            else:
                new_code, diff_txt, patch_err = pack_multifile_bundle(mf.updated_files), mf.combined_diff, ""
        else:
            new_code, diff_txt, patch_err = apply_llm_patch(parent.code, raw_reply)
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
            return ("patch_error", cand, f"patch_error: {patch_err}")

        guard_report = self._check_source_guard(new_code)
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
            return ("ast_guard", cand, f"ast_guard: {guard_report.summary()}")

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
        return ("evaluated", cand, None)

    def run(self, *, verbose: bool = True) -> Dict[str, Any]:
        resumed = self._try_resume()
        if resumed is not None:
            start_gen, seed_score = resumed[0] + 1, resumed[1]
            if verbose:
                print(
                    f"[InferEvolve] resumed target={self.target.name} from gen={start_gen} "
                    f"(archive={len(self.archive)}, seed_score={seed_score:.4f})"
                )
        else:
            seed_cand = self._seed_archive()
            seed_score = seed_cand.eval_result.score if seed_cand.eval_result else 0.0
            start_gen = 1
            self._save_checkpoint(0, seed_score)
            if verbose:
                print(
                    f"[InferEvolve] target={self.target.name} guard={self.guard.profile} "
                    f"seed_passed={bool(seed_cand.eval_result and seed_cand.eval_result.passed)} "
                    f"seed_score={seed_score:.4f}"
                )

        workers = max(1, int(self.config.max_workers))
        for gen in range(start_gen, self.config.generations + 1):
            # 1) Plan generation tasks on main thread (bandit virtual-loss spreads arms cleanly)
            tasks = []
            for child_idx in range(self.config.children_per_gen):
                island_id = (gen + child_idx) % self.config.num_islands
                parent = self.archive.select_parent(island_id)
                parent_score = parent.eval_result.score if (parent.eval_result and parent.eval_result.passed) else 0.0
                arm = self.bandit.select()
                cand_id = self._next_id(gen)
                prompt = self._build_prompt(parent, arm)
                tasks.append((cand_id, gen, island_id, parent, parent_score, arm, prompt))

            # 2) Execute mutations + sandbox evaluations (serially or concurrently)
            if workers > 1 and len(tasks) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                    outcomes = list(pool.map(lambda t: self._propose_and_evaluate(*t), tasks))
            else:
                outcomes = [self._propose_and_evaluate(*t) for t in tasks]

            gen_candidates: List[Candidate] = []
            for (cand_id, _g, _isl, parent, parent_score, arm, _pr), (status, cand, err_msg) in zip(tasks, outcomes):
                if status == "patch_error":
                    self.bandit.update(arm.name, 0.0)
                    self.memory.record(
                        MemoryEntry(
                            candidate_id=cand_id,
                            parent_id=parent.candidate_id,
                            generation=gen,
                            mutator_arm=arm.name,
                            rationale=cand.rationale,
                            passed=False,
                            parent_score=parent_score,
                            score=0.0,
                            heldout_score=0.0,
                            delta_score=-parent_score,
                            error=err_msg or "patch_error",
                        )
                    )
                    continue
                if status == "ast_guard":
                    self.bandit.update(arm.name, 0.0)
                    self.memory.record(
                        MemoryEntry(
                            candidate_id=cand_id,
                            parent_id=parent.candidate_id,
                            generation=gen,
                            mutator_arm=arm.name,
                            rationale=cand.rationale,
                            passed=False,
                            parent_score=parent_score,
                            score=0.0,
                            heldout_score=0.0,
                            delta_score=-parent_score,
                            error=err_msg or "ast_guard",
                            diff_excerpt=cand.diff[:400],
                        )
                    )
                    gen_candidates.append(cand)
                    continue
                gen_candidates.append(cand)

            # 3) Compute TF-IDF + Union-Find novelty across this generation against archive history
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

            # 4) Admit candidates into MAP-Elites archive, update UCB1 bandit & SIM ledger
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

            self._save_checkpoint(gen, seed_score)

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

        # Persist best evolved code, ready-to-apply patch, RLVR trajectories, and bilingual HTML dashboard
        best = self.archive.best()
        best_path = self.out_dir / "best_candidate.py"
        patch_path = self.out_dir / "best_patch.diff"
        best_diff_text = ""
        if best is not None:
            best_path.write_text(best.code, encoding="utf-8")
            seed_code = self.target.seed_code()
            if is_multifile_bundle(seed_code) or is_multifile_bundle(best.code):
                best_diff_text = multifile_unified_diff(
                    unpack_multifile_bundle(seed_code), unpack_multifile_bundle(best.code)
                )
            else:
                fname = str(getattr(self.target, "target_relpath", "candidate.py"))
                best_diff_text = unified_diff(seed_code, best.code, filename=fname)
            patch_path.write_text(best_diff_text, encoding="utf-8")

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
            "best_patch_path": str(patch_path) if best else None,
            "checkpoint_path": str(self.checkpoint_path),
            "max_workers": workers,
            "resumed": resumed is not None,
        }
        dashboard_path = render_evolution_dashboard(
            summary,
            self.archive.all_candidates(),
            self.memory.entries,
            str(self.out_dir / "evolution_report.html"),
            grid_bins=self.config.grid_bins,
            best_diff=best_diff_text,
        )
        summary["dashboard_path"] = dashboard_path
        (self.out_dir / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary
