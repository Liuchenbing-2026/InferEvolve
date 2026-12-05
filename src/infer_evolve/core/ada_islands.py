# SPDX-License-Identifier: Apache-2.0
"""AdaEvolve adaptive multi-island evolutionary engine with velocity-EMA + UCB1 budget allocation."""

from __future__ import annotations

import collections
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from infer_evolve.core.memory import SIMLedger
from infer_evolve.core.multipatch import (
    apply_multifile_patch,
    is_multifile_bundle,
    multifile_unified_diff,
    pack_multifile_bundle,
    unpack_multifile_bundle,
)
from infer_evolve.core.patcher import apply_llm_patch, extract_rationale, unified_diff
from infer_evolve.core.semantic_filter import SemanticRejectionFilter
from infer_evolve.core.types import (
    Candidate,
    EvalResult,
    GuardReport,
    GuardViolation,
    MemoryEntry,
    MutatorArm,
    RunConfig,
)
from infer_evolve.evolution.bandit import UCB1MutatorBandit
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.llm.client import LLMClient, OpenAICompatClient, RuleBasedDemoClient
from infer_evolve.rlvr.exporter import RLVRDatasetExporter
from infer_evolve.sandbox.runner import RemoteHTTPSandbox, SandboxBackend, SubprocessSandbox
from infer_evolve.targets import EvolutionTarget, get_target
from infer_evolve.viz.dashboard import render_evolution_dashboard

_DEFAULT_ARMS: Sequence[MutatorArm] = (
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
        strategy="Focus specifically on worst-case held-out workloads, memory bounds, and numerical locks.",
        temperature=0.7,
    ),
)

_ISLAND_SYSTEM_PROMPT = (
    "You are an expert LLM inference-engine systems engineer specializing in vLLM, vLLM-Ascend, and SGLang.\n"
    "Output a one-line `RATIONALE: <hypothesis>` followed by either:\n"
    "  1) Surgical SEARCH/REPLACE hunks (`<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`), OR\n"
    "  2) A complete fenced ```python ... ``` replacement.\n"
    "Respect all correctness invariants, avoid mutable module globals, and optimize for held-out generalization."
)


@dataclass(frozen=True)
class MigrationEvent:
    """Audit record for a single cross-island elite migration."""

    generation: int
    src_island: int
    dst_island: int
    candidate_id: str
    score: float
    policy: str


@dataclass
class IslandState:
    """Per-island evolutionary state, fitness trajectory, and deduplicated elite pool."""

    island_id: int
    best_score: float = 0.0
    velocity_ema: float = 0.0
    evaluations: int = 0
    admissions: int = 0
    stagnation_steps: int = 0
    trajectory: List[float] = field(default_factory=list)
    elites: List[Candidate] = field(default_factory=list)
    _seen_keys: Set[str] = field(default_factory=set)


def _shannon_entropy(counts: Sequence[int]) -> Tuple[float, float]:
    total = sum(c for c in counts if c > 0)
    if total <= 1:
        return 0.0, 0.0
    probs = [c / total for c in counts if c > 0]
    if len(probs) <= 1:
        return 0.0, 0.0
    nats = -sum(p * math.log(p) for p in probs)
    norm = nats / math.log(total)
    return min(1.0, max(0.0, norm)), nats


class AdaIslandManager:
    """Adaptive multi-island manager combining improvement velocity EMA, UCB1/softmax budgeting, and elite migration."""

    def __init__(
        self,
        num_islands: int = 4,
        *,
        ema_alpha: float = 0.35,
        min_explore_prob: float = 0.16,
        ucb_c: float = 0.45,
        temperature: float = 0.25,
        velocity_weight: float = 6.0,
        best_weight: float = 0.5,
        migration_interval: int = 2,
        migration_policy: str = "best_to_worst",
        elite_capacity: int = 16,
        seed: int = 42,
    ) -> None:
        if num_islands < 1:
            raise ValueError("num_islands must be >= 1")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError("ema_alpha must be in (0.0, 1.0]")
        if not (0.0 <= min_explore_prob <= 1.0):
            raise ValueError("min_explore_prob must be in [0.0, 1.0]")
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0.0")
        if migration_policy not in ("ring", "best_to_worst", "hybrid"):
            raise ValueError(f"unsupported migration_policy: {migration_policy!r}")

        self.num_islands = int(num_islands)
        self.ema_alpha = float(ema_alpha)
        self.min_explore_prob = float(min_explore_prob)
        self.ucb_c = float(ucb_c)
        self.temperature = float(temperature)
        self.velocity_weight = float(velocity_weight)
        self.best_weight = float(best_weight)
        self.migration_interval = int(migration_interval)
        self.migration_policy = migration_policy
        self.elite_capacity = max(1, int(elite_capacity))
        self.rng = random.Random(seed)

        self.islands: List[IslandState] = [IslandState(island_id=i) for i in range(self.num_islands)]
        self._all_by_id: Dict[str, Candidate] = {}
        self._pending_picks: List[int] = [0] * self.num_islands
        self._expected_pulls: List[float] = [0.0] * self.num_islands
        self._actual_pulls: List[int] = [0] * self.num_islands
        self._migrations: List[MigrationEvent] = []
        self._migration_cycle = 0
        self._suppressed_duplicates = 0
        self._seq = 0
        self._fallback_seed: Optional[Candidate] = None

    def seed_baseline(self, seed_candidate: Candidate) -> None:
        """Install an initial baseline candidate as starting parent without biasing velocity."""
        self._fallback_seed = seed_candidate
        self._all_by_id[seed_candidate.candidate_id] = seed_candidate
        seed_score = (
            float(seed_candidate.eval_result.score)
            if (seed_candidate.eval_result and seed_candidate.eval_result.passed)
            else 0.0
        )
        key = self._dedup_key(seed_candidate, seed_candidate.metadata.get("semantic_sig"))
        for st in self.islands:
            if not st.elites and seed_candidate.eval_result and seed_candidate.eval_result.passed:
                st.elites.append(seed_candidate)
                st._seen_keys.add(key)
                st.best_score = seed_score

    @staticmethod
    def _dedup_key(candidate: Candidate, semantic_sig: Optional[str]) -> str:
        return semantic_sig or candidate.code_sha256

    def _sort_and_trim_elites(self, st: IslandState) -> None:
        st.elites.sort(
            key=lambda c: (
                float(c.combined_fitness),
                float(c.eval_result.score) if c.eval_result else 0.0,
            ),
            reverse=True,
        )
        if len(st.elites) > self.elite_capacity:
            dropped = st.elites[self.elite_capacity :]
            st.elites = st.elites[: self.elite_capacity]
            kept_keys = {self._dedup_key(c, c.metadata.get("semantic_sig")) for c in st.elites}
            for d in dropped:
                dk = self._dedup_key(d, d.metadata.get("semantic_sig"))
                if dk not in kept_keys:
                    st._seen_keys.discard(dk)

    def release_pending(self, island_id: int) -> None:
        """Release a pending island slot when a proposal is pre-filtered before evaluation."""
        isl = int(island_id) % self.num_islands
        if self._pending_picks[isl] > 0:
            self._pending_picks[isl] -= 1

    def record(
        self,
        island_id: int,
        candidate: Candidate,
        *,
        semantic_sig: Optional[str] = None,
    ) -> bool:
        """Record an evaluated candidate on ``island_id``; returns True if admitted as a non-duplicate elite."""
        isl = int(island_id) % self.num_islands
        st = self.islands[isl]
        if self._pending_picks[isl] > 0:
            self._pending_picks[isl] -= 1

        self._all_by_id[candidate.candidate_id] = candidate
        if semantic_sig:
            candidate.metadata["semantic_sig"] = semantic_sig

        passed = bool(candidate.eval_result and candidate.eval_result.passed)
        raw_score = float(candidate.eval_result.score) if (candidate.eval_result and passed) else 0.0

        # Update improvement velocity EMA (first eval sets baseline without artificial delta spike)
        if st.evaluations == 0 and st.best_score <= 0.0:
            delta = 0.0
            if passed:
                st.best_score = raw_score
        elif passed and raw_score > st.best_score:
            delta = raw_score - st.best_score
            st.best_score = raw_score
            st.stagnation_steps = 0
        else:
            delta = 0.0
            st.stagnation_steps += 1

        st.velocity_ema = self.ema_alpha * delta + (1.0 - self.ema_alpha) * st.velocity_ema
        st.evaluations += 1
        st.trajectory.append(round(st.best_score, 6))

        if not passed:
            return False

        key = self._dedup_key(candidate, semantic_sig)
        if key in st._seen_keys:
            # Replace existing clone only if strictly stronger
            for idx, existing in enumerate(st.elites):
                if self._dedup_key(existing, existing.metadata.get("semantic_sig")) == key:
                    if candidate.combined_fitness > existing.combined_fitness:
                        st.elites[idx] = candidate
                        self._sort_and_trim_elites(st)
                        return True
                    self._suppressed_duplicates += 1
                    return False
            self._suppressed_duplicates += 1
            return False

        st._seen_keys.add(key)
        st.elites.append(candidate)
        st.admissions += 1
        self._sort_and_trim_elites(st)
        return True

    def record_score(
        self,
        island_id: int,
        score: float,
        *,
        passed: bool = True,
        candidate_id: Optional[str] = None,
        code: Optional[str] = None,
        behavior: Tuple[float, float] = (0.5, 0.5),
    ) -> Candidate:
        """Convenience helper to record a numeric score update directly on an island."""
        self._seq += 1
        cid = candidate_id or f"ada_i{island_id % self.num_islands}_{self._seq:04d}"
        src = code if code is not None else f"def _cand_{cid}():\n    return {float(score):.6f}\n"
        cand = Candidate(
            candidate_id=cid,
            parent_id=None,
            generation=self._seq,
            island_id=island_id % self.num_islands,
            code=src,
            eval_result=EvalResult(
                passed=passed,
                score=float(score) if passed else 0.0,
                heldout_score=float(score) if passed else 0.0,
                correctness=passed,
                behavior=behavior,
            ),
            combined_fitness=float(score) if passed else 0.0,
        )
        self.record(island_id, cand)
        return cand

    def budget_distribution(self) -> List[float]:
        """Compute UCB1 + velocity-EMA softmax probabilities with minimum exploration floor."""
        k = self.num_islands
        if k == 1:
            return [1.0]
        total_evals = sum(st.evaluations for st in self.islands)
        if total_evals == 0:
            return [1.0 / k] * k

        log_n = math.log(max(2, total_evals))
        utilities: List[float] = []
        for st in self.islands:
            ucb = self.ucb_c * math.sqrt(log_n / max(1, st.evaluations))
            util = self.velocity_weight * st.velocity_ema + self.best_weight * st.best_score + ucb
            utilities.append(util)

        max_u = max(utilities)
        exps = [math.exp(min(40.0, (u - max_u) / self.temperature)) for u in utilities]
        sum_e = sum(exps) or 1.0
        softmax = [e / sum_e for e in exps]

        floor_each = self.min_explore_prob / k
        exploit_mass = 1.0 - self.min_explore_prob
        return [floor_each + exploit_mass * s for s in softmax]

    def select_island(self) -> int:
        """Select the next island to evaluate using adaptive UCB1/softmax + exploration reservation."""
        # Cold-start: ensure every island gets at least one evaluation first
        unvisited = [
            i for i, st in enumerate(self.islands) if (st.evaluations + self._pending_picks[i]) == 0
        ]
        if unvisited:
            chosen = unvisited[0]
            self._pending_picks[chosen] += 1
            return chosen

        probs = self.budget_distribution()
        for i in range(self.num_islands):
            self._expected_pulls[i] += probs[i]

        chosen = max(
            range(self.num_islands),
            key=lambda i: (self._expected_pulls[i] - self._actual_pulls[i], probs[i], -i),
        )
        self._actual_pulls[chosen] += 1
        self._pending_picks[chosen] += 1
        return chosen

    def select_parent(self, island_id: int) -> Candidate:
        """Select a fitness-weighted parent elite from ``island_id`` (with global fallback)."""
        isl = int(island_id) % self.num_islands
        pool = list(self.islands[isl].elites)
        if not pool:
            pool = [c for st in self.islands for c in st.elites]
        if not pool:
            pool = [c for c in self._all_by_id.values() if c.eval_result and c.eval_result.passed]
        if not pool and self._fallback_seed is not None:
            return self._fallback_seed
        if not pool:
            raise RuntimeError("AdaIslandManager has no available parent candidates")

        scores = [float(c.combined_fitness) for c in pool]
        lo = min(scores)
        weights = [max(0.05, (s - lo) + 0.15) for s in scores]
        return self.rng.choices(pool, weights=weights, k=1)[0]

    def maybe_migrate(
        self,
        generation: int,
        *,
        policy: Optional[str] = None,
        top_k: int = 1,
    ) -> List[MigrationEvent]:
        """Periodically migrate top elites across islands with strict duplicate suppression."""
        if (
            generation <= 0
            or self.num_islands < 2
            or self.migration_interval <= 0
            or (generation % self.migration_interval != 0)
        ):
            return []

        eff_policy = policy or self.migration_policy
        if eff_policy == "hybrid":
            eff_policy = "best_to_worst" if (self._migration_cycle % 2 == 0) else "ring"
        self._migration_cycle += 1

        events: List[MigrationEvent] = []
        k_top = max(1, int(top_k))

        if eff_policy == "ring":
            snapshots = [list(st.elites) for st in self.islands]
            for src_idx, src_elites in enumerate(snapshots):
                dst_idx = (src_idx + 1) % self.num_islands
                dst_st = self.islands[dst_idx]
                moved = 0
                for cand in src_elites:
                    if moved >= k_top:
                        break
                    if self._try_admit_migrant(dst_st, cand):
                        score = float(cand.eval_result.score) if cand.eval_result else 0.0
                        ev = MigrationEvent(
                            generation=generation,
                            src_island=src_idx,
                            dst_island=dst_idx,
                            candidate_id=cand.candidate_id,
                            score=score,
                            policy="ring",
                        )
                        events.append(ev)
                        moved += 1
        else:
            # best_to_worst: migrate non-duplicate elites from top-scoring island(s) to lagging islands
            ranked = sorted(
                range(self.num_islands),
                key=lambda i: (self.islands[i].best_score, self.islands[i].velocity_ema, len(self.islands[i].elites)),
                reverse=True,
            )
            num_dst = max(1, self.num_islands // 2)
            src_order = ranked[: max(1, self.num_islands - num_dst)]
            dst_order = list(reversed(ranked[-num_dst:]))
            for dst_idx in dst_order:
                dst_st = self.islands[dst_idx]
                moved = 0
                for src_idx in src_order:
                    if src_idx == dst_idx or moved >= k_top:
                        continue
                    src_st = self.islands[src_idx]
                    if src_st.best_score < dst_st.best_score:
                        continue
                    for cand in list(src_st.elites):
                        if moved >= k_top:
                            break
                        if self._try_admit_migrant(dst_st, cand):
                            score = float(cand.eval_result.score) if cand.eval_result else 0.0
                            ev = MigrationEvent(
                                generation=generation,
                                src_island=src_idx,
                                dst_island=dst_idx,
                                candidate_id=cand.candidate_id,
                                score=score,
                                policy="best_to_worst",
                            )
                            events.append(ev)
                            moved += 1

        self._migrations.extend(events)
        return events

    def _try_admit_migrant(self, dst: IslandState, cand: Candidate) -> bool:
        key = self._dedup_key(cand, cand.metadata.get("semantic_sig"))
        if key in dst._seen_keys:
            self._suppressed_duplicates += 1
            return False
        dst._seen_keys.add(key)
        dst.elites.append(cand)
        if cand.eval_result and cand.eval_result.passed and cand.eval_result.score > dst.best_score:
            # Update best ceiling and reset stagnation without inflating self-discovered velocity_ema
            dst.best_score = float(cand.eval_result.score)
            dst.stagnation_steps = 0
        self._sort_and_trim_elites(dst)
        return True

    def best(self, island_id: Optional[int] = None) -> Optional[Candidate]:
        if island_id is not None:
            st = self.islands[int(island_id) % self.num_islands]
            pool = [c for c in st.elites if c.eval_result and c.eval_result.passed]
        else:
            pool = [c for c in self._all_by_id.values() if c.eval_result and c.eval_result.passed]
        if not pool:
            return None
        return max(pool, key=lambda c: float(c.eval_result.score) if c.eval_result else -1e9)

    def all_candidates(self) -> List[Candidate]:
        return list(self._all_by_id.values())

    def snapshot(self) -> Dict[str, Any]:
        """Return per-island trajectories, budget shares, migration audit, and diversity entropy metrics."""
        probs = self.budget_distribution()
        all_elite_keys: List[str] = []
        island_key_sets: List[Set[str]] = []
        for st in self.islands:
            keys = [self._dedup_key(c, c.metadata.get("semantic_sig")) for c in st.elites]
            all_elite_keys.extend(keys)
            island_key_sets.append(set(keys))

        key_counts = collections.Counter(all_elite_keys)
        div_entropy, div_nats = _shannon_entropy(list(key_counts.values()))
        alloc_entropy, alloc_nats = _shannon_entropy([st.evaluations for st in self.islands])

        unique_keys = set(key_counts.keys())
        if len(unique_keys) > 0 and self.num_islands > 1:
            # Fraction of unique elite keys present in exactly one island
            island_freq = collections.Counter()
            for ks in island_key_sets:
                for k in ks:
                    island_freq[k] += 1
            single_island_keys = sum(1 for k, cnt in island_freq.items() if cnt == 1)
            inter_divergence = single_island_keys / len(unique_keys)
        else:
            inter_divergence = 0.0

        best_cand = self.best()
        best_isl = max(range(self.num_islands), key=lambda i: (self.islands[i].best_score, -i))
        return {
            "num_islands": self.num_islands,
            "total_evaluations": sum(st.evaluations for st in self.islands),
            "total_elites": len(all_elite_keys),
            "unique_elites": len(unique_keys),
            "diversity_entropy": round(div_entropy, 6),
            "diversity_entropy_nats": round(div_nats, 6),
            "allocation_entropy": round(alloc_entropy, 6),
            "allocation_entropy_nats": round(alloc_nats, 6),
            "inter_island_divergence": round(inter_divergence, 6),
            "suppressed_duplicates": self._suppressed_duplicates,
            "migrations_count": len(self._migrations),
            "recent_migrations": [asdict(m) for m in self._migrations[-8:]],
            "budget_shares": [round(p, 6) for p in probs],
            "best_island": best_isl,
            "best_id": best_cand.candidate_id if best_cand else None,
            "best_score": round(best_cand.eval_result.score, 6) if (best_cand and best_cand.eval_result) else 0.0,
            "best_heldout": (
                round(best_cand.eval_result.heldout_score, 6) if (best_cand and best_cand.eval_result) else 0.0
            ),
            "islands": [
                {
                    "island_id": st.island_id,
                    "evaluations": st.evaluations,
                    "admissions": st.admissions,
                    "best_score": round(st.best_score, 6),
                    "velocity_ema": round(st.velocity_ema, 6),
                    "stagnation_steps": st.stagnation_steps,
                    "elites_count": len(st.elites),
                    "budget_share": round(probs[st.island_id], 6),
                    "trajectory": list(st.trajectory[-20:]),
                }
                for st in self.islands
            ],
        }


@dataclass
class AdaEvolveConfig:
    """Configuration for running AdaEvolve + SemanticRejectionFilter on any EvolutionTarget."""

    target: str = "vllm_ascend_triton_attention"
    output_dir: str = "outputs/infer_evolve_islands"
    num_islands: int = 3
    generations: int = 4
    children_per_gen: int = 4
    migration_interval: int = 2
    migration_policy: str = "best_to_worst"
    semantic_threshold: float = 0.90
    min_explore_prob: float = 0.16
    guard_profile: str = "vllm_ascend"
    enforce_mutation_gate: bool = True
    seed: int = 42
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key_env: str = "INFER_EVOLVE_API_KEY"
    sandbox_mode: str = "subprocess"
    sandbox_url: str = ""
    sandbox_timeout_s: float = 30.0
    sandbox_memory_mb: int = 1024
    max_workers: int = 1
    export_rlvr: bool = True
    target_kwargs: Dict[str, Any] = field(default_factory=dict)


class AdaEvolveRunner:
    """End-to-end adaptive multi-island evolution loop with AST semantic rejection pre-filtering."""

    def __init__(
        self,
        config: AdaEvolveConfig,
        *,
        target: Optional[EvolutionTarget] = None,
        llm: Optional[LLMClient] = None,
        sandbox: Optional[SandboxBackend] = None,
        arms: Sequence[MutatorArm] = _DEFAULT_ARMS,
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
            self.sandbox = RemoteHTTPSandbox(url=config.sandbox_url, timeout_s=config.sandbox_timeout_s)
        else:
            self.sandbox = SubprocessSandbox(
                timeout_s=config.sandbox_timeout_s,
                memory_limit_mb=config.sandbox_memory_mb,
            )

        self.guard = InferenceASTGuard(profile=config.guard_profile or self.target.default_guard_profile)
        self.islands = AdaIslandManager(
            num_islands=config.num_islands,
            min_explore_prob=config.min_explore_prob,
            migration_interval=config.migration_interval,
            migration_policy=config.migration_policy,
            seed=config.seed,
        )
        self.semantic_filter = SemanticRejectionFilter(
            threshold=config.semantic_threshold,
            auto_register=True,
        )
        self.bandit = UCB1MutatorBandit(arms=arms)
        self.memory = SIMLedger(str(self.out_dir / "sim_ledger.jsonl"))
        self.exporter = RLVRDatasetExporter()
        self._seq = 0

    def _next_id(self, gen: int) -> str:
        self._seq += 1
        return f"g{gen:02d}_c{self._seq:04d}"

    def _check_source_guard(self, code: str) -> GuardReport:
        if not is_multifile_bundle(code):
            return self.guard.check_candidate(code)
        all_v: List[GuardViolation] = []
        all_w: List[GuardViolation] = []
        for rel, content in unpack_multifile_bundle(code).items():
            if not rel.endswith(".py"):
                continue
            rep = self.guard.check_candidate(content)
            all_v.extend(GuardViolation(v.rule, f"{rel}: {v.message}", line=v.line, severity=v.severity) for v in rep.violations)
            all_w.extend(GuardViolation(w.rule, f"{rel}: {w.message}", line=w.line, severity=w.severity) for w in rep.warnings)
        return GuardReport(passed=not all_v, violations=all_v, warnings=all_w)

    def _build_prompt(self, parent: Candidate, arm: MutatorArm, island_id: int) -> str:
        reflection = self.memory.format_reflection_context()
        p_score = parent.eval_result.score if parent.eval_result else 0.0
        p_held = parent.eval_result.heldout_score if parent.eval_result else 0.0
        p_metrics = parent.eval_result.metrics if parent.eval_result else {}
        parts = [
            f"## Target: {self.target.name} (Island {island_id})",
            self.target.task_instructions(),
            f"\n## Mutation Strategy ({arm.name})\n{arm.strategy}",
            (
                f"\n## Parent Candidate ({parent.candidate_id})\n"
                f"score={p_score:.4f}, heldout={p_held:.4f}, metrics={p_metrics}\n"
                f"```python\n{parent.code.rstrip()}\n```"
            ),
        ]
        if reflection:
            parts.append(f"\n## Self-Improvement Memory (SIM)\n{reflection}")
        return "\n".join(parts)

    def _propose_filter_and_evaluate(
        self,
        cand_id: str,
        gen: int,
        island_id: int,
        parent: Candidate,
        arm: MutatorArm,
        prompt: str,
    ) -> Tuple[str, Candidate, Optional[str], Optional[str]]:
        raw_reply = self.llm.complete(_ISLAND_SYSTEM_PROMPT, prompt, temperature=arm.temperature, model=arm.model)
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
            return ("patch_error", cand, f"patch_error: {patch_err}", None)

        guard_rep = self._check_source_guard(new_code)
        if not guard_rep.passed:
            cand = Candidate(
                candidate_id=cand_id,
                parent_id=parent.candidate_id,
                generation=gen,
                island_id=island_id,
                code=new_code,
                diff=diff_txt,
                rationale=rationale,
                mutator_arm=arm.name,
                guard=guard_rep,
            )
            return ("ast_guard", cand, f"ast_guard: {guard_rep.summary()}", None)

        # ShinkaEvolve-style AST + TF-IDF semantic rejection BEFORE expensive evaluator execution
        decision = self.semantic_filter.should_accept(new_code, candidate_id=cand_id)
        if not decision.accepted:
            cand = Candidate(
                candidate_id=cand_id,
                parent_id=parent.candidate_id,
                generation=gen,
                island_id=island_id,
                code=new_code,
                diff=diff_txt,
                rationale=rationale,
                mutator_arm=arm.name,
                guard=guard_rep,
                metadata={
                    "semantic_sig": decision.normalized_sha256,
                    "nearest_neighbor": decision.nearest_neighbor_id,
                    "similarity": decision.similarity,
                },
            )
            msg = (
                f"semantic_filter:{decision.reason} "
                f"(nn={decision.nearest_neighbor_id}, sim={decision.similarity:.3f})"
            )
            return ("semantic_filtered", cand, msg, decision.normalized_sha256)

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
            guard=guard_rep,
            eval_result=eval_res,
            novelty=max(0.0, 1.0 - decision.similarity),
            combined_fitness=(
                eval_res.score * (0.85 + 0.15 * max(0.0, 1.0 - decision.similarity))
                if eval_res.passed
                else 0.0
            ),
            metadata={"semantic_sig": decision.normalized_sha256},
        )
        return ("evaluated", cand, None, decision.normalized_sha256)

    def run(self, *, verbose: bool = True) -> Dict[str, Any]:
        seed_code = self.target.seed_code()
        seed_guard = self._check_source_guard(seed_code)
        seed_eval = self.target.evaluate(
            seed_code,
            self.sandbox,
            enforce_mutation_gate=self.config.enforce_mutation_gate,
        )
        seed_sig = self.semantic_filter.register("g00_seed", seed_code)
        seed_cand = Candidate(
            candidate_id="g00_seed",
            parent_id=None,
            generation=0,
            island_id=0,
            code=seed_code,
            rationale="initial baseline seed",
            mutator_arm="seed",
            guard=seed_guard,
            eval_result=seed_eval,
            novelty=1.0,
            combined_fitness=seed_eval.score if seed_eval.passed else 0.0,
            metadata={"semantic_sig": seed_sig},
        )
        seed_score = seed_eval.score if seed_eval.passed else 0.0
        self.islands.seed_baseline(seed_cand)

        if verbose:
            print(
                f"[AdaEvolve] target={self.target.name} islands={self.config.num_islands} "
                f"seed_passed={seed_eval.passed} seed_score={seed_score:.4f}"
            )

        workers = max(1, int(self.config.max_workers))
        skipped_evals = 0
        attempted_cands: List[Candidate] = [seed_cand]
        for gen in range(1, self.config.generations + 1):
            tasks = []
            for _ in range(self.config.children_per_gen):
                island_id = self.islands.select_island()
                parent = self.islands.select_parent(island_id)
                arm = self.bandit.select()
                cand_id = self._next_id(gen)
                prompt = self._build_prompt(parent, arm, island_id)
                tasks.append((cand_id, gen, island_id, parent, arm, prompt))

            if workers > 1 and len(tasks) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                    outcomes = list(pool.map(lambda t: self._propose_filter_and_evaluate(*t), tasks))
            else:
                outcomes = [self._propose_filter_and_evaluate(*t) for t in tasks]

            for (cand_id, _g, island_id, parent, arm, _pr), (status, cand, err_msg, sem_sig) in zip(tasks, outcomes):
                attempted_cands.append(cand)
                p_score = (
                    parent.eval_result.score
                    if (parent.eval_result and parent.eval_result.passed)
                    else 0.0
                )
                if status in ("patch_error", "semantic_filtered"):
                    if status == "semantic_filtered":
                        skipped_evals += 1
                    self.islands.release_pending(island_id)
                    self.bandit.update(arm.name, 0.0)
                    self.memory.record(
                        MemoryEntry(
                            candidate_id=cand_id,
                            parent_id=parent.candidate_id,
                            generation=gen,
                            mutator_arm=arm.name,
                            rationale=cand.rationale,
                            passed=False,
                            parent_score=p_score,
                            score=0.0,
                            heldout_score=0.0,
                            delta_score=-p_score,
                            error=err_msg or status,
                            diff_excerpt=cand.diff[:400],
                        )
                    )
                    continue
                if status == "ast_guard":
                    self.bandit.update(arm.name, 0.0)
                    self.islands.record(island_id, cand, semantic_sig=sem_sig)
                    self.memory.record(
                        MemoryEntry(
                            candidate_id=cand_id,
                            parent_id=parent.candidate_id,
                            generation=gen,
                            mutator_arm=arm.name,
                            rationale=cand.rationale,
                            passed=False,
                            parent_score=p_score,
                            score=0.0,
                            heldout_score=0.0,
                            delta_score=-p_score,
                            error=err_msg or status,
                            diff_excerpt=cand.diff[:400],
                        )
                    )
                    continue

                assert cand.eval_result is not None
                self.islands.record(island_id, cand, semantic_sig=sem_sig)
                score = cand.eval_result.score if cand.eval_result.passed else 0.0
                delta = score - p_score
                reward = max(0.0, score + max(0.0, delta)) if cand.eval_result.passed else 0.0
                self.bandit.update(arm.name, reward)
                self.memory.record(
                    MemoryEntry(
                        candidate_id=cand_id,
                        parent_id=parent.candidate_id,
                        generation=gen,
                        mutator_arm=arm.name,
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

            migs = self.islands.maybe_migrate(gen)
            if verbose:
                snap = self.islands.snapshot()
                sf_st = self.semantic_filter.stats()
                print(
                    f"[AdaGen {gen:02d}/{self.config.generations:02d}] "
                    f"best={snap['best_score']:.4f} (heldout={snap['best_heldout']:.4f}) "
                    f"shares={snap['budget_shares']} div_H={snap['diversity_entropy']:.3f} "
                    f"filtered={sf_st['rejected_count']}/{sf_st['total_checked']} mig={len(migs)}"
                )

        best = self.islands.best()
        best_path = self.out_dir / "best_candidate.py"
        patch_path = self.out_dir / "best_patch.diff"
        best_diff_text = ""
        if best is not None:
            best_path.write_text(best.code, encoding="utf-8")
            if is_multifile_bundle(seed_code) or is_multifile_bundle(best.code):
                best_diff_text = multifile_unified_diff(
                    unpack_multifile_bundle(seed_code), unpack_multifile_bundle(best.code)
                )
            else:
                fname = str(getattr(self.target, "target_relpath", "candidate.py"))
                best_diff_text = unified_diff(seed_code, best.code, filename=fname)
            patch_path.write_text(best_diff_text, encoding="utf-8")

        all_cands = attempted_cands
        rlvr_stats: Dict[str, int] = {}
        if self.config.export_rlvr:
            rlvr_stats = self.exporter.export(
                all_cands,
                str(self.out_dir / "rlvr_trajectories.jsonl"),
                target_name=self.target.name,
            )

        snap = self.islands.snapshot()
        snap_path = self.out_dir / "ada_snapshot.json"
        snap_path.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        summary: Dict[str, Any] = {
            "mode": "ada_islands",
            "target": self.target.name,
            "seed_score": round(seed_score, 6),
            "best_score": snap["best_score"],
            "best_heldout": snap["best_heldout"],
            "skipped_evaluations": skipped_evals,
            "ada_islands": snap,
            "semantic_filter": self.semantic_filter.stats(),
            "archive": {
                "total_candidates": len(all_cands),
                "passing_candidates": sum(1 for c in all_cands if c.eval_result and c.eval_result.passed),
                "best_id": snap["best_id"],
                "best_score": snap["best_score"],
                "best_heldout": snap["best_heldout"],
            },
            "bandit": self.bandit.stats(),
            "sim_memory": self.memory.stats(),
            "rlvr_export": rlvr_stats,
            "best_candidate_path": str(best_path) if best else None,
            "best_patch_path": str(patch_path) if best else None,
            "snapshot_path": str(snap_path),
        }
        dashboard_path = render_evolution_dashboard(
            summary,
            all_cands,
            self.memory.entries,
            str(self.out_dir / "evolution_report.html"),
            best_diff=best_diff_text,
        )
        summary["dashboard_path"] = dashboard_path
        (self.out_dir / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary
