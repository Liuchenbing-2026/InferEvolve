# SPDX-License-Identifier: Apache-2.0
"""Challenger <-> Solver Self-Play Co-Evolution Engine (AZR / R-Zero / Twinkle paradigm).

Co-evolves two asymmetric roles against inference-engine workloads:
  - **Challenger** synthesizes harder adversarial KV-cache / chunked-prefill workloads,
    verified by an Oracle solvability check and rewarded in the learnability sweet-spot
    band ``[target_low, target_high]`` multiplied by TF-IDF anti-collapse novelty.
  - **Solver** evolves stronger scheduling algorithms against BOTH the Challenger's active
    adversarial curriculum and a **frozen held-out anchor suite** (preventing collusion
    and catastrophic forgetting).
  - Exports separate ``challenger_rlvr.jsonl`` and ``solver_rlvr.jsonl`` datasets.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infer_evolve.core.memory import SIMLedger
from infer_evolve.core.patcher import apply_llm_patch, extract_rationale, unified_diff
from infer_evolve.core.types import Candidate, EvalResult, MemoryEntry, MutatorArm, sha256_text
from infer_evolve.evolution.archive import IslandArchive
from infer_evolve.evolution.bandit import UCB1MutatorBandit
from infer_evolve.evolution.novelty import NoveltyScorer, novelty_factor
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.llm.client import LLMClient, OpenAICompatClient, RuleBasedDemoClient
from infer_evolve.sandbox.runner import SandboxBackend, SubprocessSandbox
from infer_evolve.targets.base import RESULT_MARKER, parse_result_marker
from infer_evolve.targets.vllm_scheduler import _SEED_SCHEDULER
from infer_evolve.viz.rsi_dashboard import render_rsi_report

_CHALLENGER_EVAL_HARNESS = f'''\
import json
import random

from candidate import schedule_step

MARKER = {RESULT_MARKER!r}


def _gen_task_workload(spec):
    rng = random.Random(int(spec["seed"]))
    num_reqs = int(spec["num_reqs"])
    burst_prob = float(spec["burst_prob"])
    long_prompt = int(spec["long_prompt"])
    short_prompt = int(spec["short_prompt"])
    max_decode = int(spec["max_decode"])
    reqs = []
    t = 0
    for i in range(num_reqs):
        if rng.random() < burst_prob:
            plen = long_prompt
            t += rng.randint(0, 1)
        else:
            plen = short_prompt
            t += rng.randint(0, 2)
        reqs.append({{
            "req_id": f"r{{i}}",
            "arrival_step": t,
            "prompt_len": plen,
            "decode_len": rng.randint(6, max_decode),
        }})
    return reqs


def _simulate(fn, spec):
    workload = _gen_task_workload(spec)
    total_blocks = int(spec["total_blocks"])
    max_tokens_budget = int(spec["max_tokens_budget"])
    block_size = 16
    max_steps = 700

    pending = sorted(workload, key=lambda r: (r["arrival_step"], r["req_id"]))
    waiting = []
    running = []
    free_blocks = total_blocks
    used_blocks = {{}}
    ttft_list = []
    stalls = 0
    checks = 0
    completed = 0
    step = 0
    idx = 0

    while (idx < len(pending) or waiting or running) and step < max_steps:
        while idx < len(pending) and pending[idx]["arrival_step"] <= step:
            r = pending[idx]
            waiting.append({{
                "req_id": r["req_id"],
                "arrival_step": r["arrival_step"],
                "prompt_len": r["prompt_len"],
                "prompt_done": 0,
                "decode_len": r["decode_len"],
                "wait_age": 0,
            }})
            used_blocks[r["req_id"]] = 0
            idx += 1

        for w in waiting:
            w["wait_age"] = step - w["arrival_step"]

        decision = fn([dict(w) for w in waiting], [dict(r) for r in running], free_blocks, max_tokens_budget, block_size)
        if not isinstance(decision, dict):
            return None, "must return dict"
        dec_list = decision.get("decode", [])
        pre_list = decision.get("prefill", [])
        running_map = {{r["req_id"]: r for r in running}}
        waiting_map = {{w["req_id"]: w for w in waiting}}
        seen = set()
        step_toks = 0
        dec_ids = set()

        for rid, toks in dec_list:
            if rid not in running_map or rid in seen or toks != 1:
                return None, "invalid decode entry"
            seen.add(rid)
            dec_ids.add(rid)
            step_toks += 1
            r = running_map[rid]
            need = 1 if (r["tokens_done"] % block_size == 0) else 0
            if free_blocks < need:
                return None, "decode OOM"
            free_blocks -= need
            used_blocks[rid] += need
            r["tokens_done"] += 1
            r["remaining_decode"] -= 1

        checks += len(running)
        stalls += max(0, len(running) - len(dec_ids))

        for rid, chunk in pre_list:
            if rid not in waiting_map or rid in seen or not isinstance(chunk, int) or chunk <= 0:
                return None, "invalid prefill entry"
            w = waiting_map[rid]
            if chunk > w["prompt_len"] - w["prompt_done"]:
                return None, "chunk > rem"
            seen.add(rid)
            step_toks += chunk
            prev = used_blocks[rid]
            new_tot = (w["prompt_done"] + chunk + block_size - 1) // block_size
            need = max(0, new_tot - prev)
            if free_blocks < need:
                return None, "prefill OOM"
            free_blocks -= need
            used_blocks[rid] = new_tot
            w["prompt_done"] += chunk

        if step_toks > max_tokens_budget or (step_toks == 0 and (waiting or running)):
            return None, "budget exceeded or deadlock"

        next_w = []
        for w in waiting:
            if w["prompt_done"] >= w["prompt_len"]:
                ttft_list.append(max(1, (step + 1) - w["arrival_step"]))
                running.append({{
                    "req_id": w["req_id"],
                    "arrival_step": w["arrival_step"],
                    "tokens_done": w["prompt_len"],
                    "remaining_decode": w["decode_len"],
                }})
            else:
                next_w.append(w)
        waiting = next_w

        next_r = []
        for r in running:
            if r["remaining_decode"] <= 0:
                free_blocks += used_blocks.pop(r["req_id"], 0)
                completed += 1
            else:
                next_r.append(r)
        running = next_r
        step += 1

    if completed != len(workload):
        return None, "incomplete workload"

    ttft_sorted = sorted(ttft_list)
    mean_ttft = sum(ttft_sorted) / len(ttft_sorted)
    p95_ttft = ttft_sorted[min(len(ttft_sorted) - 1, int(0.95 * len(ttft_sorted)))]
    stall_rate = stalls / max(1, checks)
    score = (
        0.45 * (12.0 / (12.0 + mean_ttft))
        + 0.35 * (24.0 / (24.0 + p95_ttft))
        + 0.20 * (1.0 - stall_rate)
    )
    return round(score, 6), ""


def main():
    specs = json.loads(open("tasks.json", encoding="utf-8").read())
    scores = []
    for spec in specs:
        s, err = _simulate(schedule_step, spec)
        if err:
            scores.append(0.0)
        else:
            scores.append(s)
    print(MARKER + json.dumps({{"passed": True, "scores": scores}}))


if __name__ == "__main__":
    main()
'''

# Oracle reference solver used purely to verify that Challenger-synthesized tasks are solvable
_ORACLE_SOLVER_CODE = '''\
def schedule_step(waiting, running, free_blocks, max_tokens_budget, block_size):
    selected_decode = []
    selected_prefill = []
    used_tokens = 0
    avail_blocks = free_blocks
    for req in sorted(running, key=lambda r: (r['remaining_decode'], r['arrival_step'])):
        need = 1 if (req['tokens_done'] % block_size == 0) else 0
        if used_tokens + 1 <= max_tokens_budget and avail_blocks >= need:
            selected_decode.append((req['req_id'], 1))
            used_tokens += 1
            avail_blocks -= need
    reserve = min(len(running), 2) if avail_blocks > 4 else 0
    p_blocks = max(0, avail_blocks - reserve)
    for req in sorted(waiting, key=lambda r: (r['prompt_len'] - r['prompt_done'], r['arrival_step'])):
        rem = req['prompt_len'] - req['prompt_done']
        if rem <= 0:
            continue
        cap = min(rem, max_tokens_budget - used_tokens, p_blocks * block_size)
        need = (cap + block_size - 1) // block_size
        if cap > 0 and p_blocks >= need:
            selected_prefill.append((req['req_id'], cap))
            used_tokens += cap
            p_blocks -= need
    return {'decode': selected_decode, 'prefill': selected_prefill}
'''


@dataclass(frozen=True)
class ChallengerTask:
    task_id: str
    round_idx: int
    seed: int
    num_reqs: int
    burst_prob: float
    short_prompt: int
    long_prompt: int
    max_decode: int
    total_blocks: int
    max_tokens_budget: int
    oracle_score: float = 0.0
    solver_score: float = 0.0
    learnability_reward: float = 0.0
    novelty: float = 1.0
    admitted: bool = False

    def signature_text(self) -> str:
        return (
            f"reqs={self.num_reqs} burst={self.burst_prob:.2f} short={self.short_prompt} "
            f"long={self.long_prompt} dec={self.max_decode} blocks={self.total_blocks} "
            f"budget={self.max_tokens_budget}"
        )


@dataclass(frozen=True)
class SelfPlayRoundSummary:
    round_idx: int
    proposed_tasks: int
    admitted_tasks: int
    mean_challenger_reward: float
    solver_curriculum_score: float
    solver_anchor_score: float
    best_solver_id: str


@dataclass
class SelfPlayConfig:
    output_dir: str = "outputs/infer_evolve_self_play"
    rounds: int = 3
    tasks_per_round: int = 4
    solver_children_per_round: int = 3
    sweet_spot_low: float = 0.35
    sweet_spot_high: float = 0.78
    novelty_floor: float = 0.70
    seed: int = 42
    llm_base_url: str = ""
    llm_model: str = ""


_FROZEN_ANCHOR_TASKS: Tuple[Dict[str, Any], ...] = (
    {
        "seed": 9001,
        "num_reqs": 28,
        "burst_prob": 0.25,
        "short_prompt": 48,
        "long_prompt": 320,
        "max_decode": 28,
        "total_blocks": 240,
        "max_tokens_budget": 128,
    },
    {
        "seed": 9002,
        "num_reqs": 34,
        "burst_prob": 0.45,
        "short_prompt": 64,
        "long_prompt": 512,
        "max_decode": 32,
        "total_blocks": 240,
        "max_tokens_budget": 112,
    },
)


def _learnability_reward(solver_score: float, oracle_score: float, lo: float, hi: float) -> float:
    """Triangular AZR/Twinkle learnability reward peaking inside [lo, hi] when Oracle solves cleanly."""
    if oracle_score <= 0.15:
        return 0.0  # unsolvable / invalid task rejected
    gap = max(0.0, oracle_score - solver_score)
    if solver_score <= 0.05:
        return 0.15  # too hard / deadlocked for current solver
    if lo <= solver_score <= hi:
        mid = 0.5 * (lo + hi)
        dist = abs(solver_score - mid) / max(1e-6, 0.5 * (hi - lo))
        return round(min(1.0, 0.55 + 0.35 * (1.0 - dist) + 0.40 * gap), 6)
    if solver_score > hi:
        # Too easy: decays linearly as solver saturates
        return round(max(0.05, 0.45 * (1.0 - (solver_score - hi) / max(1e-6, 1.0 - hi))), 6)
    return round(0.25 + 0.3 * (solver_score / max(1e-6, lo)), 6)


class SelfPlayCoevolver:
    """Runs Challenger <-> Solver co-evolution with Oracle solvability and frozen anchor anti-forgetting."""

    def __init__(
        self,
        config: SelfPlayConfig,
        *,
        llm: Optional[LLMClient] = None,
        sandbox: Optional[SandboxBackend] = None,
    ) -> None:
        self.config = config
        self.out_dir = Path(config.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(config.seed)
        if llm is not None:
            self.llm = llm
        elif config.llm_base_url and config.llm_model:
            self.llm = OpenAICompatClient(config.llm_base_url, config.llm_model)
        else:
            self.llm = RuleBasedDemoClient()
        self.sandbox = sandbox or SubprocessSandbox(timeout_s=20.0)
        self.guard = InferenceASTGuard("vllm_ascend")
        self.archive = IslandArchive(num_islands=2, grid_bins=(5, 5), cmp_weight=0.35, seed=config.seed)
        self.memory = SIMLedger(str(self.out_dir / "self_play_sim.jsonl"))
        self.bandit = UCB1MutatorBandit(
            [
                MutatorArm("surgical_diff", "Targeted scheduler optimization for bursty KV stress.", 0.5),
                MutatorArm("tail_latency_guard", "Minimize P95 TTFT and prevent long-prompt starvation.", 0.7),
            ]
        )
        self._curriculum: List[ChallengerTask] = []
        self._all_tasks: List[ChallengerTask] = []
        self._solver_seq = 0
        self._task_seq = 0

    def _eval_solver_on_specs(self, code: str, specs: Sequence[Dict[str, Any]]) -> Optional[List[float]]:
        run = self.sandbox.run_python(
            {
                "candidate.py": code,
                "harness.py": _CHALLENGER_EVAL_HARNESS,
                "tasks.json": json.dumps(list(specs)),
            },
            "harness.py",
        )
        if run.exit_code != 0:
            return None
        parsed = parse_result_marker(run.stdout)
        if not parsed or not isinstance(parsed.get("scores"), list):
            return None
        return [float(x) for x in parsed["scores"]]

    def _propose_challenger_batch(self, round_idx: int, current_best_code: str) -> List[ChallengerTask]:
        """Synthesize adversarial KV workloads, verify Oracle solvability, and score learnability * novelty."""
        raw_specs: List[Dict[str, Any]] = []
        # Escalate stress smoothly across rounds while keeping tasks physically solvable
        for _ in range(self.config.tasks_per_round):
            self._task_seq += 1
            burst = round(min(0.65, 0.20 + 0.10 * round_idx + self.rng.uniform(0.0, 0.18)), 2)
            num_reqs = self.rng.randint(24 + 2 * round_idx, 36 + 3 * round_idx)
            short_p = self.rng.choice([32, 48, 64])
            long_p = self.rng.choice([256, 384, 512, 640])
            max_dec = self.rng.choice([20, 28, 36])
            total_blk = self.rng.choice([224, 256, 288])
            budget = self.rng.choice([96, 112, 128, 144])
            raw_specs.append(
                {
                    "task_id": f"r{round_idx:02d}_t{self._task_seq:03d}",
                    "round_idx": round_idx,
                    "seed": 1000 * round_idx + self._task_seq * 17,
                    "num_reqs": num_reqs,
                    "burst_prob": burst,
                    "short_prompt": short_p,
                    "long_prompt": long_p,
                    "max_decode": max_dec,
                    "total_blocks": total_blk,
                    "max_tokens_budget": budget,
                }
            )

        oracle_scores = self._eval_solver_on_specs(_ORACLE_SOLVER_CODE, raw_specs) or [0.0] * len(raw_specs)
        solver_scores = self._eval_solver_on_specs(current_best_code, raw_specs) or [0.0] * len(raw_specs)

        # Compute TF-IDF novelty across proposed Challenger tasks vs history
        hist_sigs = [t.signature_text() for t in self._all_tasks]
        draft_tasks = [
            ChallengerTask(
                task_id=s["task_id"],
                round_idx=round_idx,
                seed=s["seed"],
                num_reqs=s["num_reqs"],
                burst_prob=s["burst_prob"],
                short_prompt=s["short_prompt"],
                long_prompt=s["long_prompt"],
                max_decode=s["max_decode"],
                total_blocks=s["total_blocks"],
                max_tokens_budget=s["max_tokens_budget"],
            )
            for s in raw_specs
        ]
        batch_sigs = [t.signature_text() for t in draft_tasks]
        nov_scores = NoveltyScorer(hist_sigs + batch_sigs).score(batch_sigs)

        scored: List[ChallengerTask] = []
        for t, o_s, s_s, nov in zip(draft_tasks, oracle_scores, solver_scores, nov_scores):
            raw_rew = _learnability_reward(s_s, o_s, self.config.sweet_spot_low, self.config.sweet_spot_high)
            final_rew = round(raw_rew * novelty_factor(nov, self.config.novelty_floor), 6)
            admitted = o_s > 0.25 and final_rew >= 0.25
            scored.append(
                ChallengerTask(
                    task_id=t.task_id,
                    round_idx=t.round_idx,
                    seed=t.seed,
                    num_reqs=t.num_reqs,
                    burst_prob=t.burst_prob,
                    short_prompt=t.short_prompt,
                    long_prompt=t.long_prompt,
                    max_decode=t.max_decode,
                    total_blocks=t.total_blocks,
                    max_tokens_budget=t.max_tokens_budget,
                    oracle_score=round(o_s, 6),
                    solver_score=round(s_s, 6),
                    learnability_reward=final_rew,
                    novelty=round(nov, 6),
                    admitted=admitted,
                )
            )
        return scored

    def run(self, *, verbose: bool = True) -> Dict[str, Any]:
        # 1) Seed Solver archive evaluated on frozen anchors
        anchor_scores = self._eval_solver_on_specs(_SEED_SCHEDULER, _FROZEN_ANCHOR_TASKS) or [0.0, 0.0]
        seed_anchor = sum(anchor_scores) / len(anchor_scores)
        seed_cand = Candidate(
            candidate_id="sp_seed",
            parent_id=None,
            generation=0,
            island_id=0,
            code=_SEED_SCHEDULER,
            rationale="initial baseline FCFS scheduler",
            mutator_arm="seed",
            eval_result=EvalResult(
                passed=seed_anchor > 0.0,
                score=seed_anchor,
                train_score=seed_anchor,
                heldout_score=seed_anchor,
                correctness=seed_anchor > 0.0,
                behavior=(min(0.999, seed_anchor), 0.5),
            ),
            combined_fitness=seed_anchor,
        )
        self.archive.add(seed_cand)

        round_summaries: List[SelfPlayRoundSummary] = []
        challenger_rlvr: List[Dict[str, Any]] = []
        solver_rlvr: List[Dict[str, Any]] = []

        for rnd in range(1, self.config.rounds + 1):
            current_best = self.archive.best() or seed_cand

            # Phase A: Challenger proposes adversarial workloads around current Solver boundary
            batch_tasks = self._propose_challenger_batch(rnd, current_best.code)
            self._all_tasks.extend(batch_tasks)
            admitted = [t for t in batch_tasks if t.admitted]
            self._curriculum.extend(admitted)
            # Keep active sliding frontier of top-6 hardest learnable tasks
            self._curriculum.sort(key=lambda t: (-t.learnability_reward, -t.round_idx))
            active_curriculum = self._curriculum[:6]
            active_specs = [asdict(t) for t in active_curriculum] or list(_FROZEN_ANCHOR_TASKS)
            seed_curr_scores = self._eval_solver_on_specs(_SEED_SCHEDULER, active_specs) or [0.0]
            seed_curr_mean = sum(seed_curr_scores) / max(1, len(seed_curr_scores))

            for t in batch_tasks:
                challenger_rlvr.append(
                    {
                        "role": "challenger",
                        "round": rnd,
                        "task_id": t.task_id,
                        "prompt": f"Synthesize solvable high-learnability KV workload for round {rnd}",
                        "response": json.dumps(asdict(t)),
                        "reward": t.learnability_reward,
                        "oracle_score": t.oracle_score,
                        "solver_score_before": t.solver_score,
                        "novelty": t.novelty,
                        "admitted": t.admitted,
                    }
                )

            # Phase B: Solver evolves against active Challenger curriculum + frozen held-out anchors
            round_cands: List[Candidate] = []
            for idx in range(self.config.solver_children_per_round):
                self._solver_seq += 1
                cid = f"sp_r{rnd:02d}_s{self._solver_seq:03d}"
                parent = self.archive.select_parent((rnd + idx) % 2)
                arm = self.bandit.select()
                prompt = (
                    f"## Self-Play Round {rnd}\n"
                    f"Optimize `schedule_step(waiting, running, free_blocks, max_tokens_budget, block_size)` "
                    f"to beat {len(active_specs)} adversarial Challenger workloads AND frozen held-out anchors.\n"
                    f"Strategy ({arm.name}): {arm.strategy}\n"
                    f"```python\n{parent.code.rstrip()}\n```\n"
                    f"{self.memory.format_reflection_context()}"
                )
                reply = self.llm.complete("You are an inference scheduling expert.", prompt, temperature=arm.temperature)
                rationale = extract_rationale(reply)
                new_code, diff_txt, err = apply_llm_patch(parent.code, reply)
                if new_code is None:
                    self.bandit.update(arm.name, 0.0)
                    continue
                grep = self.guard.check_candidate(new_code)
                if not grep.passed:
                    self.bandit.update(arm.name, 0.0)
                    self.memory.record(
                        MemoryEntry(cid, parent.candidate_id, rnd, arm.name, rationale, False, 0.0, 0.0, 0.0, 0.0, error=grep.summary())
                    )
                    continue

                curr_scores = self._eval_solver_on_specs(new_code, active_specs)
                anch_scores = self._eval_solver_on_specs(new_code, _FROZEN_ANCHOR_TASKS)
                if not curr_scores or not anch_scores or min(anch_scores) <= 0.0:
                    self.bandit.update(arm.name, 0.0)
                    cand = Candidate(
                        candidate_id=cid,
                        parent_id=parent.candidate_id,
                        generation=rnd,
                        island_id=(rnd + idx) % 2,
                        code=new_code,
                        diff=diff_txt,
                        rationale=rationale,
                        mutator_arm=arm.name,
                        eval_result=EvalResult(passed=False, score=0.0, error="failed anchor or curriculum"),
                    )
                    round_cands.append(cand)
                    continue

                c_mean = sum(curr_scores) / len(curr_scores)
                a_mean = sum(anch_scores) / len(anch_scores)
                # Anchor-protected joint fitness + curriculum advantage over baseline seed (scale-invariant)
                curr_advantage = max(0.0, c_mean - seed_curr_mean)
                joint = min(1.0, a_mean + 0.50 * curr_advantage)
                cand = Candidate(
                    candidate_id=cid,
                    parent_id=parent.candidate_id,
                    generation=rnd,
                    island_id=(rnd + idx) % 2,
                    code=new_code,
                    diff=diff_txt,
                    rationale=rationale,
                    mutator_arm=arm.name,
                    eval_result=EvalResult(
                        passed=True,
                        score=round(joint, 6),
                        train_score=round(c_mean, 6),
                        heldout_score=round(a_mean, 6),
                        correctness=True,
                        behavior=(min(0.999, c_mean), min(0.999, a_mean)),
                    ),
                    combined_fitness=round(joint, 6),
                )
                round_cands.append(cand)
                self.archive.add(cand)
                p_score = parent.eval_result.score if (parent.eval_result and parent.eval_result.passed) else 0.0
                self.bandit.update(arm.name, joint)
                self.memory.record(
                    MemoryEntry(cid, parent.candidate_id, rnd, arm.name, rationale, True, p_score, joint, a_mean, joint - p_score)
                )

            # Export Solver RLVR pairs if non-zero spread in this round
            if round_cands:
                rewards = [c.eval_result.score if (c.eval_result and c.eval_result.passed) else 0.0 for c in round_cands]
                best_r = max(round_cands, key=lambda c: c.eval_result.score if (c.eval_result and c.eval_result.passed) else -1.0)
                if max(rewards) - min(rewards) >= 1e-4 or max(rewards) > seed_anchor:
                    for c, rew in zip(round_cands, rewards):
                        solver_rlvr.append(
                            {
                                "role": "solver",
                                "round": rnd,
                                "candidate_id": c.candidate_id,
                                "prompt": f"Self-Play Round {rnd}: solve adversarial Challenger KV curriculum + frozen anchors",
                                "teacher_prompt": f"Reference rationale: {best_r.rationale}\nDiff:\n{best_r.diff[:800]}",
                                "response": c.code,
                                "reward": round(rew, 6),
                                "anchor_score": round(c.eval_result.heldout_score, 6) if c.eval_result else 0.0,
                                "passed": bool(c.eval_result and c.eval_result.passed),
                            }
                        )

            best_now = self.archive.best() or seed_cand
            best_curr = best_now.eval_result.train_score if best_now.eval_result else 0.0
            best_anch = best_now.eval_result.heldout_score if best_now.eval_result else 0.0
            mean_c_rew = sum(t.learnability_reward for t in batch_tasks) / max(1, len(batch_tasks))
            r_sum = SelfPlayRoundSummary(
                round_idx=rnd,
                proposed_tasks=len(batch_tasks),
                admitted_tasks=len(admitted),
                mean_challenger_reward=round(mean_c_rew, 6),
                solver_curriculum_score=round(best_curr, 6),
                solver_anchor_score=round(best_anch, 6),
                best_solver_id=best_now.candidate_id,
            )
            round_summaries.append(r_sum)
            if verbose:
                print(
                    f"[SelfPlay R{rnd:02d}/{self.config.rounds:02d}] "
                    f"challenger_admitted={len(admitted)}/{len(batch_tasks)} (mean_rew={mean_c_rew:.3f}) "
                    f"solver_anchor={best_anch:.4f} (seed={seed_anchor:.4f})"
                )

        # Write artifacts
        best_final = self.archive.best() or seed_cand
        best_path = self.out_dir / "best_solver.py"
        best_path.write_text(best_final.code, encoding="utf-8")
        (self.out_dir / "best_solver.diff").write_text(
            unified_diff(_SEED_SCHEDULER, best_final.code, filename="schedule_step.py"), encoding="utf-8"
        )
        c_rlvr_path = self.out_dir / "challenger_rlvr.jsonl"
        c_rlvr_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in challenger_rlvr), encoding="utf-8"
        )
        s_rlvr_path = self.out_dir / "solver_rlvr.jsonl"
        s_rlvr_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in solver_rlvr), encoding="utf-8"
        )

        summary: Dict[str, Any] = {
            "mode": "challenger_solver_self_play",
            "seed_anchor_score": round(seed_anchor, 6),
            "best_anchor_score": round(best_final.eval_result.heldout_score, 6) if best_final.eval_result else 0.0,
            "best_solver_id": best_final.candidate_id,
            "total_challenger_tasks": len(self._all_tasks),
            "admitted_curriculum_tasks": len(self._curriculum),
            "challenger_rlvr_count": len(challenger_rlvr),
            "solver_rlvr_count": len(solver_rlvr),
            "rounds": [asdict(r) for r in round_summaries],
            "best_solver_path": str(best_path),
            "challenger_rlvr_path": str(c_rlvr_path),
            "solver_rlvr_path": str(s_rlvr_path),
        }
        summary["report_path"] = render_rsi_report(summary, str(self.out_dir / "rsi_report.html"))
        (self.out_dir / "self_play_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary
