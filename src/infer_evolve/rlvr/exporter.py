# SPDX-License-Identifier: Apache-2.0
"""Export verified evolutionary trajectories to GRPO / RLSD / OPSD / Twinkle / verl JSONL."""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from infer_evolve.core.types import Candidate


class RLVRDatasetExporter:
    """Bridges Paradigm B (inference-time evolution) into Paradigm A/C (weight-level RL).

    Filters candidate groups by:
      1. Pass-band & non-zero reward spread (drops exact-dead groups that yield zero GRPO gradient).
      2. Emits both standard GRPO ``(prompt, response, reward, group_id)`` fields and
         ms-swift OPSD/RLSD privileged ``teacher_prompt`` fields (conditioning on best sibling code).
    """

    def __init__(self, min_reward_spread: float = 1e-4) -> None:
        self.min_reward_spread = float(min_reward_spread)

    def export(
        self,
        candidates: Sequence[Candidate],
        out_path: str,
        *,
        target_name: str,
    ) -> Dict[str, int]:
        by_parent: Dict[str, List[Candidate]] = collections.defaultdict(list)
        for cand in candidates:
            if cand.parent_id is not None:
                by_parent[cand.parent_id].append(cand)

        records: List[Dict[str, object]] = []
        admitted_groups = 0
        dropped_dead_groups = 0

        for parent_id, group in by_parent.items():
            if len(group) < 2:
                dropped_dead_groups += 1
                continue
            rewards = [
                float(c.eval_result.score) if (c.eval_result and c.eval_result.passed) else 0.0
                for c in group
            ]
            spread = max(rewards) - min(rewards)
            if spread < self.min_reward_spread:
                dropped_dead_groups += 1
                continue

            admitted_groups += 1
            best_sibling = max(
                group,
                key=lambda c: float(c.eval_result.score) if (c.eval_result and c.eval_result.passed) else -1.0,
            )
            for cand, reward in zip(group, rewards):
                student_prompt = (
                    f"Target: {target_name}\n"
                    f"Parent candidate: {parent_id}\n"
                    f"Optimize the inference-engine code while passing all accuracy, held-out, and AST redline gates."
                )
                # Privileged teacher view for ms-swift OPSD / RLSD self-distillation
                teacher_prompt = (
                    student_prompt
                    + f"\n[Privileged Reference Rationale]: {best_sibling.rationale}"
                    + f"\n[Privileged Reference Diff]:\n{best_sibling.diff[:1200]}"
                )
                records.append(
                    {
                        "group_id": f"{target_name}:{parent_id}",
                        "candidate_id": cand.candidate_id,
                        "parent_id": parent_id,
                        "generation": cand.generation,
                        "mutator_arm": cand.mutator_arm,
                        "prompt": student_prompt,
                        "teacher_prompt": teacher_prompt,
                        "response": cand.code,
                        "diff": cand.diff,
                        "rationale": cand.rationale,
                        "reward": round(reward, 6),
                        "heldout_score": round(cand.eval_result.heldout_score, 6) if cand.eval_result else 0.0,
                        "novelty": round(cand.novelty, 6),
                        "passed": bool(cand.eval_result and cand.eval_result.passed),
                        "code_sha256": cand.code_sha256,
                    }
                )

        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return {
            "admitted_groups": admitted_groups,
            "dropped_dead_groups": dropped_dead_groups,
            "exported_trajectories": len(records),
        }
