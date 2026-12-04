# SPDX-License-Identifier: Apache-2.0
"""UCB1 multi-armed bandit for selecting LLM mutation models & strategies."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

from infer_evolve.core.types import MutatorArm


class UCB1MutatorBandit:
    """Balances exploration and exploitation across mutation strategies / LLM backends."""

    def __init__(self, arms: Sequence[MutatorArm], exploration_c: float = 1.2) -> None:
        if not arms:
            raise ValueError("UCB1MutatorBandit requires at least one arm")
        self.arms: List[MutatorArm] = list(arms)
        self.exploration_c = float(exploration_c)
        self._counts: Dict[str, int] = {a.name: 0 for a in self.arms}
        self._pending: Dict[str, int] = {a.name: 0 for a in self.arms}
        self._reward_sum: Dict[str, float] = {a.name: 0.0 for a in self.arms}
        self._total = 0

    def select(self) -> MutatorArm:
        for arm in self.arms:
            if (self._counts[arm.name] + self._pending[arm.name]) == 0:
                self._pending[arm.name] += 1
                return arm
        best_arm = self.arms[0]
        best_val = -1e18
        total_eff = max(1, self._total + sum(self._pending.values()))
        log_total = math.log(total_eff)
        for arm in self.arms:
            n_done = self._counts[arm.name]
            n_eff = n_done + self._pending[arm.name]
            mean = (self._reward_sum[arm.name] / n_done) if n_done > 0 else 0.0
            ucb = mean + self.exploration_c * math.sqrt(log_total / max(1, n_eff))
            if ucb > best_val:
                best_val = ucb
                best_arm = arm
        self._pending[best_arm.name] += 1
        return best_arm

    def update(self, arm_name: str, reward: float) -> None:
        if arm_name not in self._counts:
            return
        self._counts[arm_name] += 1
        if self._pending[arm_name] > 0:
            self._pending[arm_name] -= 1
        self._reward_sum[arm_name] += max(0.0, float(reward))
        self._total += 1

    def stats(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for arm in self.arms:
            n = self._counts[arm.name]
            out[arm.name] = {
                "pulls": n,
                "mean_reward": round(self._reward_sum[arm.name] / n, 4) if n else 0.0,
            }
        return out

    def export_state(self) -> Dict[str, object]:
        return {
            "counts": dict(self._counts),
            "reward_sum": dict(self._reward_sum),
            "total": int(self._total),
        }

    def restore_state(self, state: Dict[str, object]) -> None:
        counts = state.get("counts") or {}
        sums = state.get("reward_sum") or {}
        if isinstance(counts, dict) and isinstance(sums, dict):
            for arm in self.arms:
                self._counts[arm.name] = int(counts.get(arm.name, 0))
                self._reward_sum[arm.name] = float(sums.get(arm.name, 0.0))
                self._pending[arm.name] = 0
        self._total = int(state.get("total", sum(self._counts.values())))
