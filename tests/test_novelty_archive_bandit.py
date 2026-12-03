# SPDX-License-Identifier: Apache-2.0
"""Tests for NoveltyScorer, IslandArchive (MAP-Elites + HGM CMP), and UCB1MutatorBandit."""

from __future__ import annotations

import unittest
from typing import Optional

from infer_evolve.core.types import Candidate, EvalResult, MutatorArm
from infer_evolve.evolution.archive import IslandArchive
from infer_evolve.evolution.bandit import UCB1MutatorBandit
from infer_evolve.evolution.novelty import NoveltyScorer, jaccard_ngram, novelty_factor


def _mk_cand(cid: str, parent_id: Optional[str], island: int, score: float, behavior=(0.5, 0.5)) -> Candidate:
    return Candidate(
        candidate_id=cid,
        parent_id=parent_id,
        generation=0 if parent_id is None else 1,
        island_id=island,
        code=f"def f(): return {cid!r}\n",
        eval_result=EvalResult(passed=True, score=score, heldout_score=score, correctness=True, behavior=behavior),
        combined_fitness=score,
    )


class TestEvolutionPrimitives(unittest.TestCase):
    def test_novelty_penalizes_duplicates_and_rewards_distinct_sibling(self) -> None:
        dup_a = "def sched(w, r):\n    return sorted(w, key=lambda x: x['len'])\n"
        dup_b = "def sched(w, r):\n    return sorted(w, key=lambda x: x['len'])\n"
        distinct = (
            "def sched(w, r):\n"
            "    bucket = [x for x in r if x['age'] > 5]\n"
            "    return list(reversed(bucket)) + w[:2]\n"
        )
        scorer = NoveltyScorer([dup_a, dup_b, distinct], cluster_threshold=0.75)
        scores = scorer.score([dup_a, dup_b, distinct])
        self.assertEqual(len(scores), 3)
        self.assertGreater(scores[2], scores[0])
        self.assertGreater(scores[2], scores[1])
        self.assertAlmostEqual(novelty_factor(0.0, floor=0.75), 0.75)
        self.assertAlmostEqual(novelty_factor(1.0, floor=0.75), 1.0)
        self.assertGreater(jaccard_ngram(dup_a, dup_b), 0.99)
        self.assertLess(jaccard_ngram(dup_a, distinct), 0.5)

    def test_island_archive_map_elites_cmp_and_migration(self) -> None:
        archive = IslandArchive(num_islands=2, grid_bins=(4, 4), cmp_weight=0.5, seed=7)
        root = _mk_cand("root", None, 0, 0.40, behavior=(0.1, 0.1))
        dead_end = _mk_cand("dead_end", "root", 0, 0.60, behavior=(0.8, 0.8))
        fertile = _mk_cand("fertile", "root", 0, 0.55, behavior=(0.2, 0.8))
        child_win = _mk_cand("child_win", "fertile", 0, 0.95, behavior=(0.9, 0.9))

        self.assertTrue(archive.add(root))
        self.assertTrue(archive.add(dead_end))
        self.assertTrue(archive.add(fertile))
        self.assertTrue(archive.add(child_win))

        # HGM CMP: fertile ancestor gets boosted by its 0.95 descendant above the 0.60 dead end
        self.assertGreater(archive.clade_metaproductivity("fertile"), archive.clade_metaproductivity("dead_end"))
        self.assertGreater(archive.selection_score("fertile"), archive.selection_score("dead_end"))

        # Ring migration should carry top elite from island 0 into empty island 1
        moved = archive.migrate_ring(top_k=1)
        self.assertGreaterEqual(moved, 1)
        self.assertIsNotNone(archive.best(island_id=1))
        self.assertEqual(archive.best().candidate_id, "child_win")

    def test_ucb1_bandit_explores_all_arms_then_favors_winner(self) -> None:
        arms = [MutatorArm("a", "s1"), MutatorArm("b", "s2"), MutatorArm("c", "s3")]
        bandit = UCB1MutatorBandit(arms, exploration_c=0.5)
        initial = [bandit.select().name for _ in range(3)]
        for name in initial:
            bandit.update(name, 0.1)
        self.assertEqual(set(initial), {"a", "b", "c"})

        for _ in range(20):
            chosen = bandit.select().name
            bandit.update(chosen, 0.95 if chosen == "b" else 0.10)
        stats = bandit.stats()
        self.assertGreater(stats["b"]["pulls"], stats["a"]["pulls"])
        self.assertGreater(stats["b"]["mean_reward"], stats["a"]["mean_reward"])


if __name__ == "__main__":
    unittest.main()
