# SPDX-License-Identifier: Apache-2.0
"""MAP-Elites multi-island evolutionary archive with Clade-Metaproductivity (CMP) selection."""

from __future__ import annotations

import collections
import random
from typing import Dict, List, Optional, Tuple

from infer_evolve.core.types import Candidate


class IslandArchive:
    """Quality-diversity archive combining MAP-Elites, island migration, and HGM CMP.

    - Each island maintains a 2D MAP-Elites grid indexed by normalized behavior bins.
    - Descendant fitness improvements are tracked per ancestor clade (Clade-Metaproductivity),
      preventing premature collapse to locally high-scoring dead ends.
    """

    def __init__(
        self,
        num_islands: int = 2,
        grid_bins: Tuple[int, int] = (6, 6),
        cmp_weight: float = 0.35,
        seed: int = 42,
    ) -> None:
        if num_islands < 1:
            raise ValueError("num_islands must be >= 1")
        self.num_islands = num_islands
        self.grid_bins = grid_bins
        self.cmp_weight = float(cmp_weight)
        self.rng = random.Random(seed)

        self._by_id: Dict[str, Candidate] = {}
        self._children: Dict[str, List[str]] = collections.defaultdict(list)
        self._grids: List[Dict[Tuple[int, int], str]] = [{} for _ in range(num_islands)]
        self._seen_hashes: set = set()
        self._clade_cache: Dict[str, float] = {}

    def __len__(self) -> int:
        return len(self._by_id)

    def has_code_hash(self, code_sha256: str) -> bool:
        return code_sha256 in self._seen_hashes

    def _bin(self, behavior: Tuple[float, float]) -> Tuple[int, int]:
        bx = min(self.grid_bins[0] - 1, max(0, int(behavior[0] * self.grid_bins[0])))
        by = min(self.grid_bins[1] - 1, max(0, int(behavior[1] * self.grid_bins[1])))
        return (bx, by)

    def add(self, candidate: Candidate) -> bool:
        """Insert a verified candidate; returns True if admitted into its island's MAP-Elites cell."""
        self._seen_hashes.add(candidate.code_sha256)
        self._by_id[candidate.candidate_id] = candidate
        if candidate.parent_id and candidate.parent_id in self._by_id:
            self._children[candidate.parent_id].append(candidate.candidate_id)
        self._clade_cache.clear()

        if candidate.eval_result is None or not candidate.eval_result.passed:
            return False

        island = candidate.island_id % self.num_islands
        cell = self._bin(candidate.eval_result.behavior)
        existing_id = self._grids[island].get(cell)
        if existing_id is None or candidate.combined_fitness > self._by_id[existing_id].combined_fitness:
            self._grids[island][cell] = candidate.candidate_id
            return True
        return False

    def clade_metaproductivity(self, candidate_id: str) -> float:
        """Average fitness of all passing descendants in the candidate's lineage subtree."""
        if candidate_id in self._clade_cache:
            return self._clade_cache[candidate_id]
        scores: List[float] = []
        queue = collections.deque(self._children.get(candidate_id, ()))
        while queue:
            cid = queue.popleft()
            cand = self._by_id.get(cid)
            if cand is not None and cand.eval_result is not None and cand.eval_result.passed:
                scores.append(cand.combined_fitness)
            queue.extend(self._children.get(cid, ()))
        own = self._by_id[candidate_id].combined_fitness
        val = (sum(scores) / len(scores)) if scores else own
        self._clade_cache[candidate_id] = val
        return val

    def selection_score(self, candidate_id: str) -> float:
        own = self._by_id[candidate_id].combined_fitness
        cmp_val = self.clade_metaproductivity(candidate_id)
        return (1.0 - self.cmp_weight) * own + self.cmp_weight * cmp_val

    def select_parent(self, island_id: int) -> Candidate:
        island = island_id % self.num_islands
        elite_ids = list(self._grids[island].values())
        if not elite_ids:
            elite_ids = [
                cid
                for cid, cand in self._by_id.items()
                if cand.eval_result is not None and cand.eval_result.passed
            ]
        if not elite_ids:
            elite_ids = list(self._by_id.keys())
        if not elite_ids:
            raise RuntimeError("IslandArchive is empty; seed the archive before selecting a parent")

        # Weighted sampling combining direct fitness and clade metaproductivity
        scores = [self.selection_score(cid) for cid in elite_ids]
        min_s = min(scores)
        weights = [max(0.05, (s - min_s) + 0.15) for s in scores]
        chosen = self.rng.choices(elite_ids, weights=weights, k=1)[0]
        return self._by_id[chosen]

    def best(self, island_id: Optional[int] = None) -> Optional[Candidate]:
        pool: List[Candidate] = []
        if island_id is None:
            pool = [c for c in self._by_id.values() if c.eval_result and c.eval_result.passed]
        else:
            island = island_id % self.num_islands
            pool = [self._by_id[cid] for cid in self._grids[island].values()]
        if not pool:
            return None
        return max(pool, key=lambda c: c.eval_result.score if c.eval_result else -1e9)

    def migrate_ring(self, top_k: int = 1) -> int:
        """Ring migration: copy top elites from island i into island (i + 1) % N."""
        if self.num_islands < 2:
            return 0
        migrated = 0
        snapshots: List[List[Candidate]] = []
        for idx in range(self.num_islands):
            elites = [self._by_id[cid] for cid in self._grids[idx].values()]
            elites.sort(key=lambda c: c.combined_fitness, reverse=True)
            snapshots.append(elites[:top_k])

        for idx, movers in enumerate(snapshots):
            dst = (idx + 1) % self.num_islands
            for cand in movers:
                assert cand.eval_result is not None
                cell = self._bin(cand.eval_result.behavior)
                existing_id = self._grids[dst].get(cell)
                if existing_id is None or cand.combined_fitness > self._by_id[existing_id].combined_fitness:
                    self._grids[dst][cell] = cand.candidate_id
                    migrated += 1
        return migrated

    def all_candidates(self) -> List[Candidate]:
        return list(self._by_id.values())

    def grid_snapshot(self) -> List[Dict[str, str]]:
        return [{f"{k[0]},{k[1]}": cid for k, cid in g.items()} for g in self._grids]

    def restore_grids(self, serialized: List[Dict[str, str]]) -> None:
        self._grids = [{} for _ in range(self.num_islands)]
        for idx, g in enumerate(serialized[: self.num_islands]):
            for key, cid in g.items():
                bx, by = (int(part) for part in key.split(","))
                if cid in self._by_id:
                    self._grids[idx][(bx, by)] = cid

    def summary(self) -> Dict[str, object]:
        best_cand = self.best()
        return {
            "total_candidates": len(self._by_id),
            "passing_candidates": sum(1 for c in self._by_id.values() if c.eval_result and c.eval_result.passed),
            "island_cells_filled": [len(g) for g in self._grids],
            "best_id": best_cand.candidate_id if best_cand else None,
            "best_score": round(best_cand.eval_result.score, 6) if (best_cand and best_cand.eval_result) else 0.0,
            "best_heldout": round(best_cand.eval_result.heldout_score, 6)
            if (best_cand and best_cand.eval_result)
            else 0.0,
        }
