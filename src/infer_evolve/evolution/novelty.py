# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency pure-Python TF-IDF + Union-Find novelty scorer for anti-collapse RSI."""

from __future__ import annotations

import collections
import math
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[^\s\w]")


def tokenize_ngrams(text: str, ngram_range: Tuple[int, int] = (1, 2)) -> List[str]:
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(text or "")]
    if not tokens:
        return []
    out: List[str] = []
    lo, hi = ngram_range
    for n in range(lo, hi + 1):
        if n == 1:
            out.extend(tokens)
        elif len(tokens) >= n:
            out.extend(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return out


def jaccard_ngram(left: str, right: str, n: int = 3) -> float:
    a: Set[str] = set(tokenize_ngrams(left, (n, n)))
    b: Set[str] = set(tokenize_ngrams(right, (n, n)))
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def novelty_factor(novelty: Optional[float], floor: float = 0.75) -> float:
    """Blend difficulty/fitness score with novelty in [floor, 1.0]."""
    if novelty is None:
        return 1.0
    clipped = min(1.0, max(0.0, float(novelty)))
    return floor + (1.0 - floor) * clipped


def _union_find_component_sizes(n: int, edges: Sequence[Tuple[int, int]]) -> List[int]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    counts = collections.Counter(find(i) for i in range(n))
    return [counts[find(i)] for i in range(n)]


class NoveltyScorer:
    """Compute sibling novelty via sublinear TF-IDF cosine distance + Union-Find spread.

    Pure Python stdlib (no scikit-learn/numpy required). Shared boilerplate automatically
    receives low IDF weight when fitted on the historical archive plus current batch.
    """

    def __init__(
        self,
        corpus: Sequence[str],
        *,
        ngram_range: Tuple[int, int] = (1, 2),
        cluster_threshold: Optional[float] = None,
        cluster_quantile: float = 0.75,
        calibration_groups: Optional[Sequence[Sequence[str]]] = None,
        weight_distance: float = 0.5,
        weight_spread: float = 0.5,
    ) -> None:
        self.ngram_range = ngram_range
        self.weight_distance = float(weight_distance)
        self.weight_spread = float(weight_spread)
        self.cluster_quantile = float(cluster_quantile)

        docs = [text for text in corpus if (text or "").strip()]
        if not docs:
            raise ValueError("NoveltyScorer requires at least one non-empty document")

        df: Dict[str, int] = collections.Counter()
        for doc in docs:
            for term in set(tokenize_ngrams(doc, self.ngram_range)):
                df[term] += 1
        n_docs = len(docs)
        self._idf: Dict[str, float] = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for term, freq in df.items()
        }

        if cluster_threshold is not None:
            self.cluster_threshold = float(cluster_threshold)
        else:
            pairs = self._pairwise_cosines(calibration_groups or [])
            if pairs:
                pairs.sort()
                idx = min(len(pairs) - 1, max(0, int(round(self.cluster_quantile * (len(pairs) - 1)))))
                self.cluster_threshold = pairs[idx]
            else:
                self.cluster_threshold = 0.65

    def _vectorize(self, text: str) -> Dict[str, float]:
        counts = collections.Counter(tokenize_ngrams(text, self.ngram_range))
        vec: Dict[str, float] = {}
        norm_sq = 0.0
        for term, cnt in counts.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            val = (1.0 + math.log(cnt)) * idf
            vec[term] = val
            norm_sq += val * val
        if norm_sq <= 0.0:
            return {}
        inv = 1.0 / math.sqrt(norm_sq)
        return {k: v * inv for k, v in vec.items()}

    @staticmethod
    def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        return sum(val * b.get(k, 0.0) for k, val in a.items())

    def _pairwise_cosines(self, groups: Sequence[Sequence[str]]) -> List[float]:
        out: List[float] = []
        for group in groups:
            vecs = [self._vectorize(t) for t in group if (t or "").strip()]
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    out.append(self._cosine(vecs[i], vecs[j]))
        return out

    def score(self, items: Sequence[str], *, normalize: bool = True) -> List[float]:
        if not items:
            return []
        if len(items) == 1:
            return [1.0]
        vecs = [self._vectorize(t) for t in items]
        n = len(vecs)
        max_sim = [0.0] * n
        edges: List[Tuple[int, int]] = []
        for i in range(n):
            best = -1.0
            for j in range(n):
                if i == j:
                    continue
                sim = self._cosine(vecs[i], vecs[j])
                if sim > best:
                    best = sim
                if j > i and sim >= self.cluster_threshold:
                    edges.append((i, j))
            max_sim[i] = max(0.0, best)

        comp_sizes = _union_find_component_sizes(n, edges)
        raw = [
            self.weight_distance * max(0.0, 1.0 - max_sim[i]) + self.weight_spread * (1.0 / comp_sizes[i])
            for i in range(n)
        ]
        if normalize and n > 1:
            lo, hi = min(raw), max(raw)
            if hi > lo + 1e-12:
                return [(v - lo) / (hi - lo) for v in raw]
        return raw
