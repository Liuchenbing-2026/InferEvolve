# SPDX-License-Identifier: Apache-2.0
"""AB/BA interleaved benchmark adjudicator with paired bootstrap CI and lossy quality gates.

Eliminates monotonic hardware drift (NPU/GPU thermal throttling, memory allocator
fragmentation) via balanced AB/BA ordering and issues strict 3-way verdicts:
``PASS``, ``FAIL``, or ``INCONCLUSIVE``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

Verdict = Literal["PASS", "FAIL", "INCONCLUSIVE"]


@dataclass(frozen=True)
class QualityGate:
    """Acceptance boundary for lossless or lossy inference optimizations."""

    min_relative_ratio: float = 0.995  # candidate_quality / baseline_quality >= 0.995
    min_absolute_quality: float = 0.0
    max_exact_mismatch_rate: Optional[float] = None  # optional lossless lock (e.g., 0.0)


@dataclass(frozen=True)
class PairObservation:
    pair_index: int
    order: str  # "AB" or "BA"
    baseline_metric: float
    candidate_metric: float
    baseline_quality: float
    candidate_quality: float
    mismatch_rate: float = 0.0


@dataclass(frozen=True)
class AdjudicationReport:
    verdict: Verdict
    higher_is_better: bool
    num_pairs: int
    baseline_mean: float
    candidate_mean: float
    relative_gain: float  # positive means candidate improved over baseline
    ci95_low: float
    ci95_high: float
    p_value: float
    quality_passed: bool
    quality_ratio: float
    reason: str
    pairs: Tuple[PairObservation, ...] = ()
    metadata: Dict[str, float] = field(default_factory=dict)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    num_resamples: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    n = len(deltas)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (deltas[0], deltas[0])
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(num_resamples):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, int(0.025 * (num_resamples - 1)))
    hi_idx = min(num_resamples - 1, int(0.975 * (num_resamples - 1)))
    return (means[lo_idx], means[hi_idx])


def _paired_sign_flip_pvalue(
    deltas: Sequence[float],
    *,
    max_exact_n: int = 12,
    mc_samples: int = 4000,
    seed: int = 42,
) -> float:
    """One-sided randomization p-value testing H0: mean(delta) <= 0 vs H1: mean(delta) > 0."""
    n = len(deltas)
    if n == 0:
        return 1.0
    obs = _mean(deltas)
    if obs <= 0.0:
        return 1.0
    if n <= max_exact_n:
        total = 1 << n
        ge = 0
        for mask in range(total):
            s = 0.0
            for i, d in enumerate(deltas):
                s += d if ((mask >> i) & 1) == 0 else -d
            if (s / n) >= obs - 1e-12:
                ge += 1
        return ge / total
    rng = random.Random(seed)
    ge = 0
    for _ in range(mc_samples):
        s = sum(d if rng.random() < 0.5 else -d for d in deltas)
        if (s / n) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (mc_samples + 1)


class ABBAInterleavedAdjudicator:
    """Runs balanced AB/BA paired trials and issues evidence-backed PASS/FAIL/INCONCLUSIVE verdicts."""

    def __init__(
        self,
        *,
        higher_is_better: bool = False,  # False for latency_ms; True for throughput tok/s
        min_relative_gain: float = 0.02,
        alpha: float = 0.05,
        quality_gate: Optional[QualityGate] = None,
        seed: int = 42,
    ) -> None:
        self.higher_is_better = bool(higher_is_better)
        self.min_relative_gain = float(min_relative_gain)
        self.alpha = float(alpha)
        self.quality_gate = quality_gate or QualityGate()
        self.seed = int(seed)

    def run(
        self,
        measure_baseline: Callable[[int], Tuple[float, float]],
        measure_candidate: Callable[[int], Tuple[float, float]],
        *,
        num_pairs: int = 6,
        warmup_runs: int = 1,
        mismatch_rate_fn: Optional[Callable[[int], float]] = None,
    ) -> AdjudicationReport:
        """Interleave AB and BA pairs (AB, BA, AB, BA, ...) after symmetric warmups.

        Each measurement callback accepts ``trial_idx`` and returns ``(perf_metric, quality_score)``.
        """
        if num_pairs < 2:
            raise ValueError("num_pairs must be >= 2 for balanced AB/BA adjudication")
        for w in range(max(0, warmup_runs)):
            measure_baseline(-(w + 1))
            measure_candidate(-(w + 1))

        pairs: List[PairObservation] = []
        for idx in range(num_pairs):
            if idx % 2 == 0:
                order = "AB"
                b_perf, b_qual = measure_baseline(idx)
                c_perf, c_qual = measure_candidate(idx)
            else:
                order = "BA"
                c_perf, c_qual = measure_candidate(idx)
                b_perf, b_qual = measure_baseline(idx)
            mm = float(mismatch_rate_fn(idx)) if mismatch_rate_fn else 0.0
            pairs.append(
                PairObservation(
                    pair_index=idx,
                    order=order,
                    baseline_metric=float(b_perf),
                    candidate_metric=float(c_perf),
                    baseline_quality=float(b_qual),
                    candidate_quality=float(c_qual),
                    mismatch_rate=mm,
                )
            )
        return self.adjudicate(pairs)

    def adjudicate(self, pairs: Sequence[PairObservation]) -> AdjudicationReport:
        if not pairs:
            return AdjudicationReport(
                verdict="INCONCLUSIVE",
                higher_is_better=self.higher_is_better,
                num_pairs=0,
                baseline_mean=0.0,
                candidate_mean=0.0,
                relative_gain=0.0,
                ci95_low=0.0,
                ci95_high=0.0,
                p_value=1.0,
                quality_passed=False,
                quality_ratio=0.0,
                reason="no AB/BA pairs collected",
            )

        b_vals = [p.baseline_metric for p in pairs]
        c_vals = [p.candidate_metric for p in pairs]
        b_mean = _mean(b_vals)
        c_mean = _mean(c_vals)

        # Normalize per-pair directional improvement ratio (>0 is better)
        rel_deltas: List[float] = []
        for p in pairs:
            denom = max(1e-9, abs(p.baseline_metric))
            if self.higher_is_better:
                rel_deltas.append((p.candidate_metric - p.baseline_metric) / denom)
            else:
                rel_deltas.append((p.baseline_metric - p.candidate_metric) / denom)

        mean_gain = _mean(rel_deltas)
        ci_lo, ci_hi = _paired_bootstrap_ci(rel_deltas, seed=self.seed)
        p_val = _paired_sign_flip_pvalue(rel_deltas, seed=self.seed)

        # Quality gate checks
        b_qual = _mean([p.baseline_quality for p in pairs])
        c_qual = _mean([p.candidate_quality for p in pairs])
        qual_ratio = (c_qual / b_qual) if b_qual > 1e-12 else (1.0 if c_qual >= b_qual else 0.0)
        max_mm = max(p.mismatch_rate for p in pairs)

        q_ok = True
        q_fail_reason = ""
        if c_qual < self.quality_gate.min_absolute_quality - 1e-12:
            q_ok = False
            q_fail_reason = (
                f"candidate quality {c_qual:.4f} < floor {self.quality_gate.min_absolute_quality:.4f}"
            )
        elif qual_ratio < self.quality_gate.min_relative_ratio - 1e-12:
            q_ok = False
            q_fail_reason = (
                f"relative quality ratio {qual_ratio:.4f} < tolerance {self.quality_gate.min_relative_ratio:.4f}"
            )
        elif (
            self.quality_gate.max_exact_mismatch_rate is not None
            and max_mm > self.quality_gate.max_exact_mismatch_rate + 1e-12
        ):
            q_ok = False
            q_fail_reason = (
                f"output mismatch rate {max_mm:.4f} > allowed {self.quality_gate.max_exact_mismatch_rate:.4f}"
            )

        verdict: Verdict
        reason: str
        if not q_ok:
            verdict = "FAIL"
            reason = f"quality gate failed: {q_fail_reason}"
        elif ci_hi < 0.0:
            verdict = "FAIL"
            reason = f"statistically significant regression (gain={mean_gain:+.2%}, CI95=[{ci_lo:+.2%}, {ci_hi:+.2%}])"
        elif mean_gain >= self.min_relative_gain and ci_lo > 0.0 and p_val <= self.alpha:
            verdict = "PASS"
            reason = (
                f"verified improvement {mean_gain:+.2%} >= {self.min_relative_gain:+.2%} "
                f"(CI95=[{ci_lo:+.2%}, {ci_hi:+.2%}], p={p_val:.4f}, quality_ratio={qual_ratio:.4f})"
            )
        else:
            verdict = "INCONCLUSIVE"
            reason = (
                f"insufficient statistical separation (gain={mean_gain:+.2%}, "
                f"CI95=[{ci_lo:+.2%}, {ci_hi:+.2%}], p={p_val:.4f}, min_gain={self.min_relative_gain:+.2%})"
            )

        return AdjudicationReport(
            verdict=verdict,
            higher_is_better=self.higher_is_better,
            num_pairs=len(pairs),
            baseline_mean=round(b_mean, 6),
            candidate_mean=round(c_mean, 6),
            relative_gain=round(mean_gain, 6),
            ci95_low=round(ci_lo, 6),
            ci95_high=round(ci_hi, 6),
            p_value=round(p_val, 6),
            quality_passed=q_ok,
            quality_ratio=round(qual_ratio, 6),
            reason=reason,
            pairs=tuple(pairs),
            metadata={
                "baseline_std": round(math.sqrt(_mean([(x - b_mean) ** 2 for x in b_vals])), 6),
                "candidate_std": round(math.sqrt(_mean([(x - c_mean) ** 2 for x in c_vals])), 6),
            },
        )


PairedABBAPermutation = ABBAInterleavedAdjudicator
