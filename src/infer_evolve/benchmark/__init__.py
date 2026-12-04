# SPDX-License-Identifier: Apache-2.0
"""Drift-resistant AB/BA interleaved benchmarking and quality-gated statistical adjudication."""

from infer_evolve.benchmark.adjudicator import (
    ABBAInterleavedAdjudicator,
    AdjudicationReport,
    PairObservation,
    QualityGate,
    Verdict,
)

__all__ = [
    "ABBAInterleavedAdjudicator",
    "AdjudicationReport",
    "PairObservation",
    "QualityGate",
    "Verdict",
]
