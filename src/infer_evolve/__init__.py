# SPDX-License-Identifier: Apache-2.0
"""InferEvolve: Recursive Self-Improvement Framework for LLM Inference Engines."""

from __future__ import annotations

__version__ = "0.2.0"

from infer_evolve.benchmark import ABBAInterleavedAdjudicator, AdjudicationReport, QualityGate
from infer_evolve.core.engine import RSIEngine
from infer_evolve.core.types import Candidate, EvalResult, GuardReport, RunConfig
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.hotswap import GraphEpochGuard, HotSwapReceipt, LiveHotSwapRuntime, StaleGraphError
from infer_evolve.serving import LiveServingProbe, ProbeSummary
from infer_evolve.targets import (
    EvolutionTarget,
    GitRepoEvolutionTarget,
    get_target,
    list_targets,
    register_target,
)
from infer_evolve.viz import render_evolution_dashboard

__all__ = [
    "__version__",
    "ABBAInterleavedAdjudicator",
    "AdjudicationReport",
    "Candidate",
    "EvalResult",
    "EvolutionTarget",
    "GitRepoEvolutionTarget",
    "GraphEpochGuard",
    "GuardReport",
    "HotSwapReceipt",
    "InferenceASTGuard",
    "LiveHotSwapRuntime",
    "LiveServingProbe",
    "ProbeSummary",
    "QualityGate",
    "RSIEngine",
    "RunConfig",
    "StaleGraphError",
    "get_target",
    "list_targets",
    "register_target",
    "render_evolution_dashboard",
]
