# SPDX-License-Identifier: Apache-2.0
"""True Recursive Self-Improvement (RSI) engines: Self-Play, Meta-Self-Improvement, and Weight Closed-Loop."""

from infer_evolve.rsi.meta_evolver import MetaEvalResult, MetaPolicyCandidate, MetaRSIEvolver
from infer_evolve.rsi.self_play import (
    ChallengerTask,
    SelfPlayCoevolver,
    SelfPlayConfig,
    SelfPlayRoundSummary,
)
from infer_evolve.rsi.weight_loop import (
    CheckpointRecord,
    CommandTrainerHook,
    LoRAReloadHook,
    TrainerHook,
    WeightClosedLoopConfig,
    WeightClosedLoopCoordinator,
    WeightReloadHook,
)

__all__ = [
    "ChallengerTask",
    "CheckpointRecord",
    "CommandTrainerHook",
    "LoRAReloadHook",
    "MetaEvalResult",
    "MetaPolicyCandidate",
    "MetaRSIEvolver",
    "SelfPlayCoevolver",
    "SelfPlayConfig",
    "SelfPlayRoundSummary",
    "TrainerHook",
    "WeightClosedLoopConfig",
    "WeightClosedLoopCoordinator",
    "WeightReloadHook",
]
