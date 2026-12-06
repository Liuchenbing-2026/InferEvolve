# SPDX-License-Identifier: Apache-2.0
"""InferEvolve: Recursive Self-Improvement Framework for LLM Inference Engines."""

from __future__ import annotations

__version__ = "0.6.0"

from infer_evolve.benchmark import (
    ABBAInterleavedAdjudicator,
    AdjudicationReport,
    BestOfNComparator,
    BoNComparisonReport,
    PairedABBAPermutation,
    QualityGate,
    TrialComparison,
    render_bon_report,
)
from infer_evolve.core.ada_islands import (
    AdaEvolveConfig,
    AdaEvolveRunner,
    AdaIslandManager,
    IslandState,
    MigrationEvent,
)
from infer_evolve.core.engine import RSIEngine
from infer_evolve.core.multipatch import MultiFilePatchResult, apply_multifile_patch
from infer_evolve.core.semantic_filter import FilterDecision, SemanticRejectionFilter
from infer_evolve.core.types import Candidate, EvalResult, GuardReport, RunConfig
from infer_evolve.guards.ast_guard import InferenceASTGuard
from infer_evolve.hotswap import GraphEpochGuard, HotSwapReceipt, LiveHotSwapRuntime, StaleGraphError
from infer_evolve.llm.client import OpenAICompatibleClient
from infer_evolve.llm.mutator import LiveLLMCodeMutator, MutationOutcome
from infer_evolve.llm.router import HybridModelRouter
from infer_evolve.rsi import (
    ChallengerTask,
    CheckpointRecord,
    CommandTrainerHook,
    LoRAReloadHook,
    MetaEvalResult,
    MetaPolicyCandidate,
    MetaRSIEvolver,
    SelfPlayCoevolver,
    SelfPlayConfig,
    SelfPlayRoundSummary,
    TrainerHook,
    WeightClosedLoopConfig,
    WeightClosedLoopCoordinator,
    WeightReloadHook,
)
from infer_evolve.serving import LiveServingProbe, ProbeSummary
from infer_evolve.targets import (
    AccuracyCase,
    EvolutionTarget,
    GitRepoEvolutionTarget,
    LiveVLLMServingTarget,
    LocalMockVLLMServer,
    VLLMAscendTritonAttentionTarget,
    get_target,
    list_targets,
    register_target,
)
from infer_evolve.telemetry import (
    DeviceTelemetry,
    HardwareSafetyGate,
    SafetyCheckResult,
    collect_hardware_telemetry,
    parse_npu_smi_info,
    parse_nvidia_smi_csv,
)
from infer_evolve.viz import render_evolution_dashboard, render_rsi_report

__all__ = [
    "__version__",
    "ABBAInterleavedAdjudicator",
    "AccuracyCase",
    "AdaEvolveConfig",
    "AdaEvolveRunner",
    "AdaIslandManager",
    "AdjudicationReport",
    "BestOfNComparator",
    "BoNComparisonReport",
    "Candidate",
    "ChallengerTask",
    "CheckpointRecord",
    "CommandTrainerHook",
    "DeviceTelemetry",
    "EvalResult",
    "EvolutionTarget",
    "FilterDecision",
    "GitRepoEvolutionTarget",
    "GraphEpochGuard",
    "GuardReport",
    "HardwareSafetyGate",
    "HotSwapReceipt",
    "HybridModelRouter",
    "InferenceASTGuard",
    "IslandState",
    "LiveHotSwapRuntime",
    "LiveLLMCodeMutator",
    "LiveServingProbe",
    "LiveVLLMServingTarget",
    "LocalMockVLLMServer",
    "LoRAReloadHook",
    "MetaEvalResult",
    "MetaPolicyCandidate",
    "MetaRSIEvolver",
    "MigrationEvent",
    "MultiFilePatchResult",
    "MutationOutcome",
    "OpenAICompatibleClient",
    "PairedABBAPermutation",
    "ProbeSummary",
    "QualityGate",
    "RSIEngine",
    "RunConfig",
    "SafetyCheckResult",
    "SelfPlayCoevolver",
    "SelfPlayConfig",
    "SelfPlayRoundSummary",
    "SemanticRejectionFilter",
    "StaleGraphError",
    "TrainerHook",
    "TrialComparison",
    "VLLMAscendTritonAttentionTarget",
    "WeightClosedLoopConfig",
    "WeightClosedLoopCoordinator",
    "WeightReloadHook",
    "apply_multifile_patch",
    "collect_hardware_telemetry",
    "get_target",
    "list_targets",
    "parse_npu_smi_info",
    "parse_nvidia_smi_csv",
    "register_target",
    "render_bon_report",
    "render_evolution_dashboard",
    "render_rsi_report",
]
