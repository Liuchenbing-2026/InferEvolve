# SPDX-License-Identifier: Apache-2.0
"""Speculative Decoding Auto-Adaptation & Joint Train <-> Infer RSI Evolution package."""

from __future__ import annotations

from infer_evolve.specdecode.codegen import generate_adaptation_scaffold
from infer_evolve.specdecode.contract import (
    ASCEND_UB_BYTES_LIMIT,
    ContractCheck,
    ContractReport,
    L1ParityReceipt,
    TrainInferContractVerifier,
    audit_python_source_for_ascend,
    run_l1_synthetic_roundtrip,
)
from infer_evolve.specdecode.fingerprint import (
    BUILTIN_MODEL_PROFILES,
    DRAFTER_CAPABILITY_MATRIX,
    NO_FINAL_NORM_MODEL_TYPES,
    SUPPORTED_DRAFTER_FAMILIES,
    AdaptationGap,
    DrafterFitAssessment,
    ModelAdaptationManifest,
    ModelFingerprintInspector,
    inspect_builtin_profile,
    inspect_model_config,
    inspect_model_dir,
    list_builtin_profiles,
    recommend_aux_layers,
)
from infer_evolve.specdecode.report import render_specdecode_report
from infer_evolve.specdecode.target import SpecDecodeAutoAdaptTarget

__all__ = [
    "ASCEND_UB_BYTES_LIMIT",
    "AdaptationGap",
    "BUILTIN_MODEL_PROFILES",
    "ContractCheck",
    "ContractReport",
    "DRAFTER_CAPABILITY_MATRIX",
    "DrafterFitAssessment",
    "L1ParityReceipt",
    "ModelAdaptationManifest",
    "ModelFingerprintInspector",
    "NO_FINAL_NORM_MODEL_TYPES",
    "SUPPORTED_DRAFTER_FAMILIES",
    "SpecDecodeAutoAdaptTarget",
    "TrainInferContractVerifier",
    "audit_python_source_for_ascend",
    "generate_adaptation_scaffold",
    "inspect_builtin_profile",
    "inspect_model_config",
    "inspect_model_dir",
    "list_builtin_profiles",
    "recommend_aux_layers",
    "render_specdecode_report",
    "run_l1_synthetic_roundtrip",
]
