# SPDX-License-Identifier: Apache-2.0
"""Built-in inference-engine evolution targets."""

from __future__ import annotations

from infer_evolve.specdecode.target import SpecDecodeAutoAdaptTarget
from infer_evolve.targets.base import EvolutionTarget, get_target, list_targets, register_target
from infer_evolve.targets.git_repo import GitRepoEvolutionTarget
from infer_evolve.targets.live_vllm_serving import (
    DEFAULT_CEVAL_CASES,
    AccuracyCase,
    LiveVLLMServingTarget,
    LocalMockVLLMServer,
    build_benchmark_prompts,
    check_accuracy_case,
    load_accuracy_cases_jsonl,
)
from infer_evolve.targets.npu_op_bench import VLLMAscendRMSNormTarget
from infer_evolve.targets.self_play_swe import SelfPlaySWETarget
from infer_evolve.targets.vllm_ascend_aclgraph import VLLMAscendACLGraphTarget
from infer_evolve.targets.vllm_ascend_kv_tiering import VLLMAscendKVTieringTarget
from infer_evolve.targets.vllm_ascend_triton import VLLMAscendTritonTarget
from infer_evolve.targets.vllm_ascend_triton_attention import VLLMAscendTritonAttentionTarget
from infer_evolve.targets.vllm_scheduler import VLLMSchedulerTarget

__all__ = [
    "AccuracyCase",
    "DEFAULT_CEVAL_CASES",
    "EvolutionTarget",
    "GitRepoEvolutionTarget",
    "LiveVLLMServingTarget",
    "LocalMockVLLMServer",
    "SelfPlaySWETarget",
    "SpecDecodeAutoAdaptTarget",
    "VLLMAscendACLGraphTarget",
    "VLLMAscendKVTieringTarget",
    "VLLMAscendRMSNormTarget",
    "VLLMAscendTritonAttentionTarget",
    "VLLMAscendTritonTarget",
    "VLLMSchedulerTarget",
    "build_benchmark_prompts",
    "check_accuracy_case",
    "get_target",
    "list_targets",
    "load_accuracy_cases_jsonl",
    "register_target",
]
