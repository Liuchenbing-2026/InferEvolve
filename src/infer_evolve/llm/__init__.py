# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible LLM clients and hybrid multi-model routing."""

from infer_evolve.llm.client import (
    LLMClient,
    OpenAICompatClient,
    OpenAICompatibleClient,
    RuleBasedDemoClient,
)
from infer_evolve.llm.mutator import LiveLLMCodeMutator, MutationOutcome
from infer_evolve.llm.router import HybridModelRouter

__all__ = [
    "HybridModelRouter",
    "LLMClient",
    "LiveLLMCodeMutator",
    "MutationOutcome",
    "OpenAICompatClient",
    "OpenAICompatibleClient",
    "RuleBasedDemoClient",
]
