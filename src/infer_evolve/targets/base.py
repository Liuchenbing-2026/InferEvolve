# SPDX-License-Identifier: Apache-2.0
"""Base target contract and registry for inference-framework RSI benchmarks."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Type

from infer_evolve.core.types import EvalResult
from infer_evolve.sandbox.runner import SandboxBackend

RESULT_MARKER = "__INFER_EVOLVE_RESULT__"


def parse_result_marker(stdout: str) -> Optional[Dict[str, Any]]:
    pos = (stdout or "").rfind(RESULT_MARKER)
    if pos < 0:
        return None
    line = stdout[pos + len(RESULT_MARKER) :].splitlines()[0].strip()
    try:
        parsed = json.loads(line)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class EvolutionTarget(ABC):
    """Defines a concrete inference-engine optimization or self-play SWE target."""

    name: str = ""
    description: str = ""
    default_guard_profile: str = "vllm_ascend"

    @abstractmethod
    def seed_code(self) -> str:
        """Return the baseline implementation to evolve."""

    @abstractmethod
    def task_instructions(self) -> str:
        """Describe the exact function signature, invariants, and optimization goal."""

    @abstractmethod
    def evaluate(
        self,
        candidate_code: str,
        sandbox: SandboxBackend,
        *,
        enforce_mutation_gate: bool = True,
    ) -> EvalResult:
        """Run candidate inside ``sandbox`` against train + held-out workloads and anti-hacking gates."""


_REGISTRY: Dict[str, Type[EvolutionTarget]] = {}


def register_target(cls: Type[EvolutionTarget]) -> Type[EvolutionTarget]:
    if not cls.name:
        raise ValueError(f"target {cls.__name__} must define a non-empty name")
    _REGISTRY[cls.name] = cls
    return cls


def get_target(name: str, **kwargs: Any) -> EvolutionTarget:
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown target {name!r}; available: {available}")
    return _REGISTRY[name](**kwargs)


def list_targets() -> List[Dict[str, str]]:
    return [
        {
            "name": name,
            "guard_profile": cls.default_guard_profile,
            "description": cls.description,
        }
        for name, cls in sorted(_REGISTRY.items())
    ]
