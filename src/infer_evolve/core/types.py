# SPDX-License-Identifier: Apache-2.0
"""Core data contracts for InferEvolve."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class GuardViolation:
    rule: str
    message: str
    line: Optional[int] = None
    severity: str = "error"  # "error" | "warning"


@dataclass
class GuardReport:
    passed: bool
    violations: List[GuardViolation] = field(default_factory=list)
    warnings: List[GuardViolation] = field(default_factory=list)

    def summary(self) -> str:
        if self.passed:
            return "PASS"
        return "; ".join(f"[{v.rule}] {v.message}" for v in self.violations)


@dataclass
class EvalResult:
    passed: bool
    score: float
    train_score: float = 0.0
    heldout_score: float = 0.0
    correctness: bool = False
    mutation_passed: bool = True
    latency_ms: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)
    behavior: Tuple[float, float] = (0.0, 0.0)  # 2D MAP-Elites descriptor
    error: str = ""
    stdout: str = ""
    stderr: str = ""


@dataclass
class Candidate:
    candidate_id: str
    parent_id: Optional[str]
    generation: int
    island_id: int
    code: str
    diff: str = ""
    rationale: str = ""
    mutator_arm: str = "seed"
    code_sha256: str = ""
    guard: Optional[GuardReport] = None
    eval_result: Optional[EvalResult] = None
    novelty: float = 1.0
    combined_fitness: float = 0.0
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.code_sha256:
            self.code_sha256 = sha256_text(self.code)


@dataclass
class MemoryEntry:
    candidate_id: str
    parent_id: Optional[str]
    generation: int
    mutator_arm: str
    rationale: str
    passed: bool
    parent_score: float
    score: float
    heldout_score: float
    delta_score: float
    error: str = ""
    diff_excerpt: str = ""
    created_at: float = field(default_factory=time.time)


@dataclass
class MutatorArm:
    name: str
    strategy: str
    temperature: float = 0.7
    model: Optional[str] = None
    system_hint: str = ""


@dataclass
class RunConfig:
    target: str = "vllm_scheduler"
    output_dir: str = "outputs/infer_evolve_run"
    generations: int = 8
    children_per_gen: int = 4
    num_islands: int = 2
    migration_interval: int = 3
    grid_bins: Tuple[int, int] = (6, 6)
    cmp_weight: float = 0.35
    novelty_floor: float = 0.75
    novelty_quantile: float = 0.75
    guard_profile: str = "vllm_ascend"
    enforce_mutation_gate: bool = True
    seed: int = 42
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key_env: str = "INFER_EVOLVE_API_KEY"
    sandbox_mode: str = "subprocess"  # "subprocess" | "remote_http"
    sandbox_url: str = ""
    sandbox_timeout_s: float = 30.0
    sandbox_memory_mb: int = 1024
    max_workers: int = 1
    resume: bool = False
    export_rlvr: bool = True
    target_kwargs: Dict[str, Any] = field(default_factory=dict)
