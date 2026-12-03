# SPDX-License-Identifier: Apache-2.0
"""AST static guard: inference-engine engineering redlines & anti-brittle verifier checks."""

from __future__ import annotations

import ast
import re
from typing import FrozenSet, List, Optional, Sequence, Tuple

from infer_evolve.core.types import GuardReport, GuardViolation

_SIZE_OR_HASH_NAMES: FrozenSet[str] = frozenset(
    {"getsize", "st_size", "sha256", "sha1", "md5", "hexdigest", "digest"}
)
_LOOKS_LIKE_PYTHON: Tuple[str, ...] = ("import ", "def ", "print(", "with open(", "if __name__")
_HARDCODED_MODEL_RE = re.compile(
    r"^(?:is_)?(?:deepseek|qwen|llama|glm|kimi|mistral|gemma)[a-z0-9_]*$",
    re.IGNORECASE,
)
_DANGEROUS_MODULES: FrozenSet[str] = frozenset(
    {"socket", "urllib", "http", "ftplib", "smtplib", "ctypes", "multiprocessing"}
)
_DANGEROUS_CALLS: FrozenSet[str] = frozenset({"eval", "exec", "__import__", "compile"})


class InferenceASTGuard:
    """Static AST guardrail enforcing inference-engine redlines and anti-hacking rules.

    Profiles:
      - ``vllm_ascend``: blocks hardcoded model-name branches, mutable module globals,
        raw ``torch.cuda`` calls inside NPU kernels, and unsafe runtime shortcuts.
      - ``generic``: enforces syntax, safety, and anti-hacking rules without NPU-only checks.
      - ``verifier``: additionally enforces anti-brittle verifier checks (blocks exact Python
        source ``==``, exact byte-size/checksum ``==``, raw bytes ``==``).
    """

    def __init__(
        self,
        profile: str = "vllm_ascend",
        *,
        allow_network: bool = False,
        allowed_module_globals: Sequence[str] = ("__all__",),
    ) -> None:
        self.profile = profile
        self.allow_network = allow_network
        self.allowed_module_globals = set(allowed_module_globals)

    def check_candidate(self, source: str) -> GuardReport:
        violations: List[GuardViolation] = []
        warnings: List[GuardViolation] = []
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return GuardReport(
                passed=False,
                violations=[GuardViolation("syntax", f"SyntaxError: {exc.msg}", line=exc.lineno)],
            )

        # 1. Dangerous imports / dynamic execution
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if not self.allow_network and root in _DANGEROUS_MODULES:
                        violations.append(
                            GuardViolation("unsafe_import", f"disallowed import {root!r}", line=node.lineno)
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if not self.allow_network and root in _DANGEROUS_MODULES:
                    violations.append(
                        GuardViolation("unsafe_import", f"disallowed import from {root!r}", line=node.lineno)
                    )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _DANGEROUS_CALLS:
                    violations.append(
                        GuardViolation("unsafe_call", f"disallowed builtin call {node.func.id}()", line=node.lineno)
                    )
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("_exit", "system", "popen"):
                    violations.append(
                        GuardViolation("unsafe_call", f"disallowed OS shortcut .{node.func.attr}()", line=node.lineno)
                    )

        # 2. vLLM-Ascend / inference-engine engineering redlines
        if self.profile == "vllm_ascend":
            self._check_vllm_ascend_redlines(tree, violations, warnings)

        return GuardReport(passed=not violations, violations=violations, warnings=warnings)

    def _check_vllm_ascend_redlines(
        self,
        tree: ast.AST,
        violations: List[GuardViolation],
        warnings: List[GuardViolation],
    ) -> None:
        # Redline: no mutable module-level globals (UPPER_CASE constants permitted)
        for node in getattr(tree, "body", ()):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        name = target.id
                        if name in self.allowed_module_globals or name.isupper() or name.startswith("_CONST_"):
                            continue
                        if isinstance(node.value, (ast.List, ast.Dict, ast.Set)):
                            violations.append(
                                GuardViolation(
                                    "no_module_mutable_global",
                                    f"mutable module-level global {name!r} violates inference-engine redline",
                                    line=node.lineno,
                                )
                            )

        for node in ast.walk(tree):
            # Redline: no hardcoded model-name helper / branch
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _HARDCODED_MODEL_RE.match(node.name):
                    violations.append(
                        GuardViolation(
                            "no_model_hardcoding",
                            f"hardcoded model-specific function {node.name!r} violates generality redline",
                            line=node.lineno,
                        )
                    )
            # Redline: no direct torch.cuda.* leak inside NPU target
            if isinstance(node, ast.Attribute) and node.attr == "cuda":
                if isinstance(node.value, ast.Name) and node.value.id == "torch":
                    violations.append(
                        GuardViolation(
                            "no_cuda_leak_on_npu",
                            "direct torch.cuda usage found under vllm_ascend NPU profile",
                            line=node.lineno,
                        )
                    )
            # Warning: explicit 310P string in docs/comments/strings (prefer Atlas 300I DUO)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and "310P" in node.value:
                warnings.append(
                    GuardViolation(
                        "naming_hint",
                        "prefer 'Atlas 300I DUO' over '310P' in public text",
                        line=node.lineno,
                        severity="warning",
                    )
                )

    def check_verifier_script(self, script: str) -> GuardReport:
        """Reject brittle verifier assertions that only one author's exact output can pass."""
        violations: List[GuardViolation] = []
        try:
            tree = ast.parse(script)
        except SyntaxError as exc:
            return GuardReport(
                passed=False,
                violations=[GuardViolation("syntax", f"invalid verifier syntax: {exc.msg}", line=exc.lineno)],
            )

        for node in ast.walk(tree):
            if not (isinstance(node, ast.Compare) and any(isinstance(op, ast.Eq) for op in node.ops)):
                continue
            sides = [node.left] + list(node.comparators)
            for side in sides:
                if isinstance(side, ast.Constant) and isinstance(side.value, str):
                    if any(marker in side.value for marker in _LOOKS_LIKE_PYTHON):
                        violations.append(
                            GuardViolation(
                                "brittle_source_eq",
                                "verifier compares full Python source string with ==; assert semantic outputs instead",
                                line=node.lineno,
                            )
                        )
                if isinstance(side, ast.Constant) and isinstance(side.value, bytes):
                    violations.append(
                        GuardViolation(
                            "brittle_raw_bytes_eq",
                            "verifier compares raw file bytes with ==; assert parsed structure/values instead",
                            line=node.lineno,
                        )
                    )

            has_literal = any(
                isinstance(s, ast.Constant)
                and isinstance(s.value, (int, float, str))
                and not isinstance(s.value, bool)
                for s in sides
            )
            if has_literal:
                for side in sides:
                    names = {n.attr for n in ast.walk(side) if isinstance(n, ast.Attribute)}
                    names |= {n.id for n in ast.walk(side) if isinstance(n, ast.Name)}
                    hit = names & _SIZE_OR_HASH_NAMES
                    if hit:
                        violations.append(
                            GuardViolation(
                                "brittle_size_or_hash_eq",
                                f"verifier pins exact byte-size/checksum via {sorted(hit)}",
                                line=node.lineno,
                            )
                        )

        return GuardReport(passed=not violations, violations=violations)
