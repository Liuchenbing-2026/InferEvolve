# SPDX-License-Identifier: Apache-2.0
"""ShinkaEvolve-style hybrid AST-normalized n-gram + TF-IDF semantic rejection filter."""

from __future__ import annotations

import ast
import builtins
import collections
import hashlib
import math
import re
import threading
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from infer_evolve.core.multipatch import is_multifile_bundle, unpack_multifile_bundle

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[^\s\w]")
_BUILTIN_NAMES: FrozenSet[str] = frozenset(dir(builtins)) | frozenset({"self", "cls", "True", "False", "None"})


@dataclass(frozen=True)
class FilterDecision:
    """Outcome emitted by :class:`SemanticRejectionFilter` before evaluator execution."""

    accepted: bool
    similarity: float
    ast_jaccard: float
    tfidf_cosine: float
    nearest_neighbor_id: Optional[str]
    reason: str
    normalized_sha256: str


def _strip_docstring(body: List[ast.stmt]) -> List[ast.stmt]:
    if not body:
        return body
    first = body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        trimmed = body[1:]
        return trimmed if trimmed else [ast.Pass()]
    return body


class _ASTAlphaNormalizer(ast.NodeTransformer):
    """Canonicalize Python AST by stripping docstrings/annotations & alpha-renaming identifiers."""

    def __init__(self, extra_preserved: Optional[Set[str]] = None) -> None:
        self.preserved: Set[str] = set(_BUILTIN_NAMES)
        if extra_preserved:
            self.preserved |= extra_preserved
        self._alias_map: Dict[str, str] = {}
        self._fn_map: Dict[str, str] = {}
        self._cls_map: Dict[str, str] = {}
        self._var_map: Dict[str, str] = {}

    def _collect_imports(self, tree: ast.AST) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.preserved.add(root)
                    if alias.asname:
                        self._alias_map[alias.asname] = root
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    self.preserved.add(alias.name)
                    if alias.asname:
                        self._alias_map[alias.asname] = alias.name

    def _map_fn(self, name: str) -> str:
        if name in self.preserved:
            return name
        mapped = self._fn_map.get(name)
        if mapped is None:
            mapped = f"_fn{len(self._fn_map)}"
            self._fn_map[name] = mapped
        return mapped

    def _map_cls(self, name: str) -> str:
        if name in self.preserved:
            return name
        mapped = self._cls_map.get(name)
        if mapped is None:
            mapped = f"_cls{len(self._cls_map)}"
            self._cls_map[name] = mapped
        return mapped

    def _map_var(self, name: str) -> str:
        if name in self._alias_map:
            return self._alias_map[name]
        if name in self.preserved:
            return name
        if name in self._fn_map:
            return self._fn_map[name]
        if name in self._cls_map:
            return self._cls_map[name]
        mapped = self._var_map.get(name)
        if mapped is None:
            mapped = f"_v{len(self._var_map)}"
            self._var_map[name] = mapped
        return mapped

    def normalize(self, tree: ast.AST) -> ast.AST:
        self._collect_imports(tree)
        out = self.visit(tree)
        ast.fix_missing_locations(out)
        return out

    def visit_Module(self, node: ast.Module) -> ast.AST:
        node.body = _strip_docstring(list(node.body))
        if hasattr(node, "type_ignores"):
            node.type_ignores = []
        self.generic_visit(node)
        return node

    def visit_Import(self, node: ast.Import) -> ast.AST:
        for alias in node.names:
            alias.asname = None
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
        for alias in node.names:
            alias.asname = None
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = self._map_cls(node.name)
        node.body = _strip_docstring(list(node.body))
        self.generic_visit(node)
        return node

    def _visit_func_common(self, node: ast.AST) -> ast.AST:
        assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        node.name = self._map_fn(node.name)
        node.returns = None
        node.type_comment = None
        args = node.args
        all_args: List[ast.arg] = list(getattr(args, "posonlyargs", ())) + list(args.args) + list(args.kwonlyargs)
        if args.vararg is not None:
            all_args.append(args.vararg)
        if args.kwarg is not None:
            all_args.append(args.kwarg)
        for arg in all_args:
            arg.arg = self._map_var(arg.arg)
            arg.annotation = None
            arg.type_comment = None
        node.body = _strip_docstring(list(node.body))
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._visit_func_common(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._visit_func_common(node)

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        node.type_comment = None
        self.generic_visit(node)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        # Collapse `x: int = 1` into `x = 1` so type-hint-only diffs normalize identically
        target = self.visit(node.target)
        value = self.visit(node.value) if node.value is not None else None
        if value is not None:
            return ast.Assign(targets=[target], value=value)
        return ast.Pass()

    def visit_For(self, node: ast.For) -> ast.AST:
        node.type_comment = None
        self.generic_visit(node)
        return node

    def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AST:
        node.type_comment = None
        self.generic_visit(node)
        return node

    def visit_With(self, node: ast.With) -> ast.AST:
        node.type_comment = None
        self.generic_visit(node)
        return node

    def visit_AsyncWith(self, node: ast.AsyncWith) -> ast.AST:
        node.type_comment = None
        self.generic_visit(node)
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.name:
            node.name = self._map_var(node.name)
        self.generic_visit(node)
        return node

    def visit_Global(self, node: ast.Global) -> ast.AST:
        node.names = [self._map_var(n) for n in node.names]
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.AST:
        node.names = [self._map_var(n) for n in node.names]
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._map_var(node.id)
        return node


def _ast_node_label(node: ast.AST) -> str:
    cls_name = type(node).__name__
    if isinstance(node, ast.Name):
        return f"Name:{node.id}"
    if isinstance(node, ast.Attribute):
        return f"Attr:{node.attr}"
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return f"{cls_name}:{node.name}"
    if isinstance(node, ast.ClassDef):
        return f"ClassDef:{node.name}"
    if isinstance(node, ast.BinOp):
        return f"BinOp:{type(node.op).__name__}"
    if isinstance(node, ast.UnaryOp):
        return f"UnaryOp:{type(node.op).__name__}"
    if isinstance(node, ast.AugAssign):
        return f"AugAssign:{type(node.op).__name__}"
    if isinstance(node, ast.BoolOp):
        return f"BoolOp:{type(node.op).__name__}"
    if isinstance(node, ast.Compare):
        ops = ",".join(type(op).__name__ for op in node.ops)
        return f"Compare:{ops}"
    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, str):
            short = val if len(val) <= 24 else f"len={len(val)}"
            return f"Const:str:{short}"
        return f"Const:{type(val).__name__}:{val!r}"
    return cls_name


def _preorder_ast_tokens(node: ast.AST) -> List[str]:
    tokens: List[str] = []
    stack: List[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.Load, ast.Store, ast.Del, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)):
            continue
        tokens.append(_ast_node_label(cur))
        children = list(ast.iter_child_nodes(cur))
        for ch in reversed(children):
            stack.append(ch)
    return tokens


def _make_shingles(tokens: Sequence[str], n: int) -> Set[str]:
    if not tokens:
        return set()
    if len(tokens) < n:
        return {"|".join(tokens)}
    return {"|".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_hybrid_terms(norm_source: str, char_ngram: int = 3) -> collections.Counter:
    """Combine lexical 1..2-grams and whitespace-collapsed character n-grams."""
    terms: collections.Counter = collections.Counter()
    lex_tokens = [tok.lower() for tok in _TOKEN_RE.findall(norm_source)]
    for tok in lex_tokens:
        terms[f"t:{tok}"] += 1
    for i in range(len(lex_tokens) - 1):
        terms[f"b:{lex_tokens[i]} {lex_tokens[i + 1]}"] += 1

    collapsed = re.sub(r"\s+", " ", norm_source).strip()
    if collapsed:
        if len(collapsed) < char_ngram:
            terms[f"c:{collapsed}"] += 1
        else:
            for i in range(len(collapsed) - char_ngram + 1):
                terms[f"c:{collapsed[i : i + char_ngram]}"] += 1
    return terms


def normalize_python_source(source: str, *, ast_ngram: int = 3, char_ngram: int = 3) -> Tuple[str, Set[str], collections.Counter]:
    """Normalize single or multi-file Python source into canonical code, AST shingles, and n-gram counts."""
    if is_multifile_bundle(source):
        parts: List[str] = []
        for rel, content in sorted(unpack_multifile_bundle(source).items()):
            parts.append(f"# FILE {rel}\n{content}")
        combined = "\n".join(parts)
        return normalize_python_source(combined, ast_ngram=ast_ngram, char_ngram=char_ngram)

    try:
        tree = ast.parse(source or "")
        norm_tree = _ASTAlphaNormalizer().normalize(tree)
        norm_src = ast.unparse(norm_tree).strip()
        ast_tokens = _preorder_ast_tokens(norm_tree)
        shingles = _make_shingles(ast_tokens, ast_ngram)
    except SyntaxError:
        # Fallback for non-syntactic snippets: strip comments & collapse whitespace
        stripped_lines = [re.sub(r"#.*$", "", ln).strip() for ln in (source or "").splitlines()]
        norm_src = "\n".join(ln for ln in stripped_lines if ln)
        lex = [tok.lower() for tok in _TOKEN_RE.findall(norm_src)]
        shingles = _make_shingles(lex, ast_ngram)

    terms = _extract_hybrid_terms(norm_src, char_ngram=char_ngram)
    return norm_src, shingles, terms


@dataclass(frozen=True)
class _IndexedCandidate:
    candidate_id: str
    raw_sha256: str
    normalized_sha256: str
    ast_shingles: FrozenSet[str]
    term_counts: Dict[str, int]


class SemanticRejectionFilter:
    """Pre-filters syntactic clones and near-duplicate candidates before evaluator execution.

    Combines:
      1. AST alpha-renaming & docstring/comment stripping -> structural AST n-gram Jaccard.
      2. Smoothed TF-IDF cosine similarity over canonical lexical & character trigrams.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.90,
        ast_weight: float = 0.55,
        tfidf_weight: float = 0.45,
        ast_ngram: int = 3,
        char_ngram: int = 3,
        auto_register: bool = True,
    ) -> None:
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must be in [0.0, 1.0]")
        total_w = float(ast_weight) + float(tfidf_weight)
        if total_w <= 0.0:
            raise ValueError("ast_weight + tfidf_weight must be > 0")
        self.threshold = float(threshold)
        self.ast_weight = float(ast_weight) / total_w
        self.tfidf_weight = float(tfidf_weight) / total_w
        self.ast_ngram = max(1, int(ast_ngram))
        self.char_ngram = max(2, int(char_ngram))
        self.auto_register = bool(auto_register)

        self._lock = threading.RLock()
        self._archive: List[_IndexedCandidate] = []
        self._df: Dict[str, int] = collections.Counter()
        self._seq = 0
        self._total_checked = 0
        self._accepted_count = 0
        self._rejected_count = 0
        self._rejection_reasons: Dict[str, int] = collections.Counter()

    @staticmethod
    def _sha256(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _jaccard(self, a: FrozenSet[str], b: FrozenSet[str]) -> float:
        if not a and not b:
            return 1.0
        union = a | b
        return len(a & b) / len(union) if union else 0.0

    def _tfidf_cosine(self, a: Dict[str, int], b: Dict[str, int]) -> float:
        if not a or not b:
            return 0.0
        n_docs = max(1, len(self._archive))
        va: Dict[str, float] = {}
        vb: Dict[str, float] = {}
        na = 0.0
        nb = 0.0
        for term, cnt in a.items():
            idf = math.log((1.0 + n_docs) / (1.0 + self._df.get(term, 0))) + 1.0
            val = (1.0 + math.log(cnt)) * idf
            va[term] = val
            na += val * val
        for term, cnt in b.items():
            idf = math.log((1.0 + n_docs) / (1.0 + self._df.get(term, 0))) + 1.0
            val = (1.0 + math.log(cnt)) * idf
            vb[term] = val
            nb += val * val
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        dot = sum(val * vb.get(term, 0.0) for term, val in va.items())
        return min(1.0, max(0.0, dot / (math.sqrt(na) * math.sqrt(nb))))

    def _build_entry(self, candidate_id: str, code: str) -> _IndexedCandidate:
        raw_sha = self._sha256((code or "").strip())
        norm_src, shingles, terms = normalize_python_source(
            code,
            ast_ngram=self.ast_ngram,
            char_ngram=self.char_ngram,
        )
        norm_sha = self._sha256(norm_src)
        return _IndexedCandidate(
            candidate_id=candidate_id,
            raw_sha256=raw_sha,
            normalized_sha256=norm_sha,
            ast_shingles=frozenset(shingles),
            term_counts=dict(terms),
        )

    def _add_entry(self, entry: _IndexedCandidate) -> None:
        self._archive.append(entry)
        for term in entry.term_counts:
            self._df[term] += 1

    def register(self, candidate_id: str, code: str) -> str:
        """Manually register a candidate into the semantic archive; returns normalized SHA-256."""
        with self._lock:
            entry = self._build_entry(candidate_id, code)
            self._add_entry(entry)
            return entry.normalized_sha256

    def should_accept(
        self,
        code: str,
        *,
        candidate_id: Optional[str] = None,
        register: Optional[bool] = None,
    ) -> FilterDecision:
        """Check whether ``code`` is semantically novel enough to merit evaluator execution."""
        with self._lock:
            self._total_checked += 1
            self._seq += 1
            cid = candidate_id or f"cand_{self._seq:04d}"
            probe = self._build_entry(cid, code)
            do_register = self.auto_register if register is None else bool(register)

            if not self._archive:
                if do_register:
                    self._add_entry(probe)
                self._accepted_count += 1
                return FilterDecision(
                    accepted=True,
                    similarity=0.0,
                    ast_jaccard=0.0,
                    tfidf_cosine=0.0,
                    nearest_neighbor_id=None,
                    reason="accepted",
                    normalized_sha256=probe.normalized_sha256,
                )

            best_sim = -1.0
            best_ast = 0.0
            best_tfidf = 0.0
            nearest_id: Optional[str] = None
            exact_raw_hit: Optional[_IndexedCandidate] = None
            alpha_clone_hit: Optional[_IndexedCandidate] = None

            for ref in self._archive:
                if ref.raw_sha256 == probe.raw_sha256:
                    exact_raw_hit = ref
                    break
                if ref.normalized_sha256 == probe.normalized_sha256:
                    alpha_clone_hit = ref
                    break
                ast_sim = self._jaccard(probe.ast_shingles, ref.ast_shingles)
                tfidf_sim = self._tfidf_cosine(probe.term_counts, ref.term_counts)
                hybrid = self.ast_weight * ast_sim + self.tfidf_weight * tfidf_sim
                if hybrid > best_sim:
                    best_sim = hybrid
                    best_ast = ast_sim
                    best_tfidf = tfidf_sim
                    nearest_id = ref.candidate_id

            if exact_raw_hit is not None:
                self._rejected_count += 1
                self._rejection_reasons["exact_duplicate"] += 1
                return FilterDecision(
                    accepted=False,
                    similarity=1.0,
                    ast_jaccard=1.0,
                    tfidf_cosine=1.0,
                    nearest_neighbor_id=exact_raw_hit.candidate_id,
                    reason="exact_duplicate",
                    normalized_sha256=probe.normalized_sha256,
                )

            if alpha_clone_hit is not None:
                self._rejected_count += 1
                self._rejection_reasons["ast_alpha_clone"] += 1
                return FilterDecision(
                    accepted=False,
                    similarity=1.0,
                    ast_jaccard=1.0,
                    tfidf_cosine=1.0,
                    nearest_neighbor_id=alpha_clone_hit.candidate_id,
                    reason="ast_alpha_clone",
                    normalized_sha256=probe.normalized_sha256,
                )

            if best_sim >= self.threshold:
                reason = "ast_alpha_clone" if best_ast >= 0.98 else "semantic_near_duplicate"
                self._rejected_count += 1
                self._rejection_reasons[reason] += 1
                return FilterDecision(
                    accepted=False,
                    similarity=round(best_sim, 6),
                    ast_jaccard=round(best_ast, 6),
                    tfidf_cosine=round(best_tfidf, 6),
                    nearest_neighbor_id=nearest_id,
                    reason=reason,
                    normalized_sha256=probe.normalized_sha256,
                )

            if do_register:
                self._add_entry(probe)
            self._accepted_count += 1
            return FilterDecision(
                accepted=True,
                similarity=round(max(0.0, best_sim), 6),
                ast_jaccard=round(best_ast, 6),
                tfidf_cosine=round(best_tfidf, 6),
                nearest_neighbor_id=nearest_id,
                reason="accepted",
                normalized_sha256=probe.normalized_sha256,
            )

    def stats(self) -> Dict[str, object]:
        with self._lock:
            acc_rate = (self._accepted_count / self._total_checked) if self._total_checked > 0 else 1.0
            return {
                "threshold": self.threshold,
                "total_checked": self._total_checked,
                "accepted_count": self._accepted_count,
                "rejected_count": self._rejected_count,
                "acceptance_rate": round(acc_rate, 6),
                "archived_count": len(self._archive),
                "rejection_reasons": dict(self._rejection_reasons),
            }
