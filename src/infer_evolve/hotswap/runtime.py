# SPDX-License-Identifier: Apache-2.0
"""Transactional zero-restart hot-swap runtime with stale-graph epoch protection.

Addresses the core bottleneck of evolving live LLM inference engines (vLLM-Ascend / vLLM / SGLang):
avoiding multi-minute weight reloads on every policy/kernel mutation while guaranteeing:
  1. Atomic commit or instant zero-restart rollback on invariant/accuracy failure;
  2. Monotonic code-epoch tracking so stale captured ACLGraph / CUDA Graph handles
     can never be silently replayed after a live mutation;
  3. Selective bucket recapture (recapturing only hot batch-size buckets while routing
     cold buckets to eager fallback).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from infer_evolve.core.types import sha256_text
from infer_evolve.guards.ast_guard import InferenceASTGuard


class StaleGraphError(RuntimeError):
    """Raised when a captured graph bucket is replayed after code_epoch advanced."""


@dataclass(frozen=True)
class HotSwapSnapshot:
    epoch: int
    symbol: str
    code_sha256: str
    fn: Callable[..., Any]
    captured_buckets: Tuple[int, ...]
    graph_epochs: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class HotSwapReceipt:
    committed: bool
    rolled_back: bool
    epoch: int
    symbol: str
    code_sha256: str
    recaptured_buckets: Tuple[int, ...] = ()
    eager_buckets: Tuple[int, ...] = ()
    swap_latency_ms: float = 0.0
    error: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


class GraphEpochGuard:
    """Tracks captured graph buckets (ACLGraph / CUDA Graph) against live code epochs.

    Replaying a graph bucket whose stamped epoch differs from ``code_epoch`` raises
    :class:`StaleGraphError`, preventing silent numeric corruption after hot-swaps.
    """

    def __init__(self, initial_buckets: Iterable[int] = ()) -> None:
        self._code_epoch: int = 0
        self._bucket_epochs: Dict[int, int] = {int(b): 0 for b in initial_buckets}

    @property
    def code_epoch(self) -> int:
        return self._code_epoch

    @property
    def captured_buckets(self) -> Tuple[int, ...]:
        return tuple(sorted(self._bucket_epochs))

    def advance_epoch(self) -> int:
        self._code_epoch += 1
        return self._code_epoch

    def stamp_bucket(self, bucket: int, *, epoch: Optional[int] = None) -> None:
        self._bucket_epochs[int(bucket)] = self._code_epoch if epoch is None else int(epoch)

    def drop_bucket(self, bucket: int) -> None:
        self._bucket_epochs.pop(int(bucket), None)

    def is_fresh(self, bucket: int) -> bool:
        return self._bucket_epochs.get(int(bucket)) == self._code_epoch

    def verify_replay(self, bucket: int) -> str:
        """Return ``'graph'`` if fresh, ``'eager'`` if omitted, or raise :class:`StaleGraphError`."""
        b = int(bucket)
        if b not in self._bucket_epochs:
            return "eager"
        stamped = self._bucket_epochs[b]
        if stamped != self._code_epoch:
            raise StaleGraphError(
                f"stale graph replay blocked for bucket={b}: stamped_epoch={stamped} != live_epoch={self._code_epoch}"
            )
        return "graph"

    def snapshot(self) -> Tuple[int, Tuple[Tuple[int, int], ...]]:
        return (self._code_epoch, tuple(sorted(self._bucket_epochs.items())))

    def restore(self, snap: Tuple[int, Tuple[Tuple[int, int], ...]]) -> None:
        epoch, pairs = snap
        self._code_epoch = int(epoch)
        self._bucket_epochs = {int(k): int(v) for k, v in pairs}


class LiveHotSwapRuntime:
    """In-process transactional hot-swap container for evolving inference-engine callables.

    Instead of restarting a 70B-parameter serving worker for each candidate patch,
    ``apply_transaction`` compiles and AST-audits the patch, advances the graph epoch,
    selectively recaptures requested buckets, runs the caller's verification callback,
    and either commits atomically or rolls back to the exact prior callable and graph state.
    """

    def __init__(
        self,
        symbol: str,
        initial_code: str,
        *,
        initial_buckets: Iterable[int] = (1, 2, 4, 8, 16, 32),
        guard_profile: str = "vllm_ascend",
    ) -> None:
        self.symbol = symbol
        self.guard = InferenceASTGuard(profile=guard_profile)
        self.graph_guard = GraphEpochGuard(initial_buckets=initial_buckets)
        self._all_buckets: Set[int] = {int(b) for b in initial_buckets}
        self._code = initial_code
        self._code_sha = sha256_text(initial_code)
        self._fn = self._compile_symbol(initial_code)
        self._history: List[HotSwapReceipt] = []

    @property
    def epoch(self) -> int:
        return self.graph_guard.code_epoch

    @property
    def current_fn(self) -> Callable[..., Any]:
        return self._fn

    @property
    def history(self) -> List[HotSwapReceipt]:
        return list(self._history)

    def _compile_symbol(self, code: str) -> Callable[..., Any]:
        report = self.guard.check_candidate(code)
        if not report.passed:
            raise ValueError(f"AST guard rejected hot-swap candidate: {report.summary()}")
        namespace: Dict[str, Any] = {}
        exec(compile(code, f"<hotswap:{self.symbol}>", "exec"), namespace)
        fn = namespace.get(self.symbol)
        if not callable(fn):
            raise ValueError(f"hot-swap source did not define callable {self.symbol!r}")
        return fn

    def snapshot(self) -> HotSwapSnapshot:
        epoch, graph_pairs = self.graph_guard.snapshot()
        return HotSwapSnapshot(
            epoch=epoch,
            symbol=self.symbol,
            code_sha256=self._code_sha,
            fn=self._fn,
            captured_buckets=self.graph_guard.captured_buckets,
            graph_epochs=graph_pairs,
        )

    def restore(self, snap: HotSwapSnapshot) -> None:
        self._fn = snap.fn
        self._code_sha = snap.code_sha256
        self.graph_guard.restore((snap.epoch, snap.graph_epochs))

    def apply_transaction(
        self,
        candidate_code: str,
        *,
        recapture_buckets: Optional[Iterable[int]] = None,
        verify_fn: Optional[Callable[[Callable[..., Any], GraphEpochGuard], Tuple[bool, str]]] = None,
    ) -> HotSwapReceipt:
        """Atomically hot-swap ``symbol`` with selective graph recapture and rollback on failure."""
        t0 = time.perf_counter()
        snap = self.snapshot()
        cand_sha = sha256_text(candidate_code)

        try:
            new_fn = self._compile_symbol(candidate_code)
        except Exception as exc:
            receipt = HotSwapReceipt(
                committed=False,
                rolled_back=False,
                epoch=self.epoch,
                symbol=self.symbol,
                code_sha256=cand_sha,
                swap_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                error=str(exc),
            )
            self._history.append(receipt)
            return receipt

        new_epoch = self.graph_guard.advance_epoch()
        selected = (
            set(int(b) for b in recapture_buckets)
            if recapture_buckets is not None
            else set(self._all_buckets)
        )
        # Drop omitted buckets to eager mode and re-stamp selected buckets at new_epoch
        for bucket in list(self._all_buckets | set(self.graph_guard.captured_buckets)):
            if bucket in selected:
                self.graph_guard.stamp_bucket(bucket, epoch=new_epoch)
            else:
                self.graph_guard.drop_bucket(bucket)

        self._fn = new_fn
        self._code = candidate_code
        self._code_sha = cand_sha

        ok = True
        err = ""
        if verify_fn is not None:
            try:
                ok, err = verify_fn(self._fn, self.graph_guard)
            except Exception as exc:
                ok = False
                err = f"{type(exc).__name__}: {exc}"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if not ok:
            self.restore(snap)
            receipt = HotSwapReceipt(
                committed=False,
                rolled_back=True,
                epoch=self.epoch,
                symbol=self.symbol,
                code_sha256=cand_sha,
                swap_latency_ms=elapsed_ms,
                error=err or "verification callback rejected hot-swap",
            )
            self._history.append(receipt)
            return receipt

        eager = tuple(sorted(self._all_buckets - selected))
        receipt = HotSwapReceipt(
            committed=True,
            rolled_back=False,
            epoch=new_epoch,
            symbol=self.symbol,
            code_sha256=cand_sha,
            recaptured_buckets=tuple(sorted(selected)),
            eager_buckets=eager,
            swap_latency_ms=elapsed_ms,
        )
        self._history.append(receipt)
        return receipt
