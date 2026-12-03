# SPDX-License-Identifier: Apache-2.0
"""Self-Improvement Memory (SIM) ledger for continual, regression-aware evolution."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from infer_evolve.core.types import MemoryEntry


def _atomic_append_line(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(payload + "\n")
        handle.flush()


class SIMLedger:
    """Persistent ledger storing edit rationales, score deltas, and failure traces.

    Prevents cyclic regressions across generations by exposing both top positive
    lessons and recent failure anti-patterns to the mutator prompt builder.
    """

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = Path(path) if path else None
        self._entries: List[MemoryEntry] = []
        if self.path and self.path.is_file():
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        with open(self.path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    self._entries.append(MemoryEntry(**raw))
                except (json.JSONDecodeError, TypeError):
                    continue

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> List[MemoryEntry]:
        return list(self._entries)

    def record(self, entry: MemoryEntry) -> None:
        self._entries.append(entry)
        if self.path is not None:
            _atomic_append_line(self.path, json.dumps(asdict(entry), ensure_ascii=False))

    def top_improvements(self, k: int = 4) -> List[MemoryEntry]:
        positives = [e for e in self._entries if e.passed and e.delta_score > 0]
        positives.sort(key=lambda e: (-e.delta_score, -e.score))
        return positives[:k]

    def recent_failures(self, k: int = 4) -> List[MemoryEntry]:
        failures = [e for e in self._entries if not e.passed or e.delta_score < 0]
        return failures[-k:]

    def format_reflection_context(self, max_pos: int = 3, max_fail: int = 3) -> str:
        lines: List[str] = []
        wins = self.top_improvements(max_pos)
        if wins:
            lines.append("Proven improvements from earlier generations:")
            for w in wins:
                lines.append(
                    f"  + [{w.mutator_arm}] score {w.parent_score:.4f} -> {w.score:.4f} "
                    f"(heldout={w.heldout_score:.4f}): {w.rationale[:180]}"
                )
        fails = self.recent_failures(max_fail)
        if fails:
            lines.append("Recent failures / regressions to avoid repeating:")
            for f in fails:
                err = (f.error or "score regression").replace("\n", " ")[:140]
                lines.append(
                    f"  - [{f.mutator_arm}] delta={f.delta_score:+.4f}: {f.rationale[:120]} | cause: {err}"
                )
        return "\n".join(lines)

    def save_snapshot(self, out_path: str) -> None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".sim_", suffix=".tmp", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                for entry in self._entries:
                    handle.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, dest)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def stats(self) -> Dict[str, float]:
        if not self._entries:
            return {"total": 0, "passed": 0, "improved": 0, "best_score": 0.0}
        passed = sum(1 for e in self._entries if e.passed)
        improved = sum(1 for e in self._entries if e.passed and e.delta_score > 0)
        best = max((e.score for e in self._entries if e.passed), default=0.0)
        return {
            "total": len(self._entries),
            "passed": passed,
            "improved": improved,
            "best_score": round(best, 6),
        }
