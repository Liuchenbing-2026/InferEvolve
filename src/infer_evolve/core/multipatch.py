# SPDX-License-Identifier: Apache-2.0
"""Atomic multi-file SEARCH/REPLACE patcher for cross-module inference-engine evolution."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from infer_evolve.core.patcher import apply_llm_patch, unified_diff

_FILE_SECTION_RE = re.compile(
    r"^===\s*FILE\s*:\s*([^\s=][^=\n]*?)\s*===\s*$",
    re.MULTILINE | re.IGNORECASE,
)


@dataclass(frozen=True)
class MultiFilePatchResult:
    ok: bool
    updated_files: Dict[str, str]
    combined_diff: str
    changed_paths: Tuple[str, ...]
    error: str = ""


def _validate_relpath(rel_path: str, allowed_paths: Optional[Sequence[str]] = None) -> str:
    cleaned = rel_path.strip().replace("\\", "/")
    norm = os.path.normpath(cleaned).replace("\\", "/")
    if not cleaned or os.path.isabs(cleaned) or norm in (".", "..") or norm.startswith("../"):
        raise ValueError(f"disallowed relative path in multi-file patch: {rel_path!r}")
    if allowed_paths is not None:
        allowed_norm = {os.path.normpath(p.strip().replace("\\", "/")).replace("\\", "/") for p in allowed_paths}
        if norm not in allowed_norm:
            raise ValueError(f"path {norm!r} is outside declared target files {sorted(allowed_norm)}")
    return norm


def parse_multifile_sections(llm_response: str) -> List[Tuple[str, str]]:
    """Split an LLM response containing ``=== FILE: path/to/file.py ===`` headers."""
    text = llm_response or ""
    matches = list(_FILE_SECTION_RE.finditer(text))
    if not matches:
        return []
    sections: List[Tuple[str, str]] = []
    for idx, match in enumerate(matches):
        path = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections.append((path, text[start:end].strip()))
    return sections


def is_multifile_bundle(text: str) -> bool:
    return bool(text and _FILE_SECTION_RE.search(text))


def pack_multifile_bundle(files: Dict[str, str]) -> str:
    """Serialize a mapping of ``relpath -> content`` into canonical ``=== FILE: ... ===`` form."""
    parts: List[str] = []
    for path in sorted(files):
        body = files[path]
        if not body.endswith("\n"):
            body += "\n"
        parts.append(f"=== FILE: {path} ===\n{body}")
    return "\n".join(parts)


def unpack_multifile_bundle(blob: str) -> Dict[str, str]:
    """Parse a canonical ``=== FILE: ... ===`` bundle back into ``{relpath: content}``."""
    out: Dict[str, str] = {}
    for path, body in parse_multifile_sections(blob):
        out[path] = body + ("\n" if body and not body.endswith("\n") else "")
    return out


def multifile_unified_diff(before: Dict[str, str], after: Dict[str, str]) -> str:
    diffs: List[str] = []
    for path in sorted(set(before) | set(after)):
        b = before.get(path, "")
        a = after.get(path, "")
        if b != a:
            diffs.append(unified_diff(b, a, filename=path))
    return "".join(diffs)


def apply_multifile_patch(
    base_files: Dict[str, str],
    llm_response: str,
    *,
    allowed_paths: Optional[Sequence[str]] = None,
) -> MultiFilePatchResult:
    """Atomically apply a multi-file patch across ``base_files``.

    All hunks across all referenced files must succeed; if any file fails path
    validation or SEARCH matching, zero files are modified and ``ok=False`` is returned.
    """
    sections = parse_multifile_sections(llm_response)
    if not sections:
        # Single-file convenience fallback when only one file is managed
        if len(base_files) == 1:
            only_path = next(iter(base_files))
            new_code, diff_txt, err = apply_llm_patch(base_files[only_path], llm_response)
            if new_code is None:
                return MultiFilePatchResult(False, {}, "", (), err)
            return MultiFilePatchResult(
                True,
                {only_path: new_code},
                unified_diff(base_files[only_path], new_code, filename=only_path),
                (only_path,),
            )
        return MultiFilePatchResult(
            False,
            {},
            "",
            (),
            "multi-file response must declare `=== FILE: <relpath> ===` sections",
        )

    staged: Dict[str, str] = dict(base_files)
    changed: List[str] = []
    diffs: List[str] = []

    for raw_path, body in sections:
        try:
            norm = _validate_relpath(raw_path, allowed_paths=allowed_paths or list(base_files.keys()))
        except ValueError as exc:
            return MultiFilePatchResult(False, {}, "", (), str(exc))
        if norm not in staged:
            return MultiFilePatchResult(False, {}, "", (), f"target file {norm!r} not in base_files")
        new_code, _diff, err = apply_llm_patch(staged[norm], body)
        if new_code is None:
            return MultiFilePatchResult(False, {}, "", (), f"{norm}: {err}")
        if new_code != staged[norm]:
            diffs.append(unified_diff(staged[norm], new_code, filename=norm))
            staged[norm] = new_code
            if norm not in changed:
                changed.append(norm)

    if not changed:
        return MultiFilePatchResult(False, {}, "", (), "multi-file patch produced no changes")

    return MultiFilePatchResult(
        ok=True,
        updated_files=staged,
        combined_diff="".join(diffs),
        changed_paths=tuple(changed),
    )
