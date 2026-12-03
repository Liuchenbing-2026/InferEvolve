# SPDX-License-Identifier: Apache-2.0
"""Surgical SEARCH/REPLACE diff patching and fenced code extraction."""

from __future__ import annotations

import difflib
import re
from typing import List, Optional, Tuple

_SEARCH_REPLACE_RE = re.compile(
    r"<<<<<<<\s*SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>>\s*REPLACE",
    re.DOTALL,
)
_FENCED_PY_RE = re.compile(r"```(?:python|py)?\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_RATIONALE_RE = re.compile(r"(?:RATIONALE|SUMMARY|HYPOTHESIS)\s*:\s*(.+)", re.IGNORECASE)


def extract_rationale(response: str) -> str:
    match = _RATIONALE_RE.search(response or "")
    if match:
        return match.group(1).strip()[:280]
    first_nonempty = next(
        (ln.strip() for ln in (response or "").splitlines() if ln.strip() and not ln.strip().startswith("```")),
        "",
    )
    return first_nonempty[:240] or "evolutionary mutation"


def unified_diff(before: str, after: str, filename: str = "candidate.py") -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            n=2,
        )
    )


def apply_llm_patch(base_code: str, llm_response: str) -> Tuple[Optional[str], str, str]:
    """Apply either SEARCH/REPLACE hunks or a full fenced Python block.

    Returns ``(new_code_or_none, unified_diff_text, error_message)``.
    """
    blocks: List[Tuple[str, str]] = _SEARCH_REPLACE_RE.findall(llm_response or "")
    if blocks:
        updated = base_code
        for idx, (search_block, replace_block) in enumerate(blocks, start=1):
            if search_block not in updated:
                return None, "", f"SEARCH hunk #{idx} not found verbatim in parent source"
            updated = updated.replace(search_block, replace_block, 1)
        if updated == base_code:
            return None, "", "patch produced no changes"
        return updated, unified_diff(base_code, updated), ""

    fenced = _FENCED_PY_RE.findall(llm_response or "")
    if fenced:
        candidate_code = max(fenced, key=len).strip() + "\n"
        if candidate_code.strip() == base_code.strip():
            return None, "", "full-code replacement identical to parent"
        return candidate_code, unified_diff(base_code, candidate_code), ""

    return None, "", "response contained neither SEARCH/REPLACE blocks nor fenced Python code"
