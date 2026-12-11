"""Resilient parsers for small-LLM outputs (JSON blocks and fenced code)."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)


def strip_code_fences(text: str) -> str:
    """Return the first fenced block body if present, otherwise trimmed text."""
    stripped = text.strip()
    match = _FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def extract_json_object(text: str, default: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract a JSON object from a small-model reply, tolerating prose wrappers."""
    candidates: list[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
    for match in _FENCE_RE.finditer(stripped):
        candidates.append(match.group(1).strip())

    # Fallback: span from first '{' to last '}'
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    if default is not None:
        return dict(default)
    raise ValueError(f"Could not extract a JSON object from agent reply: {stripped[:200]!r}")


def extract_json_list(text: str, default: list[Any] | None = None) -> list[Any]:
    """Extract a JSON list (or list under a top-level key) from an agent reply."""
    stripped = text.strip()
    candidates = [stripped] + [m.group(1).strip() for m in _FENCE_RE.finditer(stripped)]
    first_br = stripped.find("[")
    last_br = stripped.rfind("]")
    if first_br != -1 and last_br > first_br:
        candidates.append(stripped[first_br : last_br + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                for key in ("chunks", "hypotheses", "items", "results"):
                    val = parsed.get(key)
                    if isinstance(val, list):
                        return val
        except json.JSONDecodeError:
            continue

    if default is not None:
        return list(default)
    raise ValueError(f"Could not extract a JSON list from agent reply: {stripped[:200]!r}")


def truncate_for_small_model(text: str, max_chars: int = 3500) -> str:
    """Keep diagnostics concise so small models never blow their context window."""
    if len(text) <= max_chars:
        return text
    head = max_chars // 3
    tail = max_chars - head - 40
    return f"{text[:head]}\n... [truncated {len(text) - max_chars} chars] ...\n{text[-tail:]}"
