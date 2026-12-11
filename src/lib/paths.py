"""Repository-anchored paths, slug helpers, and isolated workspace management."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

# src/lib/paths.py -> parents[2] is repository root
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
SKILLS_ROOT = REPO_ROOT / ".wf" / "skills"
LOCKS_ROOT = REPO_ROOT / ".locks"
WORKTREES_ROOT = REPO_ROOT / "worktrees"
RAG_INDEX_ROOT = REPO_ROOT / ".rag_index"


def slugify(text: str, max_len: int = 48) -> str:
    """Convert arbitrary text into a clean lowercase filesystem-safe slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    if not cleaned:
        cleaned = "item"
    return cleaned[:max_len].rstrip("-") or "item"


def resolve_repo_path(path_str: str) -> Path:
    """Resolve a relative path against ``REPO_ROOT`` rather than cwd."""
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def operator_report_dir(reports_root: str, model_name: str, operator_name: str) -> Path:
    """Return ``reports/<model>-<operator>/``."""
    base = resolve_repo_path(reports_root)
    return base / f"{slugify(model_name, 40)}-{slugify(operator_name, 40)}"


def chunk_report_dir(op_report_dir: Path, chunk_index: int, chunk_name: str) -> Path:
    """Return ``<op_report_dir>/01-<chunk-slug>/``."""
    return op_report_dir / f"{chunk_index:02d}-{slugify(chunk_name, 40)}"


def hypothesis_report_path(chunk_dir: Path, hyp_index: int, hyp_name: str) -> Path:
    """Return ``<chunk_dir>/01-<hypothesis-slug>.md``."""
    return chunk_dir / f"{hyp_index:02d}-{slugify(hyp_name, 48)}.md"


def create_isolated_workspace(source_dir: Path, dest_dir: Path) -> Path:
    """Create a clean isolated copy of ``source_dir`` at ``dest_dir``.

    Uses ``git worktree`` when ``source_dir`` is a clean git repository root;
    otherwise falls back to a deterministic directory copy excluding build caches.
    """
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if dest_dir.exists():
        shutil.rmtree(dest_dir, ignore_errors=True)

    git_dir = source_dir / ".git"
    if git_dir.exists():
        proc = subprocess.run(
            ["git", "-C", str(source_dir), "worktree", "add", "--detach", str(dest_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and dest_dir.exists():
            return dest_dir

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        skip = {".git", "__pycache__", ".pytest_cache", "build", "wf-out"}
        return {n for n in names if n in skip}

    if source_dir.exists():
        shutil.copytree(source_dir, dest_dir, ignore=_ignore)
    else:
        dest_dir.mkdir(parents=True, exist_ok=True)
    return dest_dir
