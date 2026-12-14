"""Repository-anchored paths, POSIX-safe target paths, and isolated workspace management."""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from lib.models import ExecutionTarget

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


def join_target_path(base: str, *parts: str, execution: ExecutionTarget | None = None) -> str:
    """Join path segments using POSIX separators for remote/docker targets, native locally."""
    if execution is not None and execution.is_remote:
        p = PurePosixPath(base.replace("\\", "/"))
        for part in parts:
            p = p / part.replace("\\", "/")
        return str(p)
    p_local = Path(base)
    for part in parts:
        p_local = p_local / part
    return str(p_local)


def map_to_container_path(host_path: str, execution: ExecutionTarget) -> str:
    """Translate a host path into its mounted container path when configured."""
    norm_path = host_path.replace("\\", "/")
    if not execution.uses_docker:
        return norm_path
    host_prefix = execution.docker_mount_host.replace("\\", "/").rstrip("/")
    cont_prefix = execution.docker_mount_container.replace("\\", "/").rstrip("/")
    if not host_prefix or not cont_prefix:
        return norm_path
    if norm_path == host_prefix:
        return cont_prefix
    if norm_path.startswith(host_prefix + "/"):
        return cont_prefix + norm_path[len(host_prefix) :]
    return norm_path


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


def ensure_target_dir(
    target_dir: str,
    execution: ExecutionTarget | None = None,
    *,
    dry_run: bool = False,
) -> str:
    """Ensure a local or remote directory exists."""
    if execution is not None and execution.is_remote and not dry_run:
        if not execution.ssh_host:
            raise ValueError("execution.ssh_host must be set for ssh / ssh_docker modes")
        remote_cmd = f"mkdir -p {shlex.quote(target_dir)}"
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", execution.ssh_host, remote_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to create remote dir {target_dir} on {execution.ssh_host}: {proc.stderr}"
            )
        return target_dir

    Path(target_dir).mkdir(parents=True, exist_ok=True)
    return target_dir


def create_isolated_workspace(
    source_dir: Path | str,
    dest_dir: Path | str,
    execution: ExecutionTarget | None = None,
    *,
    dry_run: bool = False,
) -> Path:
    """Create a clean isolated copy of ``source_dir`` at ``dest_dir``.

    Supports both local workspaces (using ``git worktree`` when available or
    ``shutil.copytree``) and remote SSH workspaces (copying directly on ``ssh_host``).
    """
    if execution is not None and execution.is_remote and not dry_run:
        if not execution.ssh_host:
            raise ValueError("execution.ssh_host must be set for ssh / ssh_docker modes")
        src_s = str(source_dir).replace("\\", "/")
        dst_s = str(dest_dir).replace("\\", "/")
        parent_s = str(PurePosixPath(dst_s).parent)
        remote_cmd = (
            f"mkdir -p {shlex.quote(parent_s)} && "
            f"rm -rf {shlex.quote(dst_s)} && "
            f"mkdir -p {shlex.quote(dst_s)} && "
            f"(if [ -d {shlex.quote(src_s)} ]; then cp -a {shlex.quote(src_s)}/. {shlex.quote(dst_s)}/; fi)"
        )
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", execution.ssh_host, remote_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to isolate remote workspace {src_s} -> {dst_s} "
                f"on {execution.ssh_host}: {proc.stderr}"
            )
        return Path(dst_s)

    src = Path(source_dir)
    dst = Path(dest_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)

    git_dir = src / ".git"
    if git_dir.exists():
        proc = subprocess.run(
            ["git", "-C", str(src), "worktree", "add", "--detach", str(dst)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and dst.exists():
            return dst

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        skip = {".git", "__pycache__", ".pytest_cache", "build", "wf-out"}
        return {n for n in names if n in skip}

    if src.exists():
        shutil.copytree(src, dst, ignore=_ignore)
    else:
        dst.mkdir(parents=True, exist_ok=True)
    return dst
