"""Runtime configuration loaded from environment variables.

Nothing a wfpy run needs may live only in ``__main__``; reading config here
ensures both ``wfpy run src/<flow>.py`` and ``python src/<flow>.py`` see the
exact same settings.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from lib.paths import REPO_ROOT, SKILLS_ROOT

logger = logging.getLogger("ascend_opt")

_BANNER_PRINTED = False


def ensure_skills_root() -> None:
    """Append the repository's ``.wf/skills`` directory to ``WF_SKILLS_ROOT``.

    Follows wfpy's skill resolution rule: append rather than ``setdefault`` so
    an externally configured ``WF_SKILLS_ROOT`` keeps its runtime root while
    project skills remain discoverable.
    """
    skills_str = str(SKILLS_ROOT)
    existing = os.environ.get("WF_SKILLS_ROOT", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if skills_str not in parts:
        parts.append(skills_str)
        os.environ["WF_SKILLS_ROOT"] = os.pathsep.join(parts)


@dataclass(frozen=True)
class RuntimeConfig:
    """Global execution parameters resolved from environment variables."""

    config_path: Path
    transport: str
    connector: str
    model: str
    npu_devices: tuple[str, ...]
    max_workers: int
    dry_run_npu: bool
    own_max_retries: int
    opt_max_retries: int
    ub_relief_max_retries: int
    dummy_min_speedup: float
    opt_min_speedup: float
    out_dir: Path
    agent_timeout_ms: int


def load_runtime_config() -> RuntimeConfig:
    """Read and validate runtime configuration from the environment."""
    ensure_skills_root()

    cfg_env = os.environ.get(
        "ASCEND_OPT_CONFIG",
        str(REPO_ROOT / "configs" / "example_glm53_lightning_indexer.json"),
    )
    cfg_path = Path(cfg_env)
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path).resolve()

    out_env = os.environ.get("ASCEND_OPT_OUT_DIR", str(REPO_ROOT / "wf-out"))
    out_dir = Path(out_env)
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()

    devices_raw = os.environ.get("ASCEND_OPT_NPU_DEVICES", "0")
    devices = tuple(d.strip() for d in devices_raw.split(",") if d.strip()) or ("0",)

    return RuntimeConfig(
        config_path=cfg_path,
        transport=os.environ.get("ASCEND_OPT_TRANSPORT", "acp").strip(),
        connector=os.environ.get("ASCEND_OPT_CONNECTOR", "opencode").strip(),
        model=os.environ.get("ASCEND_OPT_MODEL", "deepseek-v4.1-flash").strip(),
        npu_devices=devices,
        max_workers=max(1, int(os.environ.get("ASCEND_OPT_MAX_WORKERS", "4"))),
        dry_run_npu=os.environ.get("ASCEND_OPT_DRY_RUN_NPU", "0").strip()
        in {"1", "true", "TRUE", "yes"},
        own_max_retries=max(1, int(os.environ.get("ASCEND_OPT_OWN_RETRIES", "4"))),
        opt_max_retries=max(1, int(os.environ.get("ASCEND_OPT_OPT_RETRIES", "4"))),
        ub_relief_max_retries=max(0, int(os.environ.get("ASCEND_OPT_UB_RELIEF_RETRIES", "2"))),
        dummy_min_speedup=float(os.environ.get("ASCEND_OPT_DUMMY_MIN_SPEEDUP", "1.03")),
        opt_min_speedup=float(os.environ.get("ASCEND_OPT_OPT_MIN_SPEEDUP", "1.01")),
        out_dir=out_dir,
        agent_timeout_ms=int(os.environ.get("ASCEND_OPT_AGENT_TIMEOUT_MS", "600000")),
    )


def log_runtime_banner(cfg: RuntimeConfig | None = None) -> RuntimeConfig:
    """Print transport, connector, model, and NPU mode once per process."""
    global _BANNER_PRINTED
    resolved = cfg or load_runtime_config()
    if not _BANNER_PRINTED:
        _BANNER_PRINTED = True
        logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
        logging.getLogger("wfpy").setLevel(logging.INFO)
        logger.info(
            "ascend-op-opt-flow | transport=%s connector=%s model=%s npus=%s dry_run_npu=%s",
            resolved.transport,
            resolved.connector,
            resolved.model,
            ",".join(resolved.npu_devices),
            resolved.dry_run_npu,
        )
    return resolved


# Initialize skills root on import so `wfpy run` and `wfpy skills` both see `.wf/skills`.
ensure_skills_root()
