"""Runtime configuration loaded from environment variables and target JSON config.

Nothing a wfpy run needs may live only in ``__main__``; reading config here
ensures both ``wfpy run src/<flow>.py`` and ``python src/<flow>.py`` see the
exact same settings.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


def _read_config_json(cfg_path: Path) -> dict[str, Any]:
    if not cfg_path.is_file():
        return {}
    try:
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


@dataclass(frozen=True)
class RuntimeConfig:
    """Global execution parameters resolved from environment variables & target config."""

    config_path: Path
    transport: str
    connector: str
    model: str | None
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
    work_root_override: str


def load_runtime_config() -> RuntimeConfig:
    """Read and validate runtime configuration from env vars (overriding config JSON defaults)."""
    ensure_skills_root()

    cfg_env = os.environ.get(
        "ASCEND_OPT_CONFIG",
        str(REPO_ROOT / "configs" / "deepseek_v32_sfa_codeagent_docker.json"),
    )
    cfg_path = Path(cfg_env)
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path).resolve()

    cfg_json = _read_config_json(cfg_path)
    agent_cfg = cfg_json.get("agent", {}) if isinstance(cfg_json.get("agent"), dict) else {}

    out_env = os.environ.get("ASCEND_OPT_OUT_DIR", str(REPO_ROOT / "wf-out"))
    out_dir = Path(out_env)
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()

    devices_raw = os.environ.get("ASCEND_OPT_NPU_DEVICES", "0")
    devices = tuple(d.strip() for d in devices_raw.split(",") if d.strip()) or ("0",)

    default_connector = str(agent_cfg.get("connector", "codeagent")).strip() or "codeagent"
    connector = (
        os.environ.get("ASCEND_OPT_CONNECTOR", default_connector).strip() or default_connector
    )

    raw_default_model = agent_cfg.get("model")
    default_model = str(raw_default_model).strip() if raw_default_model else ""
    model_str = os.environ.get("ASCEND_OPT_MODEL", default_model).strip()
    model: str | None = model_str if model_str else None

    return RuntimeConfig(
        config_path=cfg_path,
        transport=os.environ.get("ASCEND_OPT_TRANSPORT", "acp").strip(),
        connector=connector,
        model=model,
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
        work_root_override=os.environ.get("ASCEND_OPT_WORK_ROOT", "").strip(),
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
            resolved.model or "<connector-default>",
            ",".join(resolved.npu_devices),
            resolved.dry_run_npu,
        )
    return resolved


# Initialize skills root on import so `wfpy run` and `wfpy skills` both see `.wf/skills`.
ensure_skills_root()
