"""Initialize workspace and report directories from the target JSON config file."""

from __future__ import annotations

import json
from pathlib import Path

from lib.config import load_runtime_config, log_runtime_banner
from lib.models import ExecutionTarget, RunSpec
from lib.paths import (
    WORKTREES_ROOT,
    ensure_target_dir,
    join_target_path,
    operator_report_dir,
    resolve_repo_path,
    slugify,
)
from wfpy import File, Port, action, task


@task
class PrepareWorkspace:
    """Loads the run config JSON, logs runtime settings, and creates workspaces."""

    class Ports:
        ConfigFile = Port[File](direction="in", ext=".json")
        RunSpecOut = Port[RunSpec](direction="out")

    @action(consumes={"ConfigFile": 1}, produces={"RunSpecOut": 1})
    def prepare(self, config_file: File) -> RunSpec:
        cfg = load_runtime_config()
        log_runtime_banner(cfg)
        cfg_path = Path(str(config_file))
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))

        model_name = str(raw["model_name"])
        operator_name = str(raw["operator_name"])
        reports_root = str(raw.get("reports_root", "reports"))
        rep_dir = operator_report_dir(reports_root, model_name, operator_name)
        rep_dir.mkdir(parents=True, exist_ok=True)

        exec_raw = dict(raw.get("execution") or {})
        if cfg.work_root_override:
            exec_raw["work_root"] = cfg.work_root_override
        execution = ExecutionTarget.from_dict(exec_raw)

        slug_dir = f"{slugify(model_name, 32)}-{slugify(operator_name, 32)}"
        if cfg.dry_run_npu:
            # Keep offline dry-run tests sandboxed inside repo worktrees even for remote configs.
            ws_dir = str(WORKTREES_ROOT / slug_dir)
            Path(ws_dir).mkdir(parents=True, exist_ok=True)
        elif execution.work_root:
            ws_dir = join_target_path(execution.work_root, slug_dir, execution=execution)
            ensure_target_dir(ws_dir, execution=execution, dry_run=False)
        else:
            ws_dir = str(WORKTREES_ROOT / slug_dir)
            Path(ws_dir).mkdir(parents=True, exist_ok=True)

        papers_dir = str(resolve_repo_path(str(raw.get("papers_dir", "papers"))))
        owned_raw = str(raw.get("owned_source_dir", "")).strip()
        if owned_raw and not execution.is_remote:
            owned_resolved = str(resolve_repo_path(owned_raw))
        else:
            owned_resolved = owned_raw

        raw["workspace_dir"] = ws_dir
        raw["report_dir"] = str(rep_dir)
        raw["papers_dir"] = papers_dir
        raw["owned_source_dir"] = owned_resolved
        raw["execution"] = execution
        return RunSpec.from_dict(raw)
