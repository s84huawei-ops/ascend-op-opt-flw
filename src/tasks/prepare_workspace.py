"""Initialize workspace and report directories from the target JSON config file."""

from __future__ import annotations

import json
from pathlib import Path

from lib.config import log_runtime_banner
from lib.models import RunSpec
from lib.paths import WORKTREES_ROOT, operator_report_dir, resolve_repo_path, slugify
from wfpy import File, Port, action, task


@task
class PrepareWorkspace:
    """Loads the run config JSON, logs runtime settings, and creates workspaces."""

    class Ports:
        ConfigFile = Port[File](direction="in", ext=".json")
        RunSpecOut = Port[RunSpec](direction="out")

    @action(consumes={"ConfigFile": 1}, produces={"RunSpecOut": 1})
    def prepare(self, config_file: File) -> RunSpec:
        log_runtime_banner()
        cfg_path = Path(str(config_file))
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))

        model_name = str(raw["model_name"])
        operator_name = str(raw["operator_name"])
        reports_root = str(raw.get("reports_root", "reports"))
        rep_dir = operator_report_dir(reports_root, model_name, operator_name)
        rep_dir.mkdir(parents=True, exist_ok=True)

        ws_dir = WORKTREES_ROOT / f"{slugify(model_name, 32)}-{slugify(operator_name, 32)}"
        ws_dir.mkdir(parents=True, exist_ok=True)

        papers_dir = str(resolve_repo_path(str(raw.get("papers_dir", "papers"))))
        owned_raw = str(raw.get("owned_source_dir", "")).strip()
        owned_resolved = str(resolve_repo_path(owned_raw)) if owned_raw else ""

        raw["workspace_dir"] = str(ws_dir)
        raw["report_dir"] = str(rep_dir)
        raw["papers_dir"] = papers_dir
        raw["owned_source_dir"] = owned_resolved
        return RunSpec.from_dict(raw)
