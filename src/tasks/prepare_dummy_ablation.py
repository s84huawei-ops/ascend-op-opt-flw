"""Node 9 pre-step: creates an isolated dummy-ablation worktree and builds agent request."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from lib.config import load_runtime_config
from lib.models import DummyWorktreeMeta, HypothesisSpec, ResearchBrief
from lib.npu_runner import format_execution_context
from lib.paths import create_isolated_workspace, join_target_path
from wfpy import Port, action, task


@task
class PrepareDummyAblation:
    """Loads one hypothesis payload and creates an isolated worktree for Node 9."""

    class Ports:
        HypPayloadPath = Port[str](direction="in")
        DummyMeta = Port[DummyWorktreeMeta](direction="out")
        DummyRequest = Port[str](direction="out")

    @action(
        consumes={"HypPayloadPath": 1},
        produces={"DummyMeta": 1, "DummyRequest": 1},
    )
    def prepare(self, payload_path: str) -> dict[str, object]:
        cfg = load_runtime_config()
        raw = json.loads(Path(str(payload_path)).read_text(encoding="utf-8"))
        research = ResearchBrief.from_dict(raw["research"])
        hyp = HypothesisSpec.from_dict(raw["hypothesis"])
        exec_target = research.profile.run_spec.execution

        dest_dir = join_target_path(
            research.profile.run_spec.workspace_dir,
            f"chunk_{hyp.chunk_index:02d}_{hyp.chunk_name}",
            f"hyp_{hyp.hyp_index:02d}_{hyp.hyp_name}",
            "dummy_worktree",
            execution=exec_target,
        )
        wt = create_isolated_workspace(
            research.profile.owned_dir,
            dest_dir,
            execution=exec_target,
            dry_run=cfg.dry_run_npu,
        )
        wt_str = (
            str(wt).replace("\\", "/")
            if (exec_target.is_remote and not cfg.dry_run_npu)
            else str(wt)
        )
        kernel_name = PurePosixPath(research.profile.kernel_file.replace("\\", "/")).name
        kernel_in_wt = join_target_path(wt_str, kernel_name, execution=exec_target)

        meta = DummyWorktreeMeta(
            research=research,
            hypothesis=hyp,
            worktree_dir=wt_str,
        )
        req = {
            "worktree_dir": wt_str,
            "kernel_file": kernel_in_wt,
            "chunk_id": f"{hyp.chunk_index:02d}-{hyp.chunk_name}",
            "hyp_id": f"{hyp.hyp_index:02d}-{hyp.hyp_name}",
            "title": hyp.title,
            "kind": hyp.kind,
            "code_snippet": research.chunk.code_snippet,
            "dummy_strategy": hyp.dummy_strategy,
            "execution": format_execution_context(exec_target, wt_str),
        }
        return {
            "DummyMeta": meta,
            "DummyRequest": json.dumps(req, indent=2),
        }
