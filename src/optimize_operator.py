"""Top-level workflow 1: Full end-to-end Ascend operator optimization (Nodes 1-14).

Run via CLI (recommended):
    wfpy run src/optimize_operator.py --out-dir wf-out

Offline smoke test (no NPU, no LLM tokens):
    ASCEND_OPT_TRANSPORT=mock ASCEND_OPT_DRY_RUN_NPU=1 wfpy run src/optimize_operator.py
"""

from __future__ import annotations

from lib.config import load_runtime_config
from sources.config_source import ConfigSource
from tasks.dispatch_chunks import DispatchChunks
from tasks.prepare_workspace import PrepareWorkspace
from viewers.report_viewer import ReportViewer
from wfpy import File, connect, run, workflow
from workflows.merge_and_report import merge_and_report
from workflows.prep_and_own import prep_and_own
from workflows.profile_and_split import profile_and_split


@workflow(inputs={}, outputs={"ReportFile": File(ext=".md"), "Summary": str})
def optimize_operator() -> None:
    """Full LuKA-inspired Ascend C operator optimization pipeline (Nodes 1-14)."""
    cfg = load_runtime_config()

    source_cfg = ConfigSource(path=File(str(cfg.config_path)))
    prep_ws = PrepareWorkspace()
    prep_own = prep_and_own()
    prof_split = profile_and_split()
    chunks_exec = DispatchChunks()
    merge_rep = merge_and_report()
    viewer = ReportViewer()

    connect(source_cfg.Out, prep_ws.ConfigFile)
    connect(prep_ws.RunSpecOut, prep_own.RunSpecIn)
    connect(prep_own.OwnedOut, prof_split.OwnedIn)
    connect(prof_split.ChunkPlanOut, chunks_exec.ChunkPlanIn)
    connect(chunks_exec.AllOutcomesOut, merge_rep.SummaryIn)
    connect(merge_rep.ReportFile, viewer.Report)
    connect(merge_rep.ReportFile, "ReportFile")
    connect(merge_rep.SummaryText, "Summary")


if __name__ == "__main__":
    cfg = load_runtime_config()
    print(run(optimize_operator, out_dir=cfg.out_dir))
