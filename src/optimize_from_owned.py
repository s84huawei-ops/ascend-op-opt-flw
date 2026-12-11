"""Top-level workflow 2: Optimize starting from an existing owned Ascend C operator (Nodes 5-14).

Skips Nodes 1-4 when an owned, torch-free Direct-ACL Ascend C directory is already
prepared (set ``owned_source_dir`` in the target JSON config).

Run via CLI:
    wfpy run src/optimize_from_owned.py --out-dir wf-out
"""

from __future__ import annotations

from lib.config import load_runtime_config
from sources.config_source import ConfigSource
from tasks.dispatch_chunks import DispatchChunks
from tasks.load_owned_entry import LoadOwnedEntry
from tasks.prepare_workspace import PrepareWorkspace
from viewers.report_viewer import ReportViewer
from wfpy import File, connect, run, workflow
from workflows.merge_and_report import merge_and_report
from workflows.profile_and_split import profile_and_split


@workflow(inputs={}, outputs={"ReportFile": File(ext=".md"), "Summary": str})
def optimize_from_owned() -> None:
    """Resume optimization at Node 5 from a pre-existing owned Ascend C folder (Nodes 5-14)."""
    cfg = load_runtime_config()

    source_cfg = ConfigSource(path=File(str(cfg.config_path)))
    prep_ws = PrepareWorkspace()
    load_owned = LoadOwnedEntry()
    prof_split = profile_and_split()
    chunks_exec = DispatchChunks()
    merge_rep = merge_and_report()
    viewer = ReportViewer()

    connect(source_cfg.Out, prep_ws.ConfigFile)
    connect(prep_ws.RunSpecOut, load_owned.RunSpecIn)
    connect(load_owned.OwnedOut, prof_split.OwnedIn)
    connect(prof_split.ChunkPlanOut, chunks_exec.ChunkPlanIn)
    connect(chunks_exec.AllOutcomesOut, merge_rep.SummaryIn)
    connect(merge_rep.ReportFile, viewer.Report)
    connect(merge_rep.ReportFile, "ReportFile")
    connect(merge_rep.SummaryText, "Summary")


if __name__ == "__main__":
    cfg = load_runtime_config()
    print(run(optimize_from_owned, out_dir=cfg.out_dir))
