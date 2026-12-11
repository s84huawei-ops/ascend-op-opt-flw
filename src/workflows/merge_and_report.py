"""Sub-workflow: Nodes 12 (Merge + UB-relief) -> 13 (12-layer model bench) -> 14 (Report.md)."""

from __future__ import annotations

from agents.merge_patches import MergePatchesAgent
from agents.ub_relief import UbReliefAgent
from lib.config import load_runtime_config
from lib.models import AllHypothesesSummary
from tasks.merge_controller import MergeController
from tasks.run_model_benchmark import RunModelBenchmark
from tasks.write_main_report import WriteMainReport
from wfpy import File, connect, workflow


@workflow(
    inputs={"SummaryIn": AllHypothesesSummary},
    outputs={"ReportFile": File(ext=".md"), "SummaryText": str},
)
def merge_and_report() -> None:
    """Nodes 12-14: UB-aware greedy merge, enclosing model benchmark, and main Report.md."""
    cfg = load_runtime_config()

    controller = MergeController(ub_relief_budget=cfg.ub_relief_max_retries)
    merge_agent = MergePatchesAgent()
    ub_agent = UbReliefAgent()
    model_bench = RunModelBenchmark()
    main_report = WriteMainReport()

    # Node 12: Greedy merge with UB-relief feedback edges
    connect("SummaryIn", controller.SummaryIn)
    connect(controller.ToMergeAgent, merge_agent.Request)
    connect(merge_agent.Reply, controller.PatchReply)
    connect(controller.ToUbReliefAgent, ub_agent.Request)
    connect(ub_agent.Reply, controller.UbReply)

    # Node 13: 12-layer enclosing model benchmark
    connect(controller.MergedOut, model_bench.MergeIn)

    # Node 14: Main Report.md + backfill model speedup into winning hypothesis reports
    connect(model_bench.ModelBenchOut, main_report.ModelBenchIn)
    connect(main_report.ReportFile, "ReportFile")
    connect(main_report.SummaryText, "SummaryText")
