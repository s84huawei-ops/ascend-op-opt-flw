"""Node 14 deterministic writer: generates Report.md and updates winning hypothesis reports."""

from __future__ import annotations

from lib.models import ModelBenchmarkResult
from lib.reporting import write_main_report_md
from wfpy import File, Port, action, task


@task
class WriteMainReport:
    """Writes reports/<model>-<operator>/Report.md and returns it as a File token."""

    class Ports:
        ModelBenchIn = Port[ModelBenchmarkResult](direction="in")
        ReportFile = Port[File](direction="out", ext=".md")
        SummaryText = Port[str](direction="out")

    @action(
        consumes={"ModelBenchIn": 1},
        produces={"ReportFile": 1, "SummaryText": 1},
    )
    def write_report(self, model_bench: ModelBenchmarkResult) -> dict[str, object]:
        report_path = write_main_report_md(model_bench)
        merge = model_bench.merge
        summary_line = (
            f"Report written to {report_path} | "
            f"operator_speedup={merge.final_operator_speedup:.3f}x "
            f"({merge.baseline_us:.2f} -> {merge.merged_us:.2f} us) | "
            f"model_speedup={model_bench.model_speedup:.3f}x | "
            f"applied={len(merge.applied_hypotheses)} patches"
        )
        return {
            "ReportFile": str(report_path),
            "SummaryText": summary_line,
        }
