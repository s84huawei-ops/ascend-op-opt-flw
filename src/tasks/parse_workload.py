"""Parse Node 1 output into WorkloadSpec and build the compact Node 2 request."""

from __future__ import annotations

import json

from lib.models import RunSpec, WorkloadSpec
from lib.npu_runner import format_execution_context
from lib.parsers import extract_json_object
from wfpy import Port, action, task


@task
class ParseWorkload:
    """Parses DefineWorkloadAgent JSON reply and prepares the Node 2 brief."""

    class Ports:
        RunSpecIn = Port[RunSpec](direction="in")
        AgentReply = Port[str](direction="in")
        WorkloadOut = Port[WorkloadSpec](direction="out")
        ReproRequest = Port[str](direction="out")

    @action(
        consumes={"RunSpecIn": 1, "AgentReply": 1},
        produces={"WorkloadOut": 1, "ReproRequest": 1},
    )
    def parse(self, run_spec: RunSpec, reply: str) -> dict[str, object]:
        data = extract_json_object(
            reply,
            default={
                "source_path": f"{run_spec.workspace_dir}/kernel.cpp",
                "dispatch_hint": "unknown",
                "reference_output_summary": "unparsed",
                "notes": reply[:300],
            },
        )
        workload = WorkloadSpec(
            run_spec=run_spec,
            source_path=str(data.get("source_path", "")),
            dispatch_hint=str(data.get("dispatch_hint", "")),
            reference_output_summary=str(data.get("reference_output_summary", "")),
            notes=str(data.get("notes", "")),
        )
        repro_brief = {
            "model_name": run_spec.model_name,
            "model_path": run_spec.model_path,
            "operator_name": run_spec.operator_name,
            "reference_api": run_spec.reference_api,
            "soc_version": run_spec.soc_version,
            "source_path": workload.source_path,
            "dispatch_hint": workload.dispatch_hint,
            "shapes": list(run_spec.shapes),
            "execution": format_execution_context(run_spec.execution, run_spec.workspace_dir),
        }
        return {
            "WorkloadOut": workload,
            "ReproRequest": json.dumps(repro_brief, indent=2),
        }
