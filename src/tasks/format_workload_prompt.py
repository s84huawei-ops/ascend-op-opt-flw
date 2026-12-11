"""Format compact Node 1 prompt for DefineWorkloadAgent."""

from __future__ import annotations

import json

from lib.models import RunSpec
from wfpy import Port, action, task


@task
class FormatWorkloadPrompt:
    """Builds a minimal JSON brief for Node 1 while forwarding RunSpec downstream."""

    class Ports:
        RunSpecIn = Port[RunSpec](direction="in")
        AgentRequest = Port[str](direction="out")
        RunSpecOut = Port[RunSpec](direction="out")

    @action(consumes={"RunSpecIn": 1}, produces={"AgentRequest": 1, "RunSpecOut": 1})
    def build_request(self, run_spec: RunSpec) -> dict[str, object]:
        brief = {
            "model_name": run_spec.model_name,
            "operator_name": run_spec.operator_name,
            "reference_api": run_spec.reference_api,
            "soc_version": run_spec.soc_version,
            "cann_root": run_spec.cann_root,
            "workload_description": run_spec.workload_description,
            "shapes": list(run_spec.shapes),
            "workspace_dir": run_spec.workspace_dir,
        }
        return {
            "AgentRequest": json.dumps(brief, indent=2),
            "RunSpecOut": run_spec,
        }
