"""Format compact Node 5 measurement/profiling request for DesignMeasurementAgent."""

from __future__ import annotations

import json

from lib.models import OwnedVerifyResult
from lib.npu_runner import format_execution_context
from wfpy import Port, action, task


@task
class FormatProfilePrompt:
    """Prepares a focused Node 5 prompt while forwarding OwnedVerifyResult."""

    class Ports:
        OwnedIn = Port[OwnedVerifyResult](direction="in")
        AgentRequest = Port[str](direction="out")
        OwnedOut = Port[OwnedVerifyResult](direction="out")

    @action(consumes={"OwnedIn": 1}, produces={"AgentRequest": 1, "OwnedOut": 1})
    def format_req(self, owned: OwnedVerifyResult) -> dict[str, object]:
        brief = {
            "operator_name": owned.run_spec.operator_name,
            "soc_version": owned.run_spec.soc_version,
            "owned_dir": owned.owned_dir,
            "kernel_file": owned.kernel_file,
            "shapes": list(owned.run_spec.shapes),
            "benchmark_command": owned.run_spec.benchmark_command,
            "profile_command": owned.run_spec.profile_command,
            "execution": format_execution_context(owned.run_spec.execution, owned.owned_dir),
        }
        return {
            "AgentRequest": json.dumps(brief, indent=2),
            "OwnedOut": owned,
        }
