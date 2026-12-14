"""Node 3 loop head: merges Initial (ReproResult) and Retry (OwnedSourceRequest) via Schedule."""

from __future__ import annotations

import json

from lib.models import OwnedSourceRequest, ReproResult
from lib.npu_runner import format_execution_context
from lib.paths import join_target_path
from wfpy import Port, action, task


@task
class OwnLoopDispatch:
    """Single-entry dispatcher feeding BuildOwnedAclAgent for Node 3 ↔ Node 4."""

    class Ports:
        Initial = Port[ReproResult](direction="in")
        Retry = Port[OwnedSourceRequest](direction="in")
        AgentRequest = Port[str](direction="out")
        AttemptMeta = Port[OwnedSourceRequest](direction="out")

    class Schedule:
        initial = "fresh"
        transitions = [
            ("fresh", "from_initial", "looping"),
            ("looping", "from_retry", "looping"),
        ]

    @staticmethod
    def _format_req(req: OwnedSourceRequest) -> dict[str, object]:
        payload = {
            "attempt": req.attempt,
            "operator_name": req.run_spec.operator_name,
            "soc_version": req.run_spec.soc_version,
            "specialization": req.specialization,
            "repro_dir": req.repro_dir,
            "owned_dir": req.owned_dir,
            "build_command": req.run_spec.build_command,
            "correctness_command": req.run_spec.correctness_command,
            "benchmark_command": req.run_spec.benchmark_command,
            "execution": format_execution_context(req.run_spec.execution, req.owned_dir),
            "previous_error": req.previous_error,
        }
        return {
            "AgentRequest": json.dumps(payload, indent=2),
            "AttemptMeta": req,
        }

    @action(consumes={"Initial": 1}, produces={"AgentRequest": 1, "AttemptMeta": 1})
    def from_initial(self, repro: ReproResult) -> dict[str, object]:
        owned_dir = join_target_path(
            repro.run_spec.workspace_dir,
            "owned_operator",
            execution=repro.run_spec.execution,
        )
        req = OwnedSourceRequest(
            run_spec=repro.run_spec,
            repro_dir=repro.repro_dir,
            specialization=repro.specialization,
            owned_dir=owned_dir,
            attempt=1,
            previous_error="",
        )
        return self._format_req(req)

    @action(consumes={"Retry": 1}, produces={"AgentRequest": 1, "AttemptMeta": 1})
    def from_retry(self, retry_req: OwnedSourceRequest) -> dict[str, object]:
        return self._format_req(retry_req)
