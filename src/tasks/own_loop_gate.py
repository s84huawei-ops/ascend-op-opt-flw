"""Node 4 loop controller with bounded retries, Schedule, Priority, and pure guards."""

from __future__ import annotations

from lib.models import OwnedSourceRequest, OwnedVerifyResult
from wfpy import Port, action, guard, task


@task
class OwnLoopGate:
    """Routes Node 4 verification results to either Verified or Retry (Node 3)."""

    max_retries: int  # parameter
    _retries: int = 0  # per-actor state

    class Ports:
        EvalIn = Port[OwnedVerifyResult](direction="in")
        Retry = Port[OwnedSourceRequest](direction="out")
        Verified = Port[OwnedVerifyResult](direction="out")

    class Schedule:
        initial = "deciding"
        transitions = [
            ("deciding", "accept", "done"),
            ("deciding", "ask_again", "deciding"),
            ("deciding", "give_up", "done"),
        ]

    class Priority:
        rules = [["accept", "ask_again", "give_up"]]

    @action(consumes={"EvalIn": 1}, produces={"Verified": 1})
    @guard(lambda self, ev: ev.passed)
    def accept(self, ev: OwnedVerifyResult) -> OwnedVerifyResult:
        return ev

    @action(consumes={"EvalIn": 1}, produces={"Retry": 1})
    @guard(lambda self, ev: self._retries < self.max_retries)
    def ask_again(self, ev: OwnedVerifyResult) -> OwnedSourceRequest:
        self._retries += 1
        return OwnedSourceRequest(
            run_spec=ev.run_spec,
            repro_dir=ev.owned_dir,
            specialization="retry-from-node-4",
            owned_dir=ev.owned_dir,
            attempt=ev.attempts_used + 1,
            previous_error=ev.diagnostic,
        )

    @action(consumes={"EvalIn": 1}, produces={"Verified": 1})
    def give_up(self, ev: OwnedVerifyResult) -> OwnedVerifyResult:
        return OwnedVerifyResult(
            run_spec=ev.run_spec,
            owned_dir=ev.owned_dir,
            kernel_file=ev.kernel_file,
            passed=False,
            compiled=ev.compiled,
            torch_free=ev.torch_free,
            accuracy_passed=ev.accuracy_passed,
            latency_us=ev.latency_us,
            attempts_used=ev.attempts_used,
            diagnostic=f"Exceeded max_retries={self.max_retries}. Last error: {ev.diagnostic}",
        )
