"""Node 11 loop controller with bounded retries, Schedule, Priority, and pure guards."""

from __future__ import annotations

from lib.models import HypothesisOutcome, OptAttemptRequest, OptEvalToken
from wfpy import Port, action, guard, task


@task
class OptLoopGate:
    """Accepts winning optimization, retries Node 10 within budget, or gives up cleanly."""

    max_retries: int  # parameter
    _retries: int = 0  # per-actor state

    class Ports:
        EvalIn = Port[OptEvalToken](direction="in")
        Retry = Port[OptAttemptRequest](direction="out")
        FinalOutcome = Port[HypothesisOutcome](direction="out")

    class Schedule:
        initial = "deciding"
        transitions = [
            ("deciding", "accept", "done"),
            ("deciding", "ask_again", "deciding"),
            ("deciding", "give_up", "done"),
        ]

    class Priority:
        rules = [["accept", "ask_again", "give_up"]]

    @action(consumes={"EvalIn": 1}, produces={"FinalOutcome": 1})
    @guard(lambda self, ev: ev.outcome.succeeded)
    def accept(self, ev: OptEvalToken) -> HypothesisOutcome:
        return ev.outcome

    @action(consumes={"EvalIn": 1}, produces={"Retry": 1})
    @guard(lambda self, ev: self._retries < self.max_retries)
    def ask_again(self, ev: OptEvalToken) -> OptAttemptRequest:
        self._retries += 1
        return OptAttemptRequest(
            ablation=ev.request.ablation,
            worktree_dir=ev.request.worktree_dir,
            attempt=ev.request.attempt + 1,
            previous_error=ev.outcome.diagnostic,
        )

    @action(consumes={"EvalIn": 1}, produces={"FinalOutcome": 1})
    def give_up(self, ev: OptEvalToken) -> HypothesisOutcome:
        return ev.outcome
