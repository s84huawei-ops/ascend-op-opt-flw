"""Writes xx-<hypothesis-name>.md and persists outcome JSON for parent fan-in."""

from __future__ import annotations

import json
from pathlib import Path

from lib.models import HypothesisOutcome, to_json_dict
from lib.reporting import write_hypothesis_report_md
from wfpy import Port, action, task


@task
class WriteHypothesisReport:
    """Terminal sink for one hypothesis branch (accepts either Skipped or Evaluated)."""

    class Ports:
        Skipped = Port[HypothesisOutcome](direction="in")
        Evaluated = Port[HypothesisOutcome](direction="in")
        OutcomePath = Port[str](direction="out")

    class Schedule:
        initial = "waiting"
        transitions = [
            ("waiting", "from_skipped", "done"),
            ("waiting", "from_evaluated", "done"),
        ]

    @staticmethod
    def _persist(outcome: HypothesisOutcome) -> str:
        write_hypothesis_report_md(outcome)
        out_json = Path(outcome.report_path).with_suffix(".outcome.json")
        out_json.write_text(
            json.dumps(to_json_dict(outcome), indent=2),
            encoding="utf-8",
        )
        return str(out_json)

    @action(consumes={"Skipped": 1}, produces={"OutcomePath": 1})
    def from_skipped(self, outcome: HypothesisOutcome) -> str:
        return self._persist(outcome)

    @action(consumes={"Evaluated": 1}, produces={"OutcomePath": 1})
    def from_evaluated(self, outcome: HypothesisOutcome) -> str:
        return self._persist(outcome)
