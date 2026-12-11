"""Node 5 @agent: Define repeatable timing and msprof profiling workflow."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "benchmark_command": "bash run_benchmark.sh",
        "profile_command": "bash run_profile.sh",
        "notes": "Separated unprofiled device-event timing from msprof pipe counter collection.",
    }
)


@agent(
    skill="profile-operator",
    use_skill=True,
    use_prompt=True,
    prompt="Prepare the measurement and msprof profiling scripts for the owned operator. Return JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=False,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class DesignMeasurementAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
