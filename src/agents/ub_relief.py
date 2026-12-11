"""Node 12b @agent: Unified Buffer (UB) relief enabler optimization during Merge."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "ub_relief_summary": (
            "Aliased non-overlapping score and index staging buffers in UB, "
            "freeing 64 KB without numerical regression."
        )
    }
)


@agent(
    skill="ub-relief",
    use_skill=True,
    use_prompt=True,
    prompt="Reduce Unified Buffer footprint in the merged workspace to resolve UB overflow/pressure. Return JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=True,
    context_budget=4,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class UbReliefAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
