"""Node 12a @agent: Integrate one winning optimization patch into the merged workspace."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "merged": True,
        "note": "Applied patch cleanly onto merged Ascend C kernel workspace.",
    }
)


@agent(
    skill="merge-patches",
    use_skill=True,
    use_prompt=True,
    prompt="Integrate the candidate winning patch into the merged Ascend C workspace. Return JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=False,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class MergePatchesAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
