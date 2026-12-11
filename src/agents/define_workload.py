"""Node 1 @agent: Define workload, locate CANN source, and verify reference outputs."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "source_path": "kernel_src/quant_lightning_indexer_arch35.cpp",
        "dispatch_hint": "TND/PA_BSND fp8 topk=2048 sparse_mode=3 arch35",
        "reference_output_summary": "int32 topk_indices [B, S, 2048], all finite and in-range",
        "notes": "Located CANN quant_lightning_indexer arch35 specialization with verified reference outputs.",
    }
)


@agent(
    skill="define-workload",
    use_skill=True,
    use_prompt=True,
    prompt="Analyze the operator specification in Request and return the required JSON object only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=False,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class DefineWorkloadAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
