"""Node 8 @agent: Generate testable optimization hypotheses for one code chunk."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "hypotheses": [
            {
                "hyp_name": "mte2-ping-pong-prefetch",
                "kind": "speedup",
                "title": "Overlap MTE2 KV tile loads with ping-pong double buffering",
                "mechanism": "Allocate two half-sized ping-pong UB buffers and prefetch page i+1 while computing page i.",
                "expected_effect": "Reduces exposed MTE2 wait stalls by overlapping HBM transfer with Vector/Cube execution.",
                "dummy_strategy": "Replace paged KV DataCopy with an input-seeded 1-step LCG writing safe valid values to UB.",
            },
            {
                "hyp_name": "ub-buffer-reuse",
                "kind": "ub_relief",
                "title": "Alias non-overlapping scratch buffers in Unified Buffer",
                "mechanism": "Reuse score staging UB region for Top-K index scratch after score reduction finishes.",
                "expected_effect": "Frees ~48 KB of Unified Buffer to enable combining aggressive double-buffered patches.",
                "dummy_strategy": "Replace staging copy with input-seeded 1-step LCG index stub.",
            },
        ]
    }
)


@agent(
    skill="hypothesize-opt",
    use_skill=True,
    use_prompt=True,
    prompt="Generate 1-3 concrete, falsifiable optimization hypotheses for this code chunk. Return JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=False,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class GenerateHypothesesAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
