"""Node 6 @agent: Split owned Ascend C kernel into logical chunks."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "chunks": [
            {
                "chunk_name": "kv-page-load",
                "file_path": "kernel.cpp",
                "start_line": 1,
                "end_line": 42,
                "code_snippet": "// Stage 1: MTE2 paged KV block load into UB\nDataCopy(ubKvTile, gmKvPages[pageOffset], tileLen);",
                "dominant_pipe": "MTE2",
                "rationale": "MTE2 active ratio is 64% with exposed wait stalls on paged KV loads.",
            },
            {
                "chunk_name": "topk-vector-select",
                "file_path": "kernel.cpp",
                "start_line": 43,
                "end_line": 96,
                "code_snippet": "// Stage 2: Vector score reduction and Top-K selection\nTopKSelect(ubScores, ubIndices, topk);",
                "dominant_pipe": "Vector",
                "rationale": "Vector pipe active ratio is 52% during score reduction and Top-K selection.",
            },
        ]
    }
)


@agent(
    skill="split-chunks",
    use_skill=True,
    use_prompt=True,
    prompt="Split the owned Ascend C kernel into logical non-overlapping chunks using the profiler counters. Return JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=False,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class SplitChunksAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
