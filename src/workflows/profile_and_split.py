"""Sub-workflow: Nodes 5 -> 6 (measurement/profiling harness + logical chunk splitting)."""

from __future__ import annotations

from agents.design_measurement import DesignMeasurementAgent
from agents.split_chunks import SplitChunksAgent
from lib.models import ChunkPlan, OwnedVerifyResult
from tasks.format_profile_prompt import FormatProfilePrompt
from tasks.parse_chunk_plan import ParseChunkPlan
from tasks.run_profiler import RunProfiler
from wfpy import connect, workflow


@workflow(inputs={"OwnedIn": OwnedVerifyResult}, outputs={"ChunkPlanOut": ChunkPlan})
def profile_and_split() -> None:
    """Nodes 5-6: establish baseline timing + msprof profile, then split kernel into chunks."""
    fmt_prof = FormatProfilePrompt()
    meas_agent = DesignMeasurementAgent()
    profiler = RunProfiler()
    split_agent = SplitChunksAgent()
    parse_chunks = ParseChunkPlan()

    # Node 5
    connect("OwnedIn", fmt_prof.OwnedIn)
    connect(fmt_prof.AgentRequest, meas_agent.Request)
    connect(fmt_prof.OwnedOut, profiler.OwnedIn)
    connect(meas_agent.Reply, profiler.AgentReply)

    # Node 6
    connect(profiler.SplitRequest, split_agent.Request)
    connect(profiler.ProfileOut, parse_chunks.ProfileIn)
    connect(split_agent.Reply, parse_chunks.AgentReply)
    connect(parse_chunks.ChunkPlanOut, "ChunkPlanOut")
