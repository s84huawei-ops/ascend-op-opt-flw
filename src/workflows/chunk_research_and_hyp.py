"""Sub-workflow: Per-chunk Nodes 7 (RAG + W3 research) -> 8 (hypotheses) -> dynamic fan-out."""

from __future__ import annotations

from agents.generate_hypotheses import GenerateHypothesesAgent
from agents.research_chunk import ResearchChunkAgent
from tasks.assign_hypothesis_ids import AssignHypothesisIds
from tasks.dispatch_hypotheses import DispatchHypotheses
from tasks.finalize_research import FinalizeResearch
from tasks.run_rag_query import RunRagQuery
from wfpy import connect, workflow


@workflow(inputs={"ChunkPayloadPath": str}, outputs={"ChunkOutcomesPath": str})
def chunk_research_and_hyp() -> None:
    """Nodes 7-8 + per-hypothesis dynamic fan-out for one logical kernel chunk."""
    rag = RunRagQuery()
    research_agent = ResearchChunkAgent()
    finalize_res = FinalizeResearch()
    hyp_agent = GenerateHypothesesAgent()
    assign_ids = AssignHypothesisIds()
    dispatch_hyps = DispatchHypotheses()

    # Node 7: Local paper RAG + W3 research
    connect("ChunkPayloadPath", rag.ChunkPayloadPath)
    connect(rag.ResearchRequest, research_agent.Request)
    connect(rag.RagOut, finalize_res.RagIn)
    connect(research_agent.Reply, finalize_res.AgentReply)

    # Node 8: Formulate hypotheses & assign deterministic 01-, 02-... IDs
    connect(finalize_res.HypRequest, hyp_agent.Request)
    connect(finalize_res.ResearchOut, assign_ids.ResearchIn)
    connect(hyp_agent.Reply, assign_ids.AgentReply)

    # Dynamic fan-out into Node 9 -> 10 <-> 11 per hypothesis
    connect(assign_ids.HypPlanOut, dispatch_hyps.HypPlanIn)
    connect(dispatch_hyps.ChunkOutcomesPath, "ChunkOutcomesPath")
