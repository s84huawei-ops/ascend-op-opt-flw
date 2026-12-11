"""Sub-workflow: Per-chunk Node 7 (parallel papers RAG + W3 agent -> chunk-research) -> Node 8 -> fan-out."""

from __future__ import annotations

from agents.generate_hypotheses import GenerateHypothesesAgent
from agents.research_chunk import ResearchChunkAgent
from agents.web_research import WebResearchAgent
from tasks.assign_hypothesis_ids import AssignHypothesisIds
from tasks.dispatch_hypotheses import DispatchHypotheses
from tasks.finalize_research import FinalizeResearch
from tasks.merge_research_inputs import MergeResearchInputs
from tasks.prepare_chunk_research import PrepareChunkResearch
from tasks.run_rag_query import RunRagQuery
from wfpy import connect, workflow


@workflow(inputs={"ChunkPayloadPath": str}, outputs={"ChunkOutcomesPath": str})
def chunk_research_and_hyp() -> None:
    """Nodes 7-8 + per-hypothesis dynamic fan-out for one logical kernel chunk."""
    prep_res = PrepareChunkResearch()
    rag = RunRagQuery()
    web_agent = WebResearchAgent()
    merge_res = MergeResearchInputs()
    research_agent = ResearchChunkAgent()
    finalize_res = FinalizeResearch()
    hyp_agent = GenerateHypothesesAgent()
    assign_ids = AssignHypothesisIds()
    dispatch_hyps = DispatchHypotheses()

    # Node 7a: Fan-out in parallel to local paper RAG and dedicated W3 WebResearchAgent
    connect("ChunkPayloadPath", prep_res.ChunkPayloadPath)
    connect(prep_res.ChunkMeta, rag.ChunkMeta)
    connect(prep_res.WebRequest, web_agent.Request)

    # Node 7b: Join RAG + W3 results and synthesize via ResearchChunkAgent
    connect(rag.RagOut, merge_res.RagIn)
    connect(web_agent.Reply, merge_res.WebReply)
    connect(merge_res.ResearchRequest, research_agent.Request)
    connect(merge_res.RagOut, finalize_res.RagIn)
    connect(research_agent.Reply, finalize_res.AgentReply)

    # Node 8: Formulate hypotheses & assign deterministic 01-, 02-... IDs
    connect(finalize_res.HypRequest, hyp_agent.Request)
    connect(finalize_res.ResearchOut, assign_ids.ResearchIn)
    connect(hyp_agent.Reply, assign_ids.AgentReply)

    # Dynamic fan-out into Node 9 -> 10 <-> 11 per hypothesis
    connect(assign_ids.HypPlanOut, dispatch_hyps.HypPlanIn)
    connect(dispatch_hyps.ChunkOutcomesPath, "ChunkOutcomesPath")
