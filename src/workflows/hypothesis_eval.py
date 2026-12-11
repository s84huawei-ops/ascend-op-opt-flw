"""Sub-workflow: Per-hypothesis Node 9 (LCG dummy) -> Node 10 <-> 11 (opt/verify) -> report."""

from __future__ import annotations

from agents.implement_optimization import ImplementOptimizationAgent
from agents.write_dummy_op import WriteDummyOpAgent
from lib.config import load_runtime_config
from tasks.dummy_gate import DummyGate
from tasks.evaluate_optimization import EvaluateOptimization
from tasks.opt_loop_dispatch import OptLoopDispatch
from tasks.opt_loop_gate import OptLoopGate
from tasks.prepare_dummy_ablation import PrepareDummyAblation
from tasks.run_dummy_benchmark import RunDummyBenchmark
from tasks.write_hypothesis_report import WriteHypothesisReport
from wfpy import connect, workflow


@workflow(inputs={"HypPayloadPath": str}, outputs={"OutcomePath": str})
def hypothesis_eval() -> None:
    """Nodes 9-11 + per-hypothesis Markdown report for one isolated hypothesis worktree."""
    cfg = load_runtime_config()

    prep_dummy = PrepareDummyAblation()
    dummy_agent = WriteDummyOpAgent()
    run_dummy = RunDummyBenchmark()
    dummy_gate = DummyGate()

    opt_dispatch = OptLoopDispatch()
    opt_agent = ImplementOptimizationAgent()
    eval_opt = EvaluateOptimization()
    opt_gate = OptLoopGate(max_retries=cfg.opt_max_retries)

    write_rep = WriteHypothesisReport()

    # Node 9: Safe input-dependent O(1) LCG dummy ceiling test
    connect("HypPayloadPath", prep_dummy.HypPayloadPath)
    connect(prep_dummy.DummyRequest, dummy_agent.Request)
    connect(prep_dummy.DummyMeta, run_dummy.DummyMeta)
    connect(dummy_agent.Reply, run_dummy.AgentReply)
    connect(run_dummy.AblationOut, dummy_gate.AblationIn)

    # Non-bottleneck path skips Nodes 10-11 cleanly
    connect(dummy_gate.SkippedOutcome, write_rep.Skipped)

    # Bottleneck path enters Node 10 <-> Node 11 bounded repair loop
    connect(dummy_gate.ToOptimize, opt_dispatch.Initial)
    connect(opt_dispatch.AgentRequest, opt_agent.Request)
    connect(opt_dispatch.AttemptMeta, eval_opt.AttemptMeta)
    connect(opt_agent.Reply, eval_opt.AgentReply)
    connect(eval_opt.EvalOut, opt_gate.EvalIn)
    connect(opt_gate.Retry, opt_dispatch.Retry)  # feedback edge
    connect(opt_gate.FinalOutcome, write_rep.Evaluated)

    connect(write_rep.OutcomePath, "OutcomePath")
