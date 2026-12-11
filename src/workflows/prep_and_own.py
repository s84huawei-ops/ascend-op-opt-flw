"""Sub-workflow: Nodes 1 -> 2 -> (3 <-> 4 repair loop) for owned Direct-ACL operator."""

from __future__ import annotations

from agents.build_owned_acl import BuildOwnedAclAgent
from agents.define_workload import DefineWorkloadAgent
from agents.reproduce_perf import ReproducePerfAgent
from lib.config import load_runtime_config
from lib.models import OwnedVerifyResult, RunSpec
from tasks.evaluate_owned_acl import EvaluateOwnedAcl
from tasks.format_workload_prompt import FormatWorkloadPrompt
from tasks.own_loop_dispatch import OwnLoopDispatch
from tasks.own_loop_gate import OwnLoopGate
from tasks.parse_workload import ParseWorkload
from tasks.verify_repro import VerifyRepro
from wfpy import connect, workflow


@workflow(inputs={"RunSpecIn": RunSpec}, outputs={"OwnedOut": OwnedVerifyResult})
def prep_and_own() -> None:
    """Nodes 1-4: define workload, reproduce ±5% perf, build & verify owned Direct-ACL source."""
    cfg = load_runtime_config()

    fmt_wl = FormatWorkloadPrompt()
    wl_agent = DefineWorkloadAgent()
    parse_wl = ParseWorkload()

    repro_agent = ReproducePerfAgent()
    verify_repro = VerifyRepro()

    own_dispatch = OwnLoopDispatch()
    own_agent = BuildOwnedAclAgent()
    eval_own = EvaluateOwnedAcl()
    own_gate = OwnLoopGate(max_retries=cfg.own_max_retries)

    # Node 1
    connect("RunSpecIn", fmt_wl.RunSpecIn)
    connect(fmt_wl.AgentRequest, wl_agent.Request)
    connect(fmt_wl.RunSpecOut, parse_wl.RunSpecIn)
    connect(wl_agent.Reply, parse_wl.AgentReply)

    # Node 2
    connect(parse_wl.ReproRequest, repro_agent.Request)
    connect(parse_wl.WorkloadOut, verify_repro.WorkloadIn)
    connect(repro_agent.Reply, verify_repro.AgentReply)

    # Node 3 <-> Node 4 repair loop
    connect(verify_repro.ReproOut, own_dispatch.Initial)
    connect(own_dispatch.AgentRequest, own_agent.Request)
    connect(own_dispatch.AttemptMeta, eval_own.AttemptMeta)
    connect(own_agent.Reply, eval_own.AgentReply)
    connect(eval_own.EvalOut, own_gate.EvalIn)
    connect(own_gate.Retry, own_dispatch.Retry)  # feedback edge
    connect(own_gate.Verified, "OwnedOut")
