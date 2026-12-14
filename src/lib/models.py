"""Frozen dataclass tokens passed along wfpy dataflow edges.

Every non-file wfpy port carries a frozen dataclass (never a bare dict) so
ports stay strictly typed and immune to wfpy's single-port dict-as-port-map rule.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any


def to_json_dict(obj: Any) -> Any:
    """Recursively convert frozen dataclasses and tuples to JSON-safe dicts/lists."""
    if dataclasses.is_dataclass(obj):
        return {k: to_json_dict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): to_json_dict(v) for k, v in obj.items()}
    return obj


@dataclass(frozen=True)
class ExecutionTarget:
    """Where operator source lives and where build/NPU commands execute.

    Supported modes:
    - ``local``: direct execution in ``work_root`` (e.g. codeagent inside Docker)
    - ``local_docker``: ``docker exec`` into a local container
    - ``ssh``: remote execution over ``ssh <ssh_host>``
    - ``ssh_docker``: ``ssh <ssh_host>`` + ``docker exec`` (e.g. gemini via ssh huawei-blue-npu)
    """

    mode: str = "local"  # "local" | "local_docker" | "ssh" | "ssh_docker"
    work_root: str = ""
    ssh_host: str = ""
    docker_container: str = ""
    docker_mount_host: str = ""
    docker_mount_container: str = ""
    shell_setup: str = ""

    @property
    def is_remote(self) -> bool:
        return self.mode in {"ssh", "ssh_docker"}

    @property
    def uses_docker(self) -> bool:
        return self.mode in {"local_docker", "ssh_docker"}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ExecutionTarget:
        if not data:
            return cls()
        mode = str(data.get("mode", "local")).strip().lower()
        if mode not in {"local", "local_docker", "ssh", "ssh_docker"}:
            raise ValueError(f"Unsupported execution.mode: {mode!r}")
        return cls(
            mode=mode,
            work_root=str(data.get("work_root", "")).strip(),
            ssh_host=str(data.get("ssh_host", "")).strip(),
            docker_container=str(data.get("docker_container", "")).strip(),
            docker_mount_host=str(data.get("docker_mount_host", "")).strip(),
            docker_mount_container=str(data.get("docker_mount_container", "")).strip(),
            shell_setup=str(data.get("shell_setup", "")).strip(),
        )


@dataclass(frozen=True)
class RunSpec:
    """Top-level operator optimization job specification."""

    model_name: str
    model_path: str
    operator_name: str
    reference_api: str
    soc_version: str
    cann_root: str
    owned_source_dir: str
    workload_description: str
    shapes: tuple[dict[str, Any], ...]
    build_command: str
    correctness_command: str
    benchmark_command: str
    profile_command: str
    model_benchmark_command: str
    papers_dir: str
    reports_root: str
    ub_capacity_bytes: int
    workspace_dir: str
    report_dir: str
    execution: ExecutionTarget = field(default_factory=ExecutionTarget)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunSpec:
        exec_raw = data.get("execution")
        execution = (
            exec_raw
            if isinstance(exec_raw, ExecutionTarget)
            else ExecutionTarget.from_dict(exec_raw if isinstance(exec_raw, dict) else None)
        )
        return cls(
            model_name=str(data["model_name"]),
            model_path=str(data.get("model_path", "")),
            operator_name=str(data["operator_name"]),
            reference_api=str(data["reference_api"]),
            soc_version=str(data["soc_version"]),
            cann_root=str(data.get("cann_root", "")),
            owned_source_dir=str(data.get("owned_source_dir", "")),
            workload_description=str(data.get("workload_description", "")),
            shapes=tuple(data.get("shapes", ())),
            build_command=str(data.get("build_command", "bash build.sh")),
            correctness_command=str(data.get("correctness_command", "bash run_correctness.sh")),
            benchmark_command=str(data.get("benchmark_command", "bash run_benchmark.sh")),
            profile_command=str(data.get("profile_command", "bash run_profile.sh")),
            model_benchmark_command=str(
                data.get("model_benchmark_command", "bash run_glm_12layer_bench.sh")
            ),
            papers_dir=str(data.get("papers_dir", "papers")),
            reports_root=str(data.get("reports_root", "reports")),
            ub_capacity_bytes=int(data.get("ub_capacity_bytes", 262144)),
            workspace_dir=str(data.get("workspace_dir", "")),
            report_dir=str(data.get("report_dir", "")),
            execution=execution,
        )


@dataclass(frozen=True)
class WorkloadSpec:
    """Output of Node 1: verified workload, source provenance, and reference outputs."""

    run_spec: RunSpec
    source_path: str
    dispatch_hint: str
    reference_output_summary: str
    notes: str


@dataclass(frozen=True)
class ReproResult:
    """Output of Node 2: exact dispatch specialization and ±5% performance parity."""

    run_spec: RunSpec
    specialization: str
    reference_us: float
    reproduced_us: float
    parity_ratio: float
    within_parity: bool
    repro_dir: str
    notes: str


@dataclass(frozen=True)
class OwnedSourceRequest:
    """Compact request sent to Node 3 (BuildOwnedAcl) on initial or retry pass."""

    run_spec: RunSpec
    repro_dir: str
    specialization: str
    owned_dir: str
    attempt: int
    previous_error: str


@dataclass(frozen=True)
class OwnedSourceArtifact:
    """Output of Node 3: self-contained Ascend C source + Direct-ACL launch + build script."""

    run_spec: RunSpec
    owned_dir: str
    kernel_file: str
    build_script: str
    launch_script: str
    attempt: int
    summary: str


@dataclass(frozen=True)
class OwnedVerifyResult:
    """Output of Node 4: verified torch-free owned Ascend C operator."""

    run_spec: RunSpec
    owned_dir: str
    kernel_file: str
    passed: bool
    compiled: bool
    torch_free: bool
    accuracy_passed: bool
    latency_us: float
    attempts_used: int
    diagnostic: str


@dataclass(frozen=True)
class ProfileSummary:
    """Output of Node 5: baseline latency + structured Ascend pipe/UB counters."""

    run_spec: RunSpec
    owned_dir: str
    kernel_file: str
    baseline_us: float
    ub_used_bytes: int
    ub_capacity_bytes: int
    mte2_ratio: float
    vector_ratio: float
    cube_ratio: float
    scalar_ratio: float
    fixpipe_ratio: float
    stall_summary: str
    raw_profile_path: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProfileSummary:
        return cls(
            run_spec=RunSpec.from_dict(data["run_spec"]),
            owned_dir=str(data["owned_dir"]),
            kernel_file=str(data["kernel_file"]),
            baseline_us=float(data["baseline_us"]),
            ub_used_bytes=int(data["ub_used_bytes"]),
            ub_capacity_bytes=int(data["ub_capacity_bytes"]),
            mte2_ratio=float(data["mte2_ratio"]),
            vector_ratio=float(data["vector_ratio"]),
            cube_ratio=float(data["cube_ratio"]),
            scalar_ratio=float(data["scalar_ratio"]),
            fixpipe_ratio=float(data["fixpipe_ratio"]),
            stall_summary=str(data["stall_summary"]),
            raw_profile_path=str(data["raw_profile_path"]),
        )


@dataclass(frozen=True)
class ChunkSpec:
    """One logical Ascend C kernel chunk emitted by Node 6."""

    chunk_index: int
    chunk_name: str
    file_path: str
    start_line: int
    end_line: int
    code_snippet: str
    dominant_pipe: str
    rationale: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkSpec:
        return cls(
            chunk_index=int(data["chunk_index"]),
            chunk_name=str(data["chunk_name"]),
            file_path=str(data["file_path"]),
            start_line=int(data["start_line"]),
            end_line=int(data["end_line"]),
            code_snippet=str(data["code_snippet"]),
            dominant_pipe=str(data.get("dominant_pipe", "unknown")),
            rationale=str(data.get("rationale", "")),
        )


@dataclass(frozen=True)
class ChunkPlan:
    """Output of Node 6: ordered list of logical kernel chunks."""

    profile: ProfileSummary
    chunks: tuple[ChunkSpec, ...]


@dataclass(frozen=True)
class ChunkResearchMeta:
    """Loaded per-chunk metadata fanned out to RunRagQuery and WebResearchAgent."""

    profile: ProfileSummary
    chunk: ChunkSpec
    chunk_report_dir: str


@dataclass(frozen=True)
class RagContext:
    """Compact local paper RAG hits handed into Node 7."""

    profile: ProfileSummary
    chunk: ChunkSpec
    query: str
    excerpts_markdown: str
    chunk_report_dir: str


@dataclass(frozen=True)
class ResearchBrief:
    """Output of Node 7: compact (<1000-token) W3 + paper research synthesis."""

    profile: ProfileSummary
    chunk: ChunkSpec
    chunk_report_dir: str
    research_md_path: str
    key_findings: tuple[str, ...]
    citations: tuple[str, ...]
    summary_markdown: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchBrief:
        return cls(
            profile=ProfileSummary.from_dict(data["profile"]),
            chunk=ChunkSpec.from_dict(data["chunk"]),
            chunk_report_dir=str(data["chunk_report_dir"]),
            research_md_path=str(data["research_md_path"]),
            key_findings=tuple(data.get("key_findings", ())),
            citations=tuple(data.get("citations", ())),
            summary_markdown=str(data.get("summary_markdown", "")),
        )


@dataclass(frozen=True)
class HypothesisSpec:
    """One concrete optimization hypothesis emitted by Node 8 with deterministic ID."""

    chunk_index: int
    chunk_name: str
    hyp_index: int
    hyp_name: str
    kind: str  # "speedup" | "ub_relief"
    title: str
    mechanism: str
    expected_effect: str
    dummy_strategy: str
    report_path: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HypothesisSpec:
        return cls(
            chunk_index=int(data["chunk_index"]),
            chunk_name=str(data["chunk_name"]),
            hyp_index=int(data["hyp_index"]),
            hyp_name=str(data["hyp_name"]),
            kind=str(data.get("kind", "speedup")),
            title=str(data["title"]),
            mechanism=str(data["mechanism"]),
            expected_effect=str(data["expected_effect"]),
            dummy_strategy=str(data.get("dummy_strategy", "")),
            report_path=str(data["report_path"]),
        )


@dataclass(frozen=True)
class HypothesisPlan:
    """All deterministically numbered hypotheses for one chunk."""

    research: ResearchBrief
    hypotheses: tuple[HypothesisSpec, ...]


@dataclass(frozen=True)
class DummyWorktreeMeta:
    """Isolated worktree metadata passed across Node 9 (WriteDummyOpAgent)."""

    research: ResearchBrief
    hypothesis: HypothesisSpec
    worktree_dir: str


@dataclass(frozen=True)
class DummyAblationResult:
    """Output of Node 9: safe input-dependent O(1) LCG dummy ceiling test."""

    research: ResearchBrief
    hypothesis: HypothesisSpec
    worktree_dir: str
    compiled: bool
    baseline_us: float
    dummy_us: float
    ceiling_speedup: float
    bottleneck_confirmed: bool
    dummy_diff_summary: str
    diagnostic: str


@dataclass(frozen=True)
class OptAttemptRequest:
    """Compact request sent to Node 10 (ImplementOptimization) on initial or retry pass."""

    ablation: DummyAblationResult
    worktree_dir: str
    attempt: int
    previous_error: str


@dataclass(frozen=True)
class OptEvalToken:
    """Pairs the Node 10 attempt request with the deterministic Node 11 outcome."""

    request: OptAttemptRequest
    outcome: HypothesisOutcome


@dataclass(frozen=True)
class OptPatchProposal:
    """Output of Node 10: implemented candidate optimization in isolated worktree."""

    ablation: DummyAblationResult
    worktree_dir: str
    patch_file: str
    attempt: int
    optimization_summary: str


@dataclass(frozen=True)
class HypothesisOutcome:
    """Terminal result of one hypothesis (after Node 9 skip or Node 10<->11 exit)."""

    chunk_index: int
    chunk_name: str
    hyp_index: int
    hyp_name: str
    kind: str
    title: str
    code_snippet: str
    research_summary: str
    report_path: str
    worktree_dir: str
    patch_file: str
    bottleneck_confirmed: bool
    baseline_us: float
    dummy_us: float
    ceiling_speedup: float
    optimization_attempted: bool
    succeeded: bool
    compiled: bool
    accuracy_passed: bool
    optimized_us: float
    operator_speedup: float
    ub_delta_bytes: int
    attempts_used: int
    optimization_description: str
    bottleneck_sentence: str
    success_sentence: str
    diagnostic: str
    model_speedup_note: str = "Evaluated after Merge in final 12-layer model benchmark."

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HypothesisOutcome:
        return cls(
            chunk_index=int(data["chunk_index"]),
            chunk_name=str(data["chunk_name"]),
            hyp_index=int(data["hyp_index"]),
            hyp_name=str(data["hyp_name"]),
            kind=str(data.get("kind", "speedup")),
            title=str(data["title"]),
            code_snippet=str(data.get("code_snippet", "")),
            research_summary=str(data.get("research_summary", "")),
            report_path=str(data["report_path"]),
            worktree_dir=str(data.get("worktree_dir", "")),
            patch_file=str(data.get("patch_file", "")),
            bottleneck_confirmed=bool(data["bottleneck_confirmed"]),
            baseline_us=float(data["baseline_us"]),
            dummy_us=float(data["dummy_us"]),
            ceiling_speedup=float(data["ceiling_speedup"]),
            optimization_attempted=bool(data["optimization_attempted"]),
            succeeded=bool(data["succeeded"]),
            compiled=bool(data["compiled"]),
            accuracy_passed=bool(data["accuracy_passed"]),
            optimized_us=float(data["optimized_us"]),
            operator_speedup=float(data["operator_speedup"]),
            ub_delta_bytes=int(data.get("ub_delta_bytes", 0)),
            attempts_used=int(data.get("attempts_used", 0)),
            optimization_description=str(data.get("optimization_description", "")),
            bottleneck_sentence=str(data.get("bottleneck_sentence", "")),
            success_sentence=str(data.get("success_sentence", "")),
            diagnostic=str(data.get("diagnostic", "")),
            model_speedup_note=str(
                data.get(
                    "model_speedup_note",
                    "Evaluated after Merge in final 12-layer model benchmark.",
                )
            ),
        )


@dataclass(frozen=True)
class AllHypothesesSummary:
    """Fan-in collection of every hypothesis evaluated across every chunk."""

    profile: ProfileSummary
    outcomes: tuple[HypothesisOutcome, ...]
    child_run_dirs: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class MergeStepRecord:
    """One incremental patch-merge attempt recorded by Node 12."""

    hyp_id: str
    action: str  # "applied" | "applied_after_ub_relief" | "skipped_conflict" | "skipped_regression"
    merged_us: float
    speedup_vs_baseline: float
    ub_used_bytes: int
    note: str


@dataclass(frozen=True)
class MergeResult:
    """Output of Node 12: final merged kernel workspace + merge trace."""

    summary: AllHypothesesSummary
    merged_workspace_dir: str
    applied_hypotheses: tuple[str, ...]
    ub_relief_invocations: int
    baseline_us: float
    merged_us: float
    final_operator_speedup: float
    final_ub_used_bytes: int
    steps: tuple[MergeStepRecord, ...]


@dataclass(frozen=True)
class ModelBenchmarkResult:
    """Output of Node 13: enclosing model (e.g. 12-layer GLM) end-to-end benchmark."""

    merge: MergeResult
    baseline_model_ms: float
    optimized_model_ms: float
    model_speedup: float
    benchmark_log: str
    skipped: bool = False
