# Architecture: `ascend-op-opt-flow`

## Design Goals

1. **Low Context per Agent**: Each `@agent` actor solves a single bounded subproblem with `stateful=False` (or bounded `context_budget=6` inside repair loops) and loads one focused skill from `.wf/skills/<skill>/SKILL.md`.
2. **Deterministic Control Plane**: Compilation, accuracy checks, NPU benchmarking, `msprof` counter parsing, RAG retrieval, ID assignment, loop budgets, and report formatting all run inside deterministic Python `@task` actors.
3. **Pluggable Execution Targets & NPU Isolation**: Every run declares an `ExecutionTarget` (`local`, `local_docker`, `ssh`, or `ssh_docker`) with a user-chosen `work_root`. CodeAgent runs directly inside a Docker container (`mode="local"`), while Gemini runs from a local host against `ssh huawei-blue-npu` + `docker exec` under `/home/s84435910/op_workspace` (`mode="ssh_docker"`), keeping generated child graphs and Markdown reports locally. `NpuRunner` enforces exclusive per-device locks across `ASCEND_RT_VISIBLE_DEVICES`.
4. **Two Entry Points**:
   - `src/optimize_operator.py` (Nodes 1–14): full LuKA-inspired preparation + optimization.
   - `src/optimize_from_owned.py` (Nodes 5–14): starts directly from an existing owned Direct-ACL operator directory.

## End-to-End Actor-Dataflow Graph

```text
[Entry 1: optimize_operator.py]
  ConfigSource -> PrepareWorkspace -> prep_and_own (Nodes 1–4)
                                         |
                                         v
[Entry 2: optimize_from_owned.py] -> profile_and_split (Nodes 5–6)
                                         |
                                         v
                                   DispatchChunks (dynamic wfpy child graph, max_workers=W)
                                     ├── chunk_01: PrepareChunkResearch
                                     │              ├─> RunRagQuery (papers/ BM25) ──┐
                                     │              └─> WebResearchAgent (W3 only) ──┴─> MergeResearchInputs
                                     │              -> Node 7 (ResearchChunkAgent) -> Node 8 (Hypotheses)
                                     │              -> AssignHypothesisIds -> DispatchHypotheses (child graph)
                                     │                   ├── hyp_01: Node 9 (LCG Dummy Ceiling)
                                     │                   │            └─ if bottleneck -> Node 10 <-> Node 11 (Verify)
                                     │                   │            -> WriteHypothesisReport (01-*.md)
                                     │                   └── hyp_02: ...
                                     └── chunk_02: ...
                                         |
                                         v
                                   merge_and_report (Nodes 12–14)
                                     ├── Node 12: Greedy Merge <-> UB-Relief Micro-Loop
                                     ├── Node 13: 12-Layer Model Benchmark (baseline vs merged)
                                     └── Node 14: WriteMainReport (Report.md) -> ReportViewer
```

## Node-by-Node Mapping

| Node | Actor | Kind | Responsibility |
|---:|---|---|---|
| 0 | `ConfigSource` / `PrepareWorkspace` | `@source` / `@task` | Loads target JSON config, initializes workspace and `reports/<model>-<operator>/` |
| 1 | `DefineWorkload` | `@agent` | Defines shapes/dtypes/layouts, locates CANN source, checks reference outputs |
| 2 | `ReproducePerf` + `VerifyRepro` | `@agent` + `@task` | Identifies exact dispatch specialization and verifies ±5% performance parity |
| 3 | `OwnLoopDispatch` + `BuildOwnedAcl` | `@task` + `@agent` | Extracts self-contained atomic Ascend C source + Direct-ACL launch + build script |
| 4 | `VerifyOwnedAcl` | `@task` | Fail-fast gate: build → torch-free launch → accuracy → parity; routes retries to Node 3 (`max_retries`) |
| 5 | `DesignMeasurement` + `RunProfiler` | `@agent` + `@task` | Creates repeatable timing/profiling harness; runs `msprof` and parses pipe counters (MTE2, Vector, Cube, Scalar, FixPipe, UB) |
| 6 | `SplitChunks` | `@agent` | Splits owned Ascend C kernel into logical, non-overlapping chunks informed by `ProfileSummary` |
| 7 | `PrepareChunkResearch` + `RunRagQuery` + `WebResearchAgent` + `MergeResearchInputs` + `ResearchChunkAgent` | `@task` + `@task` + `@agent` + `@task` + `@agent` | Runs local BM25 `papers/` RAG and dedicated W3 `WebResearchAgent` in parallel, joins their outputs, and synthesizes `00-research.md` (`ResearchBrief`) |
| 8 | `GenerateHypotheses` + `AssignHypothesisIds` | `@agent` + `@task` | Proposes concrete per-chunk hypotheses (`speedup` or `ub_relief`) with deterministic `01-..`, `02-..` IDs |
| 9 | `WriteDummyOp` + `VerifyDummyAblation` | `@agent` + `@task` | Replaces chunk with safe, input-dependent $O(1)$ LCG dummy (blocks upstream DCE & downstream constant folding); measures ceiling speedup |
| 10 | `OptLoopDispatch` + `ImplementOptimization` | `@task` + `@agent` | Implements optimization patch in isolated worktree for confirmed bottlenecks |
| 11 | `VerifyOptimization` + `WriteHypothesisReport` | `@task` | Fail-fast gate: `compile` → `numerical accuracy` → `operator speedup` + UB delta; retries Node 10 up to `max_retries`; writes `xx-<name>.md` |
| 12 | `MergeController` + `MergePatches` + `UbReliefAgent` | `@task` + `@agent` + `@agent` | Greedy composition of winning patches; on UB overflow/pressure triggers UB-relief enabler loop |
| 13 | `RunModelBenchmark` | `@task` | Runs enclosing model benchmark (e.g. 12-layer GLM ~10 min) on baseline vs final merged kernel via `NpuRunner` |
| 14 | `WriteMainReport` + `ReportViewer` | `@task` + `@viewer` | Writes `Report.md` (1 sentence for every Node 9 bottleneck, 2nd sentence for every Node 11/12 success, Merge table, model speedup) |

## Key Invariants (from `wfpy` skills)

- **One actor per file** under `src/tasks/`, `src/agents/`, `src/sources/`, `src/viewers/`, `src/workflows/`, and thin top-level files under `src/`.
- **Frozen dataclasses** for all non-file tokens (never return bare dicts except as explicit multi-port maps).
- **Explicit `direction=` and `ext=`** on every `Port` and boundary `File(ext=...)`.
- **`Schedule` + `Priority`** on every loop controller (`VerifyOwnedAcl`, `VerifyOptimization`, `MergeController`) so every cycle is strictly bounded and always reaches a terminal writer.
- **Cross-process `NpuRunner`** locks ensure benchmarks never interfere on the same NPU card, even across concurrent `wfpy` child graphs.
