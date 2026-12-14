# Ascend Operator Optimization Dataflow (`ascend-op-opt-flow`)

Automated, low-context **Ascend C operator optimization** built on [huawei-csl/wfpy](https://github.com/huawei-csl/wfpy) actor-dataflow semantics and inspired by the six-stage [LuKA](https://gitcode.com/RagFull/LuKA) methodology.

Designed specifically to keep **per-agent context tiny** so small, fast models such as **DeepSeek-v4.1-flash** (driven via **CodeAgent** over ACP) or **Gemini CLI** can systematically reproduce, profile, ablate, optimize, merge, and benchmark Ascend NPU kernels across pluggable execution targets.

## Execution Targets & Profiles

Every run JSON config declares both an `agent` connector/model and an `execution` target (`mode`: `local`, `local_docker`, `ssh`, or `ssh_docker`, plus a user-configurable `work_root` or `ASCEND_OPT_WORK_ROOT`):

1. **Variant 1 — CodeAgent inside Docker (`configs/deepseek_v32_sfa_codeagent_docker.json`)**:
   - `wfpy` and `codeagent` run directly inside the Ascend Docker container (`execution.mode = "local"`, `work_root = "/workspace/op_workspace"`).
   - Launch: `./run.sh codeagent-sfa`
2. **Variant 2 — Gemini over `ssh huawei-blue-npu` + Docker (`configs/deepseek_v32_sfa_gemini_ssh_docker.json`)**:
   - `wfpy` and `gemini` run on your workstation while isolated worktrees, builds, `msprof`, and NPU benchmarks execute remotely inside the Docker container on `huawei-blue-npu` under `/home/s84435910/op_workspace` (`execution.mode = "ssh_docker"`). Reports remain local under `reports/`.
   - Set `execution.docker_container` in the JSON config and launch: `./run.sh gemini-sfa`

## Highlights

- **Two entry points**:
  - `src/optimize_operator.py` — full end-to-end flow (Nodes 1–14), starting from operator/workload specification.
  - `src/optimize_from_owned.py` — resume from an already-owned, torch-free Direct-ACL Ascend C operator (Nodes 5–14).
- **Low-context discipline for small models**:
  - Every deterministic step (compile, correctness parity, benchmarking, `msprof` parsing, RAG retrieval, report generation, loop budgeting) is a plain Python `@task`.
  - Independent LLM agents use `stateful=False` and narrow typed contracts (`frozen dataclass` tokens + focused `.wf/skills/<skill>/SKILL.md`).
  - Repair loops (`Node 3 ↔ Node 4`, `Node 10 ↔ Node 11`, `Node 12 Merge ↔ UB-Relief`) use bounded `Schedule`/`Priority` state machines with strict retry budgets.
- **Node 9 input-dependent O(1) LCG dummy-op ablation**:
  - Replaces each target chunk with an $O(1)$ safe, input-dependent LCG stub that blocks compiler DCE on upstream code and constant folding on downstream code.
  - Eliminates non-critical-path hypotheses *before* spending tokens implementing optimizations.
- **NPU-safe concurrency**:
  - `NpuRunner` serializes execution per physical NPU via cross-process file locks across `ASCEND_RT_VISIBLE_DEVICES`, while running hypotheses in isolated workspaces/worktrees.
- **Unified Buffer (UB)-aware Merge**:
  - Incrementally composes winning patches; if combining patches hits UB overflow or pressure regression, triggers a dedicated **UB-relief** enabler micro-cycle.
- **Zero-infra local Paper RAG + dedicated W3 agent**:
  - Runs local pure-Python BM25 search over `papers/` and a dedicated `WebResearchAgent` (W3-only) **in parallel**, then joins both compact results into `ResearchChunkAgent` for low-context synthesis.
- **Structured Markdown reports**:
  ```text
  reports/
    <model>-<operator>/
      Report.md
      01-<chunk-name>/
        00-research.md
        01-<hypothesis-name>.md
        02-<hypothesis-name>.md
      02-<chunk-name>/
        00-research.md
        01-<hypothesis-name>.md
  ```
  `Report.md` contains a one-sentence summary for every hypothesis that passed Node 9 (bottleneck confirmed) and a second sentence for those that succeeded through Node 11/12, plus the Merge table and final 12-layer GLM model benchmark.

## Quick Start

### 1. Local setup & offline verification (no NPU required)

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[rag,dev]"

# Verify wfpy graph plans, skills resolution, and full offline mock run
pytest -v
./run.sh mock-test
```

### 2. Server setup (Ascend NPU + Huawei OpenCode + DeepSeek-v4.1-flash)

```bash
git clone <your-repo-url>
cd ascend-op-opt-flow
pip install -e ".[rag]"

# Verify OpenCode ACP connector
wfpy connectors
wfpy skills src/optimize_operator.py
```

Configure `~/.config/wfpy/connectors.toml` (or edit `.wfpy/connectors.toml`) if your `opencode` binary or model alias differs from `deepseek-v4.1-flash`.

### 3. Run an optimization campaign

Edit a run spec JSON (see `configs/example_glm53_lightning_indexer.json`), place any reference PDFs/notes in `papers/`, and launch:

```bash
# Full pipeline (Nodes 1–14)
ASCEND_OPT_CONFIG=configs/example_glm53_lightning_indexer.json \
ASCEND_OPT_NPU_DEVICES=0,1 \
./run.sh full

# Or start directly from an existing owned Ascend C folder (Nodes 5–14)
ASCEND_OPT_CONFIG=configs/example_glm53_lightning_indexer.json \
ASCEND_OPT_NPU_DEVICES=0,1 \
./run.sh from-owned
```

## Configuration (Environment Variables)

| Variable | Default | Purpose |
|---|---|---|
| `ASCEND_OPT_CONFIG` | `configs/deepseek_v32_sfa_codeagent_docker.json` | Path to target operator/workload JSON spec |
| `ASCEND_OPT_TRANSPORT` | `acp` | wfpy `@agent` transport (`acp` for real runs, `mock` for offline tests) |
| `ASCEND_OPT_CONNECTOR` | from JSON `agent.connector` (default `codeagent`) | ACP connector name (`codeagent`, `gemini`, `opencode`, ...) |
| `ASCEND_OPT_MODEL` | from JSON `agent.model` | Model ID offered by the connector (empty = connector default) |
| `ASCEND_OPT_WORK_ROOT` | from JSON `execution.work_root` | Override workspace directory where builds/worktrees are created |
| `ASCEND_OPT_NPU_DEVICES` | `0` | Comma-separated NPU device IDs available to `NpuRunner` |
| `ASCEND_OPT_MAX_WORKERS` | `4` | Max concurrent branches inside dynamic chunk/hypothesis child workflows |
| `ASCEND_OPT_DRY_RUN_NPU` | `0` | Set to `1` to simulate compile/benchmark without Ascend hardware |
| `ASCEND_OPT_OWN_RETRIES` | `4` | Max repair retries in Node 3 ↔ Node 4 loop |
| `ASCEND_OPT_OPT_RETRIES` | `4` | Max repair retries in Node 10 ↔ Node 11 loop |
| `ASCEND_OPT_UB_RELIEF_RETRIES` | `2` | Max UB-relief enabler attempts in Node 12 Merge |
| `ASCEND_OPT_DUMMY_MIN_SPEEDUP` | `1.03` | Minimum Node 9 ceiling speedup ratio to confirm a bottleneck |
| `ASCEND_OPT_OPT_MIN_SPEEDUP` | `1.01` | Minimum Node 11 operator speedup ratio to accept an optimization |

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete actor-dataflow graph, token schemas, and design invariants.
