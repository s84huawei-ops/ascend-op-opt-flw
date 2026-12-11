"""Dynamic wfpy child-workflow generation and execution for variable fan-out.

Follows wfpy's official ``examples/advanced/03_data_shaped_workflow.py`` pattern:
generates a bounded ``@workflow(max_workers=N)`` Python module with one worker
branch per planned chunk or hypothesis, executes it in a clean child process via
``python -m wfpy.cli run`` (preventing any in-process graph-builder contention
across concurrent actors), and reads back structured outputs from ``run.wf-run.json``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from lib.config import load_runtime_config
from lib.models import (
    ChunkPlan,
    HypothesisOutcome,
    HypothesisPlan,
    to_json_dict,
)
from lib.paths import SRC_ROOT, slugify


def _run_child_wfpy_cli(
    gen_file: Path,
    out_dir: Path,
    run_id: str,
    inputs_dict: dict[str, str],
) -> dict[str, list[object]]:
    """Invoke ``python -m wfpy.cli run`` in an isolated subprocess and return outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "wfpy.cli",
        "run",
        str(gen_file),
        "--out-dir",
        str(out_dir),
        "--run-id",
        run_id,
    ]
    for port_name, val in inputs_dict.items():
        cmd.extend(["--input", f"{port_name}={val}"])

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(SRC_ROOT)] + ([existing_pp] if existing_pp else [])
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Child wfpy workflow {gen_file.name} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    run_record_path = out_dir / run_id / "run.wf-run.json"
    if not run_record_path.exists():
        raise FileNotFoundError(f"Expected child run record at {run_record_path}")
    record = json.loads(run_record_path.read_text(encoding="utf-8"))
    outputs: dict[str, list[object]] = record.get("outputs", {})
    return outputs


def run_chunks_child_workflow(
    chunk_plan: ChunkPlan,
    child_work_root: Path,
) -> tuple[list[HypothesisOutcome], str]:
    """Generate and execute a child wfpy graph with one parallel branch per chunk."""
    cfg = load_runtime_config()
    child_work_root.mkdir(parents=True, exist_ok=True)
    out_dir = child_work_root / "wf-child-chunks"
    run_id = "chunks-fanout"

    if not chunk_plan.chunks:
        return [], str(out_dir / run_id)

    inputs_dict: dict[str, str] = {}
    wf_input_types: list[str] = []
    wf_output_types: list[str] = []
    body_lines: list[str] = []

    for chunk in chunk_plan.chunks:
        tag = f"chunk_{chunk.chunk_index:02d}_{slugify(chunk.chunk_name, 16).replace('-', '_')}"
        in_port = f"In_{tag}"
        out_port = f"Out_{tag}"
        payload_file = child_work_root / f"{tag}_input.json"
        payload_file.write_text(
            json.dumps(
                {
                    "profile": to_json_dict(chunk_plan.profile),
                    "chunk": to_json_dict(chunk),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        inputs_dict[in_port] = str(payload_file)
        wf_input_types.append(f'"{in_port}": str')
        wf_output_types.append(f'"{out_port}": str')
        body_lines.append(f"    branch_{tag} = chunk_research_and_hyp()")
        body_lines.append(f'    connect("{in_port}", branch_{tag}.ChunkPayloadPath)')
        body_lines.append(f'    connect(branch_{tag}.ChunkOutcomesPath, "{out_port}")')

    module_code = (
        "from wfpy import connect, workflow\n"
        "from workflows.chunk_research_and_hyp import chunk_research_and_hyp\n\n"
        f"@workflow(\n"
        f"    inputs={{{', '.join(wf_input_types)}}},\n"
        f"    outputs={{{', '.join(wf_output_types)}}},\n"
        f"    max_workers={cfg.max_workers},\n"
        f")\n"
        "def generated_chunks_fanout() -> None:\n" + "\n".join(body_lines) + "\n"
    )
    gen_file = child_work_root / "generated_chunks_fanout.py"
    gen_file.write_text(module_code, encoding="utf-8")

    outputs = _run_child_wfpy_cli(gen_file, out_dir, run_id, inputs_dict)

    all_outcomes: list[HypothesisOutcome] = []
    for chunk in chunk_plan.chunks:
        tag = f"chunk_{chunk.chunk_index:02d}_{slugify(chunk.chunk_name, 16).replace('-', '_')}"
        out_port = f"Out_{tag}"
        tokens = outputs.get(out_port, [])
        if not tokens:
            continue
        outcomes_file = Path(str(tokens[0]))
        if outcomes_file.exists():
            raw_list = json.loads(outcomes_file.read_text(encoding="utf-8"))
            for item in raw_list:
                all_outcomes.append(HypothesisOutcome.from_dict(item))

    return all_outcomes, str(out_dir / run_id)


def run_hypotheses_child_workflow(
    hyp_plan: HypothesisPlan,
    child_work_root: Path,
) -> tuple[list[HypothesisOutcome], str]:
    """Generate and execute a child wfpy graph with one parallel branch per hypothesis."""
    cfg = load_runtime_config()
    child_work_root.mkdir(parents=True, exist_ok=True)
    out_dir = child_work_root / "wf-child-hyps"
    run_id = f"hyps-chunk-{hyp_plan.research.chunk.chunk_index:02d}"

    if not hyp_plan.hypotheses:
        return [], str(out_dir / run_id)

    inputs_dict: dict[str, str] = {}
    wf_input_types: list[str] = []
    wf_output_types: list[str] = []
    body_lines: list[str] = []

    for hyp in hyp_plan.hypotheses:
        tag = f"hyp_{hyp.hyp_index:02d}_{slugify(hyp.hyp_name, 16).replace('-', '_')}"
        in_port = f"In_{tag}"
        out_port = f"Out_{tag}"
        payload_file = child_work_root / f"{tag}_input.json"
        payload_file.write_text(
            json.dumps(
                {
                    "research": to_json_dict(hyp_plan.research),
                    "hypothesis": to_json_dict(hyp),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        inputs_dict[in_port] = str(payload_file)
        wf_input_types.append(f'"{in_port}": str')
        wf_output_types.append(f'"{out_port}": str')
        body_lines.append(f"    branch_{tag} = hypothesis_eval()")
        body_lines.append(f'    connect("{in_port}", branch_{tag}.HypPayloadPath)')
        body_lines.append(f'    connect(branch_{tag}.OutcomePath, "{out_port}")')

    module_code = (
        "from wfpy import connect, workflow\n"
        "from workflows.hypothesis_eval import hypothesis_eval\n\n"
        f"@workflow(\n"
        f"    inputs={{{', '.join(wf_input_types)}}},\n"
        f"    outputs={{{', '.join(wf_output_types)}}},\n"
        f"    max_workers={cfg.max_workers},\n"
        f")\n"
        "def generated_hyps_fanout() -> None:\n" + "\n".join(body_lines) + "\n"
    )
    gen_file = child_work_root / "generated_hyps_fanout.py"
    gen_file.write_text(module_code, encoding="utf-8")

    outputs = _run_child_wfpy_cli(gen_file, out_dir, run_id, inputs_dict)

    outcomes: list[HypothesisOutcome] = []
    for hyp in hyp_plan.hypotheses:
        tag = f"hyp_{hyp.hyp_index:02d}_{slugify(hyp.hyp_name, 16).replace('-', '_')}"
        out_port = f"Out_{tag}"
        tokens = outputs.get(out_port, [])
        if not tokens:
            continue
        outcome_file = Path(str(tokens[0]))
        if outcome_file.exists():
            raw = json.loads(outcome_file.read_text(encoding="utf-8"))
            outcomes.append(HypothesisOutcome.from_dict(raw))

    return outcomes, str(out_dir / run_id)
