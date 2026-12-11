"""Verify wfpy static graph plans and skill resolution for all workflows."""

from __future__ import annotations

import json
import os
import subprocess
import sys

from lib.paths import REPO_ROOT


def _run_wfpy(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["ASCEND_OPT_TRANSPORT"] = "mock"
    return subprocess.run(
        [sys.executable, "-m", "wfpy.cli", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_wfpy_plan_exports_valid_graphs() -> None:
    for rel_path, wf_name, expected_min_nodes in (
        ("src/optimize_operator.py", "optimize_operator", 7),
        ("src/optimize_from_owned.py", "optimize_from_owned", 7),
        ("src/workflows/prep_and_own.py", "prep_and_own", 9),
        ("src/workflows/profile_and_split.py", "profile_and_split", 5),
        ("src/workflows/chunk_research_and_hyp.py", "chunk_research_and_hyp", 9),
        ("src/workflows/hypothesis_eval.py", "hypothesis_eval", 9),
        ("src/workflows/merge_and_report.py", "merge_and_report", 5),
    ):
        proc = _run_wfpy("plan", rel_path, "--workflow", wf_name, "--format", "graph")
        assert proc.returncode == 0, f"plan failed for {rel_path}: {proc.stderr}"
        data = json.loads(proc.stdout)
        nodes = [
            n for n in data["graph"]["nodes"] if n.get("kind") not in {"wf-input", "wf-output"}
        ]
        assert len(nodes) >= expected_min_nodes, (
            f"{wf_name} had {len(nodes)} nodes, expected >= {expected_min_nodes}"
        )
        assert len(data["graph"]["edges"]) >= expected_min_nodes


def test_wfpy_skills_resolves_all_project_skills() -> None:
    proc = _run_wfpy("skills", "src/optimize_operator.py", "--json")
    assert proc.returncode == 0, f"skills failed: {proc.stderr}"
    data = json.loads(proc.stdout)
    found = {item["name"] for item in data.get("skills", [])}
    expected = {
        "define-workload",
        "reproduce-perf",
        "build-owned-acl",
        "profile-operator",
        "split-chunks",
        "web-research",
        "chunk-research",
        "hypothesize-opt",
        "dummy-ablation",
        "implement-opt",
        "merge-patches",
        "ub-relief",
    }
    missing = expected - found
    assert not missing, f"Missing project skills in wfpy resolution: {missing}"
