"""Markdown report generators for per-chunk research, hypotheses, and main Report.md."""

from __future__ import annotations

from pathlib import Path

from lib.models import (
    HypothesisOutcome,
    ModelBenchmarkResult,
    ResearchBrief,
)


def _ensure_single_sentence(text: str, fallback: str) -> str:
    cleaned = " ".join((text or fallback).strip().split())
    if not cleaned:
        cleaned = fallback
    if cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


def write_chunk_research_md(brief: ResearchBrief) -> Path:
    """Write ``<chunk_dir>/00-research.md``."""
    out_path = Path(brief.research_md_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    findings = "\n".join(f"- {item}" for item in brief.key_findings) or "- None recorded."
    citations = "\n".join(f"- {c}" for c in brief.citations) or "- None recorded."
    content = f"""# Research Brief: {brief.chunk.chunk_index:02d}-{brief.chunk.chunk_name}

- **Kernel file**: `{brief.chunk.file_path}` (lines {brief.chunk.start_line}–{brief.chunk.end_line})
- **Dominant pipe**: `{brief.chunk.dominant_pipe}`
- **Baseline latency**: `{brief.profile.baseline_us:.3f} us` (UB used: `{brief.profile.ub_used_bytes}` / `{brief.profile.ub_capacity_bytes}` bytes)

## Summary

{brief.summary_markdown.strip()}

## Key Findings

{findings}

## Citations (W3 & Local Papers)

{citations}
"""
    out_path.write_text(content, encoding="utf-8")
    return out_path


def write_hypothesis_report_md(
    outcome: HypothesisOutcome,
    *,
    model_speedup_text: str | None = None,
) -> Path:
    """Write ``<chunk_dir>/xx-<hypothesis-name>.md``."""
    out_path = Path(outcome.report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_note = model_speedup_text or outcome.model_speedup_note
    status_label = (
        "SUCCEEDED"
        if outcome.succeeded
        else ("SKIPPED_AFTER_DUMMY_ABLATION" if not outcome.bottleneck_confirmed else "FAILED")
    )
    content = f"""# {outcome.hyp_index:02d} — {outcome.title}

- **Chunk**: `{outcome.chunk_index:02d}-{outcome.chunk_name}`
- **Kind**: `{outcome.kind}`
- **Final Status**: `{status_label}`
- **Attempts Used (Node 10 ↔ 11)**: `{outcome.attempts_used}`

## 1. Analyzed Code Chunk

```cpp
{outcome.code_snippet.strip()}
```

## 2. Research Takeaways (W3 & Paper Catalog)

{outcome.research_summary.strip()}

## 3. Hypothesis Verification (Node 9 — Input-Dependent O(1) LCG Dummy Ablation)

- **Baseline operator latency**: `{outcome.baseline_us:.3f} us`
- **Dummy-op latency**: `{outcome.dummy_us:.3f} us`
- **Ceiling speedup**: `{outcome.ceiling_speedup:.3f}x`
- **Bottleneck confirmed**: `{"YES" if outcome.bottleneck_confirmed else "NO"}`

## 4. Optimization Description

{outcome.optimization_description.strip() or "_Optimization was not implemented because Node 9 did not confirm a significant bottleneck._"}

## 5. Final Speedup (Operator & Full Model)

- **Compiled**: `{outcome.compiled}`
- **Numerical accuracy**: `{outcome.accuracy_passed}`
- **Optimized operator latency**: `{outcome.optimized_us:.3f} us`
- **Operator speedup**: `{outcome.operator_speedup:.3f}x`
- **Unified Buffer delta**: `{outcome.ub_delta_bytes:+d} bytes`
- **Full model (12-layer) speedup**: {model_note}

## 6. Diagnostics

```text
{outcome.diagnostic.strip() or "OK"}
```
"""
    out_path.write_text(content, encoding="utf-8")
    return out_path


def write_main_report_md(model_bench: ModelBenchmarkResult) -> Path:
    """Write ``reports/<model>-<operator>/Report.md`` and backfill model speedup."""
    merge = model_bench.merge
    summary = merge.summary
    run_spec = summary.profile.run_spec
    report_dir = Path(run_spec.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    main_report = report_dir / "Report.md"

    applied_set = set(merge.applied_hypotheses)
    model_line = (
        f"`{model_bench.model_speedup:.3f}x` "
        f"(`{model_bench.baseline_model_ms:.2f} ms` → `{model_bench.optimized_model_ms:.2f} ms`)"
        if not model_bench.skipped
        else "_Model benchmark skipped._"
    )

    # Backfill final model speedup into individual winning hypothesis reports
    for outcome in summary.outcomes:
        hyp_uid = f"{outcome.chunk_index:02d}-{outcome.chunk_name}/{outcome.hyp_index:02d}-{outcome.hyp_name}"
        if hyp_uid in applied_set:
            write_hypothesis_report_md(
                outcome,
                model_speedup_text=f"{model_line} (included in final merged kernel)",
            )

    # Main summary list:
    # - One sentence for every hypothesis that passed Node 9 (bottleneck found)
    # - A second sentence for every hypothesis that succeeded through Node 11/12
    hypothesis_bullets: list[str] = []
    for outcome in sorted(summary.outcomes, key=lambda o: (o.chunk_index, o.hyp_index)):
        if not outcome.bottleneck_confirmed:
            continue
        rel_path = Path(outcome.report_path)
        try:
            rel_link = rel_path.relative_to(report_dir).as_posix()
        except ValueError:
            rel_link = rel_path.name

        s1 = _ensure_single_sentence(
            outcome.bottleneck_sentence,
            (
                f"In chunk `{outcome.chunk_index:02d}-{outcome.chunk_name}`, dummy ablation "
                f"confirmed `{outcome.title}` as a bottleneck with `{outcome.ceiling_speedup:.3f}x` "
                f"ceiling speedup (`{outcome.baseline_us:.2f} us` → `{outcome.dummy_us:.2f} us`)."
            ),
        )
        if outcome.succeeded:
            hyp_uid = (
                f"{outcome.chunk_index:02d}-{outcome.chunk_name}/"
                f"{outcome.hyp_index:02d}-{outcome.hyp_name}"
            )
            merged_tag = (
                "and was merged into the final kernel"
                if hyp_uid in applied_set
                else "as a standalone patch"
            )
            s2 = _ensure_single_sentence(
                outcome.success_sentence,
                (
                    f"Implementing the optimization achieved `{outcome.operator_speedup:.3f}x` "
                    f"operator speedup (`{outcome.optimized_us:.2f} us`, UB `{outcome.ub_delta_bytes:+d} B`) "
                    f"{merged_tag}."
                ),
            )
            hypothesis_bullets.append(
                f"- **[{outcome.chunk_index:02d}-{outcome.chunk_name} / {outcome.hyp_index:02d}-{outcome.hyp_name}]({rel_link})**: {s1} {s2}"
            )
        else:
            hypothesis_bullets.append(
                f"- **[{outcome.chunk_index:02d}-{outcome.chunk_name} / {outcome.hyp_index:02d}-{outcome.hyp_name}]({rel_link})**: {s1}"
            )

    bullets_block = (
        "\n".join(hypothesis_bullets)
        if hypothesis_bullets
        else "_No hypotheses passed Node 9 bottleneck verification._"
    )

    merge_rows = [
        "| Hypothesis | Action | Merged Latency (us) | Speedup vs Baseline | UB Used (B) | Note |",
        "|---|---|---:|---:|---:|---|",
    ]
    for step in merge.steps:
        merge_rows.append(
            f"| `{step.hyp_id}` | `{step.action}` | {step.merged_us:.3f} | "
            f"{step.speedup_vs_baseline:.3f}x | {step.ub_used_bytes} | {step.note} |"
        )
    if len(merge_rows) == 2:
        merge_rows.append("| _none_ | - | - | - | - | No winning patches to merge |")

    content = f"""# Optimization Report: `{run_spec.model_name}` / `{run_spec.operator_name}`

- **Reference API**: `{run_spec.reference_api}`
- **Target SoC**: `{run_spec.soc_version}`
- **Baseline operator latency**: `{merge.baseline_us:.3f} us`
- **Final merged operator latency**: `{merge.merged_us:.3f} us` (**`{merge.final_operator_speedup:.3f}x`**)
- **Final UB usage**: `{merge.final_ub_used_bytes}` / `{run_spec.ub_capacity_bytes}` bytes (UB-relief cycles used: `{merge.ub_relief_invocations}`)
- **Enclosing model benchmark (12-layer)**: {model_line}

## Confirmed Bottlenecks & Winning Optimizations

> One sentence for every hypothesis that passed Node 9 (bottleneck confirmed); a second sentence for hypotheses that succeeded through Node 11/12.

{bullets_block}

## Merge & Unified Buffer Composition Trace (Node 12)

{chr(10).join(merge_rows)}

## Enclosing Model Benchmark Log (Node 13)

```text
{model_bench.benchmark_log.strip() or "No log output."}
```
"""
    main_report.write_text(content, encoding="utf-8")
    return main_report
