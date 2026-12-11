"""Viewer sink actor for opening the generated final Report.md."""

from __future__ import annotations

from wfpy import File, Port, viewer


@viewer(action_name="open", inputs=["Report"], viewType="markdown")
class ReportViewer:
    """Presents the final Markdown optimization report in wfpy IDE / CLI runs."""

    class Ports:
        Report = Port[File](direction="in", ext=".md")
