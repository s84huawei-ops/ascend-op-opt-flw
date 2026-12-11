"""Source actor emitting the target operator JSON configuration file once."""

from __future__ import annotations

from wfpy import File, Port, source


@source(viewType="json")
class ConfigSource:
    """Emits the operator optimization config JSON file at workflow startup."""

    path: File

    class Ports:
        Out = Port[File](direction="out", ext=".json")
