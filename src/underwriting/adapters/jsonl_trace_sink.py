"""Appends trace events to ``<directory>/<case_id>.jsonl``: the long-term audit memory.

Append-only: a re-run of the same case adds a new trace (a new ``trace_id``)
rather than rewriting history. Nothing in the pipeline reads these files back
during a run, so they cannot leak stale data into a decision (ADR-0001).

The case ID becomes a file name. ``RawApplication`` already restricts it to safe
characters; ``path_for`` checks again, so no caller can write outside the directory.
"""

from pathlib import Path

from underwriting.observability.trace_event import TraceEvent


class JsonlTraceSink:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def path_for(self, case_id: str) -> Path:
        """The case's trace file. Raises ``ValueError`` if it would fall outside the directory."""
        path = self._directory / f"{case_id}.jsonl"
        if not path.resolve().is_relative_to(self._directory.resolve()):
            raise ValueError("case ID resolves to a file outside the trace directory")
        return path

    def emit(self, event: TraceEvent) -> None:
        path = self.path_for(event.case_id)
        self._directory.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(event.model_dump_json() + "\n")
