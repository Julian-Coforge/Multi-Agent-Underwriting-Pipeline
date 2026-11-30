"""Appends trace events to ``<directory>/<case_id>.jsonl``: the long-term audit memory.

Append-only: a re-run of the same case adds a new trace (a new ``trace_id``)
rather than rewriting history. Nothing in the pipeline reads these files back
during a run, so they cannot leak stale data into a decision (ADR-0001).
"""

from pathlib import Path

from underwriting.observability.trace_event import TraceEvent


class JsonlTraceSink:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def path_for(self, case_id: str) -> Path:
        return self._directory / f"{case_id}.jsonl"

    def emit(self, event: TraceEvent) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        with self.path_for(event.case_id).open("a", encoding="utf-8") as file:
            file.write(event.model_dump_json() + "\n")
