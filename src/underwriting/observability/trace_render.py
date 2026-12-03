"""Renders one case's trace events as a plain-text table for the terminal."""

import json
from collections.abc import Sequence

from underwriting.observability.trace_event import TraceEvent

_HEADER = (
    f"{'span':<5}{'step':<16}{'agent':<22}{'try':>4}  {'status':<8}"
    f"{'ms':>9}{'tok in':>9}{'tok out':>9}{'cost $':>11}"
)


def _row(event: TraceEvent) -> str:
    return (
        f"{event.span_id:<5}{event.step:<16}{event.agent:<22}{event.attempt:>4}  "
        f"{event.status.value:<8}{event.duration_ms:>9.0f}{event.tokens.input:>9}"
        f"{event.tokens.output:>9}{event.cost_usd:>11.6f}"
    )


def _detail(event: TraceEvent) -> list[str]:
    lines = [f"       in : {json.dumps(event.input, ensure_ascii=False)}"]
    if event.output is not None:
        lines.append(f"       out: {json.dumps(event.output, ensure_ascii=False)}")
    if event.error is not None:
        lines.append(f"       err: {event.error}")
    if event.fallback_from is not None:
        lines.append(f"       fallback: {event.fallback_from}; answered by {event.model}")
    return lines


def render_trace(events: Sequence[TraceEvent]) -> str:
    """Header, one row per attempt with its input and output underneath, then totals."""
    if not events:
        return "(no trace events)"
    first = events[0]
    rule = "-" * len(_HEADER)
    lines = [f"trace {first.trace_id}  case {first.case_id}", rule, _HEADER, rule]
    for event in events:
        lines.append(_row(event))
        lines.extend(_detail(event))
    lines.append(rule)
    lines.append(
        f"total  {len(events)} spans  {sum(e.duration_ms for e in events):.0f} ms  "
        f"tokens in {sum(e.tokens.input for e in events)} "
        f"out {sum(e.tokens.output for e in events)}  "
        f"cost ${sum(e.cost_usd for e in events):.6f}"
    )
    return "\n".join(lines)
