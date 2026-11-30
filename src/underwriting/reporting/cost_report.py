"""Cost and latency analysis computed from trace events (plan: cost and latency budgeting).

Every figure comes from the traces, so the report reconciles with what was
actually billed and measured. The decision rule for real-time versus batch was
written in the plan before any run, so the verdict cannot be reverse-engineered.
"""

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from underwriting.observability.pricing import call_cost_usd
from underwriting.observability.trace_event import TraceEvent

# Budgets and decision rule, copied from docs/PLAN.md (set before building).
BUDGET_COST_PER_CASE_USD = 0.05
BUDGET_LATENCY_PER_CASE_MS = 20_000.0
REALTIME_P95_LIMIT_MS = 5_000.0
CASES_PER_MONTH = 10_000
BATCH_DISCOUNT = 0.5  # Message Batches API bills at 50% of standard prices
COMPARISON_MODEL = "claude-haiku-5-5"


@dataclass(frozen=True, slots=True)
class AgentStats:
    agent: str
    calls: int
    mean_input_tokens: float
    mean_output_tokens: float
    mean_cost_usd: float
    mean_duration_ms: float
    latency_share: float  # this agent's share of all measured time, 0..1


@dataclass(frozen=True, slots=True)
class CaseStats:
    trace_id: str
    case_id: str
    decision: str | None
    spans: int
    duration_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    comparison_cost_usd: float  # same tokens repriced on COMPARISON_MODEL


@dataclass(frozen=True, slots=True)
class CostReport:
    agents: tuple[AgentStats, ...]
    cases: tuple[CaseStats, ...]
    mean_cost_per_case_usd: float
    mean_comparison_cost_per_case_usd: float
    mean_duration_per_case_ms: float
    p95_duration_per_case_ms: float
    slowest_agent: str


@dataclass(frozen=True, slots=True)
class Verdict:
    realtime_ok: bool
    batch_ok: bool
    monthly_cost_usd: float
    monthly_batch_cost_usd: float
    monthly_comparison_cost_usd: float
    summary: str


def load_events(directory: Path) -> list[TraceEvent]:
    """Read every ``*.jsonl`` trace file in a directory, in file-name order."""
    return [
        TraceEvent.model_validate_json(line)
        for path in sorted(directory.glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile: the smallest value with at least ``fraction`` of values at or below.

    With few cases this is the honest choice: p95 of three cases is the slowest one.
    """
    if not values:
        raise ValueError("percentile of no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def _comparison_cost(event: TraceEvent) -> float:
    return call_cost_usd(COMPARISON_MODEL, event.tokens.input, event.tokens.output)


def agent_stats(events: Iterable[TraceEvent]) -> tuple[AgentStats, ...]:
    by_agent: dict[str, list[TraceEvent]] = defaultdict(list)
    for event in events:
        by_agent[event.agent].append(event)
    total_ms = sum(e.duration_ms for group in by_agent.values() for e in group)
    return tuple(
        AgentStats(
            agent=agent,
            calls=len(group),
            mean_input_tokens=mean(e.tokens.input for e in group),
            mean_output_tokens=mean(e.tokens.output for e in group),
            mean_cost_usd=mean(e.cost_usd for e in group),
            mean_duration_ms=mean(e.duration_ms for e in group),
            latency_share=sum(e.duration_ms for e in group) / total_ms if total_ms else 0.0,
        )
        for agent, group in by_agent.items()
    )


def _decision(group: Sequence[TraceEvent]) -> str | None:
    final = group[-1].output or {}
    decision = final.get("decision")
    return str(decision) if decision is not None else None


def case_stats(events: Iterable[TraceEvent]) -> tuple[CaseStats, ...]:
    """One row per trace (one run of one case). Spans run in sequence, so durations add."""
    by_trace: dict[str, list[TraceEvent]] = defaultdict(list)
    for event in events:
        by_trace[event.trace_id].append(event)
    return tuple(
        CaseStats(
            trace_id=trace_id,
            case_id=group[0].case_id,
            decision=_decision(group),
            spans=len(group),
            duration_ms=sum(e.duration_ms for e in group),
            input_tokens=sum(e.tokens.input for e in group),
            output_tokens=sum(e.tokens.output for e in group),
            cost_usd=sum(e.cost_usd for e in group),
            comparison_cost_usd=sum(_comparison_cost(e) for e in group),
        )
        for trace_id, group in by_trace.items()
    )


def build_report(events: Sequence[TraceEvent]) -> CostReport:
    if not events:
        raise ValueError("no trace events to report on")
    agents = agent_stats(events)
    cases = case_stats(events)
    durations = [case.duration_ms for case in cases]
    return CostReport(
        agents=agents,
        cases=cases,
        mean_cost_per_case_usd=mean(case.cost_usd for case in cases),
        mean_comparison_cost_per_case_usd=mean(case.comparison_cost_usd for case in cases),
        mean_duration_per_case_ms=mean(durations),
        p95_duration_per_case_ms=percentile(durations, 0.95),
        slowest_agent=max(agents, key=lambda a: a.mean_duration_ms).agent,
    )


def verdict(report: CostReport) -> Verdict:
    """Apply the plan's pre-written decision rule to the measured figures."""
    realtime_ok = report.p95_duration_per_case_ms <= REALTIME_P95_LIMIT_MS
    monthly = report.mean_cost_per_case_usd * CASES_PER_MONTH
    monthly_budget = BUDGET_COST_PER_CASE_USD * CASES_PER_MONTH
    batch_ok = monthly <= monthly_budget
    realtime_text = (
        "real-time suitable"
        if realtime_ok
        else f"not real-time (p95 {report.p95_duration_per_case_ms / 1000:.1f} s "
        f"> {REALTIME_P95_LIMIT_MS / 1000:.0f} s limit)"
    )
    batch_text = (
        f"batch suitable (${monthly:,.0f}/month <= ${monthly_budget:,.0f} budget)"
        if batch_ok
        else f"over budget for batch (${monthly:,.0f}/month > ${monthly_budget:,.0f})"
    )
    return Verdict(
        realtime_ok=realtime_ok,
        batch_ok=batch_ok,
        monthly_cost_usd=monthly,
        monthly_batch_cost_usd=monthly * BATCH_DISCOUNT,
        monthly_comparison_cost_usd=report.mean_comparison_cost_per_case_usd * CASES_PER_MONTH,
        summary=f"{realtime_text}; {batch_text}",
    )


def render_report(report: CostReport, outcome: Verdict) -> str:
    rule = "-" * 92
    lines = [
        "Per agent (mean per call)",
        rule,
        f"{'agent':<22}{'calls':>6}{'tok in':>9}{'tok out':>9}{'cost $':>11}"
        f"{'ms':>9}{'share of time':>16}",
        rule,
    ]
    lines += [
        f"{a.agent:<22}{a.calls:>6}{a.mean_input_tokens:>9.0f}{a.mean_output_tokens:>9.0f}"
        f"{a.mean_cost_usd:>11.6f}{a.mean_duration_ms:>9.0f}{a.latency_share:>15.0%}"
        for a in report.agents
    ]
    lines += [
        "",
        "Per case",
        rule,
        f"{'case':<9}{'decision':<16}{'spans':>6}{'seconds':>9}{'tok in':>9}{'tok out':>9}"
        f"{'cost $':>11}{'Haiku 5.5 $':>13}",
        rule,
    ]
    lines += [
        f"{c.case_id:<9}{c.decision or '-':<16}{c.spans:>6}{c.duration_ms / 1000:>9.1f}"
        f"{c.input_tokens:>9}{c.output_tokens:>9}{c.cost_usd:>11.6f}{c.comparison_cost_usd:>13.6f}"
        for c in report.cases
    ]
    lines += [
        rule,
        f"mean cost per case      ${report.mean_cost_per_case_usd:.4f}   "
        f"(budget ${BUDGET_COST_PER_CASE_USD:.2f})",
        f"mean latency per case   {report.mean_duration_per_case_ms / 1000:.1f} s   "
        f"p95 {report.p95_duration_per_case_ms / 1000:.1f} s   "
        f"(budget {BUDGET_LATENCY_PER_CASE_MS / 1000:.0f} s; real-time limit "
        f"{REALTIME_P95_LIMIT_MS / 1000:.0f} s)",
        f"slowest agent           {report.slowest_agent}",
        f"at {CASES_PER_MONTH:,} cases/month     ${outcome.monthly_cost_usd:,.2f} standard   "
        f"${outcome.monthly_batch_cost_usd:,.2f} via Batches API   "
        f"${outcome.monthly_comparison_cost_usd:,.2f} if Haiku 5.5 (same tokens)",
        "",
        f"verdict: {outcome.summary}",
    ]
    return "\n".join(lines)
