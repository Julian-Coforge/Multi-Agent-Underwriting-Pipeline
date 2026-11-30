"""Cost and latency figures from known trace events, and the pre-written decision rule."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from underwriting.observability.trace_event import TokenUsage, TraceEvent, TraceStatus
from underwriting.reporting.cost_report import (
    BATCH_DISCOUNT,
    CASES_PER_MONTH,
    CostReport,
    agent_stats,
    build_report,
    case_stats,
    load_events,
    percentile,
    render_report,
    verdict,
)


def _event(
    trace_id: str,
    agent: str,
    duration_ms: float,
    cost_usd: float,
    output: dict[str, object] | None = None,
) -> TraceEvent:
    return TraceEvent(
        trace_id=trace_id,
        case_id=f"case-{trace_id}",
        span_id="01",
        step=agent.removesuffix("_agent"),
        agent=agent,
        attempt=1,
        status=TraceStatus.OK,
        input={},
        output=output if output is not None else {},
        duration_ms=duration_ms,
        tokens=TokenUsage.of(1000, 200),
        cost_usd=cost_usd,
        model="claude-opus-5-5",
        prompt_version="v1",
        error=None,
        timestamp=datetime(2026, 12, 1, tzinfo=UTC),
    )


# Two cases, two agents each: case A takes 3 s, case B takes 5 s.
EVENTS = [
    _event("a", "intake_agent", 1000.0, 0.01),
    _event("a", "recommendation_agent", 2000.0, 0.02, {"decision": "approve"}),
    _event("b", "intake_agent", 2000.0, 0.01),
    _event("b", "recommendation_agent", 3000.0, 0.03, {"decision": "deny"}),
]
REPORT = build_report(EVENTS)


def _report_with(p95_ms: float, cost_per_case: float) -> CostReport:
    return CostReport(
        agents=REPORT.agents,
        cases=REPORT.cases,
        mean_cost_per_case_usd=cost_per_case,
        mean_comparison_cost_per_case_usd=0.001,
        mean_duration_per_case_ms=p95_ms,
        p95_duration_per_case_ms=p95_ms,
        slowest_agent="recommendation_agent",
    )


# ---------- percentile ----------
@pytest.mark.parametrize(
    ("values", "expected"),
    [([5.0], 5.0), ([1.0, 2.0, 3.0], 3.0), ([float(n) for n in range(1, 101)], 95.0)],
    ids=["single", "three_values_takes_max", "hundred_values"],
)
def test_percentile_95_uses_nearest_rank(values: list[float], expected: float) -> None:
    assert percentile(values, 0.95) == expected


def test_percentile_of_no_values_raises() -> None:
    with pytest.raises(ValueError, match="no values"):
        percentile([], 0.95)


# ---------- per agent ----------
def test_agent_stats_counts_calls_per_agent() -> None:
    assert [a.calls for a in agent_stats(EVENTS)] == [2, 2]


def test_agent_stats_averages_duration() -> None:
    assert agent_stats(EVENTS)[1].mean_duration_ms == 2500.0


def test_agent_stats_latency_shares_sum_to_one() -> None:
    assert sum(a.latency_share for a in agent_stats(EVENTS)) == pytest.approx(1.0)


# ---------- per case ----------
def test_case_stats_adds_span_durations() -> None:
    assert [c.duration_ms for c in case_stats(EVENTS)] == [3000.0, 5000.0]


def test_case_stats_adds_span_costs() -> None:
    assert case_stats(EVENTS)[1].cost_usd == pytest.approx(0.04)


def test_case_stats_reads_decision_from_last_span() -> None:
    assert [c.decision for c in case_stats(EVENTS)] == ["approve", "deny"]


def test_case_stats_without_decision_reports_none() -> None:
    assert case_stats([_event("c", "intake_agent", 1.0, 0.0)])[0].decision is None


def test_case_stats_reprices_tokens_on_haiku() -> None:
    # 2 spans x (1000 x $0.10 + 200 x $0.50) / 1M
    assert case_stats(EVENTS)[0].comparison_cost_usd == pytest.approx(0.0004)


# ---------- report ----------
def test_build_report_mean_cost_per_case() -> None:
    assert REPORT.mean_cost_per_case_usd == pytest.approx(0.035)


def test_build_report_p95_latency_is_slowest_of_two() -> None:
    assert REPORT.p95_duration_per_case_ms == 5000.0


def test_build_report_names_slowest_agent() -> None:
    assert REPORT.slowest_agent == "recommendation_agent"


def test_build_report_without_events_raises() -> None:
    with pytest.raises(ValueError, match="no trace events"):
        build_report([])


# ---------- verdict (decision rule from docs/PLAN.md) ----------
def test_verdict_p95_over_five_seconds_is_not_realtime() -> None:
    assert verdict(_report_with(p95_ms=5001.0, cost_per_case=0.03)).realtime_ok is False


def test_verdict_p95_at_five_seconds_is_realtime() -> None:
    assert verdict(_report_with(p95_ms=5000.0, cost_per_case=0.03)).realtime_ok is True


def test_verdict_within_cost_budget_is_batch_suitable() -> None:
    assert verdict(_report_with(p95_ms=9000.0, cost_per_case=0.05)).batch_ok is True


def test_verdict_over_cost_budget_is_not_batch_suitable() -> None:
    assert verdict(_report_with(p95_ms=9000.0, cost_per_case=0.051)).batch_ok is False


def test_verdict_projects_monthly_cost() -> None:
    outcome = verdict(_report_with(p95_ms=9000.0, cost_per_case=0.03))

    assert outcome.monthly_cost_usd == pytest.approx(0.03 * CASES_PER_MONTH)


def test_verdict_batch_cost_is_half_of_standard() -> None:
    outcome = verdict(_report_with(p95_ms=9000.0, cost_per_case=0.03))

    assert outcome.monthly_batch_cost_usd == pytest.approx(
        outcome.monthly_cost_usd * BATCH_DISCOUNT
    )


@pytest.mark.parametrize(
    ("p95_ms", "cost", "expected"),
    [
        (9000.0, 0.03, "not real-time (p95 9.0 s > 5 s limit); batch suitable"),
        (4000.0, 0.03, "real-time suitable; batch suitable"),
        (9000.0, 0.09, "over budget for batch"),
    ],
    ids=["batch_only", "both", "over_budget"],
)
def test_verdict_summary_states_the_outcome(p95_ms: float, cost: float, expected: str) -> None:
    assert expected in verdict(_report_with(p95_ms, cost)).summary


# ---------- render ----------
@pytest.mark.parametrize(
    "expected",
    ["Per agent", "Per case", "case-a", "approve", "slowest agent", "via Batches API", "verdict:"],
    ids=["agent_table", "case_table", "case_id", "decision", "slowest", "batch", "verdict"],
)
def test_render_report_shows(expected: str) -> None:
    assert expected in render_report(REPORT, verdict(REPORT))


# ---------- load ----------
def test_load_events_reads_every_jsonl_line(tmp_path: Path) -> None:
    (tmp_path / "a.jsonl").write_text("".join(e.model_dump_json() + "\n" for e in EVENTS[:2]))
    (tmp_path / "b.jsonl").write_text(EVENTS[2].model_dump_json() + "\n\n")

    assert len(load_events(tmp_path)) == 3
