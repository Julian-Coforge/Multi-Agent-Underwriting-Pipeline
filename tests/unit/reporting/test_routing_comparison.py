"""Comparing routing configurations: cost, latency and decision agreement (M9)."""

from datetime import UTC, datetime

import pytest

from underwriting.model_routing import HAIKU, OPUS
from underwriting.observability.trace_event import TokenUsage, TraceEvent, TraceStatus
from underwriting.reporting.cost_report import CASES_PER_MONTH
from underwriting.reporting.routing_comparison import (
    NO_DECISION,
    ConfigurationSummary,
    DecisionAgreement,
    cost_change,
    decision_agreement,
    latest_trace_per_case,
    render_comparison,
    summarise_configuration,
)


def _event(
    trace_id: str,
    case_id: str,
    step: str,
    cost_usd: float,
    model: str | None = OPUS,
    decision: str | None = None,
    duration_ms: float = 1000.0,
) -> TraceEvent:
    return TraceEvent(
        trace_id=trace_id,
        case_id=case_id,
        span_id="01",
        step=step,
        agent=f"{step}_agent",
        attempt=1,
        status=TraceStatus.OK,
        input={},
        output={"decision": decision} if decision is not None else {},
        duration_ms=duration_ms,
        tokens=TokenUsage.of(100, 10),
        cost_usd=cost_usd,
        model=model,
        prompt_version=f"{step}_v1",
        error=None,
        timestamp=datetime(2026, 12, 1, tzinfo=UTC),
    )


def _case(trace_id: str, case_id: str, decision: str, cost: float, intake: str) -> list[TraceEvent]:
    return [
        _event(trace_id, case_id, "intake", cost / 2, model=intake),
        _event(trace_id, case_id, "recommendation", cost / 2, decision=decision),
    ]


def _table_row(rendered: str, name: str) -> list[str]:
    return next(line.split() for line in rendered.splitlines() if line.startswith(name))


# Baseline: two cases on Opus at $0.04 each. Mixed: Haiku intake, half the cost,
# and a different decision on APP-002.
OPUS_EVENTS = [
    *_case("o1", "APP-001", "approve", 0.04, OPUS),
    *_case("o2", "APP-002", "deny", 0.04, OPUS),
]
MIXED_EVENTS = [
    *_case("m1", "APP-001", "approve", 0.02, HAIKU),
    *_case("m2", "APP-002", "refer_to_human", 0.02, HAIKU),
]
BASELINE = summarise_configuration("all-opus", OPUS_EVENTS)
MIXED = summarise_configuration("mixed", MIXED_EVENTS)
RENDERED = render_comparison([BASELINE, MIXED])


# ---------- latest_trace_per_case ----------
def test_latest_trace_per_case_keeps_only_the_last_run() -> None:
    rerun = [
        *_case("old", "APP-001", "deny", 0.04, OPUS),
        *_case("new", "APP-001", "approve", 0.04, OPUS),
    ]

    assert {e.trace_id for e in latest_trace_per_case(rerun)} == {"new"}


def test_latest_trace_per_case_keeps_every_case() -> None:
    assert {e.case_id for e in latest_trace_per_case(OPUS_EVENTS)} == {"APP-001", "APP-002"}


# ---------- summarise_configuration ----------
def test_summarise_configuration_counts_cases() -> None:
    assert BASELINE.cases == 2


def test_summarise_configuration_mean_cost_per_case() -> None:
    assert BASELINE.mean_cost_per_case_usd == pytest.approx(0.04)


def test_summarise_configuration_mean_latency_per_case() -> None:
    assert BASELINE.mean_duration_per_case_ms == pytest.approx(2000.0)


def test_summarise_configuration_rerun_does_not_double_count() -> None:
    rerun = [*OPUS_EVENTS, *_case("o3", "APP-001", "approve", 0.08, OPUS)]

    assert summarise_configuration("all-opus", rerun).cases == 2


def test_summarise_configuration_records_model_per_step() -> None:
    assert MIXED.models_by_step == (("intake", HAIKU), ("recommendation", OPUS))


def test_summarise_configuration_step_on_two_models_shows_mixed() -> None:
    events = [
        *_case("a", "APP-001", "approve", 0.02, HAIKU),
        *_case("b", "APP-002", "deny", 0.02, OPUS),
    ]

    assert summarise_configuration("x", events).models_by_step[0] == ("intake", "mixed")


def test_summarise_configuration_ignores_events_without_model() -> None:
    events = [_event("e", "APP-001", "intake", 0.0, model=None, decision="refer_to_human")]

    assert summarise_configuration("x", events).models_by_step == ()


def test_summarise_configuration_records_decision_per_case() -> None:
    assert BASELINE.decisions == (("APP-001", "approve"), ("APP-002", "deny"))


def test_summarise_configuration_case_without_decision_shows_none() -> None:
    events = [_event("e", "APP-001", "intake", 0.01)]

    assert summarise_configuration("x", events).decisions == (("APP-001", NO_DECISION),)


def test_configuration_monthly_cost_scales_mean_cost() -> None:
    assert BASELINE.monthly_cost_usd == pytest.approx(0.04 * CASES_PER_MONTH)


# ---------- decision_agreement ----------
def test_decision_agreement_counts_matches_and_comparisons() -> None:
    assert decision_agreement(BASELINE, MIXED) == DecisionAgreement(
        configuration="mixed",
        matched=1,
        compared=2,
        differences=(("APP-002", "deny", "refer_to_human"),),
    )


def test_decision_agreement_with_itself_is_full() -> None:
    agreement = decision_agreement(BASELINE, BASELINE)

    assert (agreement.matched, agreement.compared) == (2, 2)


def test_decision_agreement_compares_only_shared_cases() -> None:
    partial = summarise_configuration("partial", _case("p", "APP-001", "approve", 0.02, HAIKU))

    assert decision_agreement(BASELINE, partial).compared == 1


# ---------- cost_change ----------
def test_cost_change_half_the_cost_is_minus_half() -> None:
    assert cost_change(0.04, 0.02) == pytest.approx(-0.5)


def test_cost_change_zero_baseline_is_none() -> None:
    assert cost_change(0.0, 0.02) is None


# ---------- render_comparison ----------
def test_render_comparison_fast_configuration_is_real_time() -> None:
    assert _table_row(RENDERED, "all-opus")[6] == "yes"


def test_render_comparison_names_the_baseline() -> None:
    assert "baseline: all-opus" in RENDERED


def test_render_comparison_shows_cost_change_against_baseline() -> None:
    assert "-50%" in RENDERED


def test_render_comparison_shows_decision_agreement() -> None:
    assert "1/2" in RENDERED


def test_render_comparison_lists_each_differing_decision() -> None:
    assert "APP-002: refer_to_human (baseline deny)" in RENDERED


def test_render_comparison_shows_model_per_agent() -> None:
    assert "intake=claude-haiku-5-5" in RENDERED


def test_render_comparison_states_agreement_is_not_accuracy() -> None:
    assert "not accuracy" in RENDERED


def test_render_comparison_identical_decisions_lists_none() -> None:
    rendered = render_comparison([BASELINE, summarise_configuration("again", OPUS_EVENTS)])

    assert "Decisions that differ from all-opus\n  none" in rendered


def test_render_comparison_zero_cost_baseline_shows_not_applicable() -> None:
    free = ConfigurationSummary("free", (), 1, 0.0, 1000.0, 1000.0, (("APP-001", "approve"),))

    assert "n/a" in render_comparison([free, MIXED])


def test_render_comparison_slow_configuration_is_not_real_time() -> None:
    slow = summarise_configuration(
        "slow", [_event("s", "APP-001", "intake", 0.01, duration_ms=9000.0)]
    )

    assert _table_row(render_comparison([slow]), "slow")[6] == "no"


def test_render_comparison_without_configurations_raises() -> None:
    with pytest.raises(ValueError, match="no configurations"):
        render_comparison([])
