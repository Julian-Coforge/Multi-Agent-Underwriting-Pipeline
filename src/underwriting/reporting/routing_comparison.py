"""Compare model-routing configurations on cost, latency and decisions (M9, optional extra).

Each configuration is one folder of JSONL traces from running the same sample
applications with a different step-to-model plan (all Opus, mixed, all Haiku).
Figures are computed with the M6 cost report, so they reconcile with ``uw report``.

Decisions are compared as **decision agreement** with a baseline configuration:
the share of applications on which a configuration reached the same decision.
It is not accuracy. The sample has no labelled ground truth beyond three
hand-written applications, so agreement shows consistency with the baseline only.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from underwriting.observability.trace_event import TraceEvent
from underwriting.reporting.cost_report import (
    CASES_PER_MONTH,
    REALTIME_P95_LIMIT_MS,
    build_report,
)
from underwriting.steps import STEPS

NO_DECISION = "none"


@dataclass(frozen=True, slots=True)
class ConfigurationSummary:
    name: str
    models_by_step: tuple[tuple[str, str], ...]  # (step, model), in pipeline order
    cases: int
    mean_cost_per_case_usd: float
    mean_duration_per_case_ms: float
    p95_duration_per_case_ms: float
    decisions: tuple[tuple[str, str], ...]  # (case_id, decision), sorted by case_id

    @property
    def monthly_cost_usd(self) -> float:
        return self.mean_cost_per_case_usd * CASES_PER_MONTH


@dataclass(frozen=True, slots=True)
class DecisionAgreement:
    configuration: str
    matched: int
    compared: int
    differences: tuple[tuple[str, str, str], ...]  # (case_id, baseline, this configuration)


def latest_trace_per_case(events: Iterable[TraceEvent]) -> list[TraceEvent]:
    """Keep only the last trace of each case, so a re-run replaces, not averages, a run.

    Trace files are append-only (one new trace per run), so the trace seen last
    for a case is its most recent run.
    """
    ordered = list(events)
    latest = {event.case_id: event.trace_id for event in ordered}
    return [event for event in ordered if latest[event.case_id] == event.trace_id]


def _models_by_step(events: Sequence[TraceEvent]) -> tuple[tuple[str, str], ...]:
    """The model that answered each step; ``mixed`` if a step was answered by several."""
    seen: dict[str, set[str]] = {}
    for event in events:
        if event.model is not None:
            seen.setdefault(event.step, set()).add(event.model)
    return tuple(
        (step, next(iter(seen[step])) if len(seen[step]) == 1 else "mixed")
        for step in STEPS
        if step in seen
    )


def summarise_configuration(name: str, events: Sequence[TraceEvent]) -> ConfigurationSummary:
    """One configuration's cost, latency and per-case decisions, from its latest traces."""
    latest = latest_trace_per_case(events)
    report = build_report(latest)
    return ConfigurationSummary(
        name=name,
        models_by_step=_models_by_step(latest),
        cases=len(report.cases),
        mean_cost_per_case_usd=report.mean_cost_per_case_usd,
        mean_duration_per_case_ms=report.mean_duration_per_case_ms,
        p95_duration_per_case_ms=report.p95_duration_per_case_ms,
        decisions=tuple(
            sorted((case.case_id, case.decision or NO_DECISION) for case in report.cases)
        ),
    )


def decision_agreement(
    baseline: ConfigurationSummary, candidate: ConfigurationSummary
) -> DecisionAgreement:
    """Compare decisions on the applications both configurations ran."""
    baseline_decisions = dict(baseline.decisions)
    shared = [
        (case_id, baseline_decisions[case_id], decision)
        for case_id, decision in candidate.decisions
        if case_id in baseline_decisions
    ]
    return DecisionAgreement(
        configuration=candidate.name,
        matched=sum(1 for _, ours, theirs in shared if ours == theirs),
        compared=len(shared),
        differences=tuple(row for row in shared if row[1] != row[2]),
    )


def cost_change(baseline_usd: float, candidate_usd: float) -> float | None:
    """Fractional change against the baseline; ``None`` when the baseline cost nothing."""
    if baseline_usd == 0:
        return None
    return (candidate_usd - baseline_usd) / baseline_usd


def _cost_change_text(baseline: ConfigurationSummary, candidate: ConfigurationSummary) -> str:
    if candidate is baseline:
        return "baseline"
    change = cost_change(baseline.mean_cost_per_case_usd, candidate.mean_cost_per_case_usd)
    return "n/a" if change is None else f"{change:+.0%}"


def _agreement_text(baseline: ConfigurationSummary, candidate: ConfigurationSummary) -> str:
    if candidate is baseline:
        return "baseline"
    agreement = decision_agreement(baseline, candidate)
    return f"{agreement.matched}/{agreement.compared}"


def render_comparison(configurations: Sequence[ConfigurationSummary]) -> str:
    """A table of every configuration against the first one (the baseline)."""
    if not configurations:
        raise ValueError("no configurations to compare")
    baseline = configurations[0]
    rule = "-" * 105
    lines = [
        f"Model routing comparison (baseline: {baseline.name})",
        rule,
        f"{'configuration':<16}{'cases':>6}{'cost/case $':>13}{'vs base':>9}{'mean s':>8}"
        f"{'p95 s':>7}{'real-time':>11}{f'$/month @{CASES_PER_MONTH:,}':>17}"
        f"{'decision agreement':>20}",
        rule,
    ]
    lines += [
        f"{c.name:<16}{c.cases:>6}{c.mean_cost_per_case_usd:>13.4f}"
        f"{_cost_change_text(baseline, c):>9}{c.mean_duration_per_case_ms / 1000:>8.1f}"
        f"{c.p95_duration_per_case_ms / 1000:>7.1f}"
        f"{'yes' if c.p95_duration_per_case_ms <= REALTIME_P95_LIMIT_MS else 'no':>11}"
        f"{c.monthly_cost_usd:>17,.2f}{_agreement_text(baseline, c):>20}"
        for c in configurations
    ]
    lines += [rule, "Model per agent"]
    lines += [
        f"  {c.name:<14}" + "  ".join(f"{step}={model}" for step, model in c.models_by_step)
        for c in configurations
    ]
    lines += ["", "Decisions per application"]
    lines += [
        f"  {c.name:<14}" + "  ".join(f"{case}={decision}" for case, decision in c.decisions)
        for c in configurations
    ]
    differences = [
        f"  {c.name:<14}{case}: {theirs} (baseline {ours})"
        for c in configurations[1:]
        for case, ours, theirs in decision_agreement(baseline, c).differences
    ]
    lines += ["", f"Decisions that differ from {baseline.name}"]
    lines += differences or ["  none"]
    lines += [
        "",
        f"Decision agreement = same decision as {baseline.name} on the same applications.",
        "It measures consistency with the baseline, not accuracy: there is no labelled ground",
        f"truth, and {baseline.cases} applications is too few to generalise from.",
    ]
    return "\n".join(lines)
