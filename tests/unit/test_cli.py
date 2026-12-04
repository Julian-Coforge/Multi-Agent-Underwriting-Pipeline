"""CLI wiring with a scripted model: no network, no key."""

import io
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.fakes import (
    FAKE_MODEL,
    FakeClock,
    RecordingSleeper,
    ReplyByStepLLM,
    ScriptedLLM,
    UnavailableLLM,
)
from tests.samples import ENRICHMENT_REPLY, RECOMMENDATION_REPLY, RISK_REPLY
from underwriting.adapters.azure_openai_llm import AzureOpenAISettings
from underwriting.cli import (
    EXIT_OK,
    EXIT_PERMANENT_FAILURE,
    EXIT_TRANSIENT_FAILURE,
    load_application,
    main,
    run_intake,
)
from underwriting.domain.errors import PermanentError, TransientError
from underwriting.domain.models import RawApplication
from underwriting.ports import LLMClient

APPLICATION = RawApplication(
    application_id="APP-001", submitted_text="text", form_fields={"national_id": "123-45-6789"}
)

EXTRACTION = json.dumps(
    {
        "full_name": "Priya Raman",
        "date_of_birth": "1986-04-12",
        "national_id": "123-45-6789",
        "coverage_type": "home",
        "sum_insured_usd": 420000,
        "property_postcode": "02139",
        "declared_prior_claims": [],
        "missing_fields": [],
    }
)

MISSING = json.dumps({**json.loads(EXTRACTION), "missing_fields": ["date_of_birth"]})


def _write_application(tmp_path: Path) -> Path:
    path = tmp_path / "app.json"
    path.write_text(APPLICATION.model_dump_json())
    return path


# ---------- load_application ----------
def test_load_application_reads_json_file(tmp_path: Path) -> None:
    assert load_application(_write_application(tmp_path)) == APPLICATION


# ---------- run_intake ----------
def test_run_intake_success_returns_exit_ok() -> None:
    assert run_intake(APPLICATION, ScriptedLLM([EXTRACTION]), io.StringIO()) == EXIT_OK


def test_run_intake_masks_national_id_in_output() -> None:
    out = io.StringIO()

    run_intake(APPLICATION, ScriptedLLM([EXTRACTION]), out)

    assert "123-45-6789" not in out.getvalue()


def test_run_intake_prints_token_counts() -> None:
    out = io.StringIO()

    run_intake(APPLICATION, ScriptedLLM([EXTRACTION], input_tokens=712, output_tokens=214), out)

    assert "tokens in 712 out 214 total 926" in out.getvalue()


def test_run_intake_prints_cost() -> None:
    out = io.StringIO()

    run_intake(APPLICATION, ScriptedLLM([EXTRACTION], input_tokens=712, output_tokens=214), out)

    assert "cost $0.007128" in out.getvalue()


def test_run_intake_missing_field_returns_permanent_exit_code() -> None:
    assert run_intake(APPLICATION, ScriptedLLM([MISSING]), io.StringIO()) == EXIT_PERMANENT_FAILURE


def test_run_intake_timeout_returns_transient_exit_code() -> None:
    llm = ScriptedLLM([TransientError("APITimeoutError")])

    assert run_intake(APPLICATION, llm, io.StringIO()) == EXIT_TRANSIENT_FAILURE


# ---------- main ----------
def test_main_run_intake_step_uses_injected_llm(tmp_path: Path) -> None:
    argv = ["run", "--step", "intake", str(_write_application(tmp_path))]

    assert (
        main(
            argv,
            llm_factory=lambda _model, _timeout: ScriptedLLM([EXTRACTION]),
            out=io.StringIO(),
            default_model=lambda: FAKE_MODEL,
        )
        == EXIT_OK
    )


def test_main_without_command_exits_with_usage_error() -> None:
    with pytest.raises(SystemExit):
        main([], llm_factory=lambda _model, _timeout: ScriptedLLM([]), out=io.StringIO())


# ---------- traced enrichment step ----------
TIMEOUTS: list[str | Exception] = [TransientError("APITimeoutError") for _ in range(3)]


def _run_enrichment_step(
    tmp_path: Path, script: list[str | Exception], *flags: str
) -> tuple[int, str]:
    out = io.StringIO()
    argv = ["run", "--step", "enrichment", "--trace-dir", str(tmp_path / "traces"), *flags]
    code = main(
        [*argv, str(_write_application(tmp_path))],
        llm_factory=lambda _model, _timeout: ScriptedLLM(script),
        out=out,
        clock=FakeClock(),
        new_trace_id=lambda: "trace-1",
        sleeper=RecordingSleeper(),
        default_model=lambda: FAKE_MODEL,
    )
    return code, out.getvalue()


def test_main_enrichment_step_returns_exit_ok(tmp_path: Path) -> None:
    assert _run_enrichment_step(tmp_path, [EXTRACTION, ENRICHMENT_REPLY])[0] == EXIT_OK


def test_main_enrichment_step_writes_jsonl_trace(tmp_path: Path) -> None:
    _run_enrichment_step(tmp_path, [EXTRACTION, ENRICHMENT_REPLY])

    lines = (tmp_path / "traces" / "APP-001.jsonl").read_text().splitlines()

    assert len(lines) == 2


def test_main_enrichment_step_reports_trace_location(tmp_path: Path) -> None:
    output = _run_enrichment_step(tmp_path, [EXTRACTION, ENRICHMENT_REPLY])[1]

    assert "trace trace-1 written to" in output


def test_main_enrichment_step_show_trace_prints_table(tmp_path: Path) -> None:
    output = _run_enrichment_step(tmp_path, [EXTRACTION, ENRICHMENT_REPLY], "--show-trace")[1]

    assert "total  2 spans" in output


def test_main_enrichment_step_without_flag_prints_no_table(tmp_path: Path) -> None:
    output = _run_enrichment_step(tmp_path, [EXTRACTION, ENRICHMENT_REPLY])[1]

    assert "total  2 spans" not in output


def test_main_enrichment_step_transient_failure_returns_exit_code(tmp_path: Path) -> None:
    script: list[str | Exception] = [EXTRACTION, *TIMEOUTS]

    assert _run_enrichment_step(tmp_path, script)[0] == EXIT_TRANSIENT_FAILURE


def test_main_enrichment_permanent_error_returns_permanent_exit_code(tmp_path: Path) -> None:
    script: list[str | Exception] = [EXTRACTION, PermanentError("bad request")]

    assert _run_enrichment_step(tmp_path, script)[0] == EXIT_PERMANENT_FAILURE


def test_main_enrichment_escalation_explains_the_stop(tmp_path: Path) -> None:
    script: list[str | Exception] = [EXTRACTION, *TIMEOUTS]

    assert "enrichment escalated after 3 attempt(s)" in _run_enrichment_step(tmp_path, script)[1]


def test_main_enrichment_step_permanent_failure_returns_exit_code(tmp_path: Path) -> None:
    assert _run_enrichment_step(tmp_path, [MISSING])[0] == EXIT_PERMANENT_FAILURE


def test_main_enrichment_step_failure_still_shows_failed_span(tmp_path: Path) -> None:
    script: list[str | Exception] = [EXTRACTION, *TIMEOUTS]

    output = _run_enrichment_step(tmp_path, script, "--show-trace")[1]

    assert "err: TransientError: APITimeoutError" in output


# ---------- full pipeline (default step) ----------
FULL_SCRIPT: list[str | Exception] = [
    EXTRACTION,
    ENRICHMENT_REPLY,
    RISK_REPLY,
    RECOMMENDATION_REPLY,
]


def _run_full(tmp_path: Path, script: list[str | Exception], *flags: str) -> tuple[int, str]:
    out = io.StringIO()
    code = main(
        ["run", "--trace-dir", str(tmp_path / "traces"), *flags, str(_write_application(tmp_path))],
        llm_factory=lambda _model, _timeout: ScriptedLLM(script),
        out=out,
        clock=FakeClock(),
        new_trace_id=lambda: "trace-1",
        sleeper=RecordingSleeper(),
        default_model=lambda: FAKE_MODEL,
    )
    return code, out.getvalue()


def test_main_default_step_runs_full_pipeline(tmp_path: Path) -> None:
    assert _run_full(tmp_path, FULL_SCRIPT)[0] == EXIT_OK


def test_main_full_pipeline_prints_decision(tmp_path: Path) -> None:
    assert '"decision": "approve"' in _run_full(tmp_path, FULL_SCRIPT)[1]


def test_main_full_pipeline_trace_has_four_spans(tmp_path: Path) -> None:
    assert "total  4 spans" in _run_full(tmp_path, FULL_SCRIPT, "--show-trace")[1]


def test_main_full_pipeline_writes_four_trace_lines(tmp_path: Path) -> None:
    _run_full(tmp_path, FULL_SCRIPT)

    lines = (tmp_path / "traces" / "APP-001.jsonl").read_text().splitlines()

    assert len(lines) == 4


ESCALATING_SCRIPT: list[str | Exception] = [EXTRACTION, ENRICHMENT_REPLY, *TIMEOUTS]


def test_main_full_pipeline_escalation_still_exits_ok(tmp_path: Path) -> None:
    assert _run_full(tmp_path, ESCALATING_SCRIPT)[0] == EXIT_OK


def test_main_full_pipeline_escalation_prints_referral(tmp_path: Path) -> None:
    assert '"decision": "refer_to_human"' in _run_full(tmp_path, ESCALATING_SCRIPT)[1]


def test_main_full_pipeline_escalation_prints_no_risk_score(tmp_path: Path) -> None:
    assert "risk_score" not in _run_full(tmp_path, ESCALATING_SCRIPT, "--show-trace")[1]


def test_main_injected_faults_below_limit_recover(tmp_path: Path) -> None:
    output = _run_full(tmp_path, FULL_SCRIPT, "--show-trace", "--inject-fault", "risk_scoring=2")[1]

    assert '"decision": "approve"' in output


def test_main_injected_faults_at_limit_escalate(tmp_path: Path) -> None:
    script: list[str | Exception] = [EXTRACTION, ENRICHMENT_REPLY]

    output = _run_full(tmp_path, script, "--show-trace", "--inject-fault", "risk_scoring=3")[1]

    assert "escalated" in output


def test_main_rejects_unknown_fault_step(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run_full(tmp_path, FULL_SCRIPT, "--inject-fault", "pricing=1")


def test_main_rejects_fault_without_count(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run_full(tmp_path, FULL_SCRIPT, "--inject-fault", "risk_scoring")


# ---------- report ----------
def _write_trace(tmp_path: Path) -> Path:
    _run_full(tmp_path, FULL_SCRIPT)
    return tmp_path / "traces"


def test_main_report_returns_exit_ok(tmp_path: Path) -> None:
    traces = _write_trace(tmp_path)

    assert main(["report", str(traces)], out=io.StringIO()) == EXIT_OK


def test_main_report_prints_verdict(tmp_path: Path) -> None:
    traces = _write_trace(tmp_path)
    out = io.StringIO()

    main(["report", str(traces)], out=out)

    assert "verdict:" in out.getvalue()


def test_main_report_on_empty_folder_returns_failure(tmp_path: Path) -> None:
    assert main(["report", str(tmp_path)], out=io.StringIO()) == EXIT_PERMANENT_FAILURE


def test_main_prints_non_ascii_rationale_unescaped(tmp_path: Path) -> None:
    reply = '{"decision": "approve", "rationale": "Score in the 0.0\\u20130.4 band."}'
    script: list[str | Exception] = [EXTRACTION, ENRICHMENT_REPLY, RISK_REPLY, reply]

    assert "0.0\N{EN DASH}0.4" in _run_full(tmp_path, script)[1]


# ---------- model routing (M9) ----------
HAIKU_MODEL = "claude-haiku-5-5"
REPLIES_BY_STEP = {
    "intake": EXTRACTION,
    "enrichment": ENRICHMENT_REPLY,
    "risk_scoring": RISK_REPLY,
    "recommendation": RECOMMENDATION_REPLY,
}


def _run_routed(tmp_path: Path, *flags: str, trace_dir: str = "traces") -> tuple[int, str]:
    out = io.StringIO()
    argv = ["run", "--trace-dir", str(tmp_path / trace_dir), *flags]
    code = main(
        [*argv, str(_write_application(tmp_path))],
        llm_factory=lambda model, _timeout: ReplyByStepLLM(REPLIES_BY_STEP, model=model),
        out=out,
        clock=FakeClock(),
        new_trace_id=lambda: "trace-1",
        sleeper=RecordingSleeper(),
        default_model=lambda: FAKE_MODEL,
    )
    return code, out.getvalue()


def _traced_models(tmp_path: Path) -> list[str]:
    lines = (tmp_path / "traces" / "APP-001.jsonl").read_text().splitlines()
    return [json.loads(line)["model"] for line in lines]


def test_main_default_routing_prints_default_model_for_every_agent(tmp_path: Path) -> None:
    output = _run_full(tmp_path, FULL_SCRIPT)[1]

    assert "recommendation=claude-opus-5-5" in output


def test_main_mixed_routing_prints_models_line(tmp_path: Path) -> None:
    output = _run_routed(tmp_path, "--routing", "mixed")[1]

    assert "models  intake=claude-haiku-5-5  enrichment=claude-haiku-5-5" in output


def test_main_mixed_routing_traces_model_that_answered_each_agent(tmp_path: Path) -> None:
    _run_routed(tmp_path, "--routing", "mixed")

    assert _traced_models(tmp_path) == [HAIKU_MODEL, HAIKU_MODEL, FAKE_MODEL, FAKE_MODEL]


def test_main_model_override_routes_one_agent(tmp_path: Path) -> None:
    _run_routed(tmp_path, "--model", f"risk_scoring={HAIKU_MODEL}")

    assert _traced_models(tmp_path)[2] == HAIKU_MODEL


def test_main_intake_step_uses_routed_model(tmp_path: Path) -> None:
    output = _run_routed(tmp_path, "--step", "intake", "--routing", "all-haiku")[1]

    assert "model claude-haiku-5-5" in output


def test_main_model_override_with_unknown_step_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run_routed(tmp_path, "--model", f"pricing={HAIKU_MODEL}")


def test_main_model_override_without_model_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run_routed(tmp_path, "--model", "intake=")


def test_main_model_override_with_unpriced_model_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run_routed(tmp_path, "--model", "intake=claude-unknown-1")


def test_main_unknown_routing_preset_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run_routed(tmp_path, "--routing", "all-sonnet")


# ---------- model fallback (M13) ----------
FALLBACK = ("--fallback-model", HAIKU_MODEL)


def test_main_fallback_answers_a_step_whose_model_timed_out(tmp_path: Path) -> None:
    _run_routed(tmp_path, *FALLBACK, "--inject-fault", "enrichment=1")

    assert _traced_models(tmp_path) == [FAKE_MODEL, HAIKU_MODEL, FAKE_MODEL, FAKE_MODEL]


def test_main_fallback_avoids_the_retry(tmp_path: Path) -> None:
    _run_routed(tmp_path, *FALLBACK, "--inject-fault", "enrichment=1")

    assert len(_traced_models(tmp_path)) == 4


def test_main_fallback_reason_is_shown_in_the_trace(tmp_path: Path) -> None:
    output = _run_routed(tmp_path, *FALLBACK, "--show-trace", "--inject-fault", "enrichment=1")[1]

    assert "fallback: claude-opus-5-5 failed: injected fault" in output


def test_main_fallback_recovers_where_retries_alone_would_escalate(tmp_path: Path) -> None:
    output = _run_routed(tmp_path, *FALLBACK, "--inject-fault", "enrichment=3")[1]

    assert '"decision": "approve"' in output


def test_main_fallback_set_risk_scoring_fault_still_retries(tmp_path: Path) -> None:
    _run_routed(tmp_path, *FALLBACK, "--inject-fault", "risk_scoring=1")

    # intake, enrichment, risk_scoring retry, backoff, risk_scoring ok, recommendation
    assert len(_traced_models(tmp_path)) == 6


def test_main_fallback_set_risk_scoring_at_limit_refers_to_human(tmp_path: Path) -> None:
    output = _run_routed(tmp_path, *FALLBACK, "--inject-fault", "risk_scoring=3")[1]

    assert '"decision": "refer_to_human"' in output


def test_main_prints_the_fallback_model(tmp_path: Path) -> None:
    output = _run_routed(tmp_path, *FALLBACK)[1]

    assert "fallback  claude-haiku-5-5" in output


def test_main_without_fallback_prints_no_fallback_line(tmp_path: Path) -> None:
    assert "fallback  " not in _run_routed(tmp_path)[1]


def test_main_without_fallback_injected_fault_still_retries(tmp_path: Path) -> None:
    _run_routed(tmp_path, "--inject-fault", "risk_scoring=1")

    # intake, enrichment, risk_scoring retry, backoff, risk_scoring ok, recommendation
    assert len(_traced_models(tmp_path)) == 6


def test_main_intake_step_with_fallback_uses_the_planned_model(tmp_path: Path) -> None:
    output = _run_routed(tmp_path, "--step", "intake", *FALLBACK)[1]

    assert "model claude-opus-5-5" in output


def test_main_unpriced_fallback_model_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run_routed(tmp_path, "--fallback-model", "claude-unknown-1")


# ---------- provider fallback (M14) ----------
AZURE_MODEL = "gpt-4.1-mini"
PROVIDER_FALLBACK = ("--fallback-provider", "azure-openai")


def _azure_settings(model: str = AZURE_MODEL) -> AzureOpenAISettings:
    return AzureOpenAISettings(
        endpoint="https://example.openai.azure.com",
        api_key="test-key",
        deployment="uw-fallback",
        api_version="2024-10-21",
        model=model,
    )


def _missing_azure_settings() -> AzureOpenAISettings:
    raise ValueError("missing environment variable(s): AZURE_OPENAI_API_KEY")


def _run_with_outage(
    tmp_path: Path,
    *flags: str,
    settings: Callable[[], AzureOpenAISettings] = _azure_settings,
    anthropic_down: bool = True,
) -> tuple[int, str]:
    """Run the CLI with every Claude call rejected (when ``anthropic_down``)."""
    out = io.StringIO()
    argv = ["run", "--trace-dir", str(tmp_path / "traces"), *flags]

    def claude(model: str, _timeout: float) -> LLMClient:
        return UnavailableLLM() if anthropic_down else ReplyByStepLLM(REPLIES_BY_STEP, model=model)

    code = main(
        [*argv, str(_write_application(tmp_path))],
        llm_factory=claude,
        out=out,
        clock=FakeClock(),
        new_trace_id=lambda: "trace-1",
        sleeper=RecordingSleeper(),
        default_model=lambda: FAKE_MODEL,
        azure_settings=settings,
        azure_llm_factory=lambda s, _timeout: ReplyByStepLLM(REPLIES_BY_STEP, model=s.model),
    )
    return code, out.getvalue()


def test_main_provider_fallback_answers_intake_and_enrichment(tmp_path: Path) -> None:
    _run_with_outage(tmp_path, *PROVIDER_FALLBACK)

    assert _traced_models(tmp_path)[:2] == [AZURE_MODEL, AZURE_MODEL]


def test_main_provider_fallback_still_refers_risk_scoring_to_a_human(tmp_path: Path) -> None:
    output = _run_with_outage(tmp_path, *PROVIDER_FALLBACK)[1]

    assert '"decision": "refer_to_human"' in output


def test_main_provider_fallback_reason_is_shown_in_the_trace(tmp_path: Path) -> None:
    output = _run_with_outage(tmp_path, *PROVIDER_FALLBACK, "--show-trace")[1]

    assert "fallback: Anthropic failed: AuthenticationError" in output


def test_main_provider_fallback_enrichment_step_succeeds(tmp_path: Path) -> None:
    code = _run_with_outage(tmp_path, "--step", "enrichment", *PROVIDER_FALLBACK)[0]

    assert code == EXIT_OK


def test_main_provider_fallback_layers_after_the_model_fallback(tmp_path: Path) -> None:
    _run_with_outage(tmp_path, *PROVIDER_FALLBACK, *FALLBACK)

    assert _traced_models(tmp_path)[:2] == [AZURE_MODEL, AZURE_MODEL]


def test_main_provider_fallback_unused_while_anthropic_answers(tmp_path: Path) -> None:
    _run_with_outage(tmp_path, *PROVIDER_FALLBACK, anthropic_down=False)

    assert AZURE_MODEL not in _traced_models(tmp_path)


def test_main_provider_fallback_takes_an_injected_fault_on_the_planned_model(
    tmp_path: Path,
) -> None:
    _run_with_outage(
        tmp_path, *PROVIDER_FALLBACK, "--inject-fault", "intake=1", anthropic_down=False
    )

    assert _traced_models(tmp_path)[0] == AZURE_MODEL


def test_main_prints_the_provider_fallback(tmp_path: Path) -> None:
    output = _run_with_outage(tmp_path, *PROVIDER_FALLBACK)[1]

    assert "provider fallback  azure-openai (gpt-4.1-mini, deployment uw-fallback)" in output


def test_main_without_provider_fallback_never_reads_azure_settings(tmp_path: Path) -> None:
    code = _run_with_outage(tmp_path, settings=_missing_azure_settings, anthropic_down=False)[0]

    assert code == EXIT_OK


def test_main_provider_fallback_missing_settings_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run_with_outage(tmp_path, *PROVIDER_FALLBACK, settings=_missing_azure_settings)


def test_main_provider_fallback_unpriced_model_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run_with_outage(
            tmp_path, *PROVIDER_FALLBACK, settings=lambda: _azure_settings("gpt-unknown")
        )


def test_main_unknown_fallback_provider_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run_with_outage(tmp_path, "--fallback-provider", "gemini")


# ---------- compare (M9) ----------
def _compare(tmp_path: Path, *folders: str) -> tuple[int, str]:
    out = io.StringIO()
    argv = ["compare", *(str(tmp_path / folder) for folder in folders)]
    return main(argv, out=out), out.getvalue()


def _compare_two_configurations(tmp_path: Path) -> tuple[int, str]:
    _run_routed(tmp_path, trace_dir="all-opus")
    _run_routed(tmp_path, "--routing", "mixed", trace_dir="mixed")
    return _compare(tmp_path, "all-opus", "mixed")


def test_main_compare_returns_exit_ok(tmp_path: Path) -> None:
    assert _compare_two_configurations(tmp_path)[0] == EXIT_OK


def test_main_compare_uses_folder_names_as_configuration_names(tmp_path: Path) -> None:
    assert "baseline: all-opus" in _compare_two_configurations(tmp_path)[1]


def test_main_compare_same_decisions_agree_fully(tmp_path: Path) -> None:
    assert "1/1" in _compare_two_configurations(tmp_path)[1]


def test_main_compare_empty_folder_returns_permanent_exit_code(tmp_path: Path) -> None:
    _run_routed(tmp_path, trace_dir="all-opus")
    (tmp_path / "empty").mkdir()

    assert _compare(tmp_path, "all-opus", "empty")[0] == EXIT_PERMANENT_FAILURE


def test_main_compare_empty_folder_is_named(tmp_path: Path) -> None:
    _run_routed(tmp_path, trace_dir="all-opus")
    (tmp_path / "empty").mkdir()

    assert "empty" in _compare(tmp_path, "all-opus", "empty")[1]


def test_main_compare_single_folder_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _compare(tmp_path, "all-opus")


# ---------- request timeout: a hung call must not block the case ----------
def _timeouts_passed(tmp_path: Path, *flags: str) -> list[float]:
    seen: list[float] = []

    def factory(model: str, timeout: float) -> LLMClient:
        seen.append(timeout)
        return ReplyByStepLLM(REPLIES_BY_STEP, model=model)

    main(
        ["run", "--trace-dir", str(tmp_path / "t"), *flags, str(_write_application(tmp_path))],
        llm_factory=factory,
        out=io.StringIO(),
        clock=FakeClock(),
        new_trace_id=lambda: "trace-1",
        sleeper=RecordingSleeper(),
        default_model=lambda: FAKE_MODEL,
    )
    return seen


def test_main_default_request_timeout_is_sixty_seconds(tmp_path: Path) -> None:
    assert _timeouts_passed(tmp_path) == [60.0]


def test_main_request_timeout_flag_reaches_the_client(tmp_path: Path) -> None:
    assert _timeouts_passed(tmp_path, "--request-timeout", "0.001") == [0.001]


@pytest.mark.parametrize("value", ["0", "-1", "soon"], ids=["zero", "negative", "not-a-number"])
def test_main_invalid_request_timeout_is_usage_error(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit):
        _timeouts_passed(tmp_path, "--request-timeout", value)
