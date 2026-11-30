"""CLI wiring with a scripted model: no network, no key."""

import io
import json
from pathlib import Path

import pytest

from tests.fakes import ScriptedLLM
from underwriting.cli import (
    EXIT_OK,
    EXIT_PERMANENT_FAILURE,
    EXIT_TRANSIENT_FAILURE,
    load_application,
    main,
    run_intake,
)
from underwriting.domain.errors import TransientError
from underwriting.domain.models import RawApplication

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

    assert main(argv, llm_factory=lambda: ScriptedLLM([EXTRACTION]), out=io.StringIO()) == EXIT_OK


def test_main_without_command_exits_with_usage_error() -> None:
    with pytest.raises(SystemExit):
        main([], llm_factory=lambda: ScriptedLLM([]), out=io.StringIO())
