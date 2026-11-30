"""Shared model-output parsing: every failure is transient so a retry may fix it."""

import pytest

from underwriting.agents._output import parse_json_object, validate_output
from underwriting.domain.errors import TransientError
from underwriting.domain.models import CreditReport


def test_parse_json_object_returns_dict() -> None:
    assert parse_json_object('{"a": 1}', "test") == {"a": 1}


def test_parse_json_object_invalid_json_raises_transient_error() -> None:
    with pytest.raises(TransientError, match="test: model returned invalid JSON"):
        parse_json_object("{", "test")


def test_parse_json_object_non_object_raises_transient_error() -> None:
    with pytest.raises(TransientError, match="not an object"):
        parse_json_object("[1, 2]", "test")


def test_validate_output_returns_model() -> None:
    data = {"credit_band": "B", "defaults_last_5_years": 0}

    assert validate_output(CreditReport, data, "test") == CreditReport(
        credit_band="B", defaults_last_5_years=0
    )


def test_validate_output_invalid_data_raises_transient_error() -> None:
    with pytest.raises(TransientError, match="test: model output failed validation"):
        validate_output(CreditReport, {"credit_band": "Z", "defaults_last_5_years": 0}, "test")


def _validation_error_message(data: dict[str, object]) -> str:
    try:
        validate_output(CreditReport, data, "test")
    except TransientError as error:
        return str(error)
    return ""


def test_validate_output_error_names_the_failing_field() -> None:
    message = _validation_error_message({"credit_band": "Z", "defaults_last_5_years": 0})

    assert "credit_band:" in message


def test_validate_output_error_does_not_echo_input_values() -> None:
    secret = "123-45-6789"

    message = _validation_error_message({"credit_band": secret, "defaults_last_5_years": 0})

    assert secret not in message
