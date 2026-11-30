import pytest

from underwriting.observability.masking import mask_identifier


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("123-45-6789", "***-**-6789"),
        ("AB1234567", "*****4567"),
        ("12345", "*2345"),
        ("1234", "****"),
        ("", ""),
    ],
    ids=["ssn-format", "alphanumeric", "five-chars", "four-chars", "empty"],
)
def test_mask_identifier_keeps_only_last_four_characters(value: str, expected: str) -> None:
    assert mask_identifier(value) == expected
