"""In-memory data sources: known applicants resolve, unknown ones are permanent errors."""

import pytest

from underwriting.adapters.mock_sources import (
    HIGH_RISK_ID,
    LOW_RISK_ID,
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.domain.errors import PermanentError
from underwriting.domain.models import PropertyReport

UNKNOWN_ID = "000-00-0000"


def test_credit_bureau_known_applicant_returns_band() -> None:
    assert InMemoryCreditBureau().credit_report(LOW_RISK_ID).credit_band == "A"


def test_credit_bureau_unknown_applicant_raises_permanent_error() -> None:
    with pytest.raises(PermanentError):
        InMemoryCreditBureau().credit_report(UNKNOWN_ID)


def test_credit_bureau_error_does_not_reveal_national_id() -> None:
    with pytest.raises(PermanentError, match=r"^credit bureau has no record for this applicant$"):
        InMemoryCreditBureau().credit_report(UNKNOWN_ID)


def test_claims_history_clean_applicant_has_no_claims() -> None:
    assert InMemoryClaimsHistory().claims_for(LOW_RISK_ID) == ()


def test_claims_history_high_risk_applicant_has_three_claims() -> None:
    assert len(InMemoryClaimsHistory().claims_for(HIGH_RISK_ID)) == 3


def test_claims_history_unknown_applicant_raises_permanent_error() -> None:
    with pytest.raises(PermanentError):
        InMemoryClaimsHistory().claims_for(UNKNOWN_ID)


def test_property_data_flood_postcode_returns_flood_zone_report() -> None:
    expected = PropertyReport(in_flood_zone=True, year_built=1955, construction="timber frame")

    assert InMemoryPropertyData().property_report("70112") == expected


def test_property_data_unknown_postcode_returns_none() -> None:
    assert InMemoryPropertyData().property_report("99999") is None
