"""In-memory stand-ins for the credit bureau, claims database and property register.

The lab allows mock data sources. These hold three known applicants that match the
three sample applications (low, borderline and high risk), so traces are repeatable.
They satisfy the ``CreditBureau``, ``ClaimsHistory`` and ``PropertyData`` ports.
"""

from collections.abc import Mapping

from underwriting.domain.errors import PermanentError
from underwriting.domain.models import ClaimRecord, CreditReport, PropertyReport

LOW_RISK_ID = "123-45-6789"
BORDERLINE_ID = "555-12-3456"
HIGH_RISK_ID = "987-65-4321"

CREDIT_REPORTS: Mapping[str, CreditReport] = {
    LOW_RISK_ID: CreditReport(credit_band="A", defaults_last_5_years=0),
    BORDERLINE_ID: CreditReport(credit_band="C", defaults_last_5_years=0),
    HIGH_RISK_ID: CreditReport(credit_band="E", defaults_last_5_years=2),
}

CLAIMS: Mapping[str, tuple[ClaimRecord, ...]] = {
    LOW_RISK_ID: (),
    BORDERLINE_ID: (ClaimRecord(year=2022, amount_usd=18_500, cause="Kitchen fire"),),
    HIGH_RISK_ID: (
        ClaimRecord(year=2019, amount_usd=64_000, cause="Flood damage"),
        ClaimRecord(year=2021, amount_usd=41_000, cause="Flood damage"),
        ClaimRecord(year=2023, amount_usd=22_000, cause="Storm roof damage"),
    ),
}

PROPERTIES: Mapping[str, PropertyReport] = {
    "02139": PropertyReport(in_flood_zone=False, year_built=2004, construction="brick"),
    "60614": PropertyReport(in_flood_zone=False, year_built=1978, construction="masonry"),
    "70112": PropertyReport(in_flood_zone=True, year_built=1955, construction="timber frame"),
}


class InMemoryCreditBureau:
    def __init__(self, reports: Mapping[str, CreditReport] = CREDIT_REPORTS) -> None:
        self._reports = reports

    def credit_report(self, national_id: str) -> CreditReport:
        try:
            return self._reports[national_id]
        except KeyError:
            raise PermanentError("credit bureau has no record for this applicant") from None


class InMemoryClaimsHistory:
    def __init__(self, claims: Mapping[str, tuple[ClaimRecord, ...]] = CLAIMS) -> None:
        self._claims = claims

    def claims_for(self, national_id: str) -> tuple[ClaimRecord, ...]:
        try:
            return self._claims[national_id]
        except KeyError:
            raise PermanentError("claims database has no record for this applicant") from None


class InMemoryPropertyData:
    def __init__(self, properties: Mapping[str, PropertyReport] = PROPERTIES) -> None:
        self._properties = properties

    def property_report(self, postcode: str) -> PropertyReport | None:
        return self._properties.get(postcode)
