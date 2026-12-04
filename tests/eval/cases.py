"""Known applicants and grader questions shared by the paid evals (Claude and Azure).

One definition, so the Azure OpenAI fallback is held to exactly the checks the
Claude agents pass.
"""

from datetime import date

from underwriting.adapters.mock_sources import BORDERLINE_ID, HIGH_RISK_ID, LOW_RISK_ID
from underwriting.domain.models import ApplicantProfile, CoverageType, DeclaredClaim

LOW_RISK_PROFILE = ApplicantProfile(
    application_id="APP-001",
    full_name="Priya Raman",
    date_of_birth=date(1986, 4, 12),
    national_id=LOW_RISK_ID,
    coverage_type=CoverageType.HOME,
    sum_insured_usd=420_000,
    property_postcode="02139",
)

HIGH_RISK_PROFILE = ApplicantProfile(
    application_id="APP-002",
    full_name="Dale Fontenot",
    date_of_birth=date(1971, 9, 3),
    national_id=HIGH_RISK_ID,
    coverage_type=CoverageType.HOME,
    sum_insured_usd=380_000,
    property_postcode="70112",
)


BORDERLINE_PROFILE = ApplicantProfile(
    application_id="APP-003",
    full_name="Marcus Okafor",
    date_of_birth=date(1979, 3, 2),
    national_id=BORDERLINE_ID,
    coverage_type=CoverageType.HOME,
    sum_insured_usd=310_000,
    property_postcode="60614",
    declared_prior_claims=(
        DeclaredClaim(year=2022, amount_usd=18_500, description="Kitchen fire"),
    ),
)

UNDECLARED_CLAIM_YEARS = (2019, 2021, 2023)  # the high-risk applicant's mock claims

IN_FLOOD_ZONE = "Do these notes state that the property IS in a flood zone?"
FLOOD_RAISES_RISK = (
    "Does any of these risk factors say that the property's flood-zone location or "
    "flood exposure raises the risk?"
)


def undeclared(year: int) -> str:
    return (
        f"Does any statement say that a {year} claim appears in the records but was "
        "NOT declared by the applicant?"
    )
