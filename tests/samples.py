"""Known handoff messages shared by agent tests: one low-risk home applicant (APP-001)."""

from datetime import date

from underwriting.domain.models import (
    ApplicantProfile,
    ClaimRecord,
    CoverageType,
    CreditReport,
    DeclaredClaim,
    EnrichedCase,
    PropertyReport,
    RiskAssessment,
)

NATIONAL_ID = "123-45-6789"
MASKED_NATIONAL_ID = "***-**-6789"

PROFILE = ApplicantProfile(
    application_id="APP-001",
    full_name="Priya Raman",
    date_of_birth=date(1986, 4, 12),
    national_id=NATIONAL_ID,
    coverage_type=CoverageType.HOME,
    sum_insured_usd=420_000,
    property_postcode="02139",
    declared_prior_claims=(DeclaredClaim(year=2021, amount_usd=3200, description="Burst pipe"),),
)

CREDIT = CreditReport(credit_band="A", defaults_last_5_years=0)
CLAIMS = (ClaimRecord(year=2021, amount_usd=3200, cause="Burst pipe"),)
PROPERTY = PropertyReport(in_flood_zone=False, year_built=2004, construction="brick")

CASE = EnrichedCase(
    profile=PROFILE,
    credit=CREDIT,
    claims_history=CLAIMS,
    property_report=PROPERTY,
    risk_notes=("Credit band A with no defaults.",),
    conflicts_with_declared=(),
)

ASSESSMENT = RiskAssessment(
    application_id="APP-001",
    risk_score=0.15,
    risk_factors=("prior_claim",),
    rationale="One small declared claim and strong credit.",
)
