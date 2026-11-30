"""Known handoff messages shared by agent tests: one low-risk home applicant (APP-001)."""

import json
from datetime import date

from underwriting.domain.models import (
    ApplicantProfile,
    ClaimRecord,
    CoverageType,
    CreditReport,
    DeclaredClaim,
    EnrichedCase,
    PropertyReport,
    RawApplication,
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

# Model replies a scripted LLM can return, consistent with the default mock sources.
RAW_APPLICATION = RawApplication(
    application_id="APP-001",
    submitted_text="I'm Priya Raman, born 12 April 1986. Home cover of $420,000 for 02139.",
    form_fields={"national_id": NATIONAL_ID},
)

INTAKE_REPLY = json.dumps(
    {
        "full_name": "Priya Raman",
        "date_of_birth": "1986-04-12",
        "national_id": NATIONAL_ID,
        "coverage_type": "home",
        "sum_insured_usd": 420000,
        "property_postcode": "02139",
        "declared_prior_claims": [],
        "missing_fields": [],
    }
)

ENRICHMENT_REPLY = json.dumps(
    {"risk_notes": ["Credit band A, no defaults."], "conflicts_with_declared": []}
)

RISK_REPLY = json.dumps(
    {
        "risk_score": 0.15,
        "risk_factors": [],
        "rationale": "Clean history, credit band A, brick house outside any flood zone.",
    }
)

RECOMMENDATION_REPLY = json.dumps(
    {"decision": "approve", "rationale": "Low score with no conflicting records."}
)

FULL_PIPELINE_SCRIPT: list[str | Exception] = [
    INTAKE_REPLY,
    ENRICHMENT_REPLY,
    RISK_REPLY,
    RECOMMENDATION_REPLY,
]

# A second, different applicant (the borderline mock record) for context-bleed tests.
SECOND_NATIONAL_ID = "555-12-3456"
SECOND_APPLICATION = RawApplication(
    application_id="APP-002",
    submitted_text="Marcus Okafor, born 2 March 1979. Home cover of $310,000 for 60614.",
    form_fields={"national_id": SECOND_NATIONAL_ID},
)
SECOND_INTAKE_REPLY = json.dumps(
    {
        "full_name": "Marcus Okafor",
        "date_of_birth": "1979-03-02",
        "national_id": SECOND_NATIONAL_ID,
        "coverage_type": "home",
        "sum_insured_usd": 310000,
        "property_postcode": "60614",
        "declared_prior_claims": [],
        "missing_fields": [],
    }
)
