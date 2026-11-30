"""The three sample applications load, and each matches a known mock applicant.

M5 runs these through the real model to produce one trace per outcome:
APP-001 approve (clean), APP-002 deny (flood zone, undeclared flood claims, poor
credit), APP-003 refer (one declared fire claim, middling credit).
"""

import json
from pathlib import Path

import pytest

from underwriting.adapters.mock_sources import CLAIMS, CREDIT_REPORTS, PROPERTIES
from underwriting.cli import load_application

APPLICATIONS_DIR = Path(__file__).resolve().parents[3] / "data" / "applications"
APPLICATION_FILES = sorted(APPLICATIONS_DIR.glob("*.json"))
FILE_IDS = [path.stem for path in APPLICATION_FILES]


def _national_id(path: Path) -> str:
    national_id: str = json.loads(path.read_text())["form_fields"]["national_id"]
    return national_id


def test_there_are_three_sample_applications() -> None:
    assert FILE_IDS == ["app_001_low_risk", "app_002_high_risk", "app_003_borderline"]


@pytest.mark.parametrize("path", APPLICATION_FILES, ids=FILE_IDS)
def test_sample_application_id_matches_file_number(path: Path) -> None:
    assert load_application(path).application_id == f"APP-{path.stem.split('_')[1]}"


@pytest.mark.parametrize("path", APPLICATION_FILES, ids=FILE_IDS)
def test_sample_applicant_has_a_credit_record(path: Path) -> None:
    assert _national_id(path) in CREDIT_REPORTS


@pytest.mark.parametrize("path", APPLICATION_FILES, ids=FILE_IDS)
def test_sample_applicant_has_a_claims_record(path: Path) -> None:
    assert _national_id(path) in CLAIMS


@pytest.mark.parametrize("path", APPLICATION_FILES, ids=FILE_IDS)
def test_sample_application_postcode_has_a_property_record(path: Path) -> None:
    text = load_application(path).submitted_text

    assert any(postcode in text for postcode in PROPERTIES)
