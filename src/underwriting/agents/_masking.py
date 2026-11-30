"""Masked views of handoff messages for prompts. The model never needs a national ID."""

from underwriting.domain.models import ApplicantProfile, EnrichedCase
from underwriting.observability.masking import mask_identifier


def masked_profile(profile: ApplicantProfile) -> ApplicantProfile:
    return profile.model_copy(update={"national_id": mask_identifier(profile.national_id)})


def masked_case_json(case: EnrichedCase) -> str:
    return case.model_copy(update={"profile": masked_profile(case.profile)}).model_dump_json()
