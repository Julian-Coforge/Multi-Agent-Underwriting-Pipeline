"""Underwriting policy bands: which decisions a risk score allows."""

import pytest

from underwriting.domain.models import Decision
from underwriting.domain.policy import allowed_decisions

APPROVE_OR_REFER = frozenset({Decision.APPROVE, Decision.REFER_TO_HUMAN})
REFER_ONLY = frozenset({Decision.REFER_TO_HUMAN})
DENY_OR_REFER = frozenset({Decision.DENY, Decision.REFER_TO_HUMAN})


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, APPROVE_OR_REFER),
        (0.39, APPROVE_OR_REFER),
        (0.4, REFER_ONLY),
        (0.55, REFER_ONLY),
        (0.7, REFER_ONLY),
        (0.71, DENY_OR_REFER),
        (1.0, DENY_OR_REFER),
    ],
    ids=[
        "zero",
        "just_below_approve_line",
        "approve_line",
        "middle",
        "deny_line",
        "just_above_deny_line",
        "one",
    ],
)
def test_allowed_decisions_by_score_band(score: float, expected: frozenset[Decision]) -> None:
    assert allowed_decisions(score) == expected
