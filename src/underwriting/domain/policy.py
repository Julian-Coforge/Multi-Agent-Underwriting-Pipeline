"""Underwriting decision policy: which decisions a risk score permits.

The recommendation agent reasons with an LLM, but its answer is checked against
this deterministic policy. A model that approves a high-risk case or denies a
low-risk one is not trusted silently (no silent wrong answer). Refer is always
allowed, because sending a case to a human is never unsafe.

Limit: the guard checks the decision against the score, and the score is also
model output. It catches a decision that contradicts its own score; it cannot
catch a wrong score. Correct scores are checked by the evals, not by this guard.
"""

from underwriting.domain.models import Decision

APPROVE_BELOW = 0.4
DENY_ABOVE = 0.7


def allowed_decisions(risk_score: float) -> frozenset[Decision]:
    """Below 0.4: approve or refer. 0.4 to 0.7 inclusive: refer only. Above 0.7: deny or refer."""
    if risk_score < APPROVE_BELOW:
        return frozenset({Decision.APPROVE, Decision.REFER_TO_HUMAN})
    if risk_score > DENY_ABOVE:
        return frozenset({Decision.DENY, Decision.REFER_TO_HUMAN})
    return frozenset({Decision.REFER_TO_HUMAN})
