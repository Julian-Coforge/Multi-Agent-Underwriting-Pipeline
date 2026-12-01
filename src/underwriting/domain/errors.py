"""Error taxonomy shared by agents, adapters and (from M7) the retry policy.

The split decides what happens next (Integration lecture, Use Case 5):
a transient failure is worth retrying; a permanent one is escalated at once,
because retrying cannot change the outcome.
"""


class UnderwritingError(Exception):
    """Base for every failure the pipeline knows how to classify."""


class TransientError(UnderwritingError):
    """Timeout, rate limit, server error or malformed model output: retry may succeed."""


class PermanentError(UnderwritingError):
    """Bad request, refusal or an application missing required data: retry cannot help."""


class PolicyViolationError(TransientError):
    """The model's decision breaks the underwriting policy for its risk score.

    Retried like any transient failure (a fresh attempt may comply), but named
    separately so an escalation tells the human reviewer it was a policy breach,
    not a timeout.
    """
