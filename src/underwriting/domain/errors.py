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
