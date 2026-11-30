"""Masks identifiers before they reach output, traces or logs (plan: security)."""

VISIBLE_CHARACTERS = 4


def mask_identifier(value: str) -> str:
    """Keep the last four characters; replace every other letter or digit with '*'.

    Separators are kept so the shape stays recognisable (``***-**-6789``).
    Values of four characters or fewer are masked completely.
    """
    if len(value) <= VISIBLE_CHARACTERS:
        return "*" * len(value)
    head, tail = value[:-VISIBLE_CHARACTERS], value[-VISIBLE_CHARACTERS:]
    return "".join("*" if character.isalnum() else character for character in head) + tail
