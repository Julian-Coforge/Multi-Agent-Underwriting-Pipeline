"""Building the step-to-model plan from a default, a preset and overrides (M9)."""

import pytest

from underwriting.model_routing import (
    HAIKU,
    OPUS,
    ROUTING_PRESETS,
    describe_routing,
    resolve_routing,
)
from underwriting.steps import STEPS

MIXED_EXPECTED = [
    ("intake", HAIKU),
    ("enrichment", HAIKU),
    ("risk_scoring", OPUS),
    ("recommendation", OPUS),
]


# ---------- resolve_routing ----------
def test_resolve_routing_without_preset_uses_default_for_every_step() -> None:
    assert resolve_routing(OPUS) == dict.fromkeys(STEPS, OPUS)


@pytest.mark.parametrize(("step", "model"), MIXED_EXPECTED, ids=[s for s, _ in MIXED_EXPECTED])
def test_resolve_routing_mixed_preset_routes_step_to_expected_model(step: str, model: str) -> None:
    assert resolve_routing(OPUS, "mixed")[step] == model


def test_resolve_routing_all_haiku_preset_ignores_default() -> None:
    assert resolve_routing(OPUS, "all-haiku") == dict.fromkeys(STEPS, HAIKU)


def test_resolve_routing_override_applies_after_preset() -> None:
    assert resolve_routing(OPUS, "mixed", [("intake", OPUS)])["intake"] == OPUS


def test_resolve_routing_override_leaves_other_steps_alone() -> None:
    assert resolve_routing(OPUS, None, [("intake", HAIKU)])["enrichment"] == OPUS


def test_resolve_routing_later_override_wins() -> None:
    overrides = [("intake", HAIKU), ("intake", OPUS)]

    assert resolve_routing(OPUS, None, overrides)["intake"] == OPUS


def test_resolve_routing_unknown_preset_raises() -> None:
    with pytest.raises(ValueError, match="unknown routing preset"):
        resolve_routing(OPUS, "all-sonnet")


def test_resolve_routing_unknown_step_raises() -> None:
    with pytest.raises(ValueError, match="unknown step 'pricing'"):
        resolve_routing(OPUS, None, [("pricing", HAIKU)])


def test_resolve_routing_unpriced_override_raises() -> None:
    with pytest.raises(ValueError, match="no price configured"):
        resolve_routing(OPUS, None, [("intake", "claude-unknown-1")])


def test_resolve_routing_unpriced_default_raises() -> None:
    with pytest.raises(ValueError, match="no price configured"):
        resolve_routing("claude-unknown-1")


def test_resolve_routing_does_not_mutate_preset() -> None:
    resolve_routing(OPUS, "mixed", [("intake", OPUS)])

    assert ROUTING_PRESETS["mixed"]["intake"] == HAIKU


# ---------- ROUTING_PRESETS ----------
@pytest.mark.parametrize("preset", sorted(ROUTING_PRESETS), ids=sorted(ROUTING_PRESETS))
def test_routing_preset_covers_every_step(preset: str) -> None:
    assert set(ROUTING_PRESETS[preset]) == set(STEPS)


# ---------- describe_routing ----------
def test_describe_routing_lists_steps_in_pipeline_order() -> None:
    expected = (
        "intake=claude-haiku-5-5  enrichment=claude-haiku-5-5  "
        "risk_scoring=claude-opus-5-5  recommendation=claude-opus-5-5"
    )

    assert describe_routing(resolve_routing(OPUS, "mixed")) == expected
