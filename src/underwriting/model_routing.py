"""Which Claude model each agent uses: the routing plan for M9 (optional extra).

Pure configuration, no I/O. A plan maps every pipeline step to a model ID. It is
built from a default model, an optional named preset and per-step overrides, in
that order, so ``--routing mixed --model intake=claude-opus-5-5`` means "the mixed
preset, but intake on Opus". Every model in a plan must have a price, because a
run whose cost cannot be reported would break the comparison it exists for.
"""

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from underwriting.observability.pricing import is_priced
from underwriting.steps import STEPS

OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"

# Mixed routing: the cheap model for the steps that extract and summarise
# (intake, enrichment), the strong model for the steps that judge risk and
# decide (risk scoring, recommendation). See docs/model-routing.md.
ROUTING_PRESETS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "all-opus": dict.fromkeys(STEPS, OPUS),
        "all-haiku": dict.fromkeys(STEPS, HAIKU),
        "mixed": {
            "intake": HAIKU,
            "enrichment": HAIKU,
            "risk_scoring": OPUS,
            "recommendation": OPUS,
        },
    }
)


def resolve_routing(
    default_model: str,
    preset: str | None = None,
    overrides: Sequence[tuple[str, str]] = (),
) -> dict[str, str]:
    """Build the step-to-model plan. Raises ``ValueError`` for an unknown preset,
    step or unpriced model, so a typo fails before any paid call is made."""
    if preset is not None and preset not in ROUTING_PRESETS:
        raise ValueError(
            f"unknown routing preset {preset!r}; choose from {sorted(ROUTING_PRESETS)}"
        )
    plan = dict.fromkeys(STEPS, default_model)
    if preset is not None:
        plan.update(ROUTING_PRESETS[preset])
    for step, model in overrides:
        if step not in STEPS:
            raise ValueError(f"unknown step {step!r}; choose from {list(STEPS)}")
        plan[step] = model
    unpriced = sorted({model for model in plan.values() if not is_priced(model)})
    if unpriced:
        raise ValueError(f"no price configured for model(s) {unpriced}")
    return plan


def describe_routing(plan: Mapping[str, str]) -> str:
    """One line for the console and the screenshots, in pipeline order."""
    return "  ".join(f"{step}={plan[step]}" for step in STEPS)
