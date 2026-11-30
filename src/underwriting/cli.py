"""Command-line entry point: the only place real dependencies are wired.

Usage:
    uw run --step intake data/applications/app_001_low_risk.json
"""

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO, cast

from underwriting.agents.intake import intake_agent
from underwriting.domain.errors import PermanentError, TransientError
from underwriting.domain.models import RawApplication
from underwriting.observability.masking import mask_identifier
from underwriting.observability.pricing import call_cost_usd
from underwriting.observability.usage import UsageRecorder
from underwriting.ports import LLMClient

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
REQUEST_TIMEOUT_SECONDS = 60.0

EXIT_OK = 0
EXIT_PERMANENT_FAILURE = 2
EXIT_TRANSIENT_FAILURE = 3


def load_application(path: Path) -> RawApplication:
    return RawApplication.model_validate_json(path.read_text())


def run_intake(application: RawApplication, llm: LLMClient, out: TextIO) -> int:
    """Run the intake agent once and print the masked profile, tokens and cost."""
    recorder = UsageRecorder(llm)
    try:
        profile = intake_agent(application, recorder)
    except PermanentError as error:
        print(f"intake failed permanently: {error}", file=out)
        return EXIT_PERMANENT_FAILURE
    except TransientError as error:
        print(f"intake failed (transient): {error}", file=out)
        return EXIT_TRANSIENT_FAILURE

    shown = profile.model_copy(update={"national_id": mask_identifier(profile.national_id)})
    print(f"intake_agent  {application.application_id}", file=out)
    print(json.dumps(shown.model_dump(mode="json"), indent=2), file=out)
    for response in recorder.responses:
        cost = call_cost_usd(response.model, response.input_tokens, response.output_tokens)
        total = response.input_tokens + response.output_tokens
        print(
            f"model {response.model}  tokens in {response.input_tokens} "
            f"out {response.output_tokens} total {total}  cost ${cost:.6f}",
            file=out,
        )
    return EXIT_OK


def build_llm() -> LLMClient:  # pragma: no cover - real network wiring, exercised by eval tests
    import anthropic
    from dotenv import load_dotenv

    from underwriting.adapters.anthropic_llm import AnthropicLLM, Effort

    load_dotenv()
    client = anthropic.Anthropic(max_retries=0, timeout=REQUEST_TIMEOUT_SECONDS)
    model = os.environ.get("UNDERWRITING_MODEL", DEFAULT_MODEL)
    effort = cast(Effort, os.environ.get("UNDERWRITING_EFFORT", DEFAULT_EFFORT))
    return AnthropicLLM(client, model=model, effort=effort)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uw", description="Underwriting pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the pipeline on one application file")
    run.add_argument("application", type=Path, help="path to an application JSON file")
    run.add_argument("--step", choices=["intake"], required=True, help="run a single agent")
    return parser


def main(
    argv: Sequence[str] | None = None,
    llm_factory: Callable[[], LLMClient] = build_llm,
    out: TextIO = sys.stdout,
) -> int:
    args = _parser().parse_args(argv)
    application = load_application(args.application)
    return run_intake(application, llm_factory(), out)
