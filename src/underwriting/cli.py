"""Command-line entry point: the only place real dependencies are wired.

Usage:
    uw run --step intake data/applications/app_001_low_risk.json
    uw run --step enrichment --show-trace data/applications/app_001_low_risk.json
    uw run --show-trace data/applications/app_001_low_risk.json      (all four agents)
    uw report traces                                                 (cost and latency)
    uw run --show-trace --inject-fault risk_scoring=2 <file>         (recovers on attempt 3)
    uw run --show-trace --inject-fault risk_scoring=3 <file>         (escalates to a human)
    uw run --routing mixed --trace-dir traces/routing/mixed <file>   (Haiku intake/enrichment)
    uw run --model intake=claude-haiku-5-5 <file>                    (override one agent's model)
    uw compare traces/routing/all-opus traces/routing/mixed          (first folder is the baseline)
    uw run --show-trace --request-timeout 0.001 <file>               (a real SDK timeout, escalates)
    uw run --show-trace --fallback-model claude-haiku-5-5 --inject-fault enrichment=1 <file>
                                       (Opus times out once, Haiku answers; no retry needed)
    ANTHROPIC_API_KEY=invalid uw run --show-trace --fallback-provider azure-openai <file>
                                       (Anthropic rejects the key; Azure OpenAI answers intake
                                        and enrichment; risk scoring is referred to a human)
"""

import argparse
import json
import os
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO, cast

from underwriting.adapters.azure_openai_llm import AzureOpenAISettings
from underwriting.adapters.fallback_llm import fallback_clients_by_step
from underwriting.adapters.fault_injection import FaultInjectingLLM
from underwriting.adapters.jsonl_trace_sink import JsonlTraceSink
from underwriting.adapters.mock_sources import (
    InMemoryClaimsHistory,
    InMemoryCreditBureau,
    InMemoryPropertyData,
)
from underwriting.adapters.model_router import ModelRoutingLLM, routed_llm
from underwriting.adapters.system_clock import SystemClock
from underwriting.adapters.system_sleeper import SystemSleeper
from underwriting.agents.intake import intake_agent
from underwriting.domain.errors import PermanentError, TransientError
from underwriting.domain.models import RawApplication
from underwriting.model_routing import ROUTING_PRESETS, describe_routing, resolve_routing
from underwriting.observability.masking import mask_identifier
from underwriting.observability.pricing import call_cost_usd, is_priced
from underwriting.observability.summaries import summarise_case_result, summarise_enriched_case
from underwriting.observability.trace_render import render_trace
from underwriting.observability.tracer import Tracer
from underwriting.observability.usage import UsageRecorder
from underwriting.pipeline.orchestrator import PipelineDeps, run_case, run_intake_and_enrichment
from underwriting.pipeline.retry import StepEscalatedError
from underwriting.ports import Clock, LLMClient, Sleeper
from underwriting.reporting.cost_report import build_report, load_events, render_report, verdict
from underwriting.reporting.routing_comparison import render_comparison, summarise_configuration
from underwriting.steps import STEPS

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_TRACE_DIR = Path("traces")
AZURE_OPENAI = "azure-openai"
FALLBACK_PROVIDERS = (AZURE_OPENAI,)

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
    print(json.dumps(shown.model_dump(mode="json"), indent=2, ensure_ascii=False), file=out)
    for response in recorder.responses:
        cost = call_cost_usd(response.model, response.input_tokens, response.output_tokens)
        total = response.input_tokens + response.output_tokens
        print(
            f"model {response.model}  tokens in {response.input_tokens} "
            f"out {response.output_tokens} total {total}  cost ${cost:.6f}",
            file=out,
        )
    return EXIT_OK


def _run_and_report(
    work: Callable[[], dict[str, Any]],
    label: str,
    tracer: Tracer,
    out: TextIO,
    show_trace: bool,
) -> int:
    """Run traced work, print its summary or its error, and optionally the trace.

    The trace is printed on failure too, because the failed span is what explains it.
    """
    try:
        summary = work()
    except StepEscalatedError as escalated:
        print(f"pipeline stopped: {escalated}", file=out)
        code = EXIT_PERMANENT_FAILURE if escalated.permanent else EXIT_TRANSIENT_FAILURE
    else:
        print(label, file=out)
        print(json.dumps(summary, indent=2, ensure_ascii=False), file=out)
        code = EXIT_OK
    if show_trace:
        print(render_trace(tracer.events), file=out)
    return code


def run_traced_enrichment(
    application: RawApplication,
    deps: PipelineDeps,
    tracer: Tracer,
    out: TextIO,
    show_trace: bool,
) -> int:
    """Run intake then enrichment with tracing (M3's partial pipeline)."""
    return _run_and_report(
        lambda: summarise_enriched_case(run_intake_and_enrichment(application, deps, tracer)),
        f"enriched case  {application.application_id}",
        tracer,
        out,
        show_trace,
    )


def run_traced_case(
    application: RawApplication,
    deps: PipelineDeps,
    tracer: Tracer,
    out: TextIO,
    show_trace: bool,
) -> int:
    """Run all four agents with tracing and print the case result.

    An escalated case still exits 0: the pipeline handled the failure as designed
    and the result (refer to a human, with the escalation) is printed.
    """
    return _run_and_report(
        lambda: summarise_case_result(run_case(application, deps, tracer)),
        f"case result  {application.application_id}",
        tracer,
        out,
        show_trace,
    )


def configured_default_model() -> str:  # pragma: no cover - reads the real .env
    """The model every agent uses unless routing says otherwise (``UNDERWRITING_MODEL``)."""
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("UNDERWRITING_MODEL", DEFAULT_MODEL)


def build_llm(
    model: str, timeout_seconds: float = REQUEST_TIMEOUT_SECONDS
) -> LLMClient:  # pragma: no cover - real network wiring, exercised by eval tests
    """One Claude client for one model. Routing calls this once per distinct model.

    ``timeout_seconds`` bounds each request; the SDK's own default is far longer. With
    3 attempts and 0.5 s + 1.0 s of backoff, a step that keeps timing out escalates
    after at most 3 x timeout + 1.5 s (3 min 1.5 s at the default 60 s).
    """
    import anthropic
    from dotenv import load_dotenv

    from underwriting.adapters.anthropic_llm import AnthropicLLM, Effort

    load_dotenv()
    client = anthropic.Anthropic(max_retries=0, timeout=timeout_seconds)
    effort = cast(Effort, os.environ.get("UNDERWRITING_EFFORT", DEFAULT_EFFORT))
    return AnthropicLLM(client, model=model, effort=effort)


def load_azure_settings() -> AzureOpenAISettings:  # pragma: no cover - reads the real .env
    """Azure OpenAI provider-fallback settings from ``.env`` (``AZURE_OPENAI_*``)."""
    from dotenv import load_dotenv

    load_dotenv()
    return AzureOpenAISettings.from_env(os.environ)


def build_azure_openai_llm(
    settings: AzureOpenAISettings, timeout_seconds: float = REQUEST_TIMEOUT_SECONDS
) -> LLMClient:  # pragma: no cover - real network wiring
    """One Azure OpenAI client for the provider fallback, with the same timeout as Claude's."""
    import openai

    from underwriting.adapters.azure_openai_llm import AzureOpenAILLM

    client = openai.AzureOpenAI(
        azure_endpoint=settings.endpoint,
        api_key=settings.api_key,
        api_version=settings.api_version,
        max_retries=0,
        timeout=timeout_seconds,
    )
    return AzureOpenAILLM(client, deployment=settings.deployment, model=settings.model)


def build_pipeline_llm(
    plan: Mapping[str, str],
    client_for_model: Callable[[str], LLMClient],
    fallback_model: str | None,
    faults: Mapping[str, int],
    provider_fallback: LLMClient | None = None,
) -> LLMClient:
    """Wire routing, optional fallbacks and optional fault injection into one client.

    Without a fallback, injected faults wrap the routed client, as in M7: they cost
    attempts and show retry then escalate. With a fallback (a model, a provider or
    both), they hit only the planned model, so on intake or enrichment the demo shows
    the fallback stepping in within the same attempt; on risk scoring or
    recommendation, which never fall back, they still show retry then escalate.
    """
    if fallback_model is None and provider_fallback is None:
        routed = routed_llm(plan, client_for_model)
        return FaultInjectingLLM(routed, faults) if faults else routed
    primary_for_model = (
        (lambda model: FaultInjectingLLM(client_for_model(model), faults))
        if faults
        else client_for_model
    )
    return ModelRoutingLLM(
        fallback_clients_by_step(
            plan, primary_for_model, client_for_model, fallback_model, provider_fallback
        )
    )


def _fault(value: str) -> tuple[str, int]:
    step, separator, count = value.partition("=")
    if not separator or step not in STEPS or not count.isdigit():
        raise argparse.ArgumentTypeError(f"expected STEP=N with STEP in {STEPS}, got {value!r}")
    return step, int(count)


def _step_model(value: str) -> tuple[str, str]:
    step, separator, model = value.partition("=")
    if not separator or step not in STEPS or not model:
        raise argparse.ArgumentTypeError(f"expected STEP=MODEL with STEP in {STEPS}, got {value!r}")
    return step, model


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected seconds, got {value!r}") from None
    if seconds <= 0:
        raise argparse.ArgumentTypeError(f"timeout must be positive, got {value!r}")
    return seconds


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uw", description="Underwriting pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the pipeline on one application file")
    run.add_argument("application", type=Path, help="path to an application JSON file")
    run.add_argument(
        "--step",
        choices=["intake", "enrichment", "all"],
        default="all",
        help=(
            "intake: the intake agent alone; enrichment: intake then enrichment, traced; "
            "all (default): the full four-agent pipeline, traced"
        ),
    )
    run.add_argument("--show-trace", action="store_true", help="print the trace table")
    run.add_argument(
        "--inject-fault",
        action="append",
        default=[],
        metavar="STEP=N",
        type=_fault,
        help=f"make the first N model calls of STEP fail with a timeout; STEP is one of {STEPS}",
    )
    run.add_argument(
        "--trace-dir", type=Path, default=DEFAULT_TRACE_DIR, help="where JSONL traces go"
    )
    run.add_argument(
        "--routing",
        choices=sorted(ROUTING_PRESETS),
        default=None,
        help=(
            "per-agent model preset: all-opus, all-haiku, or mixed (Haiku for intake and "
            "enrichment, Opus for risk scoring and recommendation); default: every agent "
            "uses UNDERWRITING_MODEL"
        ),
    )
    run.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="STEP=MODEL",
        type=_step_model,
        help="use MODEL for one agent, applied after --routing; repeatable",
    )
    run.add_argument(
        "--request-timeout",
        type=_positive_seconds,
        default=REQUEST_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            f"client timeout per model request (default {REQUEST_TIMEOUT_SECONDS:.0f}); a tiny "
            "value such as 0.001 makes the real SDK time out, to show retry then escalate"
        ),
    )
    run.add_argument(
        "--fallback-model",
        default=None,
        metavar="MODEL",
        help=(
            "if intake or enrichment's planned model fails transiently (timeout, rate limit, "
            "overload), send the same request to MODEL in the same attempt; risk scoring and "
            "recommendation never fall back; default: no fallback, so the retry policy "
            "handles the failure"
        ),
    )
    run.add_argument(
        "--fallback-provider",
        choices=FALLBACK_PROVIDERS,
        default=None,
        help=(
            "if Anthropic cannot answer intake or enrichment (both Claude models failed, or "
            "the key, access or budget is rejected), send the same request to this provider "
            "in the same attempt; configured by the AZURE_OPENAI_* variables in .env; risk "
            "scoring and recommendation never fall back; default: no provider fallback"
        ),
    )
    report = commands.add_parser("report", help="cost and latency analysis from trace files")
    report.add_argument(
        "traces_dir", type=Path, nargs="?", default=DEFAULT_TRACE_DIR, help="folder of JSONL traces"
    )
    compare = commands.add_parser(
        "compare", help="compare model-routing configurations, one trace folder each"
    )
    compare.add_argument(
        "traces_dirs",
        type=Path,
        nargs="+",
        help="two or more folders of JSONL traces; the first is the baseline",
    )
    return parser


def run_compare(traces_dirs: Sequence[Path], out: TextIO) -> int:
    """Print cost, latency and decision agreement for each folder against the first."""
    loaded = [(directory, load_events(directory)) for directory in traces_dirs]
    empty = [str(directory) for directory, events in loaded if not events]
    if empty:
        print(f"no trace events found in {', '.join(empty)}", file=out)
        return EXIT_PERMANENT_FAILURE
    summaries = [summarise_configuration(directory.name, events) for directory, events in loaded]
    print(render_comparison(summaries), file=out)
    return EXIT_OK


def run_report(traces_dir: Path, out: TextIO) -> int:
    """Print per-agent and per-case cost and latency, and the real-time vs batch verdict."""
    events = load_events(traces_dir)
    if not events:
        print(f"no trace events found in {traces_dir}", file=out)
        return EXIT_PERMANENT_FAILURE
    report = build_report(events)
    print(render_report(report, verdict(report)), file=out)
    return EXIT_OK


def main(
    argv: Sequence[str] | None = None,
    llm_factory: Callable[[str, float], LLMClient] = build_llm,
    out: TextIO = sys.stdout,
    clock: Clock | None = None,
    new_trace_id: Callable[[], str] = lambda: str(uuid.uuid4()),
    sleeper: Sleeper | None = None,
    default_model: Callable[[], str] = configured_default_model,
    azure_settings: Callable[[], AzureOpenAISettings] = load_azure_settings,
    azure_llm_factory: Callable[[AzureOpenAISettings, float], LLMClient] = build_azure_openai_llm,
) -> int:
    """Entry point. ``llm_factory(model, timeout)`` builds a Claude client and
    ``azure_llm_factory(settings, timeout)`` the provider fallback; tests pass fakes."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "report":
        return run_report(args.traces_dir, out)
    if args.command == "compare":
        if len(args.traces_dirs) < 2:
            parser.error("compare needs at least two trace folders")
        return run_compare(args.traces_dirs, out)
    try:
        plan = resolve_routing(default_model(), args.routing, args.model)
    except ValueError as error:
        parser.error(str(error))
    if args.fallback_model is not None and not is_priced(args.fallback_model):
        parser.error(f"no price configured for fallback model {args.fallback_model!r}")
    provider_settings: AzureOpenAISettings | None = None
    if args.fallback_provider == AZURE_OPENAI:
        try:
            provider_settings = azure_settings()
        except ValueError as error:
            parser.error(f"--fallback-provider {AZURE_OPENAI}: {error}")
        if not is_priced(provider_settings.model):
            parser.error(
                f"no price configured for Azure OpenAI model {provider_settings.model!r}; "
                "set AZURE_OPENAI_MODEL to the model your deployment runs"
            )
    application = load_application(args.application)
    print(f"models  {describe_routing(plan)}", file=out)
    if args.fallback_model is not None:
        print(f"fallback  {args.fallback_model}", file=out)
    provider_fallback: LLMClient | None = None
    if provider_settings is not None:
        print(
            f"provider fallback  {AZURE_OPENAI} ({provider_settings.model}, "
            f"deployment {provider_settings.deployment})",
            file=out,
        )
        provider_fallback = azure_llm_factory(provider_settings, args.request_timeout)

    def client_for_model(model: str) -> LLMClient:
        return llm_factory(model, args.request_timeout)

    if args.step == "intake":
        intake_llm = build_pipeline_llm(
            plan, client_for_model, args.fallback_model, {}, provider_fallback
        )
        return run_intake(application, intake_llm, out)

    sink = JsonlTraceSink(args.trace_dir)
    tracer = Tracer(sink, clock or SystemClock(), new_trace_id(), application.application_id)
    llm = build_pipeline_llm(
        plan, client_for_model, args.fallback_model, dict(args.inject_fault), provider_fallback
    )
    deps = PipelineDeps(
        llm=llm,
        credit_bureau=InMemoryCreditBureau(),
        claims_history=InMemoryClaimsHistory(),
        property_data=InMemoryPropertyData(),
        sleeper=sleeper or SystemSleeper(),
    )
    run = run_traced_enrichment if args.step == "enrichment" else run_traced_case
    code = run(application, deps, tracer, out, args.show_trace)
    print(
        f"trace {tracer.trace_id} written to {sink.path_for(application.application_id)}", file=out
    )
    return code
