# Multi-Agent Underwriting Pipeline

A four-agent insurance underwriting pipeline: **intake → enrichment → risk scoring → recommendation**. Each agent makes one Claude call (intake and enrichment can optionally fall back to Azure OpenAI if Anthropic cannot answer). The agents share state by explicit message passing ([ADR-0001](docs/adr/0001-state-pattern.md)). Every step is traced, and a failed step is retried and then escalated to a human underwriter.

The project plan and milestones are in [docs/PLAN.md](docs/PLAN.md).

## Setup

Requires Python 3.12+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env              # then add your ANTHROPIC_API_KEY
git config core.hooksPath .githooks   # blocks accidental commits to main
```

## Run

Needs `ANTHROPIC_API_KEY` in `.env`. Each run makes real, billed model calls (about $0.01 per agent call on Claude Opus 5.5).

```bash
uw run --step intake data/applications/app_001_low_risk.json
uw run --step enrichment --show-trace data/applications/app_001_low_risk.json
uw run --show-trace data/applications/app_001_low_risk.json
uw report traces
uw run --show-trace --trace-dir /tmp/uw --inject-fault risk_scoring=3 data/applications/app_001_low_risk.json
uw run --routing mixed --trace-dir traces/routing/mixed data/applications/app_001_low_risk.json
uw compare traces/routing/all-opus traces/routing/mixed traces/routing/all-haiku
uw run --show-trace --trace-dir /tmp/uw --fallback-model claude-haiku-5-5 --inject-fault enrichment=1 data/applications/app_001_low_risk.json
ANTHROPIC_API_KEY=invalid uw run --show-trace --trace-dir /tmp/uw --fallback-model claude-haiku-5-5 --fallback-provider azure-openai data/applications/app_001_low_risk.json
```

`--step intake` runs the intake agent alone and prints the extracted profile (national ID masked), the token counts and the cost.

Without `--step` (or with `--step all`), the full pipeline runs: intake, enrichment, risk scoring and recommendation, ending with a decision of approve, deny or refer_to_human. `--step enrichment` runs only the first two. Every agent call is traced. `uw report traces` reads the traces and prints cost and latency per agent and per case, with the real-time vs batch verdict explained in [docs/cost-latency.md](docs/cost-latency.md). Each run appends its trace events to `traces/<application_id>.jsonl` (change with `--trace-dir`). A failing step is retried up to 3 times with backoff; if it still fails, the case is referred to a human with the failed step recorded, and no later agent runs. `--inject-fault STEP=N` makes the first N model calls for a step fail, to show this (N=2 recovers, N=3 escalates). `--show-trace` also prints the trace as a table: agent, status, duration, tokens, cost, and the masked input and output of each step. `--routing mixed` runs intake and enrichment on Claude Haiku 5.5 and the other two agents on Claude Opus 5.5 (`all-opus` and `all-haiku` are the comparison points, and `--model STEP=MODEL` overrides one agent); `uw compare` compares the configurations, as described in [docs/model-routing.md](docs/model-routing.md). `--fallback-model MODEL` adds a model fallback: if an agent's planned model times out, is rate limited or overloaded, the same request goes to MODEL in the same attempt, and the trace shows a `fallback:` line naming the model that failed and why. It is off by default. `--fallback-provider azure-openai` adds a provider fallback for intake and enrichment: if Anthropic as a whole cannot answer (both Claude models failed, or the key, access or budget is rejected), the same request goes to an Azure OpenAI deployment configured by the `AZURE_OPENAI_*` variables in `.env` (see `.env.example`). Risk scoring and recommendation never fall back. The second example above shows it with a deliberately invalid Anthropic key.

## Checks

These are the same checks CI runs. None of them call a paid API.

```bash
ruff format --check .
ruff check .
mypy --strict src tests
pytest -m "not slow" --cov=underwriting --cov-fail-under=90
pip-audit --skip-editable
```

## Layout

| Path | Purpose |
| --- | --- |
| `src/underwriting/domain/` | Typed handoff messages between agents. No I/O. |
| `src/underwriting/ports.py` | Protocols for every external dependency (LLM, clock, sleeper, data sources). |
| `src/underwriting/agents/` | The agents: typed message in, typed message out, LLM injected. |
| `src/underwriting/prompts/` | Versioned prompts and output schemas. |
| `src/underwriting/adapters/` | Edge code. `anthropic_llm.py` is the only module that imports the Anthropic SDK; `azure_openai_llm.py` is the only one that imports the OpenAI SDK. |
| `src/underwriting/pipeline/` | The orchestrator: runs the agents in order and traces each call. |
| `src/underwriting/observability/` | Trace schema, tracer and renderer, pricing, usage recording and identifier masking. |
| `src/underwriting/cli.py` | `uw` entry point, the only place real dependencies are wired. |
| `data/applications/` | Three mock applications: low risk (approve), high risk (deny), borderline (refer). |
| `traces/` | Committed JSONL traces of the three real runs, one file per application. |
| `src/underwriting/reporting/` | Cost and latency report built from trace files (`uw report`), and the model-routing comparison (`uw compare`). |
| `tests/eval/` | Slow, paid tests against the real model, deselected by default (`pytest -m slow -rs tests/eval`). |
| `tests/unit/` | Fast AAA unit tests with fakes. |
| `tests/integration/` | Agents wired through the real orchestrator and tracer, with a scripted model. |
| `tests/test_style_guard.py` | Fails the build if a test breaks the AAA rules or the core imports an edge. |
| `docs/adr/` | Architecture decision records. |
| `docs/ARCHITECTURE.md` | How the pipeline works, file by file, with a changelog per milestone. |

## Contributing

- Nothing is committed to `main` directly. Work on a feature branch, one per milestone, and merge by pull request.
- Only one branch is open at a time. Rebase on `origin/main` before opening and before merging a PR, then squash merge.
- Tests follow Arrange-Act-Assert with one assertion per test. See the style guard.
