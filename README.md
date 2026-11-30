# Multi-Agent Underwriting Pipeline

A four-agent insurance underwriting pipeline: **intake → enrichment → risk scoring → recommendation**. Each agent makes one Claude call. The agents share state by explicit message passing ([ADR-0001](docs/adr/0001-state-pattern.md)). Every step is traced, and a failed step is retried and then escalated to a human underwriter.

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
| `tests/unit/` | Fast AAA unit tests with fakes. |
| `tests/test_style_guard.py` | Fails the build if a test breaks the AAA rules or the core imports an edge. |
| `docs/adr/` | Architecture decision records. |

## Contributing

- Nothing is committed to `main` directly. Work on a feature branch, one per milestone, and merge by pull request.
- Only one branch is open at a time. Rebase on `origin/main` before opening and before merging a PR, then squash merge.
- Tests follow Arrange-Act-Assert with one assertion per test. See the style guard.
