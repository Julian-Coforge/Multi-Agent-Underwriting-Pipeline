# Underwriting Pipeline: Project Plan

Plan as of 2026-11-30. Live, editable version with milestone status: https://claude.ai/artifact/DsUiFU61FCCH3QgURJFdAt

## Summary

We build a four-agent insurance underwriting pipeline in Python (intake, enrichment, risk scoring, recommendation), each agent making one Claude call, wired by explicit message passing, traced per step, and shipped through GitHub Actions CI. The plan is split into nine milestones (M0 to M8); each one closes a rubric line and produces the screenshot that proves it, in deliverable order.

- **Rigor tier: Internal tool.** It is a lab on mock data with one developer, so there is no production deployment or on-call. Testing, structured logging, tracing and cost tracking are still built in full, because the rubric scores exactly those (tracing 15, cost 12, failure 17, CI 10).
- **Main risks:** non-deterministic LLM output breaking tests (fixed by fakes in unit tests and schema-validated output), and a failure path that silently returns a wrong answer (fixed by a typed escalation result the recommendation agent can never ignore).
- **Estimated cost:** about $0.04 per case on Claude Opus 5.5, or about $0.001 on Claude Haiku 5.5 (estimates, arithmetic in the cost section). The whole lab, including 3 traced runs and failure demos, should cost under $1.
- **First milestone:** M0, repo scaffold with green CI and the state-design decision record (screenshot 1).

## Goal and success criteria

Goal: score 100/100 by meeting every rubric line with evidence a marker can read in one screenshot each.

| Rubric line | Points | Measurable criterion | How it is measured |
| --- | --- | --- | --- |
| State/memory designed before build | 8 | ADR-0001 committed before any orchestrator code | git log shows ADR commit precedes `orchestrator.py` |
| Four agents, each unit tested | 15 | 4 agent modules, at least 5 AAA tests each, all passing | `pytest tests/unit/agents -v` output |
| Pipeline connects all four via chosen pattern | 15 | 1 orchestrator passes typed messages A to B to C to D; integration test passes | `tests/integration/test_pipeline.py` green |
| Tracing: agent, input/output, duration, tokens per step | 15 | 100% of steps emit a trace event with those 4 fields plus cost | schema test over every emitted event |
| Legible traces for 3 applications | 8 | 3 JSONL traces plus 3 rendered console tables, different outcomes (approve, deny, refer) | `traces/` folder and terminal screenshots |
| Cost/latency analysis with a justified conclusion | 12 | Per-agent and per-case cost and latency computed from traces; explicit real-time vs batch verdict | `uw report` output plus `docs/cost-latency.md` |
| Failure: retry then escalate, no crash, no silent wrong answer | 17 | Transient fault recovers on retry; persistent fault escalates to REFER after 3 attempts; exit code 0; no score fabricated | 2 terminal runs plus retry unit tests |
| Passing CI | 10 | All CI stages green on main | GitHub Actions run page |

**Non-goals:** a web UI, a real credit bureau or document store, webhooks, a persistent queue broker, multi-tenant deployment, and real applicant data. These are named in the lectures but not scored; mentioning them as future work in the analysis costs nothing.

## Architecture and state design

The pipeline is a fixed workflow, not a dynamic agent: the order of the four steps never changes, so a code-controlled orchestrator is simpler and easier to trace than letting a model choose the next step (the pattern Anthropic's "Building Effective Agents" calls prompt chaining).

```
                 Orchestrator: run_case()
   fresh CaseContext per case | trace span per agent call | retry x3, then escalate
        |                 |                     |                       |
        v                 v                     v                       v
  intake_agent ---> enrichment_agent ---> risk_scoring_agent ---> recommendation_agent
  ApplicantProfile  EnrichedCase          RiskAssessment          Recommendation
                                                |                       |
                                     3 failed   v                       v
                                     attempts  Escalation ---REFER---> CaseResult
                                               (step, attempts, error)  (approve | deny | refer)

  Ports, wired only in cli.py and passed in:
  LLMClient (AnthropicLLM real / ScriptedLLM tests), TraceSink (JSONL + console),
  CreditBureau, ClaimsHistory, PropertyData mocks, Clock, Sleeper
```

The orchestrator owns sequencing, tracing and retries; agents only transform one typed message into the next. A risk-scoring failure that survives three attempts becomes an Escalation, which ends the case as REFER without calling the recommendation agent.

### State decision (ADR-0001): explicit message passing

Each agent receives a frozen, typed input and returns a frozen, typed output. The orchestrator hands one agent's output to the next. No agent can read or write a shared store.

| Option | For | Against | Verdict |
| --- | --- | --- | --- |
| Shared case record (dict, file or DB) | Least plumbing; any agent can see everything | Any agent can read or overwrite fields it should not; stale-data and context-bleed bugs (State lecture, Use Cases 4 and 5) | Rejected |
| Message passing with typed handoffs | Each agent's contract is its type signature; agents test in isolation; impossible to read a field you were not given | More explicit plumbing at each handoff | **Chosen** |

Why this fits the rubric: it makes the agents trivially unit-testable (rubric 15), the handoffs are the natural trace boundaries (rubric 15), and an escalation can be a distinct type that the recommendation step must handle (rubric 17).

Memory scoping follows the State lecture:

- **Short-term memory** is one `CaseContext` created fresh per case inside `run_case()` and discarded after. A test runs two cases in sequence and asserts the second trace contains no data from the first (the context-bleed test from Use Case 5).
- **Long-term memory** is the append-only trace file per case (`traces/<case_id>.jsonl`) and the final `CaseResult` JSON. Nothing reads it back during a run, so it cannot leak stale data into a decision; it exists for audit and the cost report.

### Data each agent reads and produces

| Agent | Reads (input type) | LLM reasoning step | Produces (output type) |
| --- | --- | --- | --- |
| `intake_agent` | `RawApplication` (free-text and form fields) | Extract and normalise applicant, coverage type, sum insured, declared history | `ApplicantProfile` (validated; missing required fields fail loudly) |
| `enrichment_agent` | `ApplicantProfile` plus results from injected data sources (mock credit bureau, mock claims history, mock property data) | Summarise which external facts are risk-relevant and flag conflicts with declared data | `EnrichedCase` |
| `risk_scoring_agent` | `EnrichedCase` | Score risk 0.0 to 1.0 with named risk factors and a short rationale | `RiskAssessment` |
| `recommendation_agent` | `RiskAssessment` plus `EnrichedCase` | Decide approve, deny or refer, with rationale | `Recommendation` |

Every LLM output is requested as structured JSON (`output_config.format`) and then validated by Pydantic. Invalid output is treated as a failed attempt, never patched by guesswork.

### Loose coupling

- **Pure core:** agents are functions `agent(input, llm, ...) -> output`. They take every dependency as an argument: no global client, no clock, no file I/O inside.
- **Ports** (`typing.Protocol` in `ports.py`): `LLMClient`, `Clock`, `Sleeper`, `TraceSink`, `CreditBureau`, `ClaimsHistory`, `PropertyData`. The real implementations are wired only in `cli.py`.
- **One vendor adapter:** `adapters/anthropic_llm.py` is the only module that imports `anthropic`. It returns our own `LLMResponse(content, input_tokens, output_tokens, model, latency_ms)`.
- **Import rule** (checked by a test): `domain` and `agents` never import `adapters`, `cli` or `anthropic`.

### Repository layout

```
Multi-Agent-Underwriting-Pipeline/
  pyproject.toml            ruff, mypy --strict, pytest markers, coverage
  src/underwriting/
    domain/models.py        frozen Pydantic models, Decision enum, CaseResult, Escalation
    ports.py                Protocols for every external dependency
    agents/                 intake.py, enrichment.py, risk_scoring.py, recommendation.py
    prompts/                versioned prompt templates (intake_v1.md ...)
    pipeline/orchestrator.py  run_case(): message passing between agents
    pipeline/retry.py       RetryPolicy, retry_with_backoff, error taxonomy
    observability/          tracer.py, trace_render.py, logging.py, pricing.py
    adapters/               anthropic_llm.py, mock_sources.py, jsonl_trace_sink.py, fault_injection.py
    reporting/cost_report.py  cost and latency from trace files
    cli.py                  uw run / uw report entry point (only wiring site)
  data/applications/        app_001_low_risk.json, app_002_high_risk.json, app_003_borderline.json
  tests/unit/  tests/integration/  tests/eval/  tests/test_style_guard.py
  docs/PLAN.md  docs/adr/0001-state-pattern.md  docs/cost-latency.md
  .github/workflows/ci.yml
```

## Tracing and logging

One trace per case, one trace event per agent attempt, in the Observability lecture's format extended with the fields the planning standard requires. The tracer wraps each agent call in the orchestrator, so agents stay free of tracing code.

```json
{
  "trace_id": "c0a8-...", "case_id": "APP-001", "span_id": "03",
  "step": "risk_assessment", "agent": "risk_scoring_agent",
  "attempt": 1, "status": "ok",
  "input": {"source": "enrichment_agent", "applicant_id": "APP-001", "credit_band": "B"},
  "output": {"risk_score": 0.31, "risk_factors": ["prior_claim"]},
  "duration_ms": 1840,
  "tokens": {"input": 712, "output": 214, "total": 926},
  "cost_usd": 0.007128,
  "model": "claude-opus-5-5", "prompt_version": "risk_scoring_v1",
  "error": null,
  "timestamp": "2026-12-02T14:22:03Z"
}
```

- **Rubric fields:** agent, input, output, `duration_ms`, tokens, all present on every event. A schema test fails the build if any event misses one.
- **Retries and errors** are their own events (`status`: `retry`, `failed`, `escalated`) with the error class, so the failure screenshot shows each attempt.
- **Two outputs:** `traces/<case_id>.jsonl` (machine-readable, feeds the cost report) and a rendered console table per case (`uw run --show-trace`), which is the legible screenshot.
- **Why not OpenTelemetry:** there is no tracing backend for this lab, and the lecture defines the expected format. The event already carries `trace_id` and `span_id`, so an OTel exporter can be added behind the `TraceSink` port later without touching agents.
- **Logging:** stdlib `logging` with a JSON formatter; every line carries `case_id` and `trace_id`. Never logged: API keys, full SSN or date of birth (the mock data has them, and they are masked to the last 4 characters before reaching traces or logs, so screenshots are safe).

## Cost and latency budgeting

Budgets are set now, before building, as the lecture requires, and checked against measured traces in M6.

**Cost model.** Cost per call = input tokens x input price + output tokens x output price. Prices from Anthropic's published list as cached on 2026-11-03 (verify before submitting): Opus 5.5 $4 / $20 per million tokens in/out; Haiku 5.5 $0.10 / $0.50. Thinking tokens bill as output.

**Estimate (assumption: about 800 input and 300 output tokens per agent, 4 calls per case, no retries):**

| Model | Per call | Per case (4 calls) | 10,000 cases/month |
| --- | --- | --- | --- |
| Claude Opus 5.5 | 800 x $4/1M + 300 x $20/1M = $0.0092 | $0.037 | $368 |
| Claude Haiku 5.5 | 800 x $0.10/1M + 300 x $0.50/1M = $0.00023 | $0.0009 | $9.20 |

**Budgets (targets to test against):** at most $0.05 per case on Opus 5.5; total latency at most 20 s per case; each retry adds its own call cost, so the escalated case is reported separately.

**Measurement:** the adapter reads `usage.input_tokens` and `usage.output_tokens` from every response; `pricing.py` holds the price table as config, so a price change is one edit. `uw report traces/` prints per-agent and per-case cost, latency share, and the slowest step.

**Decision rule for the analysis (written now so the conclusion is not reverse-engineered):** real-time (an applicant waiting on a web form) is acceptable only if p95 total latency is 5 s or less, since four sequential calls stack. Overnight batch is acceptable if cost at 10,000 cases per month fits the budget, and the Message Batches API would halve it. The expected verdict is batch-suitable, not real-time, with enrichment and risk scoring as candidates to parallelise if real-time were needed.

**Controls:** `max_tokens` cap per agent, a per-run hard stop if cumulative cost exceeds $1, and CI never makes paid calls.

## Failure handling: retry then escalate

Follows the Integration lecture, Use Case 5: catch the specific failure, retry a limited number of times with backoff, then escalate for manual review instead of blocking or guessing.

- **Error taxonomy:** `TransientError` (timeout, rate limit, 5xx, invalid JSON from the model) is retried. `PermanentError` (intake validation failure, 400) is not retried and is escalated at once with its reason.
- **Policy:** `RetryPolicy(max_attempts=3, base_delay_s=0.5, multiplier=2.0)`, so waits of 0.5 s then 1.0 s. The `Sleeper` is injected, so tests take no real time.
- **Escalation is a type, not a flag:** after the last attempt, the orchestrator returns `CaseResult(decision=REFER_TO_HUMAN, escalation=Escalation(step, attempts, error))`. The recommendation agent is never called without a `RiskAssessment`, so no score is ever invented.
- **Fault injection:** `FaultInjectingLLM` wraps the real client and raises `TimeoutError` for a named agent on a named case, N times. `uw run app_004 --fail risk_scoring --times 2` shows recovery on attempt 3; `--times 99` shows escalation. Process exit code stays 0 in both, proving no crash.
- **No silent wrong answer:** a test asserts that an escalated case's output has no `risk_score` and that its decision is REFER, and the trace shows the escalated event.

## Testing, CI and security

All tests follow strict Arrange-Act-Assert: one behaviour and one assert per test, names in `test_<unit>_<condition>_<expected>` form, fakes injected as arguments instead of patching, and no `if` or loops in test bodies. TDD: each test is written and seen failing before the code.

### Test layers

| Layer | Covers | Dependencies | Runs in CI |
| --- | --- | --- | --- |
| Unit (`tests/unit`) | Each agent with a hardcoded known input; retry policy; trace schema; pricing maths; masking | `ScriptedLLM` fake returning fixed JSON and token counts; `FakeClock`; `RecordingSleeper`; in-memory `TraceSink` | Yes, every push |
| Integration (`tests/integration`) | Full `run_case()` across four agents; context bleed; fault injection to recovery and to escalation | Same fakes, wired through the real orchestrator | Yes, every push |
| Eval (`tests/eval`, `slow` + `eval` markers) | `test_real_` twin per agent against Claude, on the 3 mock applications | Real Anthropic API, skipped when `ANTHROPIC_API_KEY` is unset | No, run locally only |
| Style guard (`tests/test_style_guard.py`) | AST check: every test has exactly one `assert` (or `pytest.raises`), no `if`/`for` in test bodies, parametrize has `ids=`; import-direction rule | None | Yes |

### Per-agent unit test set (example: risk scoring)

- `test_risk_scoring_agent_known_low_risk_case_returns_score_below_threshold`
- `test_risk_scoring_agent_returns_factors_from_model_output`
- `test_risk_scoring_agent_score_outside_unit_interval_raises_transient_error`
- `test_risk_scoring_agent_malformed_json_raises_transient_error`
- `test_risk_scoring_agent_passes_prompt_version_to_llm` (spy)
- `test_risk_scoring_agent_does_not_mutate_enriched_case`

Orchestrator and retry tests include: `test_retry_with_backoff_succeeds_on_third_attempt_returns_result`, `test_retry_with_backoff_waits_doubling_delays` (asserts `[0.5, 1.0]`), `test_retry_with_backoff_permanent_error_is_not_retried`, `test_run_case_persistent_timeout_returns_refer_to_human`, `test_run_case_escalated_case_never_calls_recommendation_agent` (exploding fake), and `test_run_case_second_case_trace_contains_no_first_case_data`.

### CI (GitHub Actions, ordered fast to slow)

1. `ruff format --check` and `ruff check`
2. `mypy --strict src tests`
3. `pytest -m "not slow" --cov=underwriting --cov-fail-under=90 -rs`
4. `pip-audit`

CI never calls a paid API: the eval layer is deselected by default (`addopts = "--strict-markers -m 'not slow'"`). Branch protection on `main` requires the CI check.

### Security

- `ANTHROPIC_API_KEY` lives only in a gitignored `.env` locally. CI needs no key. If a key ever appears in a commit, log or screenshot, it is rotated.
- Mock applicant data is synthetic; identifiers are masked in traces and logs regardless.
- `pip-audit` covers dependency vulnerabilities; dependencies are pinned in `pyproject.toml`.

### Delivery

One short-lived branch per milestone (`m3-tracing`), merged by pull request into protected `main` after CI passes. The tag `submission` marks the commit the PDF was taken from, so the screenshots are reproducible.

### Branching and merge policy

Nothing lands on `main` except through a pull request; the initial commit is the only direct commit. Merge conflicts are prevented by design rather than resolved later.

**No direct commits to main**

- GitHub branch protection on `main`: require a pull request, require the CI check, require branches to be up to date before merging, require linear history, block force pushes and deletion, and include administrators.
- A local `pre-commit` hook in `.githooks/` (enabled with `git config core.hooksPath .githooks`) refuses any commit while `main` is checked out, so a slip is caught before it reaches GitHub.

**Feature branches**

- One branch per milestone: `docs/project-plan`, `m0-scaffold`, `m1-intake-agent`, `m2-agents`, `m3-tracing`, `m4-pipeline`, `m5-traces`, `m6-cost-latency`, `m7-failure-handling`, `m8-submission`.
- Each branch is cut from the latest `main`: `git switch main && git pull --ff-only && git switch -c <branch>`.

**No merge conflicts**

1. Strictly sequential: one open branch at a time. The next branch starts only after the previous PR is merged, so no two branches edit the same file in parallel.
2. Before opening and before merging a PR: `git fetch origin && git rebase origin/main`, then re-run tests. The up-to-date rule enforces this.
3. Squash merge only, then delete the branch. `main` stays linear, one commit per milestone.
4. Shared files (`pyproject.toml`, `README.md`, `ci.yml`, `.gitignore`) are created complete in M0, so later milestones only append small sections.
5. No edits on GitHub's web editor while a branch is open, since that changes `main` under the branch.

## Milestones

Nine milestones, in the lab's suggested build order: agents standalone first, state decision before orchestration, two agents connected with tracing before adding the rest, failure handling last. Each milestone closes on its own branch and PR, and its definition of done always includes: CI green, new tests passing, traces and cost visible where the milestone touches an LLM call, and README updated.

| # | Milestone | Target | Scope | Rubric line (points) | Screenshot | Definition of done |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | Scaffold and state decision | Mon 30 Nov | Repo, `pyproject.toml`, ruff, mypy, pytest markers, CI workflow, style-guard test, domain models, ports; ADR-0001 message passing | State design (8); CI groundwork (10) | 1: ADR-0001 rendered on GitHub | CI green on main; ADR committed before any orchestrator code |
| M1 | Thin slice: intake agent | Mon 30 Nov | `AnthropicLLM` adapter, `ScriptedLLM` fake, prompt v1, `intake_agent`, `uw run --step intake` on one real application | Agents (15), part | 2a: intake tests passing | Unit tests pass; one real call prints tokens and cost |
| M2 | Remaining three agents standalone | Tue 1 Dec | `enrichment_agent` with mock sources, `risk_scoring_agent`, `recommendation_agent`, each with its own unit tests | Agents (15) | 2: each agent's test file plus `pytest tests/unit/agents -v` output | At least 5 AAA tests per agent, all green; style guard green |
| M3 | Two agents connected, with tracing | Tue 1 Dec | Orchestrator passing `ApplicantProfile` from intake to enrichment; tracer, JSONL sink, console renderer, masking | Tracing (15); wiring (15), part | 4: `tracer.py` and trace schema test | Trace shows both steps with all rubric fields; schema test green |
| M4 | Full four-agent pipeline | Wed 2 Dec | Add risk scoring then recommendation, one at a time; integration test; context-bleed test | Wiring (15) | 3: `orchestrator.py` and handoff types | Integration test green; trace shows 4 steps in order |
| M5 | Three traced applications | Wed 2 Dec | Run low-risk, high-risk and borderline mock applications through the real model | Traces for 3 apps (8) | 5: three rendered traces, one per outcome | 3 JSONL files committed; outcomes approve, deny, refer |
| M6 | Cost and latency analysis | Thu 3 Dec | `uw report`, per-agent and per-case table, compare to budgets, written real-time vs batch verdict in `docs/cost-latency.md` | Cost/latency (12) | 6: report output plus analysis text | Figures reconcile with trace totals; verdict follows the pre-written decision rule |
| M7 | Failure: retry then escalate | Thu 3 Dec | Error taxonomy, `RetryPolicy`, `FaultInjectingLLM`, escalation type, retry and escalation tests | Failure handling (17) | 7: handling code, recovery run, escalation run, tests | Recovery on attempt 3; escalation to REFER with exit code 0; no risk score in escalated output |
| M8 | Final CI run and deliverable | Fri 4 Dec | Coverage at least 90%, `pip-audit` clean, tag `submission`, assemble PDF in rubric order | CI (10) | 8: green GitHub Actions run | All 8 screenshots in one PDF, order checked against the rubric; submitted by the deadline |

Deadline Friday 4 December 2026. M8 is set for Friday morning so a slipped milestone has a half-day buffer. Track status on the live plan or as GitHub milestones.

## Deliverable screenshot checklist

One PDF, in this order. Tick each when the screenshot is captured into `docs/screenshots/`.

- [x] 1. ADR-0001: state/memory decision and rationale (M0)
- [x] 2. Each agent's unit test file and `pytest tests/unit/agents -v` passing (M1, M2)
- [x] 3. `orchestrator.py` and the handoff types showing message passing (M4)
- [x] 4. Tracing implementation: `tracer.py`, trace event schema (M3)
- [x] 5. Full rendered traces for 3 mock applications: approve, deny, refer (M5)
- [x] 6. `uw report` cost/latency table and the written real-time vs batch analysis (M6)
- [x] 7. Fault injection, handling code, terminal output of retry then recovery and of retry then escalation, with exit code (M7)
- [x] 8. Green GitHub Actions run (M8)

Screenshot rules: dark-on-light terminal, font large enough to read at PDF scale, no API key or `.env` visible, and a caption naming the rubric line on each page.

## Risks

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Model output varies, so the 3 apps do not land on approve, deny and refer | Medium | Traces less convincing (rubric 8) | Design mock apps with clear signals; borderline case sits in the refer band (0.4 to 0.7); re-run only that case if needed and say so |
| Unit tests become flaky by depending on the real model | Low | CI fails (rubric 10) | Unit and integration tests use `ScriptedLLM` only; real calls are `slow`/`eval` and never run in CI |
| Failure path quietly returns a guessed recommendation | Low | Loses most of rubric 17 | Escalation is a separate type; exploding-fake test proves recommendation is not called |
| Token usage missing from some trace events (for example on a timeout) | Medium | Tracing incomplete (rubric 15) | Failed attempts record 0 tokens explicitly, never omit the field; schema test covers every status |
| API key leaks into a screenshot or commit | Low | Security incident | `.env` gitignored, key never printed, screenshots reviewed before PDF |
| Price list changes before submission | Low | Cost figures off | Prices live in `pricing.py` config; verify against Anthropic's pricing page in M6 |

**Assumptions:** Python 3.12; GitHub Actions for CI; mock applications are JSON files with free-text fields the intake agent must normalise; an Anthropic API key is available locally for M1, M5, M6 and M7 real runs.

## Decisions

Decided by Julian on 30 November 2026:

1. **Model:** `claude-opus-5-5` as the single config default for traced runs; the cost analysis adds a Claude Haiku 5.5 comparison.
2. **API key:** available locally, kept in a gitignored `.env`. Real runs in M1, M5, M6 and M7.
3. **Due date:** Friday 4 December 2026; milestone targets above.
4. **Repository:** `Multi-Agent-Underwriting-Pipeline` on GitHub; this plan lives in it as `docs/PLAN.md`.
