# Architecture guide

This is a living document. It explains how the underwriting pipeline works, what each file and function does, and what changed in each milestone. Every milestone PR updates it. For the reasons behind decisions, see [PLAN.md](PLAN.md) and the ADRs in [adr/](adr/).

**Current state (end of M2):** all four agents exist and work on their own. They are not yet joined into one pipeline. That happens in M4. Only the intake agent can be run from the command line so far.

---

## 1. The big picture

An insurance application passes through four agents in a fixed order. Each agent receives one frozen message and returns the next one. Nothing else is shared between them (ADR-0001, message passing).

```mermaid
flowchart LR
    A[RawApplication<br/>JSON file] --> I[Intake agent]
    I -->|ApplicantProfile| E[Enrichment agent]
    CB[(Credit bureau)] --> E
    CH[(Claims history)] --> E
    PD[(Property data)] --> E
    E -->|EnrichedCase| R[Risk scoring agent]
    R -->|RiskAssessment| D[Recommendation agent]
    E -.->|EnrichedCase| D
    P{{Policy guard<br/>domain/policy.py}} --> D
    D -->|Recommendation| OUT[approve / deny / refer_to_human]
```

| Step | Agent | Input | Output | What the model does | What code does |
|---|---|---|---|---|---|
| 1 | Intake | `RawApplication` | `ApplicantProfile` | Extracts fields from free text and form fields | Sets `application_id`; rejects an application that is missing data |
| 2 | Enrichment | `ApplicantProfile` | `EnrichedCase` | Writes risk notes and lists conflicts with what was declared | Fetches the credit, claims and property records |
| 3 | Risk scoring | `EnrichedCase` | `RiskAssessment` | Scores risk from 0.0 to 1.0, names the factors | Sets `application_id`; rejects a score outside 0 to 1 |
| 4 | Recommendation | `RiskAssessment` + `EnrichedCase` | `Recommendation` | Chooses approve, deny or refer, with a rationale | Rejects a decision that breaks the policy bands |

### One agent call, step by step

Every agent follows the same five steps:

1. **Build the request.** A `build_<agent>_request()` function puts the input into the prompt template and returns an `LLMRequest`. National IDs are masked first.
2. **Call the model.** `llm.complete(request)` goes through the `LLMClient` port. In production that is `AnthropicLLM`; in tests it is `ScriptedLLM`.
3. **Parse.** `parse_json_object()` turns the reply into a dict.
4. **Add trusted fields.** Code overwrites fields the model must not decide, such as `application_id` and the external records.
5. **Validate.** `validate_output()` builds the frozen Pydantic message. Anything invalid becomes a `TransientError`.

The recommendation agent adds a sixth step: the **policy guard** checks the decision against the score.

---

## 2. Layers and the dependency rule

```mermaid
flowchart TB
    CLI[cli.py<br/>entry point and wiring] --> AG
    CLI --> AD
    AD[adapters/<br/>Anthropic SDK, mock data] --> PO
    AG[agents/] --> PO[ports.py<br/>Protocols]
    AG --> DO[domain/<br/>models, errors, policy]
    AG --> PR[prompts/]
    AG --> OB[observability/<br/>masking, pricing, usage]
    PO --> DO
```

- The **core** is `domain/`, `agents/` and later `pipeline/`. It never imports `adapters/`, `cli.py` or the `anthropic` SDK. `tests/test_style_guard.py` enforces this.
- **Ports** (`ports.py`) are the only way the core knows about the outside world. The core asks for "something with a `complete()` method", not for Anthropic.
- **Adapters** are the real implementations of ports. Only `adapters/anthropic_llm.py` imports `anthropic`.
- **`cli.py`** is the one place where real adapters are created and passed in (dependency injection).

So any agent can be tested with fakes and no network, and the model vendor can change in one file.

---

## 3. Error flow

| Error | Meaning | Examples | What happens (from M7) |
|---|---|---|---|
| `TransientError` | A retry may succeed | Timeout, connection error, 429, 5xx, invalid JSON, output that fails validation, a decision that breaks policy | Retry with backoff, then escalate to a human |
| `PermanentError` | A retry cannot help | 4xx bad request, refusal, `max_tokens` cut-off, missing application fields, an applicant unknown to a data source | Escalate to a human at once |

Both inherit from `UnderwritingError` (`domain/errors.py`). Until M7, an error simply propagates. The CLI turns it into exit code 2 (permanent) or 3 (transient).

---

## 4. File and function reference

### `src/underwriting/domain/` (pure business logic, no I/O)

| File | Contents |
|---|---|
| `models.py` | Every handoff message, as frozen Pydantic models with `extra="forbid"`. `RawApplication`, `DeclaredClaim`, `ApplicantProfile`, `CreditReport`, `ClaimRecord`, `PropertyReport`, `EnrichedCase`, `RiskAssessment`, `Recommendation`, `Escalation`, `CaseResult`. Enums `CoverageType` (home, auto, life) and `Decision` (approve, deny, refer_to_human). `CaseResult` enforces "exactly one of recommendation or escalation", and "an escalated case is always referred". |
| `errors.py` | `UnderwritingError`, `TransientError`, `PermanentError` (see section 3). |
| `policy.py` | `allowed_decisions(risk_score)` returns the decisions the policy allows. Below `APPROVE_BELOW` (0.4): approve or refer. From 0.4 to `DENY_ABOVE` (0.7): refer only. Above 0.7: deny or refer. Referral is always allowed. |

### `src/underwriting/ports.py`

| Name | Purpose |
|---|---|
| `LLMRequest` | One model call: system prompt, user prompt, JSON output schema, prompt version, max tokens. |
| `LLMResponse` | The reply text, plus input tokens, output tokens and the model ID (for cost and tracing). |
| `LLMClient` | Protocol with `complete(request) -> LLMResponse`. |
| `Clock`, `Sleeper` | Injected time, so tracing (M3) and retry backoff (M7) are deterministic in tests. |
| `CreditBureau`, `ClaimsHistory`, `PropertyData` | Protocols for the three external data sources the enrichment agent uses. |

### `src/underwriting/agents/`

| File | Main function | Notes |
|---|---|---|
| `intake.py` | `intake_agent(application, llm) -> ApplicantProfile` | `build_intake_request()` formats the text and form fields. If the model reports `missing_fields`, it raises `PermanentError`. |
| `enrichment.py` | `enrichment_agent(profile, llm, credit_bureau, claims_history, property_data) -> EnrichedCase` | Code fetches the records; the model only interprets them. Property data is looked up only when there is a postcode. The model cannot overwrite the records. |
| `risk_scoring.py` | `risk_scoring_agent(case, llm) -> RiskAssessment` | A score outside 0 to 1 raises `TransientError`. |
| `recommendation.py` | `recommendation_agent(assessment, case, llm) -> Recommendation` | After validation, the policy guard rejects a decision not in `allowed_decisions(score)`. |
| `_output.py` | `parse_json_object(content, agent)`, `validate_output(model, data, agent)` | One parsing and error policy for every agent. |
| `_masking.py` | `masked_profile(profile)`, `masked_case_json(case)` | Masks the national ID before anything goes into a prompt. |

### `src/underwriting/prompts/`

There is one file per agent: `intake.py`, `enrichment.py`, `risk_scoring.py`, `recommendation.py`. Each holds `PROMPT_VERSION` (for example `risk_scoring_v1`), `SYSTEM_PROMPT`, `USER_TEMPLATE`, `OUTPUT_SCHEMA` and `MAX_TOKENS`. The model is forced to return JSON that matches `OUTPUT_SCHEMA` (structured outputs). The prompt version is sent with every call, so traces show which prompt produced which output.

### `src/underwriting/adapters/`

| File | Contents |
|---|---|
| `anthropic_llm.py` | `AnthropicLLM(client, model, effort="low")`. Its `complete()` calls `messages.create` with a JSON-schema output format and maps SDK exceptions to `TransientError` or `PermanentError`. The SDK's own retries are off (`max_retries=0`) so that our retry layer (M7) sees and traces every attempt. |
| `mock_sources.py` | `InMemoryCreditBureau`, `InMemoryClaimsHistory`, `InMemoryPropertyData`. They hold three known applicants: low risk (`123-45-6789`), borderline (`555-12-3456`) and high risk (`987-65-4321`), and three postcodes. An unknown applicant raises `PermanentError`; the message does not include the ID. |

### `src/underwriting/observability/`

| File | Contents |
|---|---|
| `masking.py` | `mask_identifier(value)` keeps the last 4 characters: `123-45-6789` becomes `***-**-6789`. |
| `pricing.py` | `PRICES` per model, and `call_cost_usd(model, input_tokens, output_tokens)`. Dated or suffixed model IDs are priced as their base model. |
| `usage.py` | `UsageRecorder(inner)` wraps any `LLMClient` and records each response (tokens, model). |

### `src/underwriting/cli.py`

| Function | Purpose |
|---|---|
| `main(argv, llm_factory, out)` | Parses `uw run --step intake <file>`. Returns exit code 0 (OK), 2 (permanent failure) or 3 (transient failure). |
| `load_application(path)` | Reads an application JSON file into a `RawApplication`. |
| `run_intake(application, llm, out)` | Runs intake, then prints the profile (ID masked), tokens and cost. |
| `build_llm()` | Real wiring: loads `.env`, creates the Anthropic client, reads `UNDERWRITING_MODEL` and `UNDERWRITING_EFFORT`. |

### `tests/`

| Path | Contents |
|---|---|
| `fakes.py` | `ScriptedLLM` returns scripted replies or raises scripted errors, and records every request. `ExplodingPropertyData` fails a test if it is called. |
| `samples.py` | Known messages for APP-001 (profile, records, enriched case, assessment) shared by the agent tests. |
| `test_style_guard.py` | Enforces one assertion per test, no branching in tests, `ids=` on every parametrize, and the core import rule. |
| `unit/` | Fast tests, no network, run in CI. Arrange, Act, Assert with one assertion each. |
| `eval/` | Slow, paid twins that run the real model. They are deselected by default and skipped without an API key. Run them with `pytest -m slow -rs tests/eval`. |

---

## 5. How to run

```bash
pip install -e ".[dev]"
pytest                                  # unit tests (fast, free)
pytest -m slow -rs tests/eval           # real model (needs ANTHROPIC_API_KEY in .env)
uw run --step intake data/applications/app_001_low_risk.json
ruff format --check . && ruff check . && mypy --strict src tests
```

---

## 6. Changelog

### M2: remaining three agents (enrichment, risk scoring, recommendation)

- Added `agents/enrichment.py`, `agents/risk_scoring.py` and `agents/recommendation.py`, each with a versioned prompt in `prompts/`.
- Added `domain/policy.py`: score bands that the recommendation must respect. A decision that breaks policy is a `TransientError`, so the M7 retry can ask again and escalate if needed.
- Added `adapters/mock_sources.py`: in-memory credit, claims and property data for three known applicants.
- Added shared helpers: `agents/_output.py` (parse and validate) and `agents/_masking.py` (mask IDs in prompts). Intake now uses `_output.py`; its behaviour is unchanged.
- Tests: 201 unit tests at 100% coverage, plus `tests/eval/test_real_agents.py` with 7 real-model checks (a low-risk applicant should be approved, a high-risk one denied).

### M1: intake agent

- Added the domain models, ports, the intake agent and prompt, the Anthropic adapter, masking, pricing, usage recording and the `uw` CLI.
- First real run: 1,089 input and 96 output tokens, about $0.0063.

### M0: project setup

- Added `pyproject.toml`, the CI workflow (ruff, mypy strict, pytest with a 90% coverage gate, pip-audit), the pre-commit hook that blocks commits on `main`, the plan and ADR-0001.
