# ADR-0001: Agents share state by explicit message passing

- **Status:** Accepted
- **Date:** 2026-11-30
- **Decided before:** any orchestrator code (rubric: state/memory approach designed and justified before implementation)

## Context

The pipeline has four agents: intake, enrichment, risk scoring and recommendation. Each makes one LLM call. The State and Memory Management lecture offers two ways for agents to share what they know:

1. **Shared state store:** one case record (a dict, file or database) that every agent reads and writes.
2. **Message passing:** each agent's output is handed explicitly to the next agent as its input. No agent reads a store it was not given.

The lecture also names three failure modes that poor memory design causes: stale data, context bleed between cases, and unbounded growth.

## Decision

Use **explicit message passing with typed, immutable handoffs**.

```
RawApplication -> intake_agent -> ApplicantProfile
ApplicantProfile (+ injected data sources) -> enrichment_agent -> EnrichedCase
EnrichedCase -> risk_scoring_agent -> RiskAssessment
RiskAssessment + EnrichedCase -> recommendation_agent -> Recommendation
```

The orchestrator (`run_case()`) is the only code that moves a message from one agent to the next. The messages are frozen Pydantic models (`src/underwriting/domain/models.py`) with `extra="forbid"`.

### What each agent reads and produces

| Agent | Reads | Produces |
| --- | --- | --- |
| `intake_agent` | `RawApplication`: free text plus form fields | `ApplicantProfile`: validated applicant, coverage type, sum insured, declared claims |
| `enrichment_agent` | `ApplicantProfile`, plus results from `CreditBureau`, `ClaimsHistory`, `PropertyData` ports | `EnrichedCase`: profile plus credit report, claims history, property report, risk notes, conflicts with declared data |
| `risk_scoring_agent` | `EnrichedCase` | `RiskAssessment`: score 0.0 to 1.0, risk factors, rationale |
| `recommendation_agent` | `RiskAssessment` and `EnrichedCase` | `Recommendation`: approve, deny or refer, with rationale |

### Memory scope

- **Short-term (working) memory:** one `CaseContext` created fresh inside each `run_case()` call and discarded when it returns. Nothing is module-level or shared between cases.
- **Long-term memory:** an append-only trace file per case (`traces/<case_id>.jsonl`) and the final `CaseResult`. They are written for audit and cost reporting only. No agent reads them during a run, so they cannot feed stale data into a decision.

## Rationale

| Concern | Shared store | Message passing |
| --- | --- | --- |
| An agent reads or overwrites a field it should not | Possible: every agent sees the whole record | Impossible: an agent only receives its input type, and messages are frozen |
| Stale data (an agent reads before the earlier step wrote) | Possible if steps run out of order | Impossible: the next agent cannot run without the previous agent's output |
| Context bleed between cases | Possible if the store is not reset per case | Prevented: a fresh context per case, tested explicitly |
| Unit testing an agent | Needs a pre-filled store | Call the function with one hardcoded message |
| Tracing | Must diff the store to see what changed | Each handoff is a natural trace boundary: input and output are whole messages |
| Failure handling | A missing field may go unnoticed | A missing `RiskAssessment` is a type error; an escalation is its own type |
| Cost | Least plumbing | More explicit plumbing at each handoff |

The extra plumbing is four function calls in one orchestrator. In return, the rubric's four hardest lines get easier: isolated agent tests, legible traces, correct wiring, and failure handling that cannot produce a silent wrong answer.

## Consequences

- Adding a field means changing the message type, which mypy and Pydantic check everywhere it is used.
- An escalated case ends as `CaseResult(decision=REFER_TO_HUMAN, escalation=...)`. The model forbids an escalated case from carrying any other decision.
- If cases later span days (State lecture, Use Case 3), the same messages can be persisted as a case log without changing the agents.

## Alternatives rejected

- **Shared dict case record:** rejected for the reasons in the table above.
- **Event-driven flow with queues (Integration lecture, Use Case 4):** the right shape at volume, but it adds a broker and asynchronous handling that the lab does not score. The typed messages here are the events such a flow would carry, so a queue could be added behind the orchestrator later.
