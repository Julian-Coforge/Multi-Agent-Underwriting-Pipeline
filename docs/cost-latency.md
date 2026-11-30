# Cost and latency analysis

This analysis covers rubric line 6. Every figure comes from the three committed traces in `traces/` (real runs on Claude Opus 5.5, effort `low`, 30 November 2026), produced by:

```bash
uw report traces
```

Prices are Anthropic's published rates as cached on 3 November 2026: Claude Opus 5.5 costs $4 per million input tokens and $20 per million output tokens; Claude Haiku 5.5 costs $0.10 and $0.50 (for prompts up to 100K tokens). The Message Batches API bills at 50% of these rates. Thinking tokens are billed as output and are included in the output counts.

## Measured figures

### Per agent (mean of 3 calls)

| Agent | Input tokens | Output tokens | Cost | Latency | Share of time |
|---|---:|---:|---:|---:|---:|
| intake | 1,081 | 112 | $0.0066 | 2.1 s | 20% |
| enrichment | 765 | 229 | $0.0076 | 2.9 s | 27% |
| risk scoring | 1,094 | 191 | $0.0082 | 2.9 s | 27% |
| recommendation | 1,176 | 187 | $0.0084 | 2.9 s | 27% |

### Per case

| Case | Decision | Latency | Input tokens | Output tokens | Cost (Opus 5.5) | Same tokens on Haiku 5.5 |
|---|---|---:|---:|---:|---:|---:|
| APP-001 | approve | 10.0 s | 3,698 | 518 | $0.0252 | $0.0006 |
| APP-002 | deny | 11.6 s | 4,496 | 868 | $0.0353 | $0.0009 |
| APP-003 | refer_to_human | 10.9 s | 4,153 | 773 | $0.0321 | $0.0008 |
| **Mean** | | **10.8 s** | | | **$0.0309** | **$0.0008** |

- **p95 latency** is 11.6 s. With three cases, nearest-rank p95 is the slowest case.
- The high-risk case costs the most because there is more to say: three claims and three conflicts make longer notes and rationales.
- **Where the money goes:** output tokens are about 15% of tokens but about 47% of cost, because output is priced 5 times higher than input.
- **Where the time goes:** latency is spread evenly. Each call takes 2 to 3 s, and no single agent is a bottleneck. Enrichment is marginally the slowest, at 2,918 ms against 2,905 ms for recommendation and 2,874 ms for risk scoring.

## Against the budgets set in the plan

| Budget (set before building) | Measured | Result |
|---|---|---|
| At most $0.05 per case on Opus 5.5 | $0.031 mean, $0.035 worst | Within budget |
| At most 20 s per case | 10.8 s mean, 11.6 s worst | Within budget |
| Plan estimate: $0.037 per case | $0.031 | 16% under estimate (fewer output tokens than assumed) |

At 10,000 cases per month:

| Option | Monthly cost |
|---|---:|
| Opus 5.5, standard API | $308.56 |
| Opus 5.5, Message Batches API (50% off) | $154.28 |
| Haiku 5.5, if it used the same tokens | $7.71 |

## Verdict: batch, not real-time

The plan wrote the decision rule before any run:

- **Real-time**, with an applicant waiting on a web form, is acceptable only if p95 total latency is 5 s or less.
- **Overnight batch** is acceptable if the monthly cost at 10,000 cases fits the budget.

Measured, **p95 is 11.6 s, more than twice the real-time limit, so the pipeline is not suitable for real time.** The monthly cost of $309 is within the $500 budget (and $154 through the Batches API), **so it is suitable for batch.**

The reason is structural. The four calls must run in sequence, because each agent needs the previous agent's output. The 10.8 s is four round trips of about 2.7 s each, and none of them can overlap. (The plan suggested running enrichment and risk scoring in parallel. That is not possible, because risk scoring reads enrichment's output.)

**Recommendation:** run underwriting as an asynchronous batch job through the Message Batches API. That halves the cost to about $0.015 per case, and a decision within hours is normal for underwriting. The applicant gets an instant "application received" response, which needs no model call. Cases referred to a human wait for an underwriter in any case, so faster model calls would not speed them up.

## If real time were required

These are options, none of them measured here. Each would need an eval before adoption.

1. **A smaller model for the simple steps.** Intake is extraction, and Haiku 5.5 would very likely handle it. Re-pricing the measured tokens on Haiku gives $0.0008 per case instead of $0.031, a 97% saving. Its latency and quality on these prompts were not measured, and token counts would differ by model. Keep Opus 5.5 for risk scoring and recommendation until an eval shows Haiku matches it there.
2. **Fast mode on Opus 5.5** generates output up to 2.5 times faster, at twice the price ($8 / $40 per million). Outputs here are short (about 190 tokens per call), so most of each call is fixed overhead, and fast mode would not get four sequential calls under 5 s.
3. **Fewer calls.** Merging risk scoring and recommendation into one call removes about a quarter of the latency. It also weakens the separation the lab asks for, and it removes the policy guard's independent check of a separate scoring step.

## Caveats

- Three cases is a small sample. The figures show the order of magnitude, not a production SLA. M7's failure runs will add retry cost: each retry is a full extra call, about $0.008.
- Latency was measured from a laptop over the public internet and includes network time.
- The Haiku figures re-price Opus token counts. They are a cost comparison, not a measured Haiku run.
