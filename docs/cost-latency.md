# Cost and latency analysis

Every figure comes from the three committed traces in `traces/final/`: real runs on Claude Opus 5.5, effort `low`, on the final code (prompt versions `intake_v3`, the others `_v2`, after the M12 hardening and the M14 national ID masking), the same runs shown as the three headline traces. They are produced by:

```bash
uw report traces/final
```

(`traces/APP-00N.jsonl` are the earlier M5 runs. The final traces were re-recorded after M12, and again after M14 masked the national ID in the intake prompt (intake_v3).)

Prices are Anthropic's published rates as cached on 3 November 2026: Claude Opus 5.5 costs $4 per million input tokens and $20 per million output tokens; Claude Haiku 5.5 costs $0.10 and $0.50 (for prompts up to 100K tokens). The Message Batches API bills at 50% of these rates. Thinking tokens are billed as output and are included in the output counts.

## Measured figures

### Per agent (mean of 3 calls)

| Agent | Input tokens | Output tokens | Cost | Latency | Share of time |
|---|---:|---:|---:|---:|---:|
| intake | 1,214 | 112 | $0.0071 | 2.2 s | 21% |
| enrichment | 854 | 229 | $0.0080 | 2.9 s | 28% |
| risk scoring | 1,183 | 171 | $0.0082 | 2.6 s | 26% |
| recommendation | 1,245 | 166 | $0.0083 | 2.6 s | 26% |

### Per case

| Case | Decision | Latency | Input tokens | Output tokens | Cost (Opus 5.5) | Same tokens on Haiku 5.5 |
|---|---|---:|---:|---:|---:|---:|
| APP-001 | approve | 8.8 s | 4,091 | 489 | $0.0261 | $0.0007 |
| APP-002 | deny | 11.3 s | 4,851 | 821 | $0.0358 | $0.0009 |
| APP-003 | refer_to_human | 10.9 s | 4,547 | 725 | $0.0327 | $0.0008 |
| **Mean** | | **10.3 s** | | | **$0.0316** | **$0.0008** |

- **p95 latency** is 11.3 s. With three cases, nearest-rank p95 is the slowest case.
- The high-risk case costs the most because there is more to say: three claims and three conflicts make longer notes and rationales.
- **Where the money goes:** output tokens are about 13% of tokens but about 43% of cost, because output is priced 5 times higher than input.
- **Where the time goes:** latency is spread evenly. Each call takes 2 to 3 s, and no single agent is a bottleneck. Enrichment is the slowest, at 2,870 ms against 2,649 ms for risk scoring and 2,634 ms for recommendation.

## Against the budgets set in the plan

| Budget (set before building) | Measured | Result |
|---|---|---|
| At most $0.05 per case on Opus 5.5 | $0.032 mean, $0.036 worst | Within budget |
| At most 20 s per case | 10.3 s mean, 11.3 s worst | Within budget |
| Plan estimate: $0.037 per case | $0.032 | 15% under estimate (fewer output tokens than assumed) |

At 10,000 cases per month:

| Option | Monthly cost |
|---|---:|
| Opus 5.5, standard API | $315.52 |
| Opus 5.5, Message Batches API (50% off) | $157.76 |
| Haiku 5.5, if it used the same tokens | $7.89 |

## Verdict: batch, not real-time

The plan wrote the decision rule before any run:

- **Real-time**, with an applicant waiting on a web form, is acceptable only if p95 total latency is 5 s or less.
- **Overnight batch** is acceptable if the monthly cost at 10,000 cases fits the budget.

The lab brief gives no thresholds, so these are our own assumptions, set in the plan before building. 5 s is a common limit for how long a person will wait after pressing submit. The $500 monthly budget is $0.05 per case at 10,000 cases, an assumed volume; it keeps model cost a small fraction of what manual handling of a case costs.

Measured, **p95 is 11.3 s, more than twice the real-time limit, so the pipeline is not suitable for real time.** The monthly cost of $316 is within the $500 budget (and $158 through the Batches API), **so it is suitable for batch.**

The reason is structural. The four calls must run in sequence, because each agent needs the previous agent's output. The 10.3 s is four round trips of about 2.6 s each, and none of them can overlap. (The plan suggested running enrichment and risk scoring in parallel. That is not possible, because risk scoring reads enrichment's output.)

**Recommendation:** run underwriting as an asynchronous batch job. The applicant gets an instant "application received" response, which needs no model call. Cases referred to a human wait for an underwriter in any case, so faster model calls would not speed them up.

Two ways to run the batch, with different turnaround:

1. **Standard API, overnight.** Run the current pipeline case by case (or several cases in parallel) on a schedule. 10,000 cases a month is about 330 a day (about 450 on working days only). At the measured 10.3 s per case that is 1 to 1.3 hours of calls run one at a time, so a nightly run needs no parallelism. Cost stays at about $0.032 per case. The code works this way today.
2. **Message Batches API, half price.** The four steps depend on each other, so a case cannot go in one batch. Instead, batch one stage across all of the day's cases: submit every intake request, wait for the batch, then submit every enrichment request, and so on. That is four batches in a row. Anthropic says most batches finish within an hour, but a batch can take up to 24 hours, so the worst case is four days, not hours. The cost falls to about $0.016 per case. This needs a different orchestrator: the current one calls the model synchronously and retries in-process, which does not fit batch semantics. A failed request in a batch would be resubmitted in the next stage's batch, and the retry and escalation rules would apply per stage.

For a normal underwriting turnaround (a decision the next working day), option 1 is the safer fit. Option 2 suits a back-office queue where several days is acceptable.

## If real time were required

These are options, none of them measured here. Each would need an eval before adoption.

1. **A smaller model for the simple steps.** Intake is extraction, and Haiku 5.5 would very likely handle it. Re-pricing the measured tokens on Haiku gives $0.0008 per case instead of $0.032, a 97% saving. Its latency and quality on these prompts were not measured, and token counts would differ by model. Keep Opus 5.5 for risk scoring and recommendation until an eval shows Haiku matches it there.
2. **Fast mode on Opus 5.5** generates output up to 2.5 times faster, at twice the price ($8 / $40 per million). Outputs here are short (about 170 tokens per call), so most of each call is fixed overhead, and fast mode would not get four sequential calls under 5 s.
3. **Fewer calls.** Merging risk scoring and recommendation into one call removes about a quarter of the latency. It also weakens the separation the lab asks for, and it removes the separate scoring step that the policy guard checks the decision against. That check is a consistency check, not an independent one: the scoring prompt also states the 0.4 and 0.7 bands (see section 7).

## Caveats

- Three cases is a small sample. The figures show the order of magnitude, not a production SLA.
- Retries add cost and time. A retry after a bad answer is a full extra call, about $0.008. A retry after a timeout costs time instead: each model request has a 60 s client timeout (`--request-timeout`, much shorter than the SDK default), so a step that keeps timing out escalates after at most 3 × 60 s plus 1.5 s of backoff, just over 3 minutes. The backoff waits are traced as their own events, so they count in the per-case latency. Cost under timeouts is a lower bound: a timed-out attempt is recorded as 0 tokens, but with a real 60 s timeout the server may already have processed, and billed, the request.
- Latency was measured from a laptop over the public internet and includes network time.
- The Haiku figures re-price Opus token counts. They are a cost comparison, not a measured Haiku run. A measured comparison is in [model-routing.md](model-routing.md).
