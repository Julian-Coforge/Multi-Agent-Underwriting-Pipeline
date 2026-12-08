# Per-agent model routing (optional extra, M9)

This is an extra beyond the Week 8 rubric. It follows up option 1 in [cost-latency.md](cost-latency.md), "a smaller model for the simple steps", which M6 only estimated by re-pricing Opus tokens. Here the cheaper model is actually run, and the results are measured.

## Question

Can the pipeline run intake and enrichment on Claude Haiku 5.5 and keep Claude Opus 5.5 for risk scoring and recommendation, and what does that change in cost, latency and decisions?

## Design

| Configuration | Intake | Enrichment | Risk scoring | Recommendation |
|---|---|---|---|---|
| `all-opus` (baseline, the submitted pipeline) | Opus 5.5 | Opus 5.5 | Opus 5.5 | Opus 5.5 |
| `mixed` | Haiku 5.5 | Haiku 5.5 | Opus 5.5 | Opus 5.5 |
| `all-haiku` | Haiku 5.5 | Haiku 5.5 | Haiku 5.5 | Haiku 5.5 |

Why this split: intake extracts fields from text, and its identity fields are checked against the form in code. Risk scoring and recommendation make the final judgement, so they keep the stronger model. Enrichment is the debatable step. Code fetches the records, but the model writes `conflicts_with_declared`, and that list drives decisions: the undeclared claims it found are what led to APP-002's denial. Moving enrichment to Haiku therefore moves a step that affects decisions, and the comparison below is partly a test of whether Haiku finds the same conflicts. Code still guards the end of the pipeline: the policy guard rejects a decision outside the risk bands, whichever model produced it.

The model is configuration, not code. `ModelRoutingLLM` (`adapters/model_router.py`) is one `LLMClient` that forwards each request to the client for its step, so no agent, prompt or orchestrator code changed. Every trace event records the model that actually answered, so the routing is auditable span by span. Effort stays at `low` for every model.

## How to run

Each configuration writes to its own trace folder. The loop runs the three sample applications through each configuration (9 pipeline runs, 36 model calls, well under $1).

```bash
for routing in all-opus mixed all-haiku; do
  for app in data/applications/app_00*.json; do
    uw run --routing "$routing" --trace-dir "traces/routing/$routing" "$app"
  done
done
uw compare traces/routing/all-opus traces/routing/mixed traces/routing/all-haiku
```

The first folder given to `uw compare` is the baseline. If a case is run twice in the same folder, only its latest run counts. To try another split, override one agent, for example `--routing mixed --model risk_scoring=claude-haiku-5-5`.

## How to read the comparison

| Column | Meaning |
|---|---|
| cost/case $ | Mean cost per case, from the traced token counts and `observability/pricing.py`. |
| vs base | Cost change against the baseline. |
| mean s, p95 s | Latency per case (nearest-rank p95; with three cases this is the slowest). |
| real-time | Whether p95 meets the plan's 5 s real-time limit. |
| $/month @10,000 | Mean cost per case times the plan's 10,000 cases a month, at standard prices. |
| decision agreement | Applications on which the configuration reached the same decision as the baseline. |

**Decision agreement is not accuracy.** There are three hand-written applications and no labelled ground truth beyond the outcome each was written to produce. Agreement shows whether a cheaper configuration reaches the same decisions as the submitted pipeline. It cannot show that either one is right, and three cases cannot show how often they would differ in production.

## Results

Real runs on 1 December 2026: the three sample applications, once per configuration, effort `low`. Screenshot 09b is the `uw compare` output.

| Configuration | Cost per case | vs all-opus | Mean latency | p95 latency | Real-time (p95 ≤ 5 s) | At 10,000 cases/month | Decision agreement |
|---|---:|---:|---:|---:|---|---:|---|
| all-opus (baseline) | $0.0303 | | 10.5 s | 10.8 s | no | $303.12 | baseline |
| mixed | $0.0158 | −48% | 8.6 s | 9.1 s | no | $157.92 | 3 of 3 |
| all-haiku | $0.0007 | −98% | 5.9 s | 7.1 s | no | $6.76 | 3 of 3 |

Per agent, mean of three calls (from the trace files). Latencies come from three runs per configuration and vary between runs, so treat them as indicative only:

| Agent | Opus 5.5 cost | Opus 5.5 latency | Haiku 5.5 cost | Haiku 5.5 latency |
|---|---:|---:|---:|---:|
| intake | $0.0066 | 2.2 s | $0.0002 | 1.2 to 1.6 s |
| enrichment | $0.0077 | 3.0 s | $0.0002 | 1.4 to 1.5 s |
| risk scoring | $0.0081 | 2.8 s | $0.0002 | 1.4 s |
| recommendation | $0.0080 | 2.6 s | $0.0002 | 1.5 s |

Every span succeeded on its first attempt. No configuration needed a retry or escalated a case.

### What the numbers say

- **Mixed routing halves the cost and kept every decision in this sample.** Moving intake and enrichment to Haiku cut the cost per case by 48%, from $0.030 to $0.016. All the remaining cost is the two Opus judgement steps. Its mean latency was 1.9 s lower in these runs, but that difference is not reliable: latency varies a lot from run to run. The mixed APP-002 trace shows a mixed run whose Haiku enrichment call took 4.3 s, with the whole case taking 12.2 s, slower than the 11.3 s all-Opus final run of the same application. Three runs per configuration cannot measure a latency difference.
- **Token counts barely moved.** Haiku used the same input tokens and a similar number of output tokens, so the saving comes from the price per token (40 times lower), not from shorter answers. That supports M6's estimate: re-pricing Opus tokens on Haiku predicted $0.0008 per case for all-Haiku, and the measured figure is $0.0007.
- **All-Haiku agreed on all three decisions too, but its risk scores moved.** Haiku scored APP-002 at 0.92 (Opus: 0.95) and APP-003 at 0.45 (Opus: 0.50). Both landed in the same policy band, so the decisions match. But 0.45 is close to the 0.4 approve threshold. A small shift on a borderline case would change the band, and the policy guard would then allow an approval that Opus would not have reached. Three cases cannot show how often that happens.
- **No configuration is real-time.** Even all-Haiku has a p95 of 7.1 s against the 5 s limit, because the four calls still run in sequence. M6's verdict stands: run underwriting as a batch job.

### Conclusion

Mixed routing is a **candidate, pending a labelled evaluation**. It is not ready to adopt. It halved the cost and kept every decision here, and Haiku found the same undeclared claims for APP-002 that Opus did. But three hand-written cases show consistency with the baseline, not accuracy, and this run cannot show how often Haiku's enrichment would miss a conflict that changes a decision. If the evaluation confirms it, mixed routing through the Message Batches API would come to about $0.008 per case, or about $79 a month at 10,000 cases.

All-Haiku is not a candidate on this evidence: the borderline case scored 0.45 against Opus's 0.50, closer to the approve threshold. That drift is a warning, not a measurement. Opus's own run-to-run variation on the same case was not measured (two Opus runs of APP-001 on the same code scored it 0.12 and 0.1), so some or all of the 0.05 could be noise. Repeating each case several times per model would separate the two. The evaluation needed for either is a labelled set of applications that includes cases near the 0.4 and 0.7 thresholds and cases with subtle conflicts between the declared and recorded history.

## Model fallback (M13)

Routing picks one model per agent. `--fallback-model` adds a second model per call for **intake and enrichment only**: when the planned model fails transiently, the fallback answers in the same attempt, before the retry policy waits and tries again.

```bash
uw run --show-trace --trace-dir /tmp/uw --fallback-model claude-haiku-5-5 --inject-fault enrichment=1 data/applications/app_001_low_risk.json
```

Opus times out once on enrichment (an injected fault), Haiku answers, and the case continues with no retry and no backoff. The trace shows `model` as Haiku for that span and a `fallback:` line with the Opus error. Without `--fallback-model` the same run retries, waits 0.5 s and succeeds on attempt 2.

Fallback is off by default, and risk scoring and recommendation never fall back. The comparison above found Haiku not trusted for the judgement steps (0.45 against 0.50 on the borderline case, next to the 0.4 edge), so letting it score or decide whenever Opus has a transient failure would contradict that finding. A transient failure there is retried on Opus and then referred to a human. Intake and enrichment are the steps the mixed preset already runs on Haiku, so a fallback there trades nothing the comparison did not already accept. The trace makes every fallback visible to the human reviewer.

### Provider fallback (M14)

Both Claude models go through the same Anthropic account, so an outage, a rejected key or a spent budget defeats the model fallback. `--fallback-provider azure-openai` adds an Azure OpenAI deployment as the last fallback for the same two steps: it answers when both Claude models failed transiently, or at once when Anthropic rejects the account (`ProviderUnavailableError`).

```bash
ANTHROPIC_API_KEY=invalid uw run --show-trace --trace-dir /tmp/uw --fallback-model claude-haiku-5-5 --fallback-provider azure-openai data/applications/app_001_low_risk.json
```

With the invalid key, intake and enrichment are answered by Azure (their `fallback:` lines read "Anthropic failed: AuthenticationError ..."), and risk scoring fails once and is referred to a human, as the judgement steps never fall back. The Azure deployment should be a small model, for the same reason Haiku is the model fallback: these steps extract and summarise, they do not judge.

## Caveats

- Three applications is a small sample. The figures show the order of magnitude only.
- Latency is measured from a laptop over the public internet and includes network time.
- The prompts were written and checked against Opus 5.5. Haiku may do better with prompts tuned for it.
- Claude Haiku 5.5 has no server-side refusal fallback. A refusal becomes a `PermanentError`, which escalates the case to a human, so it would show as a `refer_to_human` decision.
- Before adopting a cheaper route in production, it would need an eval over a labelled set of applications, not three samples.
