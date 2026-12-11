# Evaluation after the date-aware retrieval fix, 11 Dec 2026

Source: [Eval run 48776128886](https://github.com/mlexpnew/reglens/actions/runs/48776128886), branch `product`, config `full`, same LLM as the baseline (`gemini-2.5-flash`), so the change is attributable to retrieval.

### RegLens evaluation (36 questions: 27 single, 3 multi, 4 unanswerable, 2 off_topic)

LLM providers: `gemini:gemini-2.5-flash`

**Retrieval** (no LLM)

| Metric | Score |
|---|---|
| recall_at_1 | 95% |
| recall_at_4 | 98% |
| gate_pass_answerable | 100% |
| gate_block_negative | 50% |

| Metric | full |
|---|---|
| **Coverage (questions run)** | 36/36 |
| Answer rate (answerable) | 100% |
| Fact recall | 100% |
| Fully correct answers | 100% |
| Citation precision | 98% |
| Citation recall | 100% |
| Refusal accuracy (unanswerable + off-topic) | 100% |
| Claims with ungrounded numbers | 0% |
| Latency p50 (s) | 6.3 |
| Latency p95 (s) | 16.9 |
| LLM calls per question | 2.8 |
| Approx. tokens per question | 1,794 |
| Errors | 0 |
| Skipped (quota) | 0 |

<details><summary>Per-question results: full</summary>

| Question | Category | Outcome | Facts | Cited circulars | Latency (s) |
|---|---|---|---|---|---|
| angel-1 | single | verified | 1/1 | angel-funds-ai-timeline | 8.01 |
| angel-2 | single | verified | 1/1 | angel-funds-ai-timeline | 7.54 |
| jagrook-1 | single | verified | 1/1 | broker-investor-awareness-jagrook | 6.58 |
| jagrook-2 | single | verified | 1/1 | broker-investor-awareness-jagrook | 6.26 |
| etf-1 | single | verified | 1/1 | etf-preopen-timeline-extension | 7.04 |
| fpi-1 | single | verified | 1/1 | fpi-gsec-compliance | 5.46 |
| epi-1 | single | verified | 2/2 | epi-margin-waiver | 5.5 |
| epi-2 | single | verified | 1/1 | epi-margin-waiver | 5.3 |
| isin-1 | single | verified | 1/1 | isin-debt-private-placement | 6.03 |
| isin-2 | single | verified | 3/3 | isin-debt-private-placement | 13.27 |
| isin-3 | single | verified | 2/2 | isin-debt-private-placement | 5.8 |
| mb-1 | single | verified | 1/1 | merchant-banker-exemption-debt | 7.75 |
| mb-2 | single | verified | 1/1 | merchant-banker-exemption-debt | 5.71 |
| cyber-1 | single | verified | 2/2 | cyber-incident-fire-format | 20.15 |
| cyber-2 | single | verified | 2/2 | cyber-incident-fire-format | 8.56 |
| ra-1 | single | verified | 1/1 | ra-call-records | 6.66 |
| ra-2 | single | verified | 1/1 | master-circular-research-analysts-2026, ra-call-records | 5.62 |
| ra-3 | single | verified | 1/1 | ra-call-records | 7.78 |
| cpl-1 | single | verified | 1/1 | commodity-position-limits | 5.06 |
| cpl-2 | single | verified | 1/1 | commodity-position-limits | 5.32 |
| cpl-3 | single | verified | 2/2 | commodity-position-limits | 4.96 |
| cro-1 | single | verified | 3/3 | credit-risk-o-meter | 9.54 |
| cro-2 | single | verified | 1/1 | credit-risk-o-meter | 6.41 |
| cro-3 | single | verified | 1/1 | credit-risk-o-meter | 6.04 |
| cas-1 | single | verified | 2/2 | closing-auction-derivatives | 7.03 |
| cas-2 | single | verified | 1/1 | closing-auction-derivatives | 5.42 |
| cas-3 | single | verified | 2/2 | closing-auction-derivatives | 6.03 |
| multi-1 | multi | verified | 2/2 | isin-debt-private-placement, merchant-banker-exemption-debt | 16.77 |
| multi-2 | multi | verified | 2/2 | angel-funds-ai-timeline, broker-investor-awareness-jagrook | 16.93 |
| multi-3 | multi | verified | 2/2 | commodity-position-limits, credit-risk-o-meter | 13.51 |
| none-1 | unanswerable | refused (Analyst found no supporting evidence.) | - | - | 4.41 |
| none-2 | unanswerable | refused (Analyst found no supporting evidence.) | - | - | 4.76 |
| none-3 | unanswerable | refused (Analyst found no supporting evidence.) | - | - | 13.47 |
| none-4 | unanswerable | refused (No passage reached relevance 0.10.) | - | - | 3.69 |
| off-1 | off_topic | refused (No passage reached relevance 0.10.) | - | - | 7.37 |
| off-2 | off_topic | refused (No passage reached relevance 0.10.) | - | - | 6.0 |

</details>
