# Evaluation summary: pilot-20261123-052645

8 graded requests, 4 questions, 2 settings. Left out: 0 not applicable, 0 API errors.

## Accuracy and cost by setting

★ = on the cost/accuracy frontier (no other setting in the same mode is both cheaper and at least as accurate). 95% confidence intervals in brackets.

| Setting | n | Accuracy (95% CI) | Strict (reports) | Cost/request | Cost/correct | p50 | p95 | Retries | Over-refusal | Consistency |
|---|---|---|---|---|---|---|---|---|---|---|
| ★ claude-haiku-5-5 · full · reasoning off · retries 2 · cache on · realtime | 4 | 100% (51%–100%) | 100% | $0.00033 | $0.00033 | 1.1s | 1.7s | 0.00 | 0% | – |
| ★ gpt-6-luna · full · reasoning off · retries 2 · cache on · realtime | 4 | 75% (30%–95%) | 100% | $0.00018 | $0.00024 | 2.6s | 3.6s | 0.00 | 0% | – |

## Accuracy by tier

| Setting | Tier 1 | Tier 4 | Tier 5 |
|---|---|---|---|
| claude-haiku-5-5 · full · reasoning off · retries 2 · cache on · realtime | 100% | 100% | 100% |
| gpt-6-luna · full · reasoning off · retries 2 · cache on · realtime | 100% | 0% | 100% |

## Verdicts (all settings)

| Verdict | Count |
|---|---|
| correct | 7 |
| error | 1 |

## Wrong answers

| Question | Setting | Verdict | Detail |
|---|---|---|---|
| C001 | gpt-6-luna · full · reasoning off · retries 2 · cache on · realtime | error | invalid reference to FROM-clause entry for table "sl" |
