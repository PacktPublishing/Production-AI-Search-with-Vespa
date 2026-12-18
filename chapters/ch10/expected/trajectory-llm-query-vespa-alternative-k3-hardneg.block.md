| | |
|---|---|
| run | llm, k = 3, shape `alternative` |
| questions | 470 |
| success | 0.828 ± 0.034 (widest for this n: ± 0.045) |
| hit@k | 0.872 |
| precision@k | 0.602 |
| context bytes, mean | 868 |
| tool statuses | malformed 81, ok 994, over_constrained 25 |
| queries per task, p50 / p95 | 3 / 3 |
| surface | query |
| invalid queries per task | 0.172 |

n = 470. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1. Hard-negative subset: the 470 questions, of 872, whose pool holds at least one product labelled irrelevant (I).

