| | |
|---|---|
| run | llm, k = 3, the oracle's products supplied, shape `alternative` |
| questions | 470 |
| success | 0.983 ± 0.012 (widest for this n: ± 0.045) |
| hit@k | 0.375 |
| precision@k | 0.221 |
| context bytes, mean | 35 |
| tool statuses | malformed 3, ok 49, over_constrained 4 |
| queries per task, p50 / p95 | 0 / 1 |
| surface | query |
| invalid queries per task | 0.006 |

n = 470. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1. Hard-negative subset: the 470 questions, of 872, whose pool holds at least one product labelled irrelevant (I).

