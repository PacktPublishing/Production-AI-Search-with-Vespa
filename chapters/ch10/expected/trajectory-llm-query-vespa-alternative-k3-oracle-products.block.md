| | |
|---|---|
| run | llm, k = 3, the oracle's products supplied, shape `alternative` |
| questions | 872 |
| success | 0.990 ± 0.007 (widest for this n: ± 0.033) |
| hit@k | 0.462 |
| precision@k | 0.290 |
| context bytes, mean | 30 |
| tool statuses | malformed 5, ok 83, over_constrained 5 |
| queries per task, p50 / p95 | 0 / 1 |
| surface | query |
| invalid queries per task | 0.006 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

