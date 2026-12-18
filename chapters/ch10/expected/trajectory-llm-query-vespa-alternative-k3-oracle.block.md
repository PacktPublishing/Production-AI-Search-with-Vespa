| | |
|---|---|
| run | llm, k = 3, evidence supplied, shape `alternative` |
| questions | 872 |
| success | 0.860 ± 0.023 (widest for this n: ± 0.033) |
| hit@k | 0.872 |
| precision@k | 0.665 |
| context bytes, mean | 748 |
| tool statuses | empty 1, malformed 404, ok 1585, over_constrained 106 |
| queries per task, p50 / p95 | 3 / 4 |
| surface | query |
| invalid queries per task | 0.463 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

