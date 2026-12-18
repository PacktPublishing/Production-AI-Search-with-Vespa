| | |
|---|---|
| run | llm, k = 3, shape `alternative` |
| questions | 872 |
| success | 0.849 ± 0.024 (widest for this n: ± 0.033) |
| hit@k | 0.864 |
| precision@k | 0.615 |
| context bytes, mean | 846 |
| tool statuses | filtered 47, malformed 180, ok 1939, over_constrained 39 |
| queries per task, p50 / p95 | 3 / 4 |
| surface | query |
| invalid queries per task | 0.206 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

