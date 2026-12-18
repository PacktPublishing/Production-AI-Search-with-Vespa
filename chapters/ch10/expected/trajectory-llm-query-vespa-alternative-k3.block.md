| | |
|---|---|
| run | llm, k = 3, shape `alternative` |
| questions | 872 |
| success | 0.883 ± 0.021 (widest for this n: ± 0.033) |
| hit@k | 0.900 |
| precision@k | 0.661 |
| context bytes, mean | 869 |
| tool statuses | malformed 156, ok 1783, over_constrained 41 |
| queries per task, p50 / p95 | 3 / 3 |
| surface | query |
| invalid queries per task | 0.179 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

