| | |
|---|---|
| run | llm, k = 3, shape `alternative` |
| questions | 872 |
| success | 0.883 ± 0.021 (widest for this n: ± 0.033) |
| hit@k | 0.898 |
| precision@k | 0.664 |
| context bytes, mean | 801 |
| tool statuses | malformed 135, ok 1719, over_constrained 88 |
| queries per task, p50 / p95 | 3 / 4 |
| surface | query |
| invalid queries per task | 0.155 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

