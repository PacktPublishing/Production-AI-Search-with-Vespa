| | |
|---|---|
| run | llm, k = 3, shape `alternative` |
| questions | 872 |
| success | 0.849 ± 0.024 (widest for this n: ± 0.033) |
| hit@k | 0.837 |
| precision@k | 0.552 |
| context bytes, mean | 742 |
| tool statuses | malformed 211, ok 1661, over_constrained 16 |
| queries per task, p50 / p95 | 2 / 3 |
| surface | query |
| invalid queries per task | 0.242 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

