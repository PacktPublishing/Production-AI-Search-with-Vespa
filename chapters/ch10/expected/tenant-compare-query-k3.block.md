| | success | queries per task, p50 / p95 | context bytes, mean | invalid queries per task |
|---|---|---|---|---|
| no boundary | 0.883 ± 0.021 | 3 / 3 | 869 | 0.179 |
| boundary of 2 sellers (pair) | 0.849 ± 0.024 | 3 / 4 | 846 | 0.206 |
| difference | -0.034 [-0.062, -0.007], real | +0.35 [+0.28, +0.42], real (mean) | -23 [-56, +8], inside the noise (mean) | +0.028 [-0.013, +0.069], inside the noise (mean) |

| | tool statuses |
|---|---|
| no boundary | malformed 156, ok 1783, over_constrained 41 |
| boundary of 2 sellers (pair) | filtered 47, malformed 180, ok 1939, over_constrained 39 |

n = 872. Difference = boundary of 2 sellers (pair) minus no boundary, question by question, with a bootstrap interval; success is 1 or 0 per question, queries and bytes are per question. Invalid queries per task = statements or calls refused, over questions.

