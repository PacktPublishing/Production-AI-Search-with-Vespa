| | success | queries per task, p50 / p95 | context bytes, mean | invalid queries per task |
|---|---|---|---|---|
| k = 3 | 0.883 ± 0.021 | 3 / 3 | 869 | 0.179 |
| k = 20 | 0.898 ± 0.020 | 3 / 4 | 3,230 | 0.218 |
| difference | +0.015 [-0.005, +0.034], inside the noise | +0.01 [-0.05, +0.07], inside the noise (mean) | +2361 [+2251, +2471], real (mean) | +0.039 [+0.000, +0.077], inside the noise (mean) |

| | hit@k | precision@k |
|---|---|---|
| k = 3 | 0.900 | 0.661 |
| k = 20 | 0.948 | 0.718 |

n = 872. Difference = k = 20 minus k = 3, question by question, with a bootstrap interval; success is 1 or 0 per question, queries and bytes are per question. Invalid queries per task = statements or calls refused, over questions.

