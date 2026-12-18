| | |
|---|---|
| run | llm, k = 3, shape `brands` |
| questions | 872 |
| brand recall, mean | 0.556 |
| brand precision, mean | 0.913 |
| context bytes, mean | 1,944 |
| tool statuses | malformed 127, ok 2472, over_constrained 6 |
| queries per task, p50 / p95 | 3 / 3 |
| surface | query |
| invalid queries per task | 0.146 |

n = 872. Recall: the share of the oracle's brands the table names; precision: the share of the table's brands the oracle names.

