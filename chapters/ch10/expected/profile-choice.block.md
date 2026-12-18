| profile named | `llm-query-none-alternative-k3` | `llm-query-vespa-plain-alternative-k3` | `llm-query-vespa-alternative-k3` | `llm-query-vespa-alternative-k20` |
|---|---|---|---|---|
| `bm25_tuned` | 0 | 0 | 887 | 831 |
| `bm25_title` | 0 | 191 | 524 | 587 |
| `bm25_all` | 0 | 825 | 2 | 1 |
| `hybrid_rrf` | 0 | 0 | 126 | 101 |
| `semantic` | 0 | 17 | 37 | 15 |
| `unranked` | 0 | 11 | 6 | 2 |
| `default` | 0 | 0 | 1 | 0 |
| no profile named | 1,716 | 687 | 161 | 123 |
| statements | 1,716 | 1,731 | 1,744 | 1,660 |
| questions | 872 | 872 | 872 | 872 |

Each column is one log: how many statements named each rank profile in their `ranking` argument - every `query` statement, refused ones included. A statement that named none ran under `bm25_tuned`, the one the application's default query profile names. Counts from one model run per log; no interval.

