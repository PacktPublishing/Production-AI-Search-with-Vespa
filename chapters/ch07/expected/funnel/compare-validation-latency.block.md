| run | p50 | p95 |
|---|---|---|
| bm25_tuned | 13.0 ms | 18.6 ms |
| semantic | 23.9 ms | 30.2 ms |
| hybrid_rrf | 26.5 ms | 33.7 ms |
| hybrid_linear | 26.5 ms | 34.4 ms |
| first_stage | 113.3 ms | 122.1 ms |
| phased_title | 318.2 ms | 329.5 ms |
| phased | 938.4 ms | 949.8 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.

