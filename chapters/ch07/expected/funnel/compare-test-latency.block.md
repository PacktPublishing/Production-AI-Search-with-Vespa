| run | p50 | p95 |
|---|---|---|
| bm25_tuned | 13.1 ms | 18.4 ms |
| semantic | 23.5 ms | 29.2 ms |
| hybrid_rrf | 26.5 ms | 33.7 ms |
| hybrid_linear | 26.5 ms | 33.6 ms |
| first_stage | 113.1 ms | 122.2 ms |
| phased_title | 317.9 ms | 325.5 ms |
| phased | 939.2 ms | 951.4 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.

