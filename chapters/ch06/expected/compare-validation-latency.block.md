| run | p50 | p95 |
|---|---|---|
| first_stage | 31.1 ms | 41.8 ms |
| ltr_text | 30.8 ms | 40.3 ms |
| ltr_text_3x50 | 29.5 ms | 38.2 ms |
| ltr_text_3x200 | 30.8 ms | 40.5 ms |
| ltr_text_grid | 31.7 ms | 42.4 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.

