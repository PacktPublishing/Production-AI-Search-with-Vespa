| run | p50 | p95 |
|---|---|---|
| phased_h10 | 934.7 ms | 967.3 ms |
| ltr_global | 910.1 ms | 918.6 ms |
| ltr_global_t400 | 926.1 ms | 957.8 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.

