_Client latency, each figure the median over the measured passes of that pass's
own. The last column is Vespa's own reported time (searchtime), measured inside
the engine: it leaves out the query embedding and the network, and the rows are
not ranked by it._

| run | hits | p50 | p95 | p99 | max | Vespa-reported p50 |
|---|---|---|---|---|---|---|
| first_stage-again | 400 | 27.5 ms | 35.3 ms | 42.0 ms | 52.6 ms | 12.0 ms |
| ltr_text-before | 400 | 30.2 ms | 38.7 ms | 45.9 ms | 67.8 ms | 14.0 ms |
| ltr_text_first | 400 | 30.5 ms | 45.2 ms | 73.4 ms | 121.3 ms | 15.0 ms |
| ltr_text_d6 | 400 | 29.8 ms | 39.2 ms | 46.6 ms | 67.7 ms | 14.0 ms |
| ltr_text-after | 400 | 29.1 ms | 37.8 ms | 45.0 ms | 66.4 ms | 13.0 ms |
| first_stage-hits10 | 10 | 15.1 ms | 18.9 ms | 23.9 ms | 35.7 ms | 4.0 ms |
| ltr_text-hits10 | 10 | 15.9 ms | 20.2 ms | 24.9 ms | 41.2 ms | 4.0 ms |
| lexical-first_stage | 400 | 15.2 ms | 21.2 ms | 27.9 ms | 36.6 ms | 9.0 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.

