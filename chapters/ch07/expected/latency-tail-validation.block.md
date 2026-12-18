_Client latency, each figure the median over the measured passes of that pass's
own. The last column is Vespa's own reported time (searchtime), measured inside
the engine: it leaves out the query embedding and the network, and the rows are
not ranked by it._

| run | hits | p50 | p95 | p99 | max | Vespa-reported p50 |
|---|---|---|---|---|---|---|
| first_stage-again | 400 | 113.0 ms | 121.8 ms | 129.2 ms | 140.3 ms | 16.0 ms |
| ltr_second-before | 400 | 91.4 ms | 101.4 ms | 110.9 ms | 127.6 ms | 20.0 ms |
| ltr_second_first | 400 | 113.0 ms | 205.2 ms | 374.6 ms | 779.5 ms | 42.0 ms |
| ltr_second-after | 400 | 91.9 ms | 100.5 ms | 108.2 ms | 126.4 ms | 19.0 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.

