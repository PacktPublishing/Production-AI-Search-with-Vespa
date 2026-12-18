| run | p50 | p95 |
|---|---|---|
| first_stage | 115.9 ms | 125.8 ms |
| ltr_second_tiny | 117.6 ms | 140.0 ms |
| ltr_second | 105.3 ms | 119.9 ms |
| ltr_second_offline | 108.1 ms | 129.9 ms |
| ltr_second_mid | 111.3 ms | 128.8 ms |
| ltr_second_large | 114.6 ms | 134.5 ms |
| ltr_second_onnx | 111.1 ms | 129.4 ms |
| phased | 947.3 ms | 970.2 ms |
| ltr_global | 911.8 ms | 920.7 ms |
| ltr_global_200 | 911.7 ms | 920.3 ms |
| ltr_global_onnx | 913.1 ms | 922.3 ms |
| ltr_global_g25 | 2160.8 ms | 2174.4 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.

