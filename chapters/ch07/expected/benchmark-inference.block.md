| candidates (N) | fetch p50 (ms) | fetch p95 (ms) | ship+score p50 (ms) | ship+score p95 (ms) | external total p50 (ms) | in-engine p50 (ms) | in-engine p95 (ms) | bytes/request p50 |
|---|---|---|---|---|---|---|---|---|
| 10 | 73.5 ms | 79.4 ms | 2.8 ms | 3.8 ms | 76.3 ms | 69.5 ms | 73.3 ms | 6275 |
| 25 | 74.9 ms | 78.7 ms | 3.0 ms | 4.0 ms | 78.1 ms | 71.8 ms | 74.9 ms | 15603 |
| 100 | 79.5 ms | 83.5 ms | 2.0 ms | 3.7 ms | 81.8 ms | 75.1 ms | 79.4 ms | 61264 |

Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop). The mock model service runs on the host, not inside the container VM.

