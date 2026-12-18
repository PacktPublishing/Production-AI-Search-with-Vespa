_Candidate depth 400, second-phase count 25 (`ranking.rerankCount`), global-phase count 10 (`ranking.globalPhase.rerankCount`)_

| stage | ndcg@10 | ndcg@10 vs previous | recall@100 | p50 | p95 | Δp50 vs previous |
|---|---|---|---|---|---|---|
| first stage alone | 0.482 | — | 0.690 | 115.8 ms | 126.9 ms | — |
| + second phase | 0.494 | +0.012 [+0.006, +0.018], real | 0.690 | 114.7 ms | 124.5 ms | -1.1 ms |
| + global phase | 0.502 | +0.009 [+0.004, +0.013], real | 0.690 | 942.4 ms | 964.8 ms | +827.8 ms |

