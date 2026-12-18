_Profile `phased`, input `query(w_cross)`, second-phase count 25 (`ranking.rerankCount`), global-phase count 10 (`ranking.globalPhase.rerankCount`), candidate depth 400_

| w_cross | ndcg@10 | ndcg@10 vs floor (0.0) | ndcg@10 vs best (0.7) | recall@10 | recall@100 | mrr | p50 |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.494 | — | -0.009 [-0.013, -0.004], real | 0.337 | 0.690 | 0.786 | 952.3 ms |
| 0.3 | 0.497 | +0.004 [+0.001, +0.006], real | -0.005 [-0.008, -0.001], real | 0.337 | 0.690 | 0.790 | 941.0 ms |
| 0.5 | 0.499 | +0.005 [+0.002, +0.009], real | -0.003 [-0.006, -0.001], real | 0.337 | 0.690 | 0.794 | 986.5 ms |
| 0.7 | 0.502 | +0.009 [+0.004, +0.013], real | — | 0.337 | 0.690 | 0.801 | 987.0 ms |
| 1.0 | 0.500 | +0.006 [+0.000, +0.013], real | -0.002 [-0.005, +0.001], inside the noise | 0.337 | 0.690 | 0.798 | 986.4 ms |

