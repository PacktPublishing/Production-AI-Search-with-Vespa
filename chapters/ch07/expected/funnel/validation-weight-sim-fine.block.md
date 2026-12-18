_Profile `phased`, input `query(w_sim)`, second-phase count 100 (`ranking.rerankCount`), global-phase count 0 (`ranking.globalPhase.rerankCount`), candidate depth 400_

| w_sim | ndcg@10 | ndcg@10 vs floor (0.0) | ndcg@10 vs best (0.002) | recall@10 | recall@100 | mrr | p50 |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.482 | — | -0.012 [-0.018, -0.006], real | 0.332 | 0.690 | 0.778 | 114.2 ms |
| 0.001 | 0.492 | +0.010 [+0.006, +0.015], real | -0.002 [-0.006, +0.001], inside the noise | 0.337 | 0.690 | 0.784 | 113.9 ms |
| 0.002 | 0.494 | +0.012 [+0.006, +0.018], real | — | 0.338 | 0.690 | 0.786 | 114.1 ms |
| 0.003 | 0.491 | +0.010 [+0.003, +0.017], real | -0.003 [-0.005, -0.000], real | 0.336 | 0.690 | 0.783 | 116.6 ms |
| 0.005 | 0.488 | +0.007 [-0.002, +0.015], inside the noise | -0.006 [-0.010, -0.001], real | 0.333 | 0.690 | 0.782 | 116.5 ms |

