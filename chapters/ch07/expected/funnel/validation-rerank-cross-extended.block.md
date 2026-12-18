_Profile `phased`, phase `global` (`ranking.globalPhase.rerankCount`), candidate depth 400, other phase (`ranking.rerankCount`) pinned at 0, reference count 10_

| rerank count | ndcg@10 | ndcg@10 vs floor (0) | ndcg@10 vs reference (10) | recall@10 | recall@100 | mrr | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.482 | — | -0.014 [-0.019, -0.008], real | 0.332 | 0.690 | 0.778 | 112.5 ms | 121.3 ms | 128.9 ms |
| 5 | 0.488 | +0.007 [+0.002, +0.011], real | -0.007 [-0.010, -0.004], real | 0.332 | 0.690 | 0.799 | 537.6 ms | 546.7 ms | 560.8 ms |
| 10 | 0.495 | +0.014 [+0.008, +0.019], real | — | 0.332 | 0.690 | 0.804 | 986.9 ms | 1010.6 ms | 1035.0 ms |
| 25 | 0.511 | +0.030 [+0.020, +0.039], real | +0.016 [+0.009, +0.022], real | 0.342 | 0.690 | 0.806 | 2328.8 ms | 2347.8 ms | 2398.6 ms |

