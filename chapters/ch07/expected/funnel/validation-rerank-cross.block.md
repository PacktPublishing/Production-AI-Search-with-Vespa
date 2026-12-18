_Profile `phased`, phase `global` (`ranking.globalPhase.rerankCount`), candidate depth 400, other phase (`ranking.rerankCount`) pinned at 0, reference count 10_

| rerank count | ndcg@10 | ndcg@10 vs floor (0) | ndcg@10 vs reference (10) | recall@10 | recall@100 | mrr | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.482 | — | -0.014 [-0.019, -0.008], real | 0.332 | 0.690 | 0.778 | 115.4 ms | 124.2 ms | 132.2 ms |
| 5 | 0.488 | +0.007 [+0.002, +0.011], real | -0.007 [-0.010, -0.004], real | 0.332 | 0.690 | 0.799 | 513.8 ms | 525.0 ms | 535.5 ms |
| 10 | 0.495 | +0.014 [+0.008, +0.019], real | — | 0.332 | 0.690 | 0.804 | 937.2 ms | 947.5 ms | 958.2 ms |

