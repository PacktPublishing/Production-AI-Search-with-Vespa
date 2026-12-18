_Profile `ltr_second`, phase `second` (`ranking.rerankCount`), candidate depth 400, other phase (`ranking.globalPhase.rerankCount`) pinned at 0, reference count 400_

| rerank count | ndcg@10 | ndcg@10 vs floor (0) | ndcg@10 vs reference (400) | recall@10 | recall@100 | mrr | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.482 | — | -0.013 [-0.021, -0.005], real | 0.332 | 0.690 | 0.778 | 86.7 ms | 94.5 ms | 102.4 ms |
| 400 | 0.495 | +0.013 [+0.005, +0.021], real | — | 0.337 | 0.698 | 0.787 | 90.0 ms | 99.6 ms | 107.8 ms |
| 1000 | 0.496 | +0.015 [+0.006, +0.023], real | +0.002 [-0.001, +0.004], inside the noise | 0.338 | 0.709 | 0.789 | 96.4 ms | 107.4 ms | 118.6 ms |
| 2000 | 0.495 | +0.013 [+0.005, +0.023], real | +0.000 [-0.003, +0.004], inside the noise | 0.338 | 0.712 | 0.788 | 105.2 ms | 117.2 ms | 124.9 ms |
| 5000 | 0.495 | +0.014 [+0.005, +0.023], real | +0.001 [-0.003, +0.005], inside the noise | 0.338 | 0.716 | 0.788 | 117.1 ms | 141.0 ms | 158.8 ms |

