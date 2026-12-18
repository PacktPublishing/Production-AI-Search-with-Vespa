| depth limit | leaves | min_data_in_leaf | learning rate | rounds used | deepest tree | validation ndcg@10 (offline) | per-query ndcg@10 vs 3 x 100 |
|---|---|---|---|---|---|---|---|
| none | 3 | default | default | 100 | 2 | 0.7452 | (reference) |
| none | 31 | default | default | 100 | 17 | 0.7416 | -0.004 [-0.011, +0.004], inside the noise |
| 4 | 15 | 20 | 0.05 | 107 | 4 | 0.7432 | -0.002 [-0.007, +0.004], inside the noise |
| 4 | 15 | 100 | 0.05 | 156 | 4 | 0.7443 | -0.001 [-0.007, +0.005], inside the noise |
| 5 | 31 | 20 | 0.05 | 46 | 5 | 0.7423 | -0.003 [-0.009, +0.004], inside the noise |
| 5 | 31 | 100 | 0.05 | 50 | 5 | 0.7424 | -0.003 [-0.009, +0.004], inside the noise |
| 6 | 63 | 20 | 0.05 | 132 | 6 | 0.7411 | -0.004 [-0.012, +0.003], inside the noise |
| 6 | 63 | 100 | 0.05 | 73 | 6 | 0.7458 | +0.001 [-0.007, +0.007], inside the noise |
| 7 | 127 | 20 | 0.05 | 228 | 7 | 0.7393 | -0.006 [-0.015, +0.002], inside the noise |
| 7 | 127 | 100 | 0.05 | 107 | 7 | 0.7417 | -0.004 [-0.012, +0.004], inside the noise |
| 8 | 255 | 20 | 0.05 | 59 | 8 | 0.7374 | -0.008 [-0.017, +0.001], inside the noise |
| 8 | 255 | 100 | 0.05 | 159 | 8 | 0.7409 | -0.004 [-0.013, +0.004], inside the noise |

The stopping point and the bracket both use the validation split, so the
early-stopped rows are read optimistically against the two reference rows,
which train a fixed number of rounds.

