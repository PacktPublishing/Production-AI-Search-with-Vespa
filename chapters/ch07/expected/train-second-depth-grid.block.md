| depth limit | leaves | min_data_in_leaf | learning rate | rounds used | deepest tree | validation ndcg@10 (offline) | per-query ndcg@10 vs 3 x 100 |
|---|---|---|---|---|---|---|---|
| none | 3 | default | default | 100 | 2 | 0.7458 | (reference) |
| none | 31 | default | default | 100 | 16 | 0.7441 | -0.002 [-0.009, +0.006], inside the noise |
| 4 | 15 | 20 | 0.05 | 104 | 4 | 0.7457 | -0.000 [-0.005, +0.006], inside the noise |
| 4 | 15 | 100 | 0.05 | 226 | 4 | 0.7446 | -0.001 [-0.007, +0.005], inside the noise |
| 5 | 31 | 20 | 0.05 | 134 | 5 | 0.7476 | +0.002 [-0.005, +0.008], inside the noise |
| 5 | 31 | 100 | 0.05 | 282 | 5 | 0.7489 | +0.003 [-0.004, +0.010], inside the noise |
| 6 | 63 | 20 | 0.05 | 105 | 6 | 0.7448 | -0.001 [-0.008, +0.006], inside the noise |
| 6 | 63 | 100 | 0.05 | 205 | 6 | 0.7454 | -0.000 [-0.008, +0.007], inside the noise |
| 7 | 127 | 20 | 0.05 | 234 | 7 | 0.7445 | -0.001 [-0.010, +0.008], inside the noise |
| 7 | 127 | 100 | 0.05 | 144 | 7 | 0.7446 | -0.001 [-0.009, +0.007], inside the noise |
| 8 | 255 | 20 | 0.05 | 121 | 8 | 0.7435 | -0.002 [-0.011, +0.006], inside the noise |
| 8 | 255 | 100 | 0.05 | 43 | 8 | 0.7452 | -0.001 [-0.009, +0.008], inside the noise |

The stopping point and the bracket both use the validation split, so the
early-stopped rows are read optimistically against the two reference rows,
which train a fixed number of rounds.

