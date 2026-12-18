| | |
|---|---|
| run | llm, k = 3, shape `alternative` |
| boundary | two sellers per question: the anchor product's and the oracle seller with the most products in the oracle |
| questions | 872 |
| answerable: an oracle product inside the boundary | 872 of 872 (1.000) |
| oracle share inside the boundary, p25 / p50 / p75 | 0.143 / 0.214 / 0.333 |
| success | 0.849 ± 0.024 (widest for this n: ± 0.033) |
| tool statuses | filtered 47, malformed 180, ok 1939, over_constrained 39 |
| `filtered` statuses | 47 over 47 questions |
| after a `filtered`, the next step | final 11, lookup ok 3, query ok 32, query over_constrained 1 |
| questions with a `filtered` that went on to an ok search | 33 of 47 |
| recovered: met a `filtered`, answer in the oracle | 33 of 47 |
| no `filtered`, answer in the oracle | 707 of 825 |

n = 872. The boundary is the `tenant` each question ran under; the sellers of the oracle's products come from the build, so the answerable count is the ceiling of success under this boundary and needs no planner. The success interval is 1.96 * sqrt(p(1-p)/n).

