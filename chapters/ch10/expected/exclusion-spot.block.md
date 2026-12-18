| mode | description | success | statements | refused | refused, with `!=` | accepted `!(brand contains …)` | answers with no product id | brand recall |
|---|---|---|---|---|---|---|---|---|
| alternative | the page as it ships | 88 | 199 | 17 | 16 | 37 | 2 | — |
| alternative | with the sentence | 91 | 194 | 0 | 0 | 136 | 2 | — |
| brands | the page as it ships | 23 | 296 | 12 | 8 | 18 | — | 0.540 |
| brands | with the sentence | 27 | 295 | 6 | 0 | 183 | — | 0.610 |
| alternative, facts supplied | the page as it ships | 86 | 216 | 45 | 38 | 68 | 7 | — |
| alternative, facts supplied | with the sentence | 91 | 184 | 0 | 0 | 148 | 1 | — |

Questions: 100 drawn at random from the 872 of the split (seed 20261211), the same for every row. One model run each side; the side on the page as it ships is the same questions read from the full runs. Refused: statements the engine refused (`malformed`); with `!=`: those containing `!=`. Accepted `!(brand contains …)`: statements with that exclusion that returned results. A demonstration of what the sentence changes in the statements, not a measurement of success: 100 questions and one pass cannot tell a few points apart.

