| answer | `rules-alternative-k3` | `llm-query-none-alternative-k3` | `llm-query-vespa-plain-alternative-k3` | `llm-query-vespa-alternative-k3` | `llm-query-vespa-alternative-k20` |
|---|---|---|---|---|---|
| `E`, exact | 421 | 416 | 443 | 451 | 452 |
| `S`, substitute | 337 | 324 | 327 | 319 | 331 |
| `C`, complement | 37 | 20 | 15 | 19 | 15 |
| `I`, irrelevant | 71 | 59 | 53 | 48 | 59 |
| a product the query has no label for | 0 | 0 | 0 | 0 | 0 |
| no product id handed back (none, or a sentence) | 4 | 53 | 32 | 32 | 15 |
| `E` or `S`, the anchor's own brand | 2 | 0 | 2 | 3 | 0 |
| successes (`E` + `S`) | 758 of 872 | 740 of 872 | 770 of 872 | 770 of 872 | 783 of 872 |
| `E` among the successes | 55.5% | 56.2% | 57.5% | 58.6% | 57.7% |

Each column is one log of the `alternative` shape: the product each task handed back, by the label the shopper's query gives it in ESCI's judgements. A task succeeds when the product is `E` or `S` and of another brand than the anchor's (the question's oracle); an `E` or `S` product of the anchor's own brand is not in the oracle and is counted on its own row. Counts from one model run per log; no interval.

