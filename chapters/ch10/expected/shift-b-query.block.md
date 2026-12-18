| profile | agent statements, ndcg@10: mean (p25 / p50 / p75) | human query in the pool | human query over the corpus | agent − human, in the pool | agent − human, over the corpus |
|---|---|---|---|---|---|
| bm25_tuned | 0.752 (0.634 / 0.789 / 0.918), n = 1,101 | 0.700 (0.589 / 0.742 / 0.863) | 0.444 (0.179 / 0.451 / 0.698) | +0.051 [+0.037, +0.065], real | +0.304 [+0.283, +0.324], real |
| semantic | 0.773 (0.665 / 0.804 / 0.920), n = 1,101 | 0.736 (0.625 / 0.777 / 0.875) | 0.465 (0.233 / 0.480 / 0.718) | +0.039 [+0.027, +0.052], real | +0.311 [+0.292, +0.330], real |
| hybrid_rrf | 0.771 (0.670 / 0.804 / 0.923), n = 1,101 | 0.733 (0.623 / 0.784 / 0.872) | 0.478 (0.246 / 0.496 / 0.717) | +0.039 [+0.026, +0.051], real | +0.292 [+0.272, +0.311], real |
| phased | 0.768 (0.659 / 0.807 / 0.924), n = 1,101 | 0.737 (0.645 / 0.786 / 0.871) | 0.502 (0.276 / 0.548 / 0.751) | +0.032 [+0.019, +0.045], real | +0.265 [+0.244, +0.284], real |

| profile | agent statements, recall@100: mean (p25 / p50 / p75) | human query in the pool | human query over the corpus | agent − human, in the pool | agent − human, over the corpus |
|---|---|---|---|---|---|
| bm25_tuned | 0.930 (0.938 / 1.000 / 1.000), n = 1,101 | 0.915 (0.933 / 1.000 / 1.000) | 0.627 (0.412 / 0.688 / 0.900) | +0.022 [+0.008, +0.034], real | +0.311 [+0.292, +0.329], real |
| semantic | 1.000 (1.000 / 1.000 / 1.000), n = 1,101 | 1.000 (1.000 / 1.000 / 1.000) | 0.689 (0.500 / 0.759 / 0.933) | +0.000 [+0.000, +0.000], inside the noise | +0.316 [+0.299, +0.333], real |
| hybrid_rrf | 1.000 (1.000 / 1.000 / 1.000), n = 1,101 | 1.000 (1.000 / 1.000 / 1.000) | 0.670 (0.471 / 0.750 / 0.933) | +0.000 [+0.000, +0.000], inside the noise | +0.336 [+0.319, +0.354], real |
| phased | 1.000 (1.000 / 1.000 / 1.000), n = 1,101 | 1.000 (1.000 / 1.000 / 1.000) | 0.670 (0.471 / 0.750 / 0.933) | +0.000 [+0.000, +0.000], inside the noise | +0.336 [+0.319, +0.354], real |

n = 1101 statements from 683 questions of the query surface, k = 3; left out: 156 refused by the engine when the agent sent them, 487 with no word to score in a `query` argument, a `query` parameter or an `embed(…)` (words written into the YQL itself, as `title contains …`, are not read), 0 grouping calls. Each statement's words, the agent's own conditions dropped, and its question's human query are sent as the book's request for each profile (100 hits) and scored against that question's human judgements: in the question's pool, the paired comparison (same candidates, same labels, only the wording differs), and the human query also over the whole corpus, as context. Mean, then p25 / p50 / p75; difference = agent minus the human query of the same question, per statement, with a bootstrap interval. Profile order by mean ndcg@10, read off the means with no profile-against-profile interval - agent: semantic > hybrid_rrf > phased > bm25_tuned; human in the pool: phased > semantic > hybrid_rrf > bm25_tuned; human over the corpus: phased > hybrid_rrf > semantic > bm25_tuned.

