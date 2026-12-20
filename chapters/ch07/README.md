# Chapter 7 — Neural Reranking and Model Inference

This directory is the code for Chapter 7 of *Production AI Search with Vespa*. It extends Chapter 6's ranking pipeline with two neural ranking models and turns it into a three-stage pipeline:

- a **first phase** that scores every matched candidate with Chapter 5's formula, `lexical / (1 + lexical) + vector`;
- a **second phase** that adds ColBERT's MaxSim score, from binarized token vectors stored for every product title, for the top 25 candidates per content node;
- a **global phase** that runs a cross-encoder over the product title and bullet points for the top 10 candidates, and combines its score with the second-phase score.

The chapter selects each model's weight and rerank count on the validation set, measures how much each phase contributes to ranking quality and query latency, and then adds the two models' scores to Chapter 6's feature log and retrains LightGBM. It finishes by exporting the trained models to ONNX, checking that Vespa scores what was trained, and comparing in-engine inference with the same model in an external service.

The book explains what each step does and why. This page is the practical half: what to run, in the same order as the chapter, what you should see, and what to do when something goes wrong.

## What is in this directory

```
chapters/ch07/
├── app/                                  the application package Vespa deploys
│   ├── services.xml                      new: a colbert-embedder and a hugging-face-tokenizer beside Chapter 4's embedder
│   ├── models/
│   │   ├── cross_encoder.onnx            new: the cross-encoder, downloaded by bootstrap.sh (not in the repository)
│   │   ├── ltr_second.json               new: M1, the second-phase LightGBM model (3 leaves × 100 trees)
│   │   ├── ltr_second_tiny.json          ┐
│   │   ├── ltr_second_offline.json       │ M1's comparison configurations: 3 × 50, 3 × 300 (the offline
│   │   ├── ltr_second_mid.json           │ grid's choice), 15 × 200 and 31 × 800
│   │   ├── ltr_second_large.json         ┘
│   │   ├── ltr_global.json               new: M2, the global-phase LightGBM model (3 × 100)
│   │   ├── ltr_global_200.json           M2's runner-up, 3 × 200
│   │   └── onnx/
│   │       ├── ltr_second.onnx           new: M1 exported to ONNX
│   │       └── ltr_global.onnx           new: M2 exported to ONNX
│   ├── schemas/
│   │   ├── product.sd                    new fields: colbert, title_tokens, text_tokens; the onnx-model declarations
│   │   └── product/                      one file per rank profile
│   │       ├── phased.profile            new: ColBERT in the second phase, the cross-encoder in the global phase
│   │       ├── phased_title.profile      new: phased, with the cross-encoder reading the title only
│   │       ├── phased_replace.profile    new: MaxSim replaces the first-phase score instead of adding to it
│   │       ├── features.profile          now 52 ranking features: Chapter 6's 50, max_sim and cross_logit
│   │       ├── features_second.profile   new: M1's 51 features, used by the external-inference benchmark
│   │       ├── ltr_second.profile        new: M1 in the second phase over the top 400
│   │       ├── ltr_second_*.profile      ltr_second with a different model file, or the ONNX version
│   │       ├── ltr_global.profile        new: M1 in the second phase, M2 in the global phase over the top 10
│   │       ├── ltr_global_*.profile      ltr_global with the 3 × 200 model, or the ONNX version
│   │       ├── ltr_second_first.profile  new: M1 as the first phase, over every matched candidate
│   │       └── …                         Chapters 3 to 6's profiles, unchanged
│   └── search/query-profiles/
│       └── default.xml                   request defaults, unchanged
├── models_native/                        LightGBM's own save of each model (.lgb), read by the ONNX export and parity tools
├── chapter.toml                          what bootstrap.sh needs for this chapter
├── weight_sweep.py                       evaluates a range of values for one ranking weight
├── rerank_sweep.py                       evaluates a range of rerank counts for one phase
├── funnel_budget.py                      evaluates the pipeline one phase at a time
├── wider_net.py                          counts which relevant products reach each profile's top results
├── export_onnx.py                        converts a LightGBM model to ONNX and checks the conversion
├── test_model_parity.py                  the shape and parity checks
├── benchmark_inference.py                in-engine versus external inference
├── COMMANDS.md                           every command, as run for the book
└── expected/                             the book's reference output; expected/funnel/ holds Sections 7.3 to 7.5's
```

The feature-logging and training tools are Chapter 6's, `chapters/ch06/features_log.py` and `chapters/ch06/train_ltr.py`. The evaluation, comparison, query and memory tools are shared by every chapter and live in `shared/tools/`.

## What you need

The same as Chapter 6, plus two pinned models and the ONNX tools.

|  | Version used for the book | Notes |
| :---- | :---- | :---- |
| Docker | — | Give it **4 CPUs and 10 GB of memory**. Docker Desktop or Rancher Desktop both work. |
| Python | 3.11 (3.11.13) | Only needed to create the virtual environment. |
| Vespa CLI | 8.562.17 | macOS: `brew install vespa-cli`. Linux and Windows: the Vespa GitHub releases page. |
| Vespa image | `vespaengine/vespa:8.751.13` | The same as Chapters 2 to 6. |
| Retrieval model | `BAAI/bge-small-en-v1.5` | Chapter 4's embedder, already in place if you are continuing. |
| Ranking models | `colbert-ir/colbertv2.0`, `cross-encoder/ms-marco-MiniLM-L6-v2` | New. Both pinned to Hugging Face commits. `bootstrap.sh` downloads the cross-encoder and checks its SHA-256 checksum. |
| Training and export packages | LightGBM 4.7.0, onnxmltools 1.16.0, onnx 1.22.0, onnxruntime 1.30.0, scikit-learn, skl2onnx | The `ml` group of Python packages, which `bootstrap.sh` installs. Only the training and export tools use them; Vespa reads the model files directly. |
| Network | — | Access to Hugging Face, the first time the models are downloaded. |

Every pinned version is listed in `docs/pins.md` at the repository root.

## Run it

If you still have the Chapter 6 container running, from the repository root:

```
./bootstrap.sh ch07
```

The script downloads and verifies the cross-encoder model, deploys the application package, and feeds the whole catalogue again. The feed is needed because the three new fields are computed at indexing time; redeploying the package alone does not populate them for existing documents. The deploy prints two warnings: the `document-summary 'context'` warning from earlier chapters, and a warning that the changed fields may require re-indexing. Both are expected; the feed that follows takes care of the second. On the reference machine (Apple M4 Pro, 4 CPU / 10 GB Rancher Desktop VM), the feed took about 31 minutes, against 8½ minutes in Chapter 6, because every product now runs through three models as it is written.

If you are starting on a new machine, run `./bootstrap.sh ch07 --fresh` instead. This builds the application and feeds the catalogue once, which took 1,894.7 seconds (about 32 minutes) on the reference machine. Your timings will differ.

Both approaches produce the following state:

```
== at the start of ch07
   build      builds/esci-us-hard-book-s42-kdd-v4
   image      vespaengine/vespa:8.751.13
   documents  101341
   embedders  embedder=BAAI/bge-small-en-v1.5@5c38ec7c colbert=colbert-ir/colbertv2.0@c1e84128
```

The deployed package already carries the selected settings, `w_sim` 0.002, `w_cross` 0.7, and rerank counts of 25 and 10, and the trained model files, so every profile works before you run anything.

## The commands in this chapter

The steps below follow the chapter, section by section. Run them from the repository root after `bootstrap.sh` has finished.

Most commands save their result in `expected/` or `expected/funnel/`, replacing the book's copy of that file, so that `git diff chapters/ch07/expected/` shows how your run compares with the book's. To put the book's files back, run `git checkout chapters/ch07/expected/`.

**Run the memory reading first.** If you want a memory figure comparable with the book's, take it straight after a fresh bootstrap (`--fresh`), before any query. It takes at least twenty minutes; the command is under *Query and document token representations*.

**Budget your time.** This chapter is far slower to reproduce than Chapter 6, because every request that runs the cross-encoder costs close to a second. On the reference machine, the evaluations take roughly 16 hours in total. The ColBERT steps (Section 7.3) take about 2½ hours; the cross-encoder steps (Sections 7.4 and 7.5) about 8 hours, with the `w_cross` sweep alone taking 2 hours 20 minutes; the feature logs about 1¾ hours; the M1 evaluations under an hour; and every M2 evaluation, at about 0.9 seconds per query, 45 minutes to over an hour each. Training, export and every comparison take seconds. You do not have to run everything: every report is committed under `expected/`, and the comparison commands read those files without querying Vespa. One way to spend less time is to run the ColBERT steps, the feature logs, the training and the M1 steps, and read the cross-encoder and M2 results from the committed files.

**The query inputs.** Every request against a profile that uses ColBERT or the cross-encoder needs the query's ColBERT token vectors and cross-encoder token IDs. `evaluate.py` adds both when given `--reranker-input qt=colbert --reranker-input qt_cross=tokenizer`, and the sweep tools add them themselves. The baseline requests send them too, so every comparison measures the same query inputs.

**Two modes.** As in Chapter 6, **retrieval mode**, the default, searches the full catalogue; **rerank mode**, `--mode rerank`, restricts each query to products with known relevance judgments. Profiles that run M2 in the global phase are asked for 10 hits, the number the global phase reranks (see *Improving learned ranking with neural model scores*); every other evaluation asks for 400.

**Reading a comparison.** `compare.py --block comparison` prints each profile's change against a baseline, query by query, with a 95% interval. It labels a difference **real** when the interval excludes zero, which the chapter calls statistically significant, and **inside the noise** when the interval includes zero. The sweep tools print the same labels.

### Where expensive models run

**The baseline.** The `phased` profile with both rerank counts set to zero ranks by its first phase alone; the reports label it `first_stage`. It still sends both query inputs, so it carries the same per-query work as the reranked runs:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/funnel/validation-first_stage.json > chapters/ch07/expected/funnel/validation-first_stage.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/funnel/test-first_stage.json > chapters/ch07/expected/funnel/test-first_stage.block.md
```

**What you should see:**

| Split | NDCG@10 | Recall@10 | Recall@100 | MRR |
| :---- | :---- | :---- | :---- | :---- |
| Validation | 0.482 | 0.332 | 0.690 | 0.778 |
| Test | 0.489 | 0.347 | 0.706 | 0.790 |

These are consistent with Chapter 6's baseline. The median latency is not: about 113 ms, against 31.1 ms in Chapter 6. The difference is the query encoding, the `max_sim` match-feature computed for each of the 400 returned hits, and the cross-encoder's inputs carried with each hit.

**Chapter 5's profiles in this environment.** The chapter compares that latency with Chapter 5's `hybrid_linear`, evaluated in the same environment with 400 hits. The same commands evaluate the other earlier profiles, which the comparison tables under *Cross-encoder scoring and global-phase inference* include as reference rows:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 400 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/validation-hybrid_linear.json > chapters/ch07/expected/funnel/validation-hybrid_linear.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 400 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/test-hybrid_linear.json > chapters/ch07/expected/funnel/test-hybrid_linear.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_rrf --hits 400 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/validation-hybrid_rrf.json > chapters/ch07/expected/funnel/validation-hybrid_rrf.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_rrf --hits 400 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/test-hybrid_rrf.json > chapters/ch07/expected/funnel/test-hybrid_rrf.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever semantic --ranking semantic --hits 400 --label semantic --block headline --out chapters/ch07/expected/funnel/validation-semantic.json > chapters/ch07/expected/funnel/validation-semantic.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever semantic --ranking semantic --hits 400 --label semantic --block headline --out chapters/ch07/expected/funnel/test-semantic.json > chapters/ch07/expected/funnel/test-semantic.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever lexical --ranking bm25_tuned --hits 400 --label bm25_tuned --block headline --out chapters/ch07/expected/funnel/validation-bm25_tuned.json > chapters/ch07/expected/funnel/validation-bm25_tuned.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever lexical --ranking bm25_tuned --hits 400 --label bm25_tuned --block headline --out chapters/ch07/expected/funnel/test-bm25_tuned.json > chapters/ch07/expected/funnel/test-bm25_tuned.block.md
```

**What you should see:** `hybrid_linear` at a median of about 26.5 ms on validation, with NDCG@10 0.483. Its latency is printed under *Cross-encoder scoring and global-phase inference*, once the `phased` reports exist.

### Query and document token representations

Nothing new to query here. The three fields are defined in `app/schemas/product.sd`: `colbert` (`tensor<int8>(token{}, v[16])`, the binarized token vectors), `text_tokens` (`tensor<float>(d0[256])`, the title and bullets) and `title_tokens` (`tensor<float>(d0[96])`, the title alone).

**Memory.** At least twenty minutes. Run it first, straight after `./bootstrap.sh ch07 --fresh`:

```
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch07/expected/memory.json
.venv/bin/python shared/tools/memory.py --from chapters/ch07/expected/memory.json > chapters/ch07/expected/memory.block.md
```

**What you should see:** about 1,274 MB for the index, against 932 MB in Chapter 6, beside 156 MB computed by hand for the title embeddings. Check that the report says `settled: true`. The difference, about 342 MB, is the three new fields. A container continued from Chapter 6 has had its index fed twice and reads higher.

### Reranking candidate sets on content nodes

**Combining MaxSim with the first-phase score.** First the MaxSim weight, `w_sim`, with the second-phase rerank count fixed at 100 and the global phase off. Then a finer grid around the selected value:

```
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.002 0.005 0.01 0.02 0.05 --second 100 --global 0 --passes 1 --out chapters/ch07/expected/funnel/validation-weight-sim.json
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.002 0.005 0.01 0.02 0.05 --from chapters/ch07/expected/funnel/validation-weight-sim.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-sim.block.md
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.001 0.002 0.003 0.005 --second 100 --global 0 --passes 1 --out chapters/ch07/expected/funnel/validation-weight-sim-fine.json
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.001 0.002 0.003 0.005 --from chapters/ch07/expected/funnel/validation-weight-sim-fine.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-sim-fine.block.md
```

| Option | What it does |
| :---- | :---- |
| `--input` | The query input to vary, here `query(w_sim)`. |
| `--values` | The values to evaluate; the first is the baseline every other value is compared against. |
| `--second`, `--global` | The second-phase and global-phase rerank counts, fixed for the whole sweep. |
| `--passes 1` | One measured pass. A weight is chosen on quality, so the sweep does not repeat the query set for latency. |

**What you should see:**

| `w_sim` | NDCG@10 | Δ vs 0 | 95% interval |
| :---- | :---- | :---- | :---- |
| 0 | 0.482 | — | — |
| 0.002 | 0.494 | +0.012 | [+0.006, +0.018] |
| 0.005 | 0.488 | +0.007 | [−0.002, +0.015] |
| 0.01 | 0.481 | −0.000 | [−0.010, +0.009] |
| 0.02 | 0.477 | −0.005 | [−0.016, +0.006] |
| 0.05 | 0.472 | −0.010 | [−0.021, +0.002] |

Only 0.002 gives a statistically significant improvement. In the finer grid, 0.001 to 0.003 all improve on the baseline, and 0.002 stays the best.

**Using MaxSim alone.** `phased_replace` uses `expression: max_sim` in the second phase, replacing the first-phase score. Its rerank-count sweep:

```
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --profile phased_replace --out chapters/ch07/expected/funnel/validation-rerank-colbert-replace.json
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --profile phased_replace --from chapters/ch07/expected/funnel/validation-rerank-colbert-replace.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-colbert-replace.block.md
```

**What you should see:** at a rerank count of 100, NDCG@10 0.468, a change of −0.014 [−0.026, −0.002] against the first-phase score alone, statistically significant. No rerank count improves on the baseline. The sweep takes about 40 minutes.

**Choosing the second-phase rerank count.** With `w_sim` at 0.002 and the global phase off, rerank counts from 0 to 5,000:

```
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --counts 0 5 25 50 100 200 400 1000 2000 5000 --reference-count 100 --param 'input.query(w_sim)=0.002' --out chapters/ch07/expected/funnel/validation-rerank-colbert.json
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --from chapters/ch07/expected/funnel/validation-rerank-colbert.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-colbert.block.md
```

| Option | What it does |
| :---- | :---- |
| `--phase second` | Varies `ranking.rerankCount`, the second phase's count, and sets the global phase's count to 0. `--phase global` does the opposite. |
| `--counts` | The rerank counts to evaluate. Counts above 400 are allowed: the second phase reranks that many of the first phase's best candidates, while the request still returns 400 hits. |
| `--reference-count` | Every row is also compared against this count. |
| `--param` | A query parameter sent with every request, here the selected MaxSim weight. |

**What you should see** (about an hour on the reference machine):

| Second-phase count | NDCG@10 | Δ vs 0 | 95% interval | Recall@100 | p50 | p99 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 0 | 0.482 | — | — | 0.690 | 113.5 ms | 129.0 ms |
| 5 | 0.485 | +0.003 | [−0.000, +0.007] | 0.690 | 113.8 ms | 129.3 ms |
| 25 | 0.494 | +0.012 | [+0.006, +0.018] | 0.690 | 114.1 ms | 131.3 ms |
| 50 | 0.494 | +0.012 | [+0.007, +0.019] | 0.690 | 115.3 ms | 133.3 ms |
| 100 | 0.494 | +0.012 | [+0.006, +0.018] | 0.690 | 114.9 ms | 131.2 ms |
| 200 | 0.494 | +0.012 | [+0.006, +0.018] | 0.695 | 115.0 ms | 132.2 ms |
| 400 | 0.494 | +0.012 | [+0.006, +0.018] | 0.696 | 119.6 ms | 140.2 ms |
| 1,000 | 0.494 | +0.012 | [+0.006, +0.018] | 0.700 | 121.6 ms | 139.5 ms |
| 2,000 | 0.495 | +0.013 | [+0.007, +0.019] | 0.704 | 128.0 ms | 148.0 ms |
| 5,000 | 0.495 | +0.013 | [+0.007, +0.020] | 0.706 | 138.7 ms | 170.1 ms |

NDCG@10 reaches 0.494 at 25 candidates and stays there. Recall@100 starts to rise at 200 and reaches 0.706 at 5,000. The chapter selects 25.

### Cross-encoder scoring and global-phase inference

**Choosing the global-phase rerank count for the cross-encoder.** The second phase is set to 0, so this measures the cross-encoder on top of the first-phase score alone:

```
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --counts 0 5 10 --reference-count 10 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-rerank-cross.json
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --from chapters/ch07/expected/funnel/validation-rerank-cross.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-cross.block.md
```

The 25-candidate row comes from a separate sweep, which takes about 3 hours 20 minutes. Run it only if you want that row:

```
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --counts 0 5 10 25 --reference-count 10 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-rerank-cross-extended.json
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --from chapters/ch07/expected/funnel/validation-rerank-cross-extended.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-cross-extended.block.md
```

**What you should see:**

| Global-phase count | NDCG@10 | Δ vs 0 | 95% interval | MRR | p50 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| 0 | 0.482 | — | — | 0.778 | 115.4 ms |
| 5 | 0.488 | +0.007 | [+0.002, +0.011] | 0.799 | 513.8 ms |
| 10 | 0.495 | +0.014 | [+0.008, +0.019] | 0.804 | 937.2 ms |
| 25 (extended sweep) | 0.511 | +0.030 | [+0.020, +0.039] | 0.806 | 2,328.8 ms |

Each additional candidate adds roughly 80 to 90 ms. The step from 10 to 25 is a further +0.016 [+0.009, +0.022]. The chapter selects 10 to keep the median below one second. The extended sweep's own rows at 0 to 10 read 25 to 50 ms slower than the core sweep's, because it ran in a different session.

**Choosing the product text for cross-encoder scoring.** Evaluate `phased` (title and bullets), `phased_title` (title only) and `phased` with the global phase off, labelled `phased_maxsim_only`, on both splits. No weight or count is passed: they come from the deployed profile:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/validation-phased.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/test-phased.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased_title --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased_title --block headline --out chapters/ch07/expected/funnel/validation-phased_title.json > chapters/ch07/expected/funnel/validation-phased_title.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased_title --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased_title --block headline --out chapters/ch07/expected/funnel/test-phased_title.json > chapters/ch07/expected/funnel/test-phased_title.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --param ranking.globalPhase.rerankCount=0 --label phased_maxsim_only --block headline --out chapters/ch07/expected/funnel/validation-phased-maxsim-only.json > chapters/ch07/expected/funnel/validation-phased-maxsim-only.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --param ranking.globalPhase.rerankCount=0 --label phased_maxsim_only --block headline --out chapters/ch07/expected/funnel/test-phased-maxsim-only.json > chapters/ch07/expected/funnel/test-phased-maxsim-only.block.md
```

Then the comparisons, which read the reports and query nothing:

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_maxsim_only --out chapters/ch07/expected/funnel/compare-validation-vs-maxsim-only.json chapters/ch07/expected/funnel/validation-phased-maxsim-only.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-vs-maxsim-only.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_maxsim_only --out chapters/ch07/expected/funnel/compare-test-vs-maxsim-only.json chapters/ch07/expected/funnel/test-phased-maxsim-only.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-vs-maxsim-only.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_title --out chapters/ch07/expected/funnel/compare-validation-phased-vs-title.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-phased-vs-title.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_title --out chapters/ch07/expected/funnel/compare-test-phased-vs-title.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-phased-vs-title.block.md
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/funnel/compare-validation-latency.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-latency.block.md
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/funnel/compare-test-latency.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-latency.block.md
```

**What you should see:** the second phase alone reads NDCG@10 0.494 on validation and 0.495 on test. Against it, and against each other:

| Comparison | Validation Δ NDCG@10 | Test Δ NDCG@10 |
| :---- | :---- | :---- |
| `phased_title` vs second phase alone | −0.001 [−0.005, +0.003] | −0.003 [−0.006, +0.001] |
| `phased` vs second phase alone | +0.009 [+0.004, +0.013] | +0.004 [−0.000, +0.008] |
| `phased` vs `phased_title` | +0.009 [+0.006, +0.013] | +0.006 [+0.003, +0.010] |

The latency blocks show `phased_title` at a median of about 318 ms and `phased` at about 939 ms, beside `first_stage` at about 113 ms and `hybrid_linear` at 26.5 ms.

### Combining model scores and first-phase signals

**Combining the scores with manually selected weights.** The cross-encoder weight, `w_cross`, with the second-phase count at 25 and the global-phase count at 10. This is the longest single command in the chapter, about 2 hours 20 minutes:

```
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_cross --values 0 0.3 0.5 0.7 1.0 --second 25 --global 10 --passes 1 --param 'input.query(w_sim)=0.002' --out chapters/ch07/expected/funnel/validation-weight-cross.json
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_cross --values 0 0.3 0.5 0.7 1.0 --from chapters/ch07/expected/funnel/validation-weight-cross.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-cross.block.md
```

**What you should see:**

| `w_cross` | NDCG@10 | Δ vs 0 | 95% interval | MRR |
| :---- | :---- | :---- | :---- | :---- |
| 0.0 | 0.494 | — | — | 0.786 |
| 0.3 | 0.497 | +0.004 | [+0.001, +0.006] | 0.790 |
| 0.5 | 0.499 | +0.005 | [+0.002, +0.009] | 0.794 |
| 0.7 | 0.502 | +0.009 | [+0.004, +0.013] | 0.801 |
| 1.0 | 0.500 | +0.006 | [+0.000, +0.013] | 0.798 |

0.7 is the best row; it is not significantly different from 1.0. The median latency stays between about 941 and 987 ms whatever the weight.

**Evaluating the contribution of each ranking phase.** `funnel_budget.py` evaluates the first phase alone, then adds the second phase, then the global phase, at the selected settings, and compares each stage with the one before it (about an hour):

```
.venv/bin/python chapters/ch07/funnel_budget.py --split validation --second 25 --global 10 --hits 400 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-funnel-budget.json
.venv/bin/python chapters/ch07/funnel_budget.py --split validation --from chapters/ch07/expected/funnel/validation-funnel-budget.json --block funnel-budget > chapters/ch07/expected/funnel/validation-funnel-budget.block.md
```

**What you should see:**

| Stage | NDCG@10 | Δ vs previous stage | Recall@100 | p50 | Δ p50 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| First stage alone | 0.482 | — | 0.690 | 115.8 ms | — |
| + Second phase (ColBERT, 25) | 0.494 | +0.012 [+0.006, +0.018] | 0.690 | 114.7 ms | −1.1 ms |
| + Global phase (cross-encoder, 10) | 0.502 | +0.009 [+0.004, +0.013] | 0.690 | 942.4 ms | +827.8 ms |

The latency differences come from end-to-end timings measured on the client, not from per-phase execution times.

**The selected configuration on test.** Every profile against the first-phase baseline, both splits, and the quality tables:

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/funnel/compare-validation-vs-first-stage.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/funnel/compare-test-vs-first-stage.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/funnel/compare-validation-evaluations.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-evaluations.block.md
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/funnel/compare-test-evaluations.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-evaluations.block.md
```

**What you should see:** `phased` against the first stage, +0.021 [+0.013, +0.028] on validation and +0.010 [+0.003, +0.016] on test, statistically significant on both. Its NDCG@10 is 0.502 on validation and 0.499 on test.

### Improving learned ranking with neural model scores

**Preparing training data with neural ranking features.** Chapter 6's tool, pointed at this chapter's `features` profile. One command per split, about 1¾ hours together, because every judged pair runs the cross-encoder:

```
.venv/bin/python chapters/ch06/features_log.py --split train --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/features-train.json
.venv/bin/python chapters/ch06/features_log.py --split validation --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/features-validation.json
.venv/bin/python chapters/ch06/features_log.py --split test --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/features-test.json
```

The rows are written as CSV files under `builds/esci-us-hard-book-s42-kdd-v4/features/`, the same paths Chapter 6's log uses, so this replaces Chapter 6's log. Each JSON report records its CSV's counts and checksum.

**What you should see:**

| Split | Queries | Judged pairs |
| :---- | :---- | :---- |
| Train | 1,715 | 35,019 |
| Validation | 735 | 14,926 |
| Test | 1,050 | 21,503 |

Each log has 56 columns: four identifying the row and 52 features, Chapter 6's 50 plus `max_sim` and `cross_logit`. The BM25-based columns match the book's on every feed, because `features` fixes BM25's average field lengths, as in Chapter 6. The `vector` and `max_sim` columns can differ slightly between containers, which is why the chapter trains and evaluates on the same container.

**The baselines, measured again.** The first-phase baseline and `phased`, in retrieval and rerank mode, both splits. The learned models are compared against these reports:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/validation-first_stage.json > chapters/ch07/expected/validation-first_stage.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/test-first_stage.json > chapters/ch07/expected/test-first_stage.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/validation-first_stage-rerank.json > chapters/ch07/expected/validation-first_stage-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/test-first_stage-rerank.json > chapters/ch07/expected/test-first_stage-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/validation-phased.json > chapters/ch07/expected/validation-phased.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/test-phased.json > chapters/ch07/expected/test-phased.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/validation-phased-rerank.json > chapters/ch07/expected/validation-phased-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/test-phased-rerank.json > chapters/ch07/expected/test-phased-rerank.block.md
```

These agree with the reports under `expected/funnel/` to within 0.0002 in NDCG@10.

**Training and deploying the LightGBM models.** M1 at Chapter 6's 3 × 100, then M1's comparison configurations, then M2 with the grid search and M2's runner-up:

```
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 100 --out chapters/ch07/expected/train-second.json --model-out chapters/ch07/app/models/ltr_second.json --native-out chapters/ch07/models_native/ltr_second.lgb
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --grid --out chapters/ch07/expected/train-second-offline.json --model-out chapters/ch07/app/models/ltr_second_offline.json --native-out chapters/ch07/models_native/ltr_second_offline.lgb
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 50 --out chapters/ch07/expected/train-second-tiny.json --model-out chapters/ch07/app/models/ltr_second_tiny.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 15 --rounds 200 --out chapters/ch07/expected/train-second-mid.json --model-out chapters/ch07/app/models/ltr_second_mid.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 31 --rounds 800 --out chapters/ch07/expected/train-second-large.json --model-out chapters/ch07/app/models/ltr_second_large.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model global --grid --out chapters/ch07/expected/train-global.json --model-out chapters/ch07/app/models/ltr_global.json --native-out chapters/ch07/models_native/ltr_global.lgb
.venv/bin/python chapters/ch06/train_ltr.py --split train --model global --leaves 3 --rounds 200 --out chapters/ch07/expected/train-global-200.json --model-out chapters/ch07/app/models/ltr_global_200.json --native-out chapters/ch07/models_native/ltr_global_200.lgb
```

| Option | What it does |
| :---- | :---- |
| `--model second` | Trains M1 on the 51 features other than `cross_logit`. |
| `--model global` | Trains M2 on all 52 features. |
| `--leaves`, `--rounds` | The model's size: the maximum leaves per tree and the number of trees. |
| `--grid` | Trains 16 models (3, 7, 15 or 31 leaves × 100, 200, 300 or 800 trees) and keeps the best by offline NDCG@10. |
| `--model-out` | The JSON model file the rank profile reads through `lightgbm(...)`. |
| `--native-out` | LightGBM's own save of the same model (`.lgb`), read by the ONNX export and the parity check. |

Training takes about a minute in total. **The training commands overwrite the shipped model files** under `app/models/` and `models_native/`. With the same log they write the same bytes; each training report records the model file's SHA-256 checksum. If a checksum in your reports differs from the committed one, also run the two export commands under *Exporting, validating, and versioning the model*, then deploy, before any evaluation:

```
vespa deploy --wait 300 chapters/ch07/app
```

If your checksums match, the deployed package already serves your models, and nothing needs deploying.

**M1, retrieval mode.** The selected model and its four comparison configurations on validation, and the selected model on test:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/validation-ltr_second.json > chapters/ch07/expected/validation-ltr_second.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_tiny --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_tiny --block headline --out chapters/ch07/expected/validation-ltr_second_tiny.json > chapters/ch07/expected/validation-ltr_second_tiny.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_offline --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_offline --block headline --out chapters/ch07/expected/validation-ltr_second_offline.json > chapters/ch07/expected/validation-ltr_second_offline.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_mid --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_mid --block headline --out chapters/ch07/expected/validation-ltr_second_mid.json > chapters/ch07/expected/validation-ltr_second_mid.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_large --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_large --block headline --out chapters/ch07/expected/validation-ltr_second_large.json > chapters/ch07/expected/validation-ltr_second_large.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/test-ltr_second.json > chapters/ch07/expected/test-ltr_second.block.md
```

**M1, rerank mode,** both splits, and the offline grid's choice on validation:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/validation-ltr_second-rerank.json > chapters/ch07/expected/validation-ltr_second-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/test-ltr_second-rerank.json > chapters/ch07/expected/test-ltr_second-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_offline --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_offline --block headline --out chapters/ch07/expected/validation-ltr_second_offline-rerank.json > chapters/ch07/expected/validation-ltr_second_offline-rerank.block.md
```

**M2.** Both configurations on validation, the selected one on test, and rerank mode. Every request asks for 10 hits. Vespa computes match-features for every returned hit, and `ltr_score_global` depends on `cross_logit`, so asking for 400 hits would run the cross-encoder 400 times per query. Each of these commands takes 45 minutes to over an hour:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/validation-ltr_global.json > chapters/ch07/expected/validation-ltr_global.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_200 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_200 --block headline --out chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/validation-ltr_global_200.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/test-ltr_global.json > chapters/ch07/expected/test-ltr_global.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/validation-ltr_global-rerank.json > chapters/ch07/expected/validation-ltr_global-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_200 --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_200 --block headline --out chapters/ch07/expected/validation-ltr_global_200-rerank.json > chapters/ch07/expected/validation-ltr_global_200-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/test-ltr_global-rerank.json > chapters/ch07/expected/test-ltr_global-rerank.block.md
```

**Evaluating the learned ranking models.** The comparisons read the reports above. The validation comparison against the first stage also reads the ONNX reports from *Exporting, validating, and versioning the model*; if you run in this order, it reads the committed ONNX files for those rows:

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-validation-vs-first-stage.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-test-vs-first-stage.json chapters/ch07/expected/test-first_stage.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_second_onnx.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-vs-phased.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-test-vs-phased.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-validation-rerank-vs-first-stage.json chapters/ch07/expected/validation-first_stage-rerank.json chapters/ch07/expected/validation-ltr_second-rerank.json chapters/ch07/expected/validation-ltr_second_onnx-rerank.json chapters/ch07/expected/validation-ltr_second_offline-rerank.json chapters/ch07/expected/validation-ltr_global-rerank.json chapters/ch07/expected/validation-ltr_global_200-rerank.json chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-validation-rerank-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-test-rerank-vs-first-stage.json chapters/ch07/expected/test-first_stage-rerank.json chapters/ch07/expected/test-ltr_second-rerank.json chapters/ch07/expected/test-ltr_second_onnx-rerank.json chapters/ch07/expected/test-ltr_global-rerank.json chapters/ch07/expected/test-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-test-rerank-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-rerank-vs-phased.json chapters/ch07/expected/validation-phased-rerank.json chapters/ch07/expected/validation-ltr_global-rerank.json chapters/ch07/expected/validation-ltr_global_200-rerank.json chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-validation-rerank-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/compare-validation-evaluations.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-evaluations.block.md
```

**What you should see**, retrieval mode, against the first-phase baseline:

| Profile | Validation NDCG@10 | Δ vs first stage | Test NDCG@10 | Δ vs first stage |
| :---- | :---- | :---- | :---- | :---- |
| `first_stage` | 0.482 | — | 0.489 | — |
| `ltr_second` (M1, + `max_sim`) | 0.495 | +0.013 [+0.005, +0.021], significant | 0.495 | +0.005 [−0.002, +0.013], not significant |
| `phased` (manually selected weights) | 0.502 | +0.021 [+0.013, +0.028], significant | 0.499 | +0.010 [+0.004, +0.016], significant |
| `ltr_global` (M1 + M2, + `cross_logit`) | 0.509 | +0.028 [+0.018, +0.037], significant | 0.502 | +0.013 [+0.004, +0.021], significant |

- M1 also raises Recall@100 significantly: +0.007 [+0.002, +0.013] on validation and +0.008 [+0.002, +0.014] on test.
- `ltr_global` against `phased`: +0.007 [−0.001, +0.016] on validation and +0.003 [−0.004, +0.009] on test, not significant on either split.
- The `ltr_global` rows print a dash for Recall@100, because they ask for 10 hits.
- Chapter 6's `ltr_text`, for comparison, read +0.008 [−0.001, +0.016] on validation and +0.001 [−0.006, +0.008] on test (`chapters/ch06/expected/compare-{validation,test}-vs-first-stage.block.md`).

**Feature importance in the learned ranking models,** printed from the training reports:

```
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-second.json --block importance > chapters/ch07/expected/train-second-importance.block.md
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-global.json --block importance > chapters/ch07/expected/train-global-importance.block.md
```

**What you should see:**

| Model | Top features by share of total gain | Features never used |
| :---- | :---- | :---- |
| M1 (`ltr_second`) | `vector` 44%, `fieldMatch(title).completeness` 22%, `max_sim` 18% | 28 of 51 |
| M2 (`ltr_global`) | `cross_logit` 57%, `vector` 26%, `fieldMatch(title).completeness` 8% | 30 of 52 |

The blocks print gain values, not percentages: M1's total gain is 7,777.0 and M2's 8,240.1.

**Selecting the LightGBM model configuration using retrieval evaluation.** The offline grids, printed from the grid reports, then M2's two configurations compared with each other:

```
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-second-offline.json --block grid > chapters/ch07/expected/train-second-grid.block.md
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-global.json --block grid > chapters/ch07/expected/train-global-grid.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-global-shapes.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/compare-validation-global-shapes.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-global-tiebreak.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/compare-validation-global-tiebreak.block.md
```

**What you should see**, validation, against the first-phase baseline (NDCG@10 0.4818):

| Model | Max leaves × trees | Offline NDCG@10 | Retrieval NDCG@10 | Retrieval Δ vs baseline |
| :---- | :---- | :---- | :---- | :---- |
| M1 | 3 × 100 | 0.7458 | 0.4947 | +0.013 [+0.005, +0.021], significant |
| M1 | 3 × 300 (offline grid's choice) | 0.7478 | 0.4897 | +0.008 [−0.001, +0.017], not significant |
| M1 | 31 × 800 | 0.7299 | 0.3927 | −0.089 [−0.103, −0.074], significant |
| M2 | 3 × 100 (offline grid's choice) | 0.7579 | 0.5095 | +0.028 [+0.018, +0.037], significant |
| M2 | 3 × 200 | 0.7577 | 0.5081 | +0.026 [+0.017, +0.036], significant |

M2's 3 × 200 against 3 × 100 reads −0.001 [−0.004, +0.001], not significant, so the chapter keeps 3 × 100 for both models. The full offline grid has 16 rows for each model.

### Exporting, validating, and versioning the model

**Exporting the model.** Each command converts the native LightGBM file to ONNX with `onnxmltools`, scores every validation row with both LightGBM and ONNX Runtime, and reports the largest difference:

```
.venv/bin/python chapters/ch07/export_onnx.py --model chapters/ch07/models_native/ltr_second.lgb --out chapters/ch07/app/models/onnx/ltr_second.onnx --out-report chapters/ch07/expected/export-second.json
.venv/bin/python chapters/ch07/export_onnx.py --model chapters/ch07/models_native/ltr_global.lgb --out chapters/ch07/app/models/onnx/ltr_global.onnx --out-report chapters/ch07/expected/export-global.json
```

**What you should see:** a largest difference of 4.83 × 10⁻⁷ for M1 and 6.75 × 10⁻⁷ for M2 over all 14,926 validation rows, against a tolerance of 10⁻⁴. These commands overwrite the shipped ONNX files; deploy afterwards only if your model files differ from the book's.

**Invoking the ONNX model.** The ONNX profiles, `ltr_second_onnx` and `ltr_global_onnx`, are already deployed. The function that builds the model's input row, `ltr_input`, is generated rather than written by hand; `export_onnx.py --model chapters/ch07/models_native/ltr_second.lgb --profile-snippet` prints it. Evaluate the ONNX profiles the same way as the native ones (the `ltr_global_onnx` rows take about 45 minutes to an hour each):

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_onnx --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/validation-ltr_second_onnx.json > chapters/ch07/expected/validation-ltr_second_onnx.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second_onnx --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/test-ltr_second_onnx.json > chapters/ch07/expected/test-ltr_second_onnx.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_onnx --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/validation-ltr_second_onnx-rerank.json > chapters/ch07/expected/validation-ltr_second_onnx-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second_onnx --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/test-ltr_second_onnx-rerank.json > chapters/ch07/expected/test-ltr_second_onnx-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_onnx --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/validation-ltr_global_onnx.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global_onnx --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/test-ltr_global_onnx.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_onnx --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/validation-ltr_global_onnx-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global_onnx --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/test-ltr_global_onnx-rerank.json > chapters/ch07/expected/test-ltr_global_onnx-rerank.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-validation-native-vs-onnx.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_onnx.json > chapters/ch07/expected/compare-validation-native-vs-onnx.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-test-native-vs-onnx.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_second_onnx.json > chapters/ch07/expected/compare-test-native-vs-onnx.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-global-native-vs-onnx.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-global-native-vs-onnx.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-test-global-native-vs-onnx.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-global-native-vs-onnx.block.md
```

**What you should see:** every ONNX profile against its native profile reads `+0.000 [+0.000, +0.000]` on both splits: the same NDCG@10 for every query.

**Checking shapes and parity.** `--check-shape` compares the model's feature names, in order, with the feature-log columns before any query runs. The parity check then evaluates every judged validation pair in Vespa and compares the model's score with the score LightGBM, or ONNX Runtime, gives for the logged features. The M2 checks take about 20 minutes each:

```
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_second --model chapters/ch07/models_native/ltr_second.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_second.json --block parity > chapters/ch07/expected/parity-validation-ltr_second.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_second_onnx --model chapters/ch07/models_native/ltr_second.lgb --onnx chapters/ch07/app/models/onnx/ltr_second.onnx --check-shape --out chapters/ch07/expected/parity-validation-ltr_second_onnx.json --block parity > chapters/ch07/expected/parity-validation-ltr_second_onnx.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global --model chapters/ch07/models_native/ltr_global.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_global.json --block parity > chapters/ch07/expected/parity-validation-ltr_global.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global_onnx --model chapters/ch07/models_native/ltr_global.lgb --onnx chapters/ch07/app/models/onnx/ltr_global.onnx --check-shape --out chapters/ch07/expected/parity-validation-ltr_global_onnx.json --block parity > chapters/ch07/expected/parity-validation-ltr_global_onnx.block.md
```

**What you should see:**

| Profile | Format | Pairs compared | Largest difference | Beyond tolerance (0.001) | Shape check |
| :---- | :---- | :---- | :---- | :---- | :---- |
| `ltr_second` | LightGBM JSON | 14,926 | 0 | 0 | PASS |
| `ltr_second_onnx` | ONNX | 14,926 | 7.15 × 10⁻⁷ | 0 | PASS |
| `ltr_global` | LightGBM JSON | 14,926 | 0 | 0 | PASS |
| `ltr_global_onnx` | ONNX | 14,926 | 9.54 × 10⁻⁷ | 0 | PASS |

The tool stops with an error when the shape check fails. It reports pairs beyond tolerance but still finishes successfully, so check the "beyond tolerance" row yourself. A deployment pipeline should fail on both.

**Versioning, monitoring, and rollback.** Nothing new to run. Each training report records its model file's SHA-256 checksum, and `ltr_second` and `ltr_second_tiny` show two model versions served side by side as separate rank profiles. To try one for a single request, pass `--ranking ltr_second_tiny` (the `ranking.profile` parameter) instead of `ltr_second`.

### In-engine versus external inference

The benchmark scores M1 two ways for the same N candidates. In-engine, M1 reranks N candidates in the second phase. Externally, the tool fetches the 51 feature values through `features_second`, which never runs the cross-encoder, sends them as JSON to a small HTTP service that the tool starts on your machine, outside the container, and receives the scores. About 22 minutes:

```
.venv/bin/python chapters/ch07/benchmark_inference.py --split validation --model chapters/ch07/models_native/ltr_second.lgb --candidates 10,25,100 --passes 3 --out chapters/ch07/expected/benchmark-inference.json --block benchmark > chapters/ch07/expected/benchmark-inference.block.md
```

**What you should see** on the reference machine:

| Candidates (N) | In engine, p50 | External total, p50 | Fetch features, p50 | Ship and score, p50 | Payload per request |
| :---- | :---- | :---- | :---- | :---- | :---- |
| 10 | 69.5 ms | 76.3 ms | 73.5 ms | 2.8 ms | 6,275 bytes |
| 25 | 71.8 ms | 78.1 ms | 74.9 ms | 3.0 ms | 15,603 bytes |
| 100 | 75.1 ms | 81.8 ms | 79.5 ms | 2.0 ms | 61,264 bytes |

The external path is 6 to 7 ms slower at every count. The in-engine rows request N hits, so they are not comparable with the 400-hit latencies elsewhere in this chapter.

### Going further

The repository measures more than the chapter prints. `COMMANDS.md` and the full `README.md` in this directory have the commands for each:

- **Latency of every learned profile.** `compare.py --block evaluations-latency` over the validation reports writes `expected/compare-validation-latency.block.md`. M1 runs at a median of 105.3 ms against 115.9 ms for the first stage; `phased` at 947.3 ms and `ltr_global` at 911.8 ms. `expected/compare-validation-latency-extended.block.md` adds M2 reranking 25 candidates instead of 10: NDCG@10 0.521 in one pass, at 2,160.8 ms.
- **Reranking M1 past 400 candidates.** `rerank_sweep.py --profile ltr_second --phase second --counts 0 400 1000 2000 5000 --reference-count 400` (about 30 minutes). NDCG@10 stays at about 0.495 while Recall@100 rises from 0.698 to 0.716. The candidates each query has to choose from, a median of 3,129 and a maximum of 81,978, are in `expected/candidates-validation.block.md`.
- **M1 as the first phase.** `ltr_second_first` scores every matched candidate with M1. Against `ltr_second`, NDCG@10 +0.002 [−0.002, +0.006] and Recall@100 +0.020 [+0.014, +0.027], at a cost in the tail: p99 374.6 ms against 110.9 ms (`expected/latency-tail-validation.block.md`).
- **Which relevant products reach the top ten.** `wider_net.py` counts relevant products that only the vector side or only the keyword side reaches, and how many of them each profile places in its top ten (`expected/funnel/{validation,test}-wider-net.block.md`).
- **One query under several profiles.** `query.py --query "running shoes" ... --block features` prints `lexical`, `vector` and `max_sim` side by side for `phased`, `phased_title`, `phased_replace` and `hybrid_linear` (`expected/funnel/features-running-shoes-*.block.md`), and the model scores for `ltr_second`, `ltr_second_large` and `ltr_global` (`expected/features-running-shoes-ltr_*.block.md`). Under `ltr_second`, two products tie at 1.601: a three-leaf model can give different products exactly the same score.
- **Deeper LightGBM trees.** `train_ltr.py --model second --depth-grid` trains Chapter 6's depth grid on this chapter's log (`expected/train-second-depth-grid.block.md`). No configuration beats three-leaf trees.

## Comparing your run with the book's

`expected/` holds the output of every command above, exactly as it ran when the book was written. Five kinds of number are in there, and they behave differently:

- **Counts from the feature log.** Queries, pairs and labels come back exactly.
- **Training numbers.** The offline grids, the feature importance and the model files' checksums come back exactly when your log matches the book's. The BM25 columns always do. The `vector` and `max_sim` columns can move slightly between containers; if one crosses a tree threshold, a model file's checksum and its importance values can change.
- **Quality numbers.** NDCG@10, recall and MRR should come back within a few thousandths. The `phased` profiles read BM25 with the averages Vespa computes from the index, so a container fed in a different order can move a value in the third decimal. A difference whose interval sits close to zero, such as the test comparison of `phased` with the second phase alone, +0.004 [−0.000, +0.008], can flip between significant and not significant on another feed.
- **Parity and export differences.** The native profiles give exactly the logged scores, and the ONNX ones within about a millionth, when the model, the log and the container belong together.
- **Cost numbers.** Bootstrap timings, latency, memory and the benchmark. These describe one machine on one day (an Apple M4 Pro, Docker with 4 CPUs / 10 GB), one query at a time, after a discarded warm-up pass. Yours will differ, and that is expected. Compare latency rows only with rows from the same session; the cross-encoder's cost in particular depends on your CPU.

After a run, `git diff chapters/ch07/expected/` shows every difference.

## If something goes wrong

**The bootstrap fails while downloading the cross-encoder, or the checksum does not match** — the model is downloaded from a pinned Hugging Face commit and checked against its SHA-256 checksum before the deploy. Check your network access to Hugging Face and run `./bootstrap.sh ch07` again. The deploy cannot succeed without `app/models/cross_encoder.onnx`, because the schema refers to it by `file:`.

**Every `max_sim` is 0, or the `phased` results look like the first stage's** — either the `colbert` field is empty, because the package was deployed without the feed, or a request left out `input.query(qt)`. Rerun `./bootstrap.sh ch07`, which checks the field and feeds when it is empty, and pass both `--reranker-input` flags to `evaluate.py`.

**A request without `input.query(qt_cross)` returns results but the cross-encoder adds nothing** — Vespa does not reject the request; the cross-encoder scores against an empty query. Pass both `--reranker-input` flags, or both `input.query(...)=embed(...)` parameters to `query.py`.

**A hand-typed request against `phased` or `ltr_global` times out with "No time left to get summaries"** — the evaluation tools send a 30-second timeout, but Vespa's default is shorter. Add `timeout=10s` or more to the request.

**A sweep produces a flat line where you expected a curve** — check that it set the rerank count for the phase you meant: `ranking.rerankCount` for the second phase, `ranking.globalPhase.rerankCount` for the global phase. Setting the wrong one changes the other phase's count without an error. `rerank_sweep.py` prints which parameter it used.

**An M2 evaluation is many times slower than expected** — check that it asks for 10 hits. Asking `ltr_global` for more hits runs the cross-encoder for every hit returned.

**An evaluation stops with `ReadTimeout`** — one query got no answer within 35 seconds, usually because the machine was busy. The tool does not resume and writes no report; the previous file at its `--out` path stays in place. Run the same command again before any comparison that reads it.

**`ModuleNotFoundError: No module named 'onnxmltools'` (or `lightgbm`, `onnxruntime`)** — the `ml` group of Python packages is not installed. Run `./bootstrap.sh ch07` again.

**A model file's checksum in your training report differs from the book's** — your feature log differs slightly, usually in the `vector` or `max_sim` column. Run all the training commands and both exports, then `vespa deploy --wait 300 chapters/ch07/app`, before any evaluation, so that Vespa serves the models you trained and the parity check compares your files with your engine.

**The parity check reports pairs beyond tolerance** — the model and the feature log do not belong together: a log from another container, or a model trained on an older log. Regenerate the three feature logs on this container, retrain, export, deploy, and check again.

**`train_ltr.py` trains on the wrong columns** — another chapter's feature log written to the same `builds/…/features/` path replaces this chapter's. Rerun this chapter's three `features_log.py` commands; the log should have 56 columns.

**A comparison command fails on a missing report** — run the evaluations it names first, or restore the book's copies with `git checkout chapters/ch07/expected/`.

**The memory reading is higher than the book's** — the container was continued from Chapter 6, so its index was fed twice. The book's reading was taken straight after `./bootstrap.sh ch07 --fresh`. If the report says `settled: false`, run it again when nothing else is querying the container.

**The deploy or feed fails, or Vespa stops responding partway** — check that Docker really has 4 CPUs and 10 GB. Every run behind the book used exactly that, so too little memory is the first thing to rule out.

**The container fails to start because a port is already allocated** — something else on your machine is using port 8080 or 19071. Stop it, or stop the other Vespa container, then rerun with `--fresh`.

## Next

When you are ready for Chapter 8:

```
./bootstrap.sh ch08
```

Chapter 8 adds structured eligibility rules and access control: filterable product attributes, constraints combined with lexical, vector and hybrid retrieval, and tests that results a user is not allowed to see never appear.

