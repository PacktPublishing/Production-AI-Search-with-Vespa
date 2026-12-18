# Chapter 6 — Multi-Stage Ranking

This directory is the code for Chapter 6 of *Production AI Search with Vespa*. It turns Chapter 5's hybrid search into a two-stage ranking pipeline:

- a **first phase** that scores every match with Chapter 5's hand-written formula, `lexical / (1 + lexical) + vector`;
- a **second phase** in which a LightGBM model, a set of gradient-boosted decision trees, reads 50 ranking features for the top 400 candidates per content node and rescores them.

The chapter builds the feature log the model learns from, trains the model, serves it inside Vespa, and evaluates whether it improves on the manually tuned first phase on the same 101,341 products and judged queries. It then examines which features the model relies on, tests deeper trees and scoring every matched candidate with the model, and measures what the second phase costs. On a catalogue with no clicks, purchases, prices or ratings, most of the useful information is already present in the first-phase ranking.

The book explains what each step does and why. This page is the practical half: what to run, in the same order as the chapter, what you should see, and what to do when something goes wrong.

## What is in this directory

```
chapters/ch06/
├── app/                                  the application package Vespa deploys
│   ├── services.xml                      unchanged from Chapter 5
│   ├── models/
│   │   ├── ltr_text.json                 the served model: 100 trees, each with up to three leaves (3 × 100)
│   │   ├── ltr_text_3x50.json            the same model with 50 trees
│   │   ├── ltr_text_3x200.json           with 200 trees
│   │   ├── ltr_text_grid.json            the offline grid's choice, 3 × 300
│   │   └── ltr_text_d6.json              new: a deeper model, trees up to six levels deep
│   ├── schemas/
│   │   ├── product.sd                    Chapter 5's schema, unchanged: no new fields
│   │   └── product/                      one file per rank profile
│   │       ├── features.profile          new: exposes 50 ranking features; fixes BM25's average field lengths
│   │       ├── first_stage.profile       new: Chapter 5's first phase alone, the baseline
│   │       ├── ltr_text.profile          new: the LightGBM second phase over the top 400
│   │       ├── ltr_text_3x50.profile     ┐
│   │       ├── ltr_text_3x200.profile    │ ltr_text with a different model file
│   │       ├── ltr_text_grid.profile     │
│   │       ├── ltr_text_d6.profile       ┘
│   │       ├── ltr_text_first.profile    new: the same model as the first phase, over every match
│   │       └── …                         Chapters 3 to 5's profiles, unchanged
│   └── search/query-profiles/
│       └── default.xml                   request defaults, unchanged
├── chapter.toml                          what bootstrap.sh needs for this chapter
├── features_log.py                       builds the feature log for one split
├── train_ltr.py                          trains one model configuration, or a grid of them
├── per_document.py                       works out the per-document cost from saved query profiles
├── COMMANDS.md                           every command, as run for the book
└── expected/                             the book's reference output
```

The evaluation, comparison, query and memory tools are shared by every chapter and live in `shared/tools/`.

## What you need

The same as Chapter 5, plus one group of Python packages for training.

|  | Version used for the book | Notes |
| :---- | :---- | :---- |
| Docker | — | Give it **4 CPUs and 10 GB of memory**. Docker Desktop or Rancher Desktop both work. |
| Python | 3.11 (3.11.13) | Only needed to create the virtual environment. |
| Vespa CLI | 8.562.17 | macOS: `brew install vespa-cli`. Linux and Windows: the Vespa GitHub releases page. |
| Vespa image | `vespaengine/vespa:8.751.13` | The same as Chapters 2 to 5. |
| Model | `bge-small-en-v1.5` | Chapter 4's embedder, already in place if you are continuing. |
| Training packages | LightGBM 4.7.0, numpy 2.4.6 | New. `bootstrap.sh` installs them as the `ml` group of Python packages. Only the training tool uses them; Vespa reads the model files directly. |
| Network | — | Access to Hugging Face, only when starting fresh. |

Every pinned version is listed in `docs/pins.md` at the repository root.

## Run it

If you still have the Chapter 5 container running, from the repository root:

```
./bootstrap.sh ch06
```

This chapter adds rank profiles and model files, but no new document fields, so the catalogue does not need to be fed again. The bootstrap script redeploys the application package and installs the `ml` group of Python packages, including LightGBM. It prints `skip  101341 documents in the index, title_embedding present` in place of a feed. The model files ship with the package, so the deployed application works even before you train anything.

If you are starting on a new machine, run `./bootstrap.sh ch06 --fresh` instead. This builds the application and feeds the catalogue once. On the reference machine (Apple M4 Pro, 4 CPU / 10 GB Rancher Desktop VM), the feed took 8 minutes 33 seconds. Your timings will differ.

The deployment prints the same warning as Chapter 5, about `document-summary 'context'`. That is expected.

Both approaches produce the following state:

```
== at the start of ch06
   build      builds/esci-us-hard-book-s42-kdd-v4
   image      vespaengine/vespa:8.751.13
   documents  101341
   embedders  embedder=BAAI/bge-small-en-v1.5@5c38ec7c
```

## The commands in this chapter

The steps below follow the chapter, section by section. Run them from the repository root after `bootstrap.sh` has finished.

Most commands save their result in `expected/`, replacing the book's copy of that file, so that `git diff chapters/ch06/expected/` shows how your run compares with the book's. To put the book's files back, run `git checkout chapters/ch06/expected/`.

**Run the memory reading first.** If you want a memory figure comparable with the book's, take it straight after a fresh bootstrap, before any query. It takes at least twenty minutes; the command is under *Measuring the cost of second-phase ranking*.

**Budget your time.** Each retrieval-mode evaluation runs the query set once as a warm-up and then three measured passes, so it takes a few minutes. This chapter has about fifteen of them, so together they take roughly forty minutes on the reference machine. The two training grids, sixteen models and twelve models, are the longest training commands. Everything else finishes in seconds or only reads files.

**Two modes.** Every evaluation asks for 400 hits, so the vector side also asks for 400 neighbours.

- **Retrieval mode**, the default, searches the full catalogue using the hybrid retrieval and first-phase ranking from Chapter 5. This evaluates the learned model in the complete search pipeline.
- **Rerank mode**, `--mode rerank`, restricts each query to products with known relevance judgments, the same type of candidate set used in training. With `--passes 1`, it runs one measured pass.

**Reading a comparison.** `compare.py --block comparison` prints each profile's change against a baseline, query by query, with a 95% interval. It labels a difference **real** when the interval excludes zero, which the chapter calls statistically significant, and **inside the noise** when the interval includes zero.

### Understanding multi-stage ranking

Nothing to run. The three ranking phases, first, second and global, are declared in each rank profile under `app/schemas/product/`.

### First-phase scoring across all matches

**The baseline.** `first_stage` inherits from `hybrid_rrf` but disables the global phase, so results are ranked using only the first-phase expression. It also sets fixed BM25 average field lengths, which Section 6.3 explains. Validation and test:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking first_stage --hits 400 --label first_stage --block headline --out chapters/ch06/expected/validation-first_stage.json > chapters/ch06/expected/validation-first_stage.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking first_stage --hits 400 --label first_stage --block headline --out chapters/ch06/expected/test-first_stage.json > chapters/ch06/expected/test-first_stage.block.md
```

**What you should see:**

| Split | NDCG@10 | Recall@10 | Recall@100 | MRR |
| :---- | :---- | :---- | :---- | :---- |
| Validation | 0.482 | 0.332 | 0.691 | 0.778 |
| Test | 0.489 | 0.347 | 0.706 | 0.790 |

### Rank features and the feature log

**The feature log.** One command per split. For each query, `features_log.py` runs the hybrid retrieval from Chapter 5, restricted to products with known relevance judgments, and the `features` profile computes 50 ranking features for each retrieved query-product pair:

```
.venv/bin/python chapters/ch06/features_log.py --split train --out chapters/ch06/expected/features-train.json
.venv/bin/python chapters/ch06/features_log.py --split validation --out chapters/ch06/expected/features-validation.json
.venv/bin/python chapters/ch06/features_log.py --split test --out chapters/ch06/expected/features-test.json
.venv/bin/python chapters/ch06/features_log.py --from chapters/ch06/expected/features-train.json chapters/ch06/expected/features-validation.json chapters/ch06/expected/features-test.json --block features-log > chapters/ch06/expected/features-log.block.md
```

The rows are written as CSV files under `builds/esci-us-hard-book-s42-kdd-v4/features/`. They are build artefacts, not part of the repository. Each JSON report records its CSV's counts and checksum.

**What you should see:**

| Split | Queries | Judged pairs | Retrieved by hybrid search |
| :---- | :---- | :---- | :---- |
| Train | 1,715 | 35,019 | 35,019 |
| Validation | 735 | 14,926 | 14,926 |
| Test | 1,050 | 21,503 | 21,503 |

Each log has 54 columns: four identifying the row and 50 features. Hybrid retrieval found every judged query-product pair, so all the labeled examples are available for training and evaluation.

**Training-serving skew in practice.** The `features` and `first_stage` profiles set BM25's four average field lengths explicitly in a `rank-properties` block, and the model profiles inherit them. As a result, the BM25-based columns of your log match the book's on every feed. Only the `vector` column can differ, by a few thousandths, because the HNSW graph is built slightly differently on every feed.

### Learning a second phase from the log

**Choosing a model configuration offline.** Train the served model (3 × 100), two more configurations, and the sixteen-model grid, then print the grid:

```
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 100 --out chapters/ch06/expected/train-text.json --model-out chapters/ch06/app/models/ltr_text.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 50 --out chapters/ch06/expected/train-text-3x50.json --model-out chapters/ch06/app/models/ltr_text_3x50.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 200 --out chapters/ch06/expected/train-text-3x200.json --model-out chapters/ch06/app/models/ltr_text_3x200.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --grid --out chapters/ch06/expected/train-text-grid.json --model-out chapters/ch06/app/models/ltr_text_grid.json
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch06/expected/train-text-grid.json --block grid > chapters/ch06/expected/train-text-grid.block.md
```

| Option | What it does |
| :---- | :---- |
| `--model second` | Trains on every logged feature, all 50. |
| `--leaves`, `--rounds` | The model's size: the maximum number of leaves per tree and the number of trees. 3 × 100 means 100 trees, each with up to three leaves. |
| `--grid` | Trains 16 models (3, 7, 15 or 31 leaves × 100, 200, 300 or 800 trees) and keeps the best by offline NDCG@10 over the validation log's judged pairs. |
| `--model-out` | The model file the rank profile reads through `lightgbm(...)`. |

Training uses LambdaRank, a fixed seed (42) and LightGBM's deterministic mode, so the results are reproducible.

**Important: the training commands overwrite the shipped model files** under `app/models/`. With the same log they write the same bytes; each training report records the model file's checksum.

**What you should see:**

| Leaves | 100 trees | 200 trees | 300 trees | 800 trees |
| :---- | :---- | :---- | :---- | :---- |
| 3 | 0.7452 | 0.7449 | **0.7467** | 0.7414 |
| 7 | 0.7435 | 0.7405 | 0.7390 | 0.7359 |
| 15 | 0.7411 | 0.7403 | 0.7394 | 0.7305 |
| 31 | 0.7416 | 0.7403 | 0.7353 | 0.7257 |

The grid selects 3 × 300 at 0.7467, slightly higher than the 0.7452 achieved by 3 × 100. Models with more leaves or more trees generally score lower.

**Testing deeper LightGBM trees.** A three-leaf tree allows only two splits. `--depth-grid` trains twelve more configurations with maximum depths from four to eight, varying the maximum leaves and the minimum data per leaf, with a lower learning rate and early stopping, beside two reference rows. It writes a report only, no model file. `--columns-from` trains on exactly the 50 columns `expected/train-text.json` lists, in its order:

```
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --columns-from chapters/ch06/expected/train-text.json --depth-grid --out chapters/ch06/expected/train-text-depth-grid.json
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch06/expected/train-text-depth-grid.json --block depth-grid > chapters/ch06/expected/train-text-depth-grid.block.md
```

**What you should see** (selected rows; offline validation NDCG@10):

| Model configuration | Offline validation NDCG@10 |
| :---- | :---- |
| 3 leaves × 100 trees (reference) | 0.7452 |
| Depth 4; min leaf 100 | 0.7443 |
| Depth 6; min leaf 100 | 0.7458 |
| Depth 8; min leaf 100 | 0.7409 |

None of the deeper configurations shows a statistically significant offline improvement over 3 × 100. The early-stopped configurations also use validation data to choose their stopping points, so they read slightly optimistically.

**The depth-6 model in Vespa.** Train the best depth-6 configuration into a model file, deploy, and evaluate it through Vespa. `ltr_text_d6` is `ltr_text` with a different model file:

```
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --columns-from chapters/ch06/expected/train-text.json --leaves 63 --max-depth 6 --learning-rate 0.05 --min-data-in-leaf 100 --early-stopping 100 --rounds 3000 --out chapters/ch06/expected/train-text-d6.json --model-out chapters/ch06/app/models/ltr_text_d6.json
```

Deploy and evaluate it after the next step, together with the served model.

**Serving the model in a second phase.** The `ltr_text` profile inherits `features`, so it computes the features with the same definitions used for the training log, including the fixed BM25 average field lengths. It applies the trained model to rescore up to 400 of the highest-scoring candidates per content node and turns the inherited global phase off. Deploy the package with the model files you trained:

```
vespa deploy --wait 300 chapters/ch06/app
```

**What you should see:** `Success: Deployed 'chapters/ch06/app'`, the same `document-summary 'context'` warning, and a wait for the deployment to converge. If you skipped training, this redeploys the shipped files and nothing changes.

Now evaluate the depth-6 model through Vespa, and compare it with the first phase:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_d6 --hits 400 --label ltr_text_d6 --block headline --out chapters/ch06/expected/validation-ltr_text_d6.json > chapters/ch06/expected/validation-ltr_text_d6.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text_d6.json > chapters/ch06/expected/compare-validation-d6-vs-first-stage.block.md
```

**What you should see:** validation NDCG@10 0.472 and Recall@100 0.673. The comparison against the served 3 × 100 model, −0.017 [−0.025, −0.009], is printed under *Measuring the cost of second-phase ranking*, once `ltr_text` has been evaluated. A deeper model did not improve ranking on this catalogue.

### Evaluating the learned second phase

**Retrieval mode.** The learned second phase on both splits; the first phase was evaluated above:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text --block headline --out chapters/ch06/expected/validation-ltr_text.json > chapters/ch06/expected/validation-ltr_text.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text --block headline --out chapters/ch06/expected/test-ltr_text.json > chapters/ch06/expected/test-ltr_text.block.md
```

**The other three configurations in Vespa.** The comparison below, and the latency table under *Measuring the cost of second-phase ranking*, also read 3 × 50, 3 × 200 and the grid's 3 × 300, on validation only:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_3x50 --hits 400 --label ltr_text_3x50 --block headline --out chapters/ch06/expected/validation-ltr_text_3x50.json > chapters/ch06/expected/validation-ltr_text_3x50.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_3x200 --hits 400 --label ltr_text_3x200 --block headline --out chapters/ch06/expected/validation-ltr_text_3x200.json > chapters/ch06/expected/validation-ltr_text_3x200.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_grid --hits 400 --label ltr_text_grid --block headline --out chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/validation-ltr_text_grid.block.md
```

All four configurations read between 0.487 and 0.489 on validation. The grid's offline choice, 3 × 300, is the lowest in Vespa, which is why the chapter serves 3 × 100.

**Rerank mode.** Both profiles, both splits, restricted to the judged products:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking first_stage --hits 400 --mode rerank --passes 1 --label first_stage --block headline --out chapters/ch06/expected/validation-first_stage-rerank.json > chapters/ch06/expected/validation-first_stage-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --mode rerank --passes 1 --label ltr_text --block headline --out chapters/ch06/expected/validation-ltr_text-rerank.json > chapters/ch06/expected/validation-ltr_text-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking first_stage --hits 400 --mode rerank --passes 1 --label first_stage --block headline --out chapters/ch06/expected/test-first_stage-rerank.json > chapters/ch06/expected/test-first_stage-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_text --hits 400 --mode rerank --passes 1 --label ltr_text --block headline --out chapters/ch06/expected/test-ltr_text-rerank.json > chapters/ch06/expected/test-ltr_text-rerank.block.md
```

**The comparisons.** These read the reports and query nothing:

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_3x50.json chapters/ch06/expected/validation-ltr_text_3x200.json chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/compare-validation-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/test-first_stage.json chapters/ch06/expected/test-ltr_text.json > chapters/ch06/expected/compare-test-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/validation-first_stage-rerank.json chapters/ch06/expected/validation-ltr_text-rerank.json > chapters/ch06/expected/compare-validation-rerank-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/test-first_stage-rerank.json chapters/ch06/expected/test-ltr_text-rerank.json > chapters/ch06/expected/compare-test-rerank-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block evaluations chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_3x50.json chapters/ch06/expected/validation-ltr_text_3x200.json chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/compare-validation-evaluations.block.md
.venv/bin/python shared/tools/compare.py --block evaluations chapters/ch06/expected/test-first_stage.json chapters/ch06/expected/test-ltr_text.json > chapters/ch06/expected/compare-test-evaluations.block.md
```

**What you should see:**

| Mode | Split | first_stage | ltr_text | Δ NDCG@10 | 95% interval |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Retrieval | Validation | 0.482 | 0.489 | +0.008 | [−0.001, +0.016], not significant |
| Retrieval | Test | 0.489 | 0.491 | +0.001 | [−0.006, +0.008], not significant |
| Rerank | Validation | 0.732 | 0.745 | +0.013 | [+0.006, +0.021], significant |
| Rerank | Test | 0.723 | 0.731 | +0.008 | [+0.002, +0.015], significant |

- In retrieval mode, Recall@100 changes very little: +0.001 [−0.004, +0.007] on validation and +0.003 [−0.002, +0.009] on test.
- In rerank mode, Recall@100 is 1.000 for both profiles, because every judged product is returned and each query has fewer than 100 of them.

### Understanding the limited gains from LightGBM

The served model's gain per feature, printed from its training report:

```
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch06/expected/train-text.json --block importance > chapters/ch06/expected/train-text-importance.block.md
```

**What you should see:**

| Feature | Gain | Gain (%) |
| :---- | :---- | :---- |
| `vector` | 4,204.2 | 56% |
| `fieldMatch(title).completeness` | 1,783.7 | 24% |
| `textSimilarity(title).score` | 256.4 | 3% |
| `lexical` | 227.3 | 3% |
| `fieldMatch(title)` | 176.1 | 2% |
| `brand_score` | 174.0 | 2% |
| 15 more features | 722.9 | 10% |
| Remaining 29 features | 0 | 0% |

Total gain is 7,544.6. Two features account for 80% of it, and both are closely related to signals the first phase already uses. Twenty-nine of the 50 features are never used in a split.

### Measuring the cost of second-phase ranking

**Latency,** from the validation reports above:

```
.venv/bin/python shared/tools/compare.py --block evaluations-latency chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_3x50.json chapters/ch06/expected/validation-ltr_text_3x200.json chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/compare-validation-latency.block.md
```

**What you should see** on the reference machine:

| Profile | p50 | p95 |
| :---- | :---- | :---- |
| first_stage | 31.1 ms | 41.8 ms |
| ltr_text (3 × 100) | 30.8 ms | 40.3 ms |
| ltr_text_3x50 | 29.5 ms | 38.2 ms |
| ltr_text_3x200 | 30.8 ms | 40.5 ms |
| ltr_text_grid (3 × 300) | 31.7 ms | 42.4 ms |

**Scoring every matched candidate.** First, how many candidates the second phase's 400 are taken from. The served profile is measured again, now recording each query's match count, and once more at ten hits with the vector side still 400 deep:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text-before --block headline --out chapters/ch06/expected/validation-ltr_text-before.json > chapters/ch06/expected/validation-ltr_text-before.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 10 --target-hits 400 --label ltr_text-hits10 --block headline --out chapters/ch06/expected/validation-ltr_text-hits10.json
.venv/bin/python shared/tools/compare.py --block candidates chapters/ch06/expected/validation-ltr_text-before.json chapters/ch06/expected/validation-ltr_text-hits10.json > chapters/ch06/expected/candidates-validation.block.md
```

**What you should see:** at 400 hits, the median validation query has 3,132 matched candidates, the 95th percentile 14,427 and the maximum 81,979. These are match counts, not the 400 hits returned to the client. At ten hits the counts are lower, a median of 1,375, because the keyword side is asked for fewer candidates.

Then the same 3 × 100 model as a first-phase ranker. `ltr_text_first` replaces Chapter 5's formula with the model, so the engine computes the 50 features and evaluates the trees for every matched candidate, not only the top 400. It has no second phase:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_first --hits 400 --label ltr_text_first --block headline --out chapters/ch06/expected/validation-ltr_text_first.json > chapters/ch06/expected/validation-ltr_text_first.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_text chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_first.json chapters/ch06/expected/validation-ltr_text_d6.json > chapters/ch06/expected/compare-validation-vs-ltr_text.block.md
```

**What you should see**, against the served `ltr_text` (validation):

| Profile | NDCG@10 | Δ NDCG@10 | Recall@100 | Δ Recall@100 |
| :---- | :---- | :---- | :---- | :---- |
| ltr_text (second phase, 400) | 0.489 | — | 0.692 | — |
| ltr_text_first (first phase, every match) | 0.492 | +0.003 [−0.000, +0.007], not significant | 0.708 | +0.016 [+0.010, +0.023], significant |
| ltr_text_d6 (depth 6) | 0.472 | −0.017 [−0.025, −0.009], significant | 0.673 | −0.019 [−0.023, −0.014], significant |

**Tail latency.** The broader scoring changes latency, especially at the tail. These readings come from a separate warmed session, so measure every row of it together and do not combine it with the latency table above:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking first_stage --hits 10 --target-hits 400 --label first_stage-hits10 --block headline --out chapters/ch06/expected/validation-first_stage-hits10.json
.venv/bin/python shared/tools/evaluate.py --split validation --retriever lexical --ranking first_stage --hits 400 --label lexical-first_stage --block headline --out chapters/ch06/expected/validation-lexical-first_stage.json
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking first_stage --hits 400 --label first_stage-again --block headline --out chapters/ch06/expected/validation-first_stage-again.json
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text-after --block headline --out chapters/ch06/expected/validation-ltr_text-after.json
.venv/bin/python shared/tools/compare.py --block latency-tail chapters/ch06/expected/validation-first_stage-again.json chapters/ch06/expected/validation-ltr_text-before.json chapters/ch06/expected/validation-ltr_text_first.json chapters/ch06/expected/validation-ltr_text_d6.json chapters/ch06/expected/validation-ltr_text-after.json chapters/ch06/expected/validation-first_stage-hits10.json chapters/ch06/expected/validation-ltr_text-hits10.json chapters/ch06/expected/validation-lexical-first_stage.json > chapters/ch06/expected/latency-tail-validation.block.md
```

**What you should see**, the two rows the chapter reads:

| Configuration | p50 | p95 | p99 |
| :---- | :---- | :---- | :---- |
| LightGBM in second phase (400) | 30.2 ms | 38.7 ms | 45.9 ms |
| LightGBM in first phase (all matches) | 30.5 ms | 45.2 ms | 73.4 ms |

Scoring every match raises Recall@100 but not NDCG@10, and it slows the tail: p95 from 38.7 to 45.2 ms and p99 from 45.9 to 73.4 ms. The block also prints each row's slowest query and Vespa's own reported time, and rows for ten-hit requests and keyword-only retrieval.

**Memory.** At least twenty minutes. Run it first, straight after a fresh bootstrap:

```
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch06/expected/memory.json > chapters/ch06/expected/memory.block.md
```

**What you should see:** about 932 MB for the index, beside 156 MB computed by hand for the title embeddings (101,341 × 384 × 4 bytes). Check that the report says `settled: true`. The model files are not in this figure; they are read by the ranking code, not stored per document.

**Going further.** The repository measures more than the chapter prints. `COMMANDS.md` has the commands for each:

- **Where a query's time goes.** Saved query profiles (`vespa query --profile`, then `vespa inspect profile`) for two queries under `first_stage`, `ltr_text`, `ltr_text_first` and `ltr_text` at ten hits, in `expected/profiles/`. For `running shoes`, the second phase takes about 0.6 ms on the content node, about 0.0015 ms per candidate. `per_document.py` works those figures out from the saved profiles. The `--profile` flag is hidden in the CLI version used: `vespa query --help` does not list it.
- **Why the depth-6 model loses in Vespa.** Both models measured again, counting the never-judged products each places in the top ten and above the first judged relevant product (`expected/unjudged/`). The depth-6 model lifts more never-judged products above judged relevant ones.

## Comparing your run with the book's

`expected/` holds the output of every command above, exactly as it ran when the book was written. Five kinds of number are in there, and they behave differently:

- **Counts from the feature log.** Queries, pairs and labels come back exactly.
- **Training numbers.** The offline grids, the feature importance and the model files' checksums come back exactly when your log matches the book's. The BM25 columns always do, because the average field lengths are fixed. The `vector` column can move by a few thousandths between feeds; if it crosses a tree threshold, a model file's checksum and its importance values can change.
- **Quality numbers.** NDCG@10, recall and MRR in both modes should come back within a few thousandths, because the vector side uses an HNSW graph. A difference whose interval sits close to zero, such as validation's retrieval-mode +0.008 [−0.001, +0.016] or `ltr_text_first`'s +0.003 [−0.000, +0.007], can flip between significant and not significant on another feed.
- **Match counts.** The number of candidates per query can move slightly with the vector side.
- **Cost numbers.** Bootstrap timings, latency and memory. These describe one machine on one day (an Apple M4 Pro, Docker with 4 CPUs / 10 GB), one query at a time, after a discarded warm-up pass. Yours will differ, and that is expected. Compare latency rows only with rows from the same session.

After a run, `git diff chapters/ch06/expected/` shows every difference.

## If something goes wrong

**`ModuleNotFoundError: No module named 'lightgbm'`** — the `ml` group of Python packages is not installed. Run `./bootstrap.sh ch06` again; a venv copied from Chapter 5 does not have it.

**A model file's checksum in your training report differs from the book's** — your feature log differs slightly, usually in the `vector` column. Compare the CSV checksum in your `features-*.json` with the committed one. The Vespa results may still match within a few thousandths. To serve the models you trained, run `vespa deploy --wait 300 chapters/ch06/app` after training.

**The trained model is not what Vespa serves** — training overwrites the files under `app/models/`, but Vespa serves only what was deployed. Run `vespa deploy` after every training run, including the depth-6 model.

**The deploy fails after training** — check that `--model-out` points into `chapters/ch06/app/models/` with the file name the profile names (`ltr_text.json`, `ltr_text_d6.json` and so on). A model file elsewhere is not in the package the CLI uploads.

**`train_ltr.py` trains on the wrong columns, or refuses the log** — a later chapter's feature log written to the same `builds/…/features/` path replaces this chapter's. Rerun this chapter's three `features_log.py` commands, then train again. The commands with `--columns-from` refuse a log that lacks one of the 50 columns; the others train on whatever columns they find, so compare the `columns` list in your training report with the committed one.

**A comparison command fails on a missing report** — `compare-validation-vs-first-stage` reads the three configuration reports, `compare-validation-vs-ltr_text` reads `ltr_text_first` and `ltr_text_d6`, and the latency-tail block reads eight reports. Run the evaluations they name first.

**`vespa query --profile` is not recognized** — the flag is hidden in Vespa CLI 8.562.17 and may change in other versions. It is used only by the optional profiles under *Going further*.

**The memory reading is higher than the book's** — the container has a longer history. The book's reading was taken straight after a fresh feed. If the report says `settled: false`, run it again when nothing else is querying the container.

**The deploy or feed fails, or Vespa stops responding partway** — check that Docker really has 4 CPUs and 10 GB. Every run behind the book used exactly that, so too little memory is the first thing to rule out.

**The container fails to start because a port is already allocated** — something else on your machine is using port 8080 or 19071. Stop it, or stop the other Vespa container, then rerun with `--fresh`.

## Next

When you are ready for Chapter 7:

```
./bootstrap.sh ch07
```

Chapter 7 adds scores from ColBERT and a cross-encoder to this chapter's feature log and retrains LightGBM, to evaluate whether these additional relevance signals improve ranking quality.
