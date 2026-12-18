# Chapter 6 — Multi-Stage Ranking

This directory is the code for Chapter 6 of *Production AI Search with Vespa*. It turns Chapter 5's hybrid search into a two-stage ranking pipeline:

- a **first phase** that scores every match with Chapter 5's hand-written formula, `lexical / (1 + lexical) + vector`;
- a **second phase** in which a small gradient-boosted tree model, trained with LightGBM, reads fifty rank features for the first phase's top 400 candidates and rescores them.

The chapter builds the feature log the model learns from, trains the model, serves it inside Vespa, and measures what it adds over the first phase alone on the same 101,341 products and judged queries. It then looks inside the model to explain the result: on a catalogue with no clicks, sales, prices or ratings, a learned model is only as good as the signals you give it.

The book explains what each step does and why. This page is the practical half: what to run, in the same order as the chapter, what you should see, and what to do when something goes wrong.

**What is in this directory**

```
chapters/ch06/
├── app/                                  the application package Vespa deploys
│   ├── services.xml                      unchanged from Chapter 5
│   ├── models/
│   │   ├── ltr_text.json                 the served model, 3 leaves × 100 rounds
│   │   ├── ltr_text_3x50.json            the same model with 50 rounds
│   │   ├── ltr_text_3x200.json           with 200 rounds
│   │   └── ltr_text_grid.json            the offline grid's choice, 3 × 300
│   ├── schemas/
│   │   ├── product.sd                    Chapter 5's schema, unchanged: no new fields
│   │   └── product/                      one file per rank profile
│   │       ├── features.profile          new: logs fifty rank features; pins BM25's field-length averages
│   │       ├── first_stage.profile       new: Chapter 5's first phase alone, the baseline
│   │       ├── ltr_text.profile          new: the learned second phase over the top 400
│   │       ├── ltr_text_3x50.profile     ┐
│   │       ├── ltr_text_3x200.profile    │ ltr_text with a different model file
│   │       ├── ltr_text_grid.profile     ┘
│   │       └── …                         Chapters 3 to 5's profiles, unchanged
│   └── search/query-profiles/
│       └── default.xml                   request defaults, unchanged
├── chapter.toml                          what bootstrap.sh needs for this chapter
├── features_log.py                       builds the feature log for one split
├── train_ltr.py                          trains one model shape, or the sixteen-shape grid
├── COMMANDS.md                           every command, as run for the book
└── expected/                             the book's reference output
```

The evaluation, comparison, query and memory tools are shared by every chapter and live in `shared/tools/`.

## Understanding Multi-Stage Ranking

The first phase scores every match. The learned second phase spends more computation on the top 400 candidates per content node.

### How Vespa Runs the Stages

The first and second phases both run on the content node. The global phase runs in the container after the results merge. This chapter disables global-phase reranking in `first_stage` and the learned profiles. Find the rank profiles under `app/schemas/product/`.

## First-Phase Scoring Across All Matches

`first_stage` uses Chapter 5's `hybrid_rrf` first-phase expression with global-phase reranking disabled, so the first-phase score gives the final order.

### Starting the Chapter

**What you need**

The same as Chapter 5, plus one group of Python packages for training.

|  | Version used for the book | Notes |
| :---- | :---- | :---- |
| Docker | — | Give it **4 CPUs and 10 GB of memory**. Docker Desktop or Rancher Desktop both work. |
| Python | 3.11 (3.11.13) | Only needed to create the virtual environment. |
| Vespa CLI | 8.562.17 | macOS: `brew install vespa-cli`. Linux and Windows: the Vespa GitHub releases page. |
| Model | `bge-small-en-v1.5` | Chapter 4's embedder, already in place if you are continuing. |
| Training packages | LightGBM 4.7.0, numpy 2.4.6 | New. `bootstrap.sh` installs them as the `ml` requirements group. Only the training tool uses them; Vespa reads the model files directly. |
| Network | — | Access to Hugging Face, only when starting fresh. |

Every pinned version is listed in `docs/pins.md` at the repository root.

From the repository root:

```
./bootstrap.sh ch06
```

If you are continuing from Chapter 5, this installs the `ml` group and deploys the chapter's application package: six new rank profiles and four model files. The chapter adds no fields, so nothing is fed again; the bootstrap prints `skip  101341 documents in the index, title_embedding present`. The model files ship with the package, so the deployed application works even before you train anything.

If you are starting with this chapter, add `--fresh`. It builds everything from the beginning and feeds the catalogue once, as Chapters 4 and 5 did.

The deployment prints the same warning as Chapter 5, about `document-summary 'context'`. That is expected.

On the reference machine (Apple M4 Pro, container VM with 4 CPUs and 10 GB), the fresh feed took 8 minutes 33 seconds. Continuing from Chapter 5 is a redeploy only. Your timings will differ.

A successful run ends with:

```
== at the start of ch06
   build      builds/esci-us-hard-book-s42-kdd-v4
   image      vespaengine/vespa:8.751.13
   documents  101341
   embedders  embedder=BAAI/bge-small-en-v1.5@5c38ec7c
```

Run the remaining commands from the repository root after `bootstrap.sh` has finished.

Most commands save their result in `expected/`, replacing the book's copy of that file, so that `git diff chapters/ch06/expected/` shows how your run compares with the book's. To put the book's files back, run `git checkout chapters/ch06/expected/`.

**Run the memory reading first.** If you want a memory figure comparable with the book's, take it straight after a fresh bootstrap, before any query. It takes at least twenty minutes. The command is in [Measuring the Cost of Second-Phase Ranking](#measuring-the-cost-of-second-phase-ranking).

**Budget your time.** Each retrieval-mode evaluation runs the query set once as a warm-up and then three measured passes, so it takes a few minutes. Going by the recorded latencies, the seven retrieval-mode evaluations together take roughly a quarter of an hour on the reference machine. The training grid trains sixteen models and is the longest training command. Everything else finishes in seconds or only reads files.

### The Baseline

Run `first_stage` on validation and test. Both evaluations request 400 hits and 400 vector neighbours.

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking first_stage --hits 400 --label first_stage --block headline --out chapters/ch06/expected/validation-first_stage.json > chapters/ch06/expected/validation-first_stage.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking first_stage --hits 400 --label first_stage --block headline --out chapters/ch06/expected/test-first_stage.json > chapters/ch06/expected/test-first_stage.block.md
```

**What you should see:**

| Split | NDCG@10 | Recall@10 | Recall@100 | MRR |
| :---- | :---- | :---- | :---- | :---- |
| Validation | 0.482 | 0.332 | 0.691 | 0.778 |
| Test | 0.489 | 0.347 | 0.706 | 0.790 |

## Rank Features and the Feature Log

### What the Engine Can Compute About a Candidate

Vespa computes rank features for each query and product pair, including term coverage, proximity, BM25 and vector closeness. The trained model uses these values to score candidates.

### The Features Profile

`app/schemas/product/features.profile` inherits `hybrid_rrf` and exposes 50 values through `match-features`, including the first phase's lexical and vector scores.

### Feature Normalization

LightGBM's trees compare individual features against thresholds, so the training log can use BM25 scores and vector closeness on their original scales.

### The Feature Log

Run one command per split, then print the combined report. For each split, `features_log.py` sends Chapter 5's union request through the `features` profile, restricts each query to its judged products, and records all fifty features for every judged pair.

```
.venv/bin/python chapters/ch06/features_log.py --split train --out chapters/ch06/expected/features-train.json
.venv/bin/python chapters/ch06/features_log.py --split validation --out chapters/ch06/expected/features-validation.json
.venv/bin/python chapters/ch06/features_log.py --split test --out chapters/ch06/expected/features-test.json
.venv/bin/python chapters/ch06/features_log.py --from chapters/ch06/expected/features-train.json chapters/ch06/expected/features-validation.json chapters/ch06/expected/features-test.json --block features-log > chapters/ch06/expected/features-log.block.md
```

The logs themselves are CSV files under `builds/esci-us-hard-book-s42-kdd-v4/features/`. They are build artefacts, not part of the repository. Each JSON report records its CSV's checksum.

**What you should see:**

| Split | Queries | Judged pairs | Retrieved by the union |
| :---- | :---- | :---- | :---- |
| Train | 1,715 | 35,019 | 35,019 |
| Validation | 735 | 14,926 | 14,926 |
| Test | 1,050 | 21,503 | 21,503 |

Each log has 54 columns: four that identify the row and the fifty features. Every judged pair is retrieved by the union request, so every row is a candidate the second phase will actually meet.

### Training-Serving Skew in Practice

The `features` and `first_stage` profiles set BM25's four field-length averages explicitly in a `rank-properties` block, and the model profiles inherit them. As a result, the five BM25-based columns of your log match the book's on every feed. Only the `vector` column can differ, by a few thousandths, because the HNSW graph is built slightly differently on every feed.

## Learning a Second Phase from the Log

### Learning to Rank

The training script uses LambdaRank to give more weight to ordering errors that have a larger effect on NDCG@10.

### Gradient-Boosted Decision Trees

LightGBM builds trees in sequence. Each tree uses feature thresholds to refine the ranking scores produced by the previous trees.

### Choosing a Model Configuration Offline

Train the served model (3 × 100), two more shapes, and the sixteen-shape grid, then print the grid.

```
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 100 --out chapters/ch06/expected/train-text.json --model-out chapters/ch06/app/models/ltr_text.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 50 --out chapters/ch06/expected/train-text-3x50.json --model-out chapters/ch06/app/models/ltr_text_3x50.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 200 --out chapters/ch06/expected/train-text-3x200.json --model-out chapters/ch06/app/models/ltr_text_3x200.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --grid --out chapters/ch06/expected/train-text-grid.json --model-out chapters/ch06/app/models/ltr_text_grid.json
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch06/expected/train-text-grid.json --block grid > chapters/ch06/expected/train-text-grid.block.md
```

| Option | What it does |
| :---- | :---- |
| `--model second` | Trains on every logged feature, all fifty. |
| `--leaves`, `--rounds` | The model's shape: leaves per tree and number of trees. |
| `--grid` | Trains sixteen shapes (3, 7, 15 or 31 leaves × 100, 200, 300 or 800 rounds) and keeps the best by LightGBM's own NDCG@10 over the validation log's judged pairs. |
| `--model-out` | The model file the rank profile reads through `lightgbm(...)`. |

Training uses lambdarank, seed 42 and LightGBM's deterministic mode.

**Important: the training commands overwrite the shipped model files** under `app/models/`. With the same log they write the same bytes; each training report records the model file's sha256.

**What you should see:**

- Offline validation NDCG@10 of 0.7452 for 3 × 100.
- The grid's choice is 3 × 300 at 0.7467.
- Deeper trees and longer training score lower, down to 0.7257 for 31 × 800.

### Serving the Model in a Second Phase

The `ltr_text` profile runs the model as a second phase over the top 400 candidates per content node and turns the inherited global phase off. Deploy the package with the model files you trained.

```
vespa deploy --wait 300 chapters/ch06/app
```

**What you should see:** `Success: Deployed 'chapters/ch06/app'`, the same `document-summary 'context'` warning, and a wait for the deployment to converge. If you skipped training, this redeploys the shipped files and nothing changes.

## Evaluating the Learned Second Phase

Every evaluation asks for 400 hits, so the vector side also asks for 400 neighbours.

### Retrieval Mode

Retrieval mode is the default. It searches the whole catalogue. Run the learned second phase on both splits. The first-phase results are under [The Baseline](#the-baseline).

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text --block headline --out chapters/ch06/expected/validation-ltr_text.json > chapters/ch06/expected/validation-ltr_text.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text --block headline --out chapters/ch06/expected/test-ltr_text.json > chapters/ch06/expected/test-ltr_text.block.md
```

### Rerank Mode

Rerank mode (`--mode rerank`) restricts each query to its judged products. Run both profiles on both splits. `--passes 1` runs one measured pass.

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking first_stage --hits 400 --mode rerank --passes 1 --label first_stage --block headline --out chapters/ch06/expected/validation-first_stage-rerank.json > chapters/ch06/expected/validation-first_stage-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --mode rerank --passes 1 --label ltr_text --block headline --out chapters/ch06/expected/validation-ltr_text-rerank.json > chapters/ch06/expected/validation-ltr_text-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking first_stage --hits 400 --mode rerank --passes 1 --label first_stage --block headline --out chapters/ch06/expected/test-first_stage-rerank.json > chapters/ch06/expected/test-first_stage-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_text --hits 400 --mode rerank --passes 1 --label ltr_text --block headline --out chapters/ch06/expected/test-ltr_text-rerank.json > chapters/ch06/expected/test-ltr_text-rerank.block.md
```

**The comparisons.** These read the evaluation reports. The validation comparison also reads the three model reports from [Selecting the Model Configuration in Vespa](#selecting-the-model-configuration-in-vespa), so run those evaluations first.

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_3x50.json chapters/ch06/expected/validation-ltr_text_3x200.json chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/compare-validation-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/test-first_stage.json chapters/ch06/expected/test-ltr_text.json > chapters/ch06/expected/compare-test-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/validation-first_stage-rerank.json chapters/ch06/expected/validation-ltr_text-rerank.json > chapters/ch06/expected/compare-validation-rerank-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/test-first_stage-rerank.json chapters/ch06/expected/test-ltr_text-rerank.json > chapters/ch06/expected/compare-test-rerank-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block evaluations chapters/ch06/expected/test-first_stage.json chapters/ch06/expected/test-ltr_text.json > chapters/ch06/expected/compare-test-evaluations.block.md
```

`--block comparison` prints each profile's change against the baseline, per query, with a 95% interval, labelled **real** when the interval excludes zero and **inside the noise** when it does not.

**What you should see:**

| Mode | Split | first_stage | ltr_text | Δ NDCG@10 | 95% interval |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Retrieval | Validation | 0.482 | 0.489 | +0.008 | [−0.001, +0.016], inside the noise |
| Retrieval | Test | 0.489 | 0.491 | +0.001 | [−0.006, +0.008], inside the noise |
| Rerank | Validation | 0.732 | 0.745 | +0.013 | [+0.006, +0.021], real |
| Rerank | Test | 0.723 | 0.731 | +0.008 | [+0.002, +0.015], real |

- In retrieval mode, Recall@100 is inside the noise on both splits: +0.001 on validation and +0.003 on test. A second phase only reorders the first phase's top 400.
- In rerank mode, Recall@100 is 1.000 by construction, because every judged product is returned; only the order is measured.

## Understanding the Limited Gains from LightGBM

The served model's gain per feature, printed from its training report:

```
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch06/expected/train-text.json --block importance > chapters/ch06/expected/train-text-importance.block.md
```

**What you should see:**

- `vector` at 4,204.2 and `fieldMatch(title).completeness` at 1,783.7, out of a total of 7,544.6: about 56% and 24%.
- Then `textSimilarity(title).score` 256.4, `lexical` 227.3, `fieldMatch(title)` 176.1 and `brand_score` 174.0.
- Twenty-one of the fifty features have gain above zero; the other twenty-nine are never used.

### The Data Available to the Model

The catalogue supplies product text and human relevance judgments. The model learns from text matching and vector similarity because ESCI has no click, purchase, price or rating data.

## Selecting the Model Configuration in Vespa

The other three shapes, validation only, in retrieval mode. Test is read only for the served shape:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_3x50 --hits 400 --label ltr_text_3x50 --block headline --out chapters/ch06/expected/validation-ltr_text_3x50.json > chapters/ch06/expected/validation-ltr_text_3x50.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_3x200 --hits 400 --label ltr_text_3x200 --block headline --out chapters/ch06/expected/validation-ltr_text_3x200.json > chapters/ch06/expected/validation-ltr_text_3x200.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_grid --hits 400 --label ltr_text_grid --block headline --out chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/validation-ltr_text_grid.block.md
.venv/bin/python shared/tools/compare.py --block evaluations chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_3x50.json chapters/ch06/expected/validation-ltr_text_3x200.json chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/compare-validation-evaluations.block.md
```

Then run the validation comparison in [Evaluating the Learned Second Phase](#evaluating-the-learned-second-phase), which reads these reports.

**What you should see:** NDCG@10 between 0.487 and 0.489 for every shape. Against `first_stage`:

| Shape | NDCG@10 | Δ NDCG@10 | 95% interval |
| :---- | :---- | :---- | :---- |
| 3 × 50 | 0.488 | +0.007 | [−0.001, +0.014] |
| 3 × 100 | 0.489 | +0.008 | [−0.001, +0.016] |
| 3 × 200 | 0.488 | +0.007 | [−0.002, +0.015] |
| 3 × 300 | 0.487 | +0.006 | [−0.003, +0.014] |

All four are inside the noise. The grid's offline choice, 3 × 300, is the lowest in the engine.

## Measuring the Cost of Second-Phase Ranking

**Latency,** from the validation reports above:

```
.venv/bin/python shared/tools/compare.py --block evaluations-latency chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_3x50.json chapters/ch06/expected/validation-ltr_text_3x200.json chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/compare-validation-latency.block.md
```

**What you should see** on the reference machine: p50 31.1 ms and p95 41.8 ms for `first_stage`, against 30.8 ms and 40.3 ms for `ltr_text`. The other shapes fall between 29.5 and 31.7 ms at p50. On test, the second phase reads about 3 ms higher at p50: 33.5 against 30.6 ms, in `per_pass_p50_ms` in the two test reports.

**Memory.** At least twenty minutes. Run it first, straight after a fresh bootstrap:

```
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch06/expected/memory.json > chapters/ch06/expected/memory.block.md
```

**What you should see:** about 932 MB for the index, beside 156 MB computed by hand for the title vectors (101,341 × 384 × 4 bytes). Check that the report says `settled: true`. The model files are not in this figure; they are read by the ranking code, not stored per document.

## Summary

The learned second phase improves NDCG@10 on judged products, while its gains on full-catalogue retrieval fall within measurement noise on both splits. The 3 × 100 model scored highest on validation in Vespa. Vector similarity and title completeness account for about 80% of its feature importance by gain.

---

**Comparing your run with the book's**

`expected/` holds the reference output from the book's run. Compare the following measurements with your own run.

- **Counts from the feature log.** Queries, pairs and labels come back exactly.
- **Training numbers.** The offline grid, the feature importance and the model files' sha256 come back exactly when your log matches the book's. The BM25 columns always do, because the averages are pinned. The `vector` column can move by a few thousandths between feeds; if it crosses a tree threshold, a model file's checksum and its importance values can change.
- **Quality numbers.** NDCG@10, recall and MRR in both modes should come back within a few thousandths, because the vector side uses an HNSW graph. A difference whose interval sits close to zero, such as validation's retrieval-mode +0.008 [−0.001, +0.016], can flip between **real** and **inside the noise** on another feed.
- **Cost numbers.** Bootstrap timings, latency and memory. These describe one machine on one day (an Apple M4 Pro, Docker with 4 CPUs / 10 GB), one query at a time, after a discarded warm-up pass. Yours will differ, and that is expected.

After a run, `git diff chapters/ch06/expected/` shows every difference.

**If something goes wrong**

**`ModuleNotFoundError: No module named 'lightgbm'`** — the `ml` requirements group is not installed. Run `./bootstrap.sh ch06` again; a venv copied from Chapter 5 does not have it.

**A model file's sha256 in your training report differs from the book's** — your feature log differs slightly, usually in the `vector` column. Compare the CSV checksum in your `features-*.json` with the committed one. The engine results may still match within a few thousandths. To serve the models you trained, run `vespa deploy --wait 300 chapters/ch06/app` after training.

**The trained model is not what the engine serves** — training overwrites the files under `app/models/`, but the engine serves only what was deployed. Run `vespa deploy` after every training run.

**The deploy fails after training** — check that `--model-out` points into `chapters/ch06/app/models/` with the file name the profile names (`ltr_text.json` and so on). A model file elsewhere is not in the package the CLI uploads.

**`train_ltr.py` trains on the wrong columns** — a later chapter's feature log written to the same `builds/…/features/` path replaces this chapter's. Rerun this chapter's three `features_log.py` commands, then train again. Compare the `columns` list in your training report with the committed one.

**The comparison command fails on a missing report** — `compare-validation-vs-first-stage` reads the three shape reports. Run the evaluations in [Selecting the Model Configuration in Vespa](#selecting-the-model-configuration-in-vespa) first.

**The memory reading is higher than the book's** — the container has a longer history. The book's reading was taken straight after a fresh feed. If the report says `settled: false`, run it again when nothing else is querying the container.

**The deploy or feed fails, or Vespa stops responding partway** — check that Docker really has 4 CPUs and 10 GB. Every run behind the book used exactly that, so too little memory is the first thing to rule out.

**The container fails to start because a port is already allocated** — something else on your machine is using port 8080 or 19071. Stop it, or stop the other Vespa container, then rerun with `--fresh`.

**Next**

When you are ready for Chapter 7:

```
./bootstrap.sh ch07
```

Chapter 7 adds evidence the first phase does not have: a cross-encoder in the global phase and a late-interaction model. It adds their scores as new columns in this chapter's feature log and retrains the same kind of model.
