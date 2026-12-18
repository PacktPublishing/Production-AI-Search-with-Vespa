# ch07 COMMANDS

One command per line, verbatim, followed by the file(s) it wrote. This
chapter is two halves in one run: the funnel (the cross-encoder in the
global phase, ColBERT in the second phase, `phased`) and the retrain that
hands their scores to the GBDT, so the file has both halves' commands. Its
sections:

- **Core** is the reader's path in the order the README presents it: the
  bootstrap, then the funnel's commands (every report under
  `expected/funnel/`), then the retrain's (every report under `expected/`),
  command for command, in the order the commands ran. Nine run-sheet
  commands are not in Core: the three `chapters/ch06/features_log.py` runs
  that write the retrain's logs, `expected/features-{train,validation,test}.json`
  (no rendered block; the funnel's own log block is
  `expected/funnel/features-log.block.md`, under *Ours*), the two `w_cross`
  commands (under the funnel's *Extended*) and the four second-phase-alone
  commands (under *2026-11-10 the second phase alone*). The memory pair is
  the one place the order differs: the run sheet takes it first, straight
  after the bootstrap's feed; here it opens the retrain's half, after the
  funnel's commands.
- **Ours, not for the reader** is kept for the record but needs something a
  reader does not have: a feature log written on another container, one
  written before chapter 6's logging tool was corrected, the funnel's own
  feature logs and memory readings from when it was a chapter of its own, and
  the feed command behind `expected/feed.json` (the same command every
  bootstrap that feeds runs, so a bootstrap rewrites that file).
- **Extended**, twice: the retrain's (the large shape's training command,
  item 20, the chosen global-phase model reranking 25 candidates, and the
  latency table with that row added) and the
  funnel's (the replace-design curve, the `w_cross` grid, the cross-encoder
  count sweep out to 25).
- **Measured wall times**, then the dated sections: *2026-10-04
  re-measurement*, *2026-10-05*, *2026-11-10 re-measurement* (the retrain's),
  and *2026-10-04 regeneration*, *2026-11-10 the second phase alone* (the
  funnel's, run when it was chapter 6 and carried here under this chapter's
  paths), and *2026-11-22* (the retrain's: the four average field lengths
  pinned, every model retrained, the rows that read one taken again).

Each file below is written by exactly one command, except
`expected/funnel/memory-other-containers.md`, a hand-written note.

**Paths.** The funnel's reports and blocks are under
`chapters/ch07/expected/funnel/`. Three of its 46 reports,
`validation-weight-{sim,sim-fine,cross}.json`, still name a `chapters/ch06/…`
tool path in their `latency_conditions.note` text, from when the funnel was
its own chapter; running their commands again writes this chapter's path.


**What is served.** M1, the learned second phase, in five shapes:
`ltr_second_tiny` 3x50, `ltr_second` 3x100 (chosen before the
in-engine sweep and kept as the engine's own pick), `ltr_second_offline`
3x300 (the offline grid's own pick, kept as a comparison row),
`ltr_second_mid` 15x200, `ltr_second_large` 31x800 — plus `ltr_second`'s
ONNX pair. M2, the learned global phase over M1, in two shapes:
`ltr_global` 3x100 (chosen before its validation run, with the rule
that a tie goes to the smaller shape) and `ltr_global_200` 3x200 — plus
`ltr_global`'s ONNX pair.

**The container.** This chapter's app deployed, 101,341 documents,
`embedder=BAAI/bge-small-en-v1.5@5c38ec7c, colbert=colbert-ir/colbertv2.0@
c1e84128`, confirmed with `deployed.py` and one `query.py --ranking
ltr_second` call before anything else ran (and one `query.py --ranking
ltr_global --hits 10` call before the global-phase rows);
`git status --porcelain -- chapters/ch07/app` stayed empty throughout.

**Every `ltr_global*` request asks for as many hits as the global phase
reranks — ten by default; the parity runs and the 25-hit row widen both
counts together.** Those profiles
declare the global-phase model's score, `ltr_score_global`, as a
match-feature, and Vespa computes every declared match-feature for every hit
returned, not only for the 10 candidates the global phase reranks — so the
cost is set by whichever is larger, the hits returned or the global
rerank count, and at
`--hits 400` the cross-encoder ran about 400 times per query and the
evaluation timed out. Leaving the match-feature out does not work either: the
global phase then fails to construct ("missing global-phase input"). Asking
for the 10 hits the global phase reranks costs ≈0.91 s per query (911.8 ms
p50, `compare-validation-latency.block.md`), close to `phased`'s 947.3 ms.
A ten-hit request also asks the vector arm for ten nearest neighbours
(`evaluate.py` sends `--hits` as `totalTargetHits` and, below a hundred,
`minTargetHits` at the same number, because otherwise each content node looks
for at least a hundred), so the M2 rows' candidates
are not exactly the 400-hit rows' (README, *Reading these measurements*).
One consequence: `evaluate.py` measures recall only up to the
hits requested (`recall_cutoffs(hits)`), so no M2 report carries
`per_query_recall100`, and `compare.py` prints `recall@100` as a dash
wherever an M2 report sits beside an M1 or `phased` one in a compare block.

**The feature log is the corrected one.** An earlier version of
`chapters/ch06/features_log.py` never sent the cross-encoder its query
(`input.query(qt_cross)`) when it logged the `features` profile's
`cross_logit` column, so that column scored an empty query — no signal.
The tool was corrected and the three logs regenerated: only `cross_logit`
changed meaningfully; five BM25-based columns differ in their last digits.
Every model, both ONNX exports and every parity check now read the
corrected log, taken again with the `features` profile's four BM25 average
field lengths pinned to chapter 6's values (*2026-11-22*, at the end of this
file), and every model was retrained on it. With the
real column, `cross_logit` is the top feature at 57% of `ltr_global`'s gain
(`train-global-importance.block.md`), and the offline grid picks the M2
shape that was served and kept, 3×100 (0.7579), with 3×200 the runner-up
(0.7577). The M2 reports measured on the
defective log are kept under `expected/before-cross-fix/` — see *Ours, not
for the reader*.

**M2 choice = `ltr_global` (3×100), the shape chosen in advance.**
`compare-validation-global-shapes.block.md` puts both M2 shapes inside the
noise against `phased` (`ltr_global` +0.007 [-0.001, +0.016],
`ltr_global_200` +0.006 [-0.003, +0.014]); the tie-break
(`compare-validation-global-tiebreak.block.md`, baseline `ltr_global`) is
-0.001 [-0.004, +0.001], also inside the noise, so "a tie goes to the
smaller" keeps `ltr_global`, the name already deployed. Against
`first_stage`, M2 is real on both splits
(`compare-validation-vs-first-stage.block.md` +0.028 [+0.018, +0.037];
`compare-test-vs-first-stage.block.md` +0.013 [+0.004, +0.021]). Against
`phased` the edge is small and inside the noise on both splits (validation
+0.007 [-0.001, +0.016]; test +0.003 [-0.004, +0.009]). Native vs ONNX in
the engine is exact (`compare-*-global-native-vs-onnx`, +0.000 both splits).

## Core

# Continuing from chapter 6's end state (101,341 documents, `title_embedding`
# only): the bootstrap fetches or verifies the cross-encoder, deploys this
# package and feeds the three indexing-time fields (`colbert`, `title_tokens`,
# `text_tokens`) - this chapter's one full feed. A feed it runs writes
# `expected/feed.json` (the `feed.py` command under *Ours*, below).
PATH="$PWD/.venv/bin:$PATH" CONTAINER=vespa-book-ch06k ./bootstrap.sh ch07
(no file written under expected/; prints a state block, `chapters/ch07/review/bootstrap-continue.txt` is its transcript)

# A fresh container instead: created, deployed and fed with all three
# components.
PATH="$PWD/.venv/bin:$PATH" CONTAINER=vespa-book-ch07k ./bootstrap.sh ch07
(no file written under expected/; `chapters/ch07/review/bootstrap-fresh.txt` is its transcript)

# ===== the funnel =====

# w_sim sweep, validation, at the grid fixed before any weight sweep ran.
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.002 0.005 0.01 0.02 0.05 --second 100 --global 0 --passes 1 --out chapters/ch07/expected/funnel/validation-weight-sim.json
chapters/ch07/expected/funnel/validation-weight-sim.json

.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.002 0.005 0.01 0.02 0.05 --from chapters/ch07/expected/funnel/validation-weight-sim.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-sim.block.md
chapters/ch07/expected/funnel/validation-weight-sim.block.md

# ColBERT second-phase count sweep at the chosen w_sim (0.002). The
# replace-design curve has its own report and block under Extended below.
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --counts 0 5 25 50 100 200 400 1000 2000 5000 --reference-count 100 --param 'input.query(w_sim)=0.002' --out chapters/ch07/expected/funnel/validation-rerank-colbert.json
chapters/ch07/expected/funnel/validation-rerank-colbert.json

.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --from chapters/ch07/expected/funnel/validation-rerank-colbert.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-colbert.block.md
chapters/ch07/expected/funnel/validation-rerank-colbert.block.md


# Reference rows and the bounded first stage at depth 400, both splits, on
# the index of the shipped schema.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 400 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/validation-hybrid_linear.json > chapters/ch07/expected/funnel/validation-hybrid_linear.block.md
chapters/ch07/expected/funnel/validation-hybrid_linear.json, chapters/ch07/expected/funnel/validation-hybrid_linear.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 400 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/test-hybrid_linear.json > chapters/ch07/expected/funnel/test-hybrid_linear.block.md
chapters/ch07/expected/funnel/test-hybrid_linear.json, chapters/ch07/expected/funnel/test-hybrid_linear.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_rrf --hits 400 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/validation-hybrid_rrf.json > chapters/ch07/expected/funnel/validation-hybrid_rrf.block.md
chapters/ch07/expected/funnel/validation-hybrid_rrf.json, chapters/ch07/expected/funnel/validation-hybrid_rrf.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_rrf --hits 400 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/test-hybrid_rrf.json > chapters/ch07/expected/funnel/test-hybrid_rrf.block.md
chapters/ch07/expected/funnel/test-hybrid_rrf.json, chapters/ch07/expected/funnel/test-hybrid_rrf.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever semantic --ranking semantic --hits 400 --label semantic --block headline --out chapters/ch07/expected/funnel/validation-semantic.json > chapters/ch07/expected/funnel/validation-semantic.block.md
chapters/ch07/expected/funnel/validation-semantic.json, chapters/ch07/expected/funnel/validation-semantic.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever semantic --ranking semantic --hits 400 --label semantic --block headline --out chapters/ch07/expected/funnel/test-semantic.json > chapters/ch07/expected/funnel/test-semantic.block.md
chapters/ch07/expected/funnel/test-semantic.json, chapters/ch07/expected/funnel/test-semantic.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever lexical --ranking bm25_tuned --hits 400 --label bm25_tuned --block headline --out chapters/ch07/expected/funnel/validation-bm25_tuned.json > chapters/ch07/expected/funnel/validation-bm25_tuned.block.md
chapters/ch07/expected/funnel/validation-bm25_tuned.json, chapters/ch07/expected/funnel/validation-bm25_tuned.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever lexical --ranking bm25_tuned --hits 400 --label bm25_tuned --block headline --out chapters/ch07/expected/funnel/test-bm25_tuned.json > chapters/ch07/expected/funnel/test-bm25_tuned.block.md
chapters/ch07/expected/funnel/test-bm25_tuned.json, chapters/ch07/expected/funnel/test-bm25_tuned.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/funnel/validation-first_stage.json > chapters/ch07/expected/funnel/validation-first_stage.block.md
chapters/ch07/expected/funnel/validation-first_stage.json, chapters/ch07/expected/funnel/validation-first_stage.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/funnel/test-first_stage.json > chapters/ch07/expected/funnel/test-first_stage.block.md
chapters/ch07/expected/funnel/test-first_stage.json, chapters/ch07/expected/funnel/test-first_stage.block.md



# w_sim fine grid, plateau only. Does NOT change the chosen weight (0.002,
# already chosen from the grid above) -- this only shows where the plateau
# sits.
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.001 0.002 0.003 0.005 --second 100 --global 0 --passes 1 --out chapters/ch07/expected/funnel/validation-weight-sim-fine.json
chapters/ch07/expected/funnel/validation-weight-sim-fine.json

.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.001 0.002 0.003 0.005 --from chapters/ch07/expected/funnel/validation-weight-sim-fine.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-sim-fine.block.md
chapters/ch07/expected/funnel/validation-weight-sim-fine.block.md

# Cross-encoder global-phase count sweep, validation, at the chosen weights
# (w_sim 0.002, w_cross 0.7) -- the grid the chosen count comes from; the
# same sweep out to 25 is under Extended. --phase global pins the second
# phase's knob (ranking.rerankCount) to 0 by design, so this measures the
# cross-encoder ALONE on top of the first stage -- the README's *Where the
# cross-encoder's cost falls, and how many candidates it gets* compares this
# against the ColBERT curve (validation-rerank-colbert.json).
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --counts 0 5 10 --reference-count 10 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-rerank-cross.json
chapters/ch07/expected/funnel/validation-rerank-cross.json

.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --from chapters/ch07/expected/funnel/validation-rerank-cross.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-cross.block.md
chapters/ch07/expected/funnel/validation-rerank-cross.block.md

# Deploy of the package with the validation-chosen values: phased.profile's
# query(w_sim) / query(w_cross) and its two rerank-count defaults are
# 0.002 / 0.7 / 25 / 10, and features.profile carries cross_logit, appended
# last in match-features. No feed (rank-profile text only).
vespa deploy --wait 300 chapters/ch07/app
(session ID 10; only the pre-existing document-summary 'context' warning; no reindex warning)

.venv/bin/python shared/tools/deployed.py
(embedder=BAAI/bge-small-en-v1.5@5c38ec7c colbert=colbert-ir/colbertv2.0@c1e84128)

# phased and phased_title at the chosen settings -- no knob params passed
# (rerankCount / globalPhase.rerankCount / w_sim / w_cross all come from the
# defaults the deploy above carries); the reranker-input flags
# are not knobs, they populate the qt/qt_cross tensors the profiles need.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/validation-phased.block.md
chapters/ch07/expected/funnel/validation-phased.json, chapters/ch07/expected/funnel/validation-phased.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/test-phased.block.md
chapters/ch07/expected/funnel/test-phased.json, chapters/ch07/expected/funnel/test-phased.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased_title --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased_title --block headline --out chapters/ch07/expected/funnel/validation-phased_title.json > chapters/ch07/expected/funnel/validation-phased_title.block.md
chapters/ch07/expected/funnel/validation-phased_title.json, chapters/ch07/expected/funnel/validation-phased_title.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased_title --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased_title --block headline --out chapters/ch07/expected/funnel/test-phased_title.json > chapters/ch07/expected/funnel/test-phased_title.block.md
chapters/ch07/expected/funnel/test-phased_title.json, chapters/ch07/expected/funnel/test-phased_title.block.md

# Compare blocks over {bm25_tuned, semantic, hybrid_rrf,
# hybrid_linear, first_stage, phased_title, phased}, validation then test.
# The phased-vs-title comparison restricts to exactly two reports positionally
# (compare.py has no --display row filter; passing only phased_title.json
# and phased.json as the positional `reports` is how the tool itself
# restricts a comparison, per shared/tools/compare.py:286-292).
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/funnel/compare-validation-evaluations.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-evaluations.block.md
chapters/ch07/expected/funnel/compare-validation-evaluations.json, chapters/ch07/expected/funnel/compare-validation-evaluations.block.md

.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/funnel/compare-validation-latency.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-latency.block.md
chapters/ch07/expected/funnel/compare-validation-latency.json, chapters/ch07/expected/funnel/compare-validation-latency.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/funnel/compare-validation-vs-first-stage.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-vs-first-stage.block.md
chapters/ch07/expected/funnel/compare-validation-vs-first-stage.json, chapters/ch07/expected/funnel/compare-validation-vs-first-stage.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_title --out chapters/ch07/expected/funnel/compare-validation-phased-vs-title.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-phased-vs-title.block.md
chapters/ch07/expected/funnel/compare-validation-phased-vs-title.json, chapters/ch07/expected/funnel/compare-validation-phased-vs-title.block.md

.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/funnel/compare-test-evaluations.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-evaluations.block.md
chapters/ch07/expected/funnel/compare-test-evaluations.json, chapters/ch07/expected/funnel/compare-test-evaluations.block.md

.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/funnel/compare-test-latency.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-latency.block.md
chapters/ch07/expected/funnel/compare-test-latency.json, chapters/ch07/expected/funnel/compare-test-latency.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/funnel/compare-test-vs-first-stage.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-vs-first-stage.block.md
chapters/ch07/expected/funnel/compare-test-vs-first-stage.json, chapters/ch07/expected/funnel/compare-test-vs-first-stage.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_title --out chapters/ch07/expected/funnel/compare-test-phased-vs-title.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-phased-vs-title.block.md
chapters/ch07/expected/funnel/compare-test-phased-vs-title.json, chapters/ch07/expected/funnel/compare-test-phased-vs-title.block.md

# Per-phase cost table at the chosen counts/weights.
.venv/bin/python chapters/ch07/funnel_budget.py --split validation --second 25 --global 10 --hits 400 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-funnel-budget.json
chapters/ch07/expected/funnel/validation-funnel-budget.json

.venv/bin/python chapters/ch07/funnel_budget.py --split validation --from chapters/ch07/expected/funnel/validation-funnel-budget.json --block funnel-budget > chapters/ch07/expected/funnel/validation-funnel-budget.block.md
chapters/ch07/expected/funnel/validation-funnel-budget.block.md

# Who moved -- the wider-net count at the chosen funnel settings. phased
# requests take the defaults the deploy above carries; no --param needed.
.venv/bin/python chapters/ch07/wider_net.py --split validation --profiles phased hybrid_linear hybrid_rrf semantic --alpha 0.3 --out chapters/ch07/expected/funnel/validation-wider-net.json
chapters/ch07/expected/funnel/validation-wider-net.json

.venv/bin/python chapters/ch07/wider_net.py --from chapters/ch07/expected/funnel/validation-wider-net.json --block wider-net > chapters/ch07/expected/funnel/validation-wider-net.block.md
chapters/ch07/expected/funnel/validation-wider-net.block.md

.venv/bin/python chapters/ch07/wider_net.py --split test --profiles phased hybrid_linear hybrid_rrf semantic --alpha 0.3 --out chapters/ch07/expected/funnel/test-wider-net.json
chapters/ch07/expected/funnel/test-wider-net.json

.venv/bin/python chapters/ch07/wider_net.py --from chapters/ch07/expected/funnel/test-wider-net.json --block wider-net > chapters/ch07/expected/funnel/test-wider-net.block.md
chapters/ch07/expected/funnel/test-wider-net.block.md



# Worked query under the shipped profiles. Defaults come from the schema.
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking phased --hits 10 --block features --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' > chapters/ch07/expected/funnel/features-running-shoes-phased.block.md
chapters/ch07/expected/funnel/features-running-shoes-phased.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking phased_title --hits 10 --block features --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' > chapters/ch07/expected/funnel/features-running-shoes-phased_title.block.md
chapters/ch07/expected/funnel/features-running-shoes-phased_title.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking phased_replace --hits 10 --block features --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' > chapters/ch07/expected/funnel/features-running-shoes-phased_replace.block.md
chapters/ch07/expected/funnel/features-running-shoes-phased_replace.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking hybrid_linear --hits 10 --param 'input.query(alpha)=0.3' --block features > chapters/ch07/expected/funnel/features-running-shoes-hybrid_linear.block.md
chapters/ch07/expected/funnel/features-running-shoes-hybrid_linear.block.md

# ===== the retrain =====


# item 1: memory. The run sheet takes it before any evaluation; so was the committed
# reading (a fresh container, `./bootstrap.sh ch07`, then this command).
# settled: true.
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch07/expected/memory.json
chapters/ch07/expected/memory.json

.venv/bin/python shared/tools/memory.py --from chapters/ch07/expected/memory.json > chapters/ch07/expected/memory.block.md
chapters/ch07/expected/memory.block.md

# item 2: baselines, retrieval mode. (i) first stage alone -- `phased` with
# both rerank counts 0, depth 400, both reranker inputs (the funnel's exact
# command: `first_stage` is a label on `phased`, not a profile of its own).
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/validation-first_stage.json > chapters/ch07/expected/validation-first_stage.block.md
chapters/ch07/expected/validation-first_stage.json, chapters/ch07/expected/validation-first_stage.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/test-first_stage.json > chapters/ch07/expected/test-first_stage.block.md
chapters/ch07/expected/test-first_stage.json, chapters/ch07/expected/test-first_stage.block.md

# item 3: baselines, rerank mode (judged pairs only, passes 1) -- the
# engine-side counterpart of any offline figure.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/validation-first_stage-rerank.json > chapters/ch07/expected/validation-first_stage-rerank.block.md
chapters/ch07/expected/validation-first_stage-rerank.json, chapters/ch07/expected/validation-first_stage-rerank.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/test-first_stage-rerank.json > chapters/ch07/expected/test-first_stage-rerank.block.md
chapters/ch07/expected/test-first_stage-rerank.json, chapters/ch07/expected/test-first_stage-rerank.block.md

# item 4: `phased` baseline -- this chapter's hand-tuned funnel, the second
# baseline every learned row is compared against -- retrieval and rerank
# mode, both splits.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/validation-phased.json > chapters/ch07/expected/validation-phased.block.md
chapters/ch07/expected/validation-phased.json, chapters/ch07/expected/validation-phased.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/test-phased.json > chapters/ch07/expected/test-phased.block.md
chapters/ch07/expected/test-phased.json, chapters/ch07/expected/test-phased.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/validation-phased-rerank.json > chapters/ch07/expected/validation-phased-rerank.block.md
chapters/ch07/expected/validation-phased-rerank.json, chapters/ch07/expected/validation-phased-rerank.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/test-phased-rerank.json > chapters/ch07/expected/test-phased-rerank.block.md
chapters/ch07/expected/test-phased-rerank.json, chapters/ch07/expected/test-phased-rerank.block.md

<!-- Comparisons pairing `phased` with any `ltr_second*` / `ltr_global*`
     report (compare-{validation,test}-vs-first-stage, compare-*-vs-phased,
     compare-*-rerank-vs-first-stage, evaluations, evaluations-latency) are
     at item 21 below, once every M2 report exists. -->

# item 5: training (an artefact, not a measurement -- module docstring). One
# shape at a time, same train CSV, seed 42. M1's
# chosen shape, its offline-grid counterpart, the two extra curve points, and
# M2's two shapes (the large shape's own command is under *Extended - the
# retrain's*, below).
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 100 --out chapters/ch07/expected/train-second.json --model-out chapters/ch07/app/models/ltr_second.json --native-out chapters/ch07/models_native/ltr_second.lgb
chapters/ch07/expected/train-second.json, chapters/ch07/app/models/ltr_second.json, chapters/ch07/models_native/ltr_second.lgb

.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --grid --out chapters/ch07/expected/train-second-offline.json --model-out chapters/ch07/app/models/ltr_second_offline.json --native-out chapters/ch07/models_native/ltr_second_offline.lgb
chapters/ch07/expected/train-second-offline.json, chapters/ch07/app/models/ltr_second_offline.json, chapters/ch07/models_native/ltr_second_offline.lgb

.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 50 --out chapters/ch07/expected/train-second-tiny.json --model-out chapters/ch07/app/models/ltr_second_tiny.json
chapters/ch07/expected/train-second-tiny.json, chapters/ch07/app/models/ltr_second_tiny.json

.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 15 --rounds 200 --out chapters/ch07/expected/train-second-mid.json --model-out chapters/ch07/app/models/ltr_second_mid.json
chapters/ch07/expected/train-second-mid.json, chapters/ch07/app/models/ltr_second_mid.json

# `ltr_second_large` (31 x 800) is trained on this log by its own command,
# under *Extended - the retrain's*, below: it is the overfitting example the
# shape curve reads, served as it is, and stays ours -- the README's run
# sheet trains the shapes the chapter argues from.

.venv/bin/python chapters/ch06/train_ltr.py --split train --model global --grid --out chapters/ch07/expected/train-global.json --model-out chapters/ch07/app/models/ltr_global.json --native-out chapters/ch07/models_native/ltr_global.lgb
chapters/ch07/expected/train-global.json, chapters/ch07/app/models/ltr_global.json, chapters/ch07/models_native/ltr_global.lgb

.venv/bin/python chapters/ch06/train_ltr.py --split train --model global --leaves 3 --rounds 200 --out chapters/ch07/expected/train-global-200.json --model-out chapters/ch07/app/models/ltr_global_200.json --native-out chapters/ch07/models_native/ltr_global_200.lgb
chapters/ch07/expected/train-global-200.json, chapters/ch07/app/models/ltr_global_200.json, chapters/ch07/models_native/ltr_global_200.lgb

# item 6: ONNX export of the two chosen models only
# (`ltr_second_offline` / `ltr_global_200` are comparison rows, not a
# second ONNX pair; see `ltr_second_onnx.profile`'s own comment).
.venv/bin/python chapters/ch07/export_onnx.py --model chapters/ch07/models_native/ltr_second.lgb --out chapters/ch07/app/models/onnx/ltr_second.onnx --out-report chapters/ch07/expected/export-second.json
chapters/ch07/app/models/onnx/ltr_second.onnx, chapters/ch07/expected/export-second.json

.venv/bin/python chapters/ch07/export_onnx.py --model chapters/ch07/models_native/ltr_global.lgb --out chapters/ch07/app/models/onnx/ltr_global.onnx --out-report chapters/ch07/expected/export-global.json
chapters/ch07/app/models/onnx/ltr_global.onnx, chapters/ch07/expected/export-global.json

<!-- The package is deployed here, with the model files above and the profiles that read them (five M1 + M1 onnx + two M2 + M2 onnx) and `features_second`. The committed package already carries these files; the run sheet redeploys (`vespa deploy --wait 300 chapters/ch07/app`) only if a sha256 in a train-*.json or export-*.json differs from the committed report. -->

# item 7: M1 family, retrieval mode, validation -- the five-point shape
# curve plus the ONNX pair. Ordered along the curve: tiny, chosen,
# offline, mid, large.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_tiny --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_tiny --block headline --out chapters/ch07/expected/validation-ltr_second_tiny.json > chapters/ch07/expected/validation-ltr_second_tiny.block.md
chapters/ch07/expected/validation-ltr_second_tiny.json, chapters/ch07/expected/validation-ltr_second_tiny.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/validation-ltr_second.json > chapters/ch07/expected/validation-ltr_second.block.md
chapters/ch07/expected/validation-ltr_second.json, chapters/ch07/expected/validation-ltr_second.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_offline --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_offline --block headline --out chapters/ch07/expected/validation-ltr_second_offline.json > chapters/ch07/expected/validation-ltr_second_offline.block.md
chapters/ch07/expected/validation-ltr_second_offline.json, chapters/ch07/expected/validation-ltr_second_offline.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_mid --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_mid --block headline --out chapters/ch07/expected/validation-ltr_second_mid.json > chapters/ch07/expected/validation-ltr_second_mid.block.md
chapters/ch07/expected/validation-ltr_second_mid.json, chapters/ch07/expected/validation-ltr_second_mid.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_large --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_large --block headline --out chapters/ch07/expected/validation-ltr_second_large.json > chapters/ch07/expected/validation-ltr_second_large.block.md
chapters/ch07/expected/validation-ltr_second_large.json, chapters/ch07/expected/validation-ltr_second_large.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_onnx --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/validation-ltr_second_onnx.json > chapters/ch07/expected/validation-ltr_second_onnx.block.md
chapters/ch07/expected/validation-ltr_second_onnx.json, chapters/ch07/expected/validation-ltr_second_onnx.block.md

# item 8: M1 chosen test, retrieval mode -- only the chosen shape and its
# ONNX pair spend test (the shape-sweep rows stay validation-only).
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/test-ltr_second.json > chapters/ch07/expected/test-ltr_second.block.md
chapters/ch07/expected/test-ltr_second.json, chapters/ch07/expected/test-ltr_second.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second_onnx --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/test-ltr_second_onnx.json > chapters/ch07/expected/test-ltr_second_onnx.block.md
chapters/ch07/expected/test-ltr_second_onnx.json, chapters/ch07/expected/test-ltr_second_onnx.block.md

# item 9: M1 family, rerank mode, passes 1, both splits (chosen shape and its
# ONNX pair only -- same rule as retrieval-mode test).
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/validation-ltr_second-rerank.json > chapters/ch07/expected/validation-ltr_second-rerank.block.md
chapters/ch07/expected/validation-ltr_second-rerank.json, chapters/ch07/expected/validation-ltr_second-rerank.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_onnx --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/validation-ltr_second_onnx-rerank.json > chapters/ch07/expected/validation-ltr_second_onnx-rerank.block.md
chapters/ch07/expected/validation-ltr_second_onnx-rerank.json, chapters/ch07/expected/validation-ltr_second_onnx-rerank.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/test-ltr_second-rerank.json > chapters/ch07/expected/test-ltr_second-rerank.block.md
chapters/ch07/expected/test-ltr_second-rerank.json, chapters/ch07/expected/test-ltr_second-rerank.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second_onnx --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/test-ltr_second_onnx-rerank.json > chapters/ch07/expected/test-ltr_second_onnx-rerank.block.md
chapters/ch07/expected/test-ltr_second_onnx-rerank.json, chapters/ch07/expected/test-ltr_second_onnx-rerank.block.md

# item 9b: the offline pick's own rerank-mode row, validation only -- the
# mode where the offline choice is expected to hold.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_offline --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_offline --block headline --out chapters/ch07/expected/validation-ltr_second_offline-rerank.json > chapters/ch07/expected/validation-ltr_second_offline-rerank.block.md
chapters/ch07/expected/validation-ltr_second_offline-rerank.json, chapters/ch07/expected/validation-ltr_second_offline-rerank.block.md

# item 10: compare blocks, M1. The retrieval-mode validation block against
# first_stage over the full five-shape curve plus ONNX -- where the offline
# pick's noise against the chosen shape's real win shows -- is built at
# item 21, together with `phased` and the three M2 profiles, and shown once
# there.

# item 10 (native vs ONNX, M1):

# native vs ONNX, both splits -- parity's engine-side counterpart (the
# quality numbers, not the per-pair diffs `test_model_parity.py` reports).
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-validation-native-vs-onnx.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_onnx.json > chapters/ch07/expected/compare-validation-native-vs-onnx.block.md
chapters/ch07/expected/compare-validation-native-vs-onnx.json, chapters/ch07/expected/compare-validation-native-vs-onnx.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-test-native-vs-onnx.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_second_onnx.json > chapters/ch07/expected/compare-test-native-vs-onnx.block.md
chapters/ch07/expected/compare-test-native-vs-onnx.json, chapters/ch07/expected/compare-test-native-vs-onnx.block.md

# evaluations / evaluations-latency (validation) and the rerank-mode
# vs-first-stage compares (both splits) are likewise built at item 21, with
# `phased` and the M2 profiles included -- shown once, there.

# item 11: parity, M1 -- native first (exact agreement expected), then the
# ONNX pair. Full validation split, no --limit. The M2 parity runs are
# below, after item 17.
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_second --model chapters/ch07/models_native/ltr_second.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_second.json --block parity > chapters/ch07/expected/parity-validation-ltr_second.block.md
chapters/ch07/expected/parity-validation-ltr_second.json, chapters/ch07/expected/parity-validation-ltr_second.block.md

.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_second_onnx --model chapters/ch07/models_native/ltr_second.lgb --onnx chapters/ch07/app/models/onnx/ltr_second.onnx --check-shape --out chapters/ch07/expected/parity-validation-ltr_second_onnx.json --block parity > chapters/ch07/expected/parity-validation-ltr_second_onnx.block.md
chapters/ch07/expected/parity-validation-ltr_second_onnx.json, chapters/ch07/expected/parity-validation-ltr_second_onnx.block.md

# item 12: training-side blocks, `--from` a committed report -- no training,
# app/ untouched. M1's grid table comes from `train-second-offline.json`
# (`ltr_second`'s own report is fixed-shape, `grid: null`); M2's grid and
# importance both come from `train-global.json`, the `--grid` run above,
# whose pick is the 3 x 100 model the package ships, byte-identical.
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-second.json --block importance > chapters/ch07/expected/train-second-importance.block.md
chapters/ch07/expected/train-second-importance.block.md

.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-second-offline.json --block grid > chapters/ch07/expected/train-second-grid.block.md
chapters/ch07/expected/train-second-grid.block.md

.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-global.json --block importance > chapters/ch07/expected/train-global-importance.block.md
chapters/ch07/expected/train-global-importance.block.md

.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-global.json --block grid > chapters/ch07/expected/train-global-grid.block.md
chapters/ch07/expected/train-global-grid.block.md

# item 13: worked query -- the tie pattern (3-leaf model, many equal scores)
# against the 31-leaf model.
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking ltr_second --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' --param 'timeout=10s' --hits 10 --block features > chapters/ch07/expected/features-running-shoes-ltr_second.block.md
chapters/ch07/expected/features-running-shoes-ltr_second.block.md

.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking ltr_second_large --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' --param 'timeout=10s' --hits 10 --block features > chapters/ch07/expected/features-running-shoes-ltr_second_large.block.md
chapters/ch07/expected/features-running-shoes-ltr_second_large.block.md

# item 13b: the same worked query under M2.
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking ltr_global --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' --param 'timeout=10s' --hits 10 --block features > chapters/ch07/expected/features-running-shoes-ltr_global.block.md
chapters/ch07/expected/features-running-shoes-ltr_global.block.md

# item 14: external inference benchmark, M1 only, mock service on the host
# (not the container). Full split, no `--limit`: the fetch leg uses
# `features_second`, which never runs the cross-encoder, so the full
# validation split stays affordable (22 m measured, below).
.venv/bin/python chapters/ch07/benchmark_inference.py --split validation --model chapters/ch07/models_native/ltr_second.lgb --candidates 10,25,100 --passes 3 --out chapters/ch07/expected/benchmark-inference.json --block benchmark > chapters/ch07/expected/benchmark-inference.block.md
chapters/ch07/expected/benchmark-inference.json, chapters/ch07/expected/benchmark-inference.block.md

# items 15-20: every M2 request asks for exactly the hits the global phase
# reranks (the top of this file says why). `--hits 10` costs ≈ 0.91 s/query,
# close to `phased`'s 0.95 s.

# item 15: M2 retrieval, validation, both shapes -- the inputs to the
# choice between them.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/validation-ltr_global.json > chapters/ch07/expected/validation-ltr_global.block.md
chapters/ch07/expected/validation-ltr_global.json, chapters/ch07/expected/validation-ltr_global.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_200 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_200 --block headline --out chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/validation-ltr_global_200.block.md
chapters/ch07/expected/validation-ltr_global_200.json, chapters/ch07/expected/validation-ltr_global_200.block.md

# item 16: the tie rule -- compare.py --baseline phased over
# the two M2 shapes, then the tie-break (--baseline ltr_global over the two).
# Both inside the noise against `phased`; the tie-break also inside the noise
# -- "ties -> the smaller" keeps `ltr_global` (3x100), the name already
# deployed.
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-global-shapes.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/compare-validation-global-shapes.block.md
chapters/ch07/expected/compare-validation-global-shapes.json, chapters/ch07/expected/compare-validation-global-shapes.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-global-tiebreak.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/compare-validation-global-tiebreak.block.md
chapters/ch07/expected/compare-validation-global-tiebreak.json, chapters/ch07/expected/compare-validation-global-tiebreak.block.md

# item 18: M2 chosen (`ltr_global`), retrieval mode, test -- only the winner
# spends test.
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/test-ltr_global.json > chapters/ch07/expected/test-ltr_global.block.md
chapters/ch07/expected/test-ltr_global.json, chapters/ch07/expected/test-ltr_global.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/test-ltr_global-rerank.json > chapters/ch07/expected/test-ltr_global-rerank.block.md
chapters/ch07/expected/test-ltr_global-rerank.json, chapters/ch07/expected/test-ltr_global-rerank.block.md

# item 19: M2 chosen's ONNX pair, `ltr_global_onnx` (the winner is
# `ltr_global`, so its ONNX export is the one served) -- validation, test,
# rerank test.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_onnx --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/validation-ltr_global_onnx.block.md
chapters/ch07/expected/validation-ltr_global_onnx.json, chapters/ch07/expected/validation-ltr_global_onnx.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global_onnx --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/test-ltr_global_onnx.block.md
chapters/ch07/expected/test-ltr_global_onnx.json, chapters/ch07/expected/test-ltr_global_onnx.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global_onnx --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/test-ltr_global_onnx-rerank.json > chapters/ch07/expected/test-ltr_global_onnx-rerank.block.md
chapters/ch07/expected/test-ltr_global_onnx-rerank.json, chapters/ch07/expected/test-ltr_global_onnx-rerank.block.md

# item 17: M2 rerank mode, validation, all three profiles. Rerank mode
# restricts the candidates to a query's judged ids via `recall`, but the
# match-feature `ltr_score_global` is still computed for every hit returned,
# and most validation queries carry more than ten judged ids (mean about 20,
# up to 94) -- so these requests ask for 10 hits, as many as the global phase reranks,
# like every other request on these profiles except the parity runs and the
# 25-hit row, which widen both counts together; the committed reports record
# `hits_requested: 10`. The
# winner's own rerank test is item 18 above.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/validation-ltr_global-rerank.json > chapters/ch07/expected/validation-ltr_global-rerank.block.md
chapters/ch07/expected/validation-ltr_global-rerank.json, chapters/ch07/expected/validation-ltr_global-rerank.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_200 --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_200 --block headline --out chapters/ch07/expected/validation-ltr_global_200-rerank.json > chapters/ch07/expected/validation-ltr_global_200-rerank.block.md
chapters/ch07/expected/validation-ltr_global_200-rerank.json, chapters/ch07/expected/validation-ltr_global_200-rerank.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_onnx --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/validation-ltr_global_onnx-rerank.block.md
chapters/ch07/expected/validation-ltr_global_onnx-rerank.json, chapters/ch07/expected/validation-ltr_global_onnx-rerank.block.md

# parity, all three M2 profiles (also `recall`-bounded, unaffected): exact for
# both native shapes, about 9.5e-7 for the ONNX sibling (`expected/parity-validation-
# ltr_global*.json`). The earlier failing row belonged to the models trained
# on the defective log and lives under `expected/before-cross-fix/`.
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global --model chapters/ch07/models_native/ltr_global.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_global.json --block parity > chapters/ch07/expected/parity-validation-ltr_global.block.md
chapters/ch07/expected/parity-validation-ltr_global.json, chapters/ch07/expected/parity-validation-ltr_global.block.md

.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global_200 --model chapters/ch07/models_native/ltr_global_200.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_global_200.json --block parity > chapters/ch07/expected/parity-validation-ltr_global_200.block.md
chapters/ch07/expected/parity-validation-ltr_global_200.json, chapters/ch07/expected/parity-validation-ltr_global_200.block.md

.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global_onnx --model chapters/ch07/models_native/ltr_global.lgb --onnx chapters/ch07/app/models/onnx/ltr_global.onnx --check-shape --out chapters/ch07/expected/parity-validation-ltr_global_onnx.json --block parity > chapters/ch07/expected/parity-validation-ltr_global_onnx.block.md
chapters/ch07/expected/parity-validation-ltr_global_onnx.json, chapters/ch07/expected/parity-validation-ltr_global_onnx.block.md

# item 21: compare blocks completing item 10 / the funnel's forms, once every M2
# retrieval-mode report exists. `compare.py` prints a dash for `recall@100`
# on any M2 report (M2 reports never measure it -- the top of this file says
# why).

# vs `phased`, both splits -- `ltr_second` (M1 chosen) and the M2 winner
# (`ltr_global`) plus its ONNX pair, against the fully hand-tuned funnel.
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-vs-phased.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-vs-phased.block.md
chapters/ch07/expected/compare-validation-vs-phased.json, chapters/ch07/expected/compare-validation-vs-phased.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-test-vs-phased.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-vs-phased.block.md
chapters/ch07/expected/compare-test-vs-phased.json, chapters/ch07/expected/compare-test-vs-phased.block.md

# vs `first_stage`, validation: the five-shape M1 curve plus ONNX (item 10),
# `phased`, and the three M2 profiles (`ltr_global_200` included).
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-validation-vs-first-stage.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-vs-first-stage.block.md
chapters/ch07/expected/compare-validation-vs-first-stage.json, chapters/ch07/expected/compare-validation-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-validation-second-vs-tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_tiny.json > chapters/ch07/expected/compare-validation-second-vs-tiny.block.md
chapters/ch07/expected/compare-validation-second-vs-tiny.json, chapters/ch07/expected/compare-validation-second-vs-tiny.block.md (rendered 2026-09-27 from the two committed validation reports, offline; the chosen shape against the smaller one — ndcg@10 inside the noise, recall@100 real)

.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-test-vs-first-stage.json chapters/ch07/expected/test-first_stage.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_second_onnx.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-vs-first-stage.block.md
chapters/ch07/expected/compare-test-vs-first-stage.json, chapters/ch07/expected/compare-test-vs-first-stage.block.md

# the global phase's own share -- baseline `ltr_second` (M1 chosen, the
# learned second phase over 400), the winner (`ltr_global`, the same second
# phase plus a learned global phase over 10).
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-validation-global-vs-second.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_global.json > chapters/ch07/expected/compare-validation-global-vs-second.block.md
chapters/ch07/expected/compare-validation-global-vs-second.json, chapters/ch07/expected/compare-validation-global-vs-second.block.md

# M2 native vs ONNX, both splits -- parity's engine-side counterpart, the
# same form as item 10's M1 pair.
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-global-native-vs-onnx.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-global-native-vs-onnx.block.md
chapters/ch07/expected/compare-validation-global-native-vs-onnx.json, chapters/ch07/expected/compare-validation-global-native-vs-onnx.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-test-global-native-vs-onnx.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-global-native-vs-onnx.block.md
chapters/ch07/expected/compare-test-global-native-vs-onnx.json, chapters/ch07/expected/compare-test-global-native-vs-onnx.block.md

# rerank-mode vs `first_stage`, both splits, each including everything
# measured in that mode (on test, the M2 rows are the winner and its ONNX
# pair, the only M2 rerank-mode test rows).
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-validation-rerank-vs-first-stage.json chapters/ch07/expected/validation-first_stage-rerank.json chapters/ch07/expected/validation-ltr_second-rerank.json chapters/ch07/expected/validation-ltr_second_onnx-rerank.json chapters/ch07/expected/validation-ltr_second_offline-rerank.json chapters/ch07/expected/validation-ltr_global-rerank.json chapters/ch07/expected/validation-ltr_global_200-rerank.json chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-validation-rerank-vs-first-stage.block.md
chapters/ch07/expected/compare-validation-rerank-vs-first-stage.json, chapters/ch07/expected/compare-validation-rerank-vs-first-stage.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-test-rerank-vs-first-stage.json chapters/ch07/expected/test-first_stage-rerank.json chapters/ch07/expected/test-ltr_second-rerank.json chapters/ch07/expected/test-ltr_second_onnx-rerank.json chapters/ch07/expected/test-ltr_global-rerank.json chapters/ch07/expected/test-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-test-rerank-vs-first-stage.block.md
chapters/ch07/expected/compare-test-rerank-vs-first-stage.json, chapters/ch07/expected/compare-test-rerank-vs-first-stage.block.md

# M2 against `phased` in rerank mode, validation -- a rerank-mode reading
# of its own; the choice between the M2 shapes is made in retrieval mode
# (items 16/21), not here.
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-rerank-vs-phased.json chapters/ch07/expected/validation-phased-rerank.json chapters/ch07/expected/validation-ltr_global-rerank.json chapters/ch07/expected/validation-ltr_global_200-rerank.json chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-validation-rerank-vs-phased.block.md
chapters/ch07/expected/compare-validation-rerank-vs-phased.json, chapters/ch07/expected/compare-validation-rerank-vs-phased.block.md

# evaluations / evaluations-latency, validation, every row including
# `phased` and the three M2 profiles.
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/compare-validation-evaluations.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-evaluations.block.md
chapters/ch07/expected/compare-validation-evaluations.json, chapters/ch07/expected/compare-validation-evaluations.block.md

.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/compare-validation-latency.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-latency.block.md
chapters/ch07/expected/compare-validation-latency.json, chapters/ch07/expected/compare-validation-latency.block.md

## Ours, not for the reader (kept for the record)

# The feed behind `expected/feed.json`: the command every bootstrap that feeds
# runs (continuation or fresh), so a bootstrap rewrites that file.
.venv/bin/python shared/tools/feed.py --out chapters/ch07/expected/feed.json
chapters/ch07/expected/feed.json



# drift demonstration 1: `ltr_second` (3 x 100) against a CSV logged on an
# older container (a reader has no older container). When it was taken, a
# log written on another container carried other BM25 statistics -- the
# four average field lengths, which move with the order a feed delivers the
# documents in -- and this row shows what that does to
# parity. The `features` profile now pins those four averages, so a log
# taken on another container of the same build no longer differs there.
# Both drift demonstrations are records: their reports were taken with the
# model files of 2026-09, before the averages were pinned and every model
# was retrained, and their input CSVs are not kept, so the retrain does not
# reproduce them (the `.lgb` files these commands name are the retrained ones).
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_second --model chapters/ch07/models_native/ltr_second.lgb --check-shape --features-csv builds/esci-us-hard-book-s42-kdd-v4/features/old-container-2026-09-21/features-validation.csv --out chapters/ch07/expected/parity-validation-ltr_second-oldlog.json --block parity > chapters/ch07/expected/parity-validation-ltr_second-oldlog.block.md
chapters/ch07/expected/parity-validation-ltr_second-oldlog.json, chapters/ch07/expected/parity-validation-ltr_second-oldlog.block.md

# drift demonstration 2 (a record, as above): the corrected model scored
# against the defective log (a reader who regenerated their own log has
# no defective one to compare against -- this is ours, and it is a parity
# check catching a feature logged wrong). `nocross-2026-09-22` is the
# feature log ch06's tool wrote before it was corrected -- `cross_logit`
# computed against an empty query, no signal. The gap this shows (86%
# of pairs beyond tolerance, max 2.13) is not the drift
# approximate retrieval causes; it is what training on the
# corrected model but scoring against the broken column looks like.
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global --model chapters/ch07/models_native/ltr_global.lgb --check-shape --features-csv builds/esci-us-hard-book-s42-kdd-v4/features/nocross-2026-09-22/features-validation.csv --out chapters/ch07/expected/parity-validation-ltr_global-nocross.json --block parity > chapters/ch07/expected/parity-validation-ltr_global-nocross.block.md
chapters/ch07/expected/parity-validation-ltr_global-nocross.json, chapters/ch07/expected/parity-validation-ltr_global-nocross.block.md

# `chapters/ch07/expected/before-cross-fix/`: every M2 report this file's
# own commands (items 15-21 above) produced on the defective `cross_logit`
# log -- kept exactly as measured, not deleted or
# hand-edited, because it is the "before" half of a parity check catching
# a silently wrong feature. It holds the earlier `ltr_global` (3x100) and
# the profile then named `ltr_global_offline` (3x200, the offline grid's
# pick on that log -- on the corrected log the grid picks 3x100, the shape
# the tie rule keeps, and 3x200 lives on as `ltr_global_200`), both shapes'
# ONNX and rerank rows, and the compare blocks built from them. None of it is
# reproducible by a reader who regenerated their own (correct) log; the nocross
# drift demonstration above is the record of the defect beside the fixed
# models, read rather than run.

# --- the funnel's own, from when it was a chapter of its own ---

# The depth-100 reference runs reproduce chapter 5's own condition, to check that the same profile still gives chapter 5's number on this container; the reader's rows are the depth-400 ones above. The feed command wrote the shipped expected/feed.json, on the shipped schema; a bootstrap that feeds runs the same command and rewrites that file.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 100 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/validation-hybrid_linear-depth100.json > chapters/ch07/expected/funnel/validation-hybrid_linear-depth100.block.md
chapters/ch07/expected/funnel/validation-hybrid_linear-depth100.json, chapters/ch07/expected/funnel/validation-hybrid_linear-depth100.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 100 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/test-hybrid_linear-depth100.json > chapters/ch07/expected/funnel/test-hybrid_linear-depth100.block.md
chapters/ch07/expected/funnel/test-hybrid_linear-depth100.json, chapters/ch07/expected/funnel/test-hybrid_linear-depth100.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_rrf --hits 100 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/validation-hybrid_rrf-depth100.json > chapters/ch07/expected/funnel/validation-hybrid_rrf-depth100.block.md
chapters/ch07/expected/funnel/validation-hybrid_rrf-depth100.json, chapters/ch07/expected/funnel/validation-hybrid_rrf-depth100.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_rrf --hits 100 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/test-hybrid_rrf-depth100.json > chapters/ch07/expected/funnel/test-hybrid_rrf-depth100.block.md
chapters/ch07/expected/funnel/test-hybrid_rrf-depth100.json, chapters/ch07/expected/funnel/test-hybrid_rrf-depth100.block.md
.venv/bin/python shared/tools/feed.py --out chapters/ch07/expected/funnel/feed.json
chapters/ch07/expected/funnel/feed.json — 101,341 ok, 0 failed, 0 retried in 1717.7s (59 docs/s)

# The funnel's memory readings (a fresh container, and one continued from chapter 5), taken before the three fields were part of the retrain; this chapter's own is item 1 of Core.

# The funnel's memory.json = the reading on a FRESH container (chapter 6's bootstrap with --fresh, then this command); the readings on this chapter's long-lived container are not shipped.
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch07/expected/funnel/memory.json
chapters/ch07/expected/funnel/memory.json

.venv/bin/python shared/tools/memory.py --from chapters/ch07/expected/funnel/memory.json > chapters/ch07/expected/funnel/memory.block.md
chapters/ch07/expected/funnel/memory.block.md

# The same command on a container continued from chapter 5 (./bootstrap.sh ch05 --fresh, then ./bootstrap.sh ch06, nothing else run), 2026-10-22: the index fed by both chapters. The README's "reads higher" rests on it; expected/memory-other-containers.md lists it beside the fresh reading.
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch07/expected/funnel/memory-fed-twice.json
chapters/ch07/expected/funnel/memory-fed-twice.json

.venv/bin/python shared/tools/memory.py --from chapters/ch07/expected/funnel/memory-fed-twice.json > chapters/ch07/expected/funnel/memory-fed-twice.block.md
chapters/ch07/expected/funnel/memory-fed-twice.block.md

# The funnel's feature log (56 columns, cross_logit last), written on this package for the retrain it fed then; the retrain's own logs are on the run sheet.

# Feature log x3 at the shipped defaults, 56 columns (cross_logit last).
# Row counts: 35,019 / 14,926 / 21,503.
.venv/bin/python chapters/ch06/features_log.py --split train --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/funnel/features-train.json
chapters/ch07/expected/funnel/features-train.json (CSV to builds/esci-us-hard-book-s42-kdd-v4/features/features-train.csv, gitignored)

.venv/bin/python chapters/ch06/features_log.py --split validation --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/funnel/features-validation.json
chapters/ch07/expected/funnel/features-validation.json (CSV to builds/esci-us-hard-book-s42-kdd-v4/features/features-validation.csv, gitignored)

.venv/bin/python chapters/ch06/features_log.py --split test --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/funnel/features-test.json
chapters/ch07/expected/funnel/features-test.json (CSV to builds/esci-us-hard-book-s42-kdd-v4/features/features-test.csv, gitignored)

.venv/bin/python chapters/ch06/features_log.py --from chapters/ch07/expected/funnel/features-train.json chapters/ch07/expected/funnel/features-validation.json chapters/ch07/expected/funnel/features-test.json --block features-log > chapters/ch07/expected/funnel/features-log.block.md
chapters/ch07/expected/funnel/features-log.block.md

## Extended (ours, one machine) - the retrain's

# The large shape, 31 x 800, trained on the same log, seed 42, no native
# file: the overfitting example the shape curve reads (`ltr_second_large`),
# served as it is. Ours, not on the README's run sheet, which trains the
# shapes the chapter argues from.
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 31 --rounds 800 --out chapters/ch07/expected/train-second-large.json --model-out chapters/ch07/app/models/ltr_second_large.json
chapters/ch07/expected/train-second-large.json, chapters/ch07/app/models/ltr_second_large.json


# The extended row: M2 at global rerank-count 25 rather than 10, a served
# override (`ranking.globalPhase.rerankCount`), not a second profile -- the
# same convention the funnel uses for `phased`. Validation only, one pass.
# `--hits 25`, by the same rule as every M2 request (the top of this file),
# costs ≈ 25 x 81–85 ms ≈ 2.0–2.1 s/query. The two commands follow.
#
# Result: ndcg@10 0.521, p50 2,160.8 ms (mean 2,161.7 ms) -- above both this profile's own
# @10 row (0.509) and `phased` (0.502); no bracket taken against either (the
# extended row is reported on its own, not compared). The reading on the
# defective log is kept under `expected/before-cross-fix/`.

# item 20: @25 extended row -- the winner, validation
# only, one pass, hits 25 == the global phase's own rerank count override.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --param 'ranking.globalPhase.rerankCount=25' --hits 25 --passes 1 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_g25 --block headline --out chapters/ch07/expected/validation-ltr_global-g25.json > chapters/ch07/expected/validation-ltr_global-g25.block.md
chapters/ch07/expected/validation-ltr_global-g25.json, chapters/ch07/expected/validation-ltr_global-g25.block.md

# evaluations-latency again, adding the @25 extended report (item 20).
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/compare-validation-latency-extended.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json chapters/ch07/expected/validation-ltr_global-g25.json > chapters/ch07/expected/compare-validation-latency-extended.block.md
chapters/ch07/expected/compare-validation-latency-extended.json, chapters/ch07/expected/compare-validation-latency-extended.block.md

## Extended (ours, one machine) - the funnel's


# The negative example under its own name (phased_replace, the
# replace-design profile). Caption confirmed to show `phased_replace`, not
# `phased` -- `--profile` reaches the request and the caption. Wall time not
# separately captured (the measurement session it ran in took 165 min across
# six runs; this curve's own share was not isolated).
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --profile phased_replace --out chapters/ch07/expected/funnel/validation-rerank-colbert-replace.json
chapters/ch07/expected/funnel/validation-rerank-colbert-replace.json

.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --profile phased_replace --from chapters/ch07/expected/funnel/validation-rerank-colbert-replace.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-colbert-replace.block.md
chapters/ch07/expected/funnel/validation-rerank-colbert-replace.block.md

# w_cross sweep, validation, at the chosen w_sim (0.002), second-phase count
# pinned to 25 (chosen by the ColBERT count sweep), global-phase count pinned
# to 10 (the cross-encoder at 320 tokens, estimated before this sweep at
# ~86 ms/doc, makes 50 unaffordable for a sweep; the count sweep later
# measured 81-85 ms). Wall time (ours, one machine, Apple M4
# Pro, 4 CPU / 10 GB container VM, Rancher Desktop): started 2026-09-21
# 00:15:23, finished 02:34:40 -- 2h 19m 17s.
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_cross --values 0 0.3 0.5 0.7 1.0 --second 25 --global 10 --passes 1 --param 'input.query(w_sim)=0.002' --out chapters/ch07/expected/funnel/validation-weight-cross.json
chapters/ch07/expected/funnel/validation-weight-cross.json

.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_cross --values 0 0.3 0.5 0.7 1.0 --from chapters/ch07/expected/funnel/validation-weight-cross.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-cross.block.md
chapters/ch07/expected/funnel/validation-weight-cross.block.md

# The same cross-encoder global-phase sweep with count 25 added. Wall time (ours, one machine, Apple M4 Pro,
# 4 CPU / 10 GB container VM, Rancher Desktop): started 2026-09-21 03:59:44,
# finished 07:11:31 -- 3h 11m 47s. Does NOT change the chosen count (the
# Core sweep decides that); this is the curve for the reader's Notes.
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --counts 0 5 10 25 --reference-count 10 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-rerank-cross-extended.json
chapters/ch07/expected/funnel/validation-rerank-cross-extended.json

.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --from chapters/ch07/expected/funnel/validation-rerank-cross-extended.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-cross-extended.block.md
chapters/ch07/expected/funnel/validation-rerank-cross-extended.block.md

## Measured wall times

Every Core command was run once more from an empty machine on 2026-09-24 (Apple M4 Pro, 4 CPU / 10 GB Rancher Desktop VM), with each command's wall time recorded. Sums: cold bootstrap 45 m; feature log × 3 1 h 45 m; memory 20 m; `first_stage` four rows 18 m; `phased` four rows 2 h 48 m; training + export 1 m; M1 six validation rows 27 m, two test rows 13 m, five rerank rows 10 m; parity M1 2 m; benchmark 22 m; M2 two validation rows 1 h 30 m; M2 test + rerank test 1 h 36 m; ONNX global validation / test / rerank 2 h 21 m; M2 rerank validation rows ≈ 2 h 10 m at 43 m each (the three rows were timed at the earlier 400-hit setting; the documented 10-hit form was not re-timed); M2 parity three rows ≈ 1 h 06 m. **From an empty machine, 16 h 13 m in total. Rebuilding chapter 6's state from an empty container, then the bootstrap, the integration tests, the three feature-log passes, the first-stage baselines, every M1 row, M1 parity and the benchmark: 3 h 54 m.** An estimate for running them again starts from these numbers.

## 2026-10-04 re-measurement (targetHits decoupled from hits)

_The `ltr_global*` reports this section names were taken again on 2026-11-22, with every model retrained (that section, at the end of this file), and the rerun pair again on 2026-11-23, with `minTargetHits` below a hundred (the last section); the figures below are this run's._

`shared/tools/evaluate.py` gained `--target-hits N` (default: the same number as
`--hits`, so every earlier command and block is unchanged; the report records
`"target_hits"` beside `hits_requested`). The shipped `ltr_global*` rows return
ten hits and so also asked the vector arm for ten neighbours; with the flag a
ten-hit request keeps a four-hundred-candidate union. Run on a fresh container
at the funnel's state (see *2026-10-04 regeneration (the funnel's feature logs)*, below),
then `./bootstrap.sh ch07` (about 30 s: the `ml` group installed, the cross-encoder
file verified, this chapter's package deployed with its shipped model files, no
feed; log `chapters/ch07/review/bootstrap-regen-2026-10-04.txt`). Every new
report has its own name; no shipped file was overwritten. The `ltr_global`
rows of this section's tables (shipped and rerun, both at ten hits) and the
two differences read against them are this run's figures; those reports and
comparisons were taken again on 2026-11-10 and overwritten, and the current
figures are in the 2026-11-10 section below. The same holds for the
`ltr_global_t400` and `phased_h10` rows of the first table and the latency
line under the tables: those four reports and the latency comparison were
taken again on 2026-11-10 and overwritten, and the current figures are in that
section's 2026-11-10 subsection.

./bootstrap.sh ch07
(embedder=BAAI/bge-small-en-v1.5@5c38ec7c colbert=colbert-ir/colbertv2.0@c1e84128; 101,341 documents)

# Validation, `--passes 3` (quality from the first pass, latency the median of three).
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --hits 10 --passes 3 --label ltr_global --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --block headline --out chapters/ch07/expected/validation-ltr_global-rerun.json > chapters/ch07/expected/validation-ltr_global-rerun.block.md
chapters/ch07/expected/validation-ltr_global-rerun.json, chapters/ch07/expected/validation-ltr_global-rerun.block.md
(45m 08s)

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --hits 10 --target-hits 400 --passes 3 --label ltr_global_t400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --block headline --out chapters/ch07/expected/validation-ltr_global-t400.json > chapters/ch07/expected/validation-ltr_global-t400.block.md
chapters/ch07/expected/validation-ltr_global-t400.json, chapters/ch07/expected/validation-ltr_global-t400.block.md
(45m 19s)

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 10 --target-hits 400 --passes 3 --label phased_h10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --block headline --out chapters/ch07/expected/validation-phased-h10-t400.json > chapters/ch07/expected/validation-phased-h10-t400.block.md
chapters/ch07/expected/validation-phased-h10-t400.json, chapters/ch07/expected/validation-phased-h10-t400.block.md
(45m 35s)

# Test, `--passes 1` (quality only).
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --hits 10 --passes 1 --label ltr_global --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --block headline --out chapters/ch07/expected/test-ltr_global-rerun.json > chapters/ch07/expected/test-ltr_global-rerun.block.md
chapters/ch07/expected/test-ltr_global-rerun.json, chapters/ch07/expected/test-ltr_global-rerun.block.md
(31m 58s)

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --hits 10 --target-hits 400 --passes 1 --label ltr_global_t400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --block headline --out chapters/ch07/expected/test-ltr_global-t400.json > chapters/ch07/expected/test-ltr_global-t400.block.md
chapters/ch07/expected/test-ltr_global-t400.json, chapters/ch07/expected/test-ltr_global-t400.block.md
(32m 01s)

# Comparisons. The rerun and the shipped report carry the same label
# (`ltr_global`), and `compare.py` keys runs by label, so two reports with one
# label would collapse into one row; the rerun is read from a copy whose
# `label` is `ltr_global_rerun` (only that key changed; the copy lives outside
# the repository). Everything else is `compare.py` as it is.
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-target400.json chapters/ch07/expected/validation-ltr_global-rerun.json chapters/ch07/expected/validation-ltr_global-t400.json > chapters/ch07/expected/compare-validation-target400.block.md
chapters/ch07/expected/compare-validation-target400.json, chapters/ch07/expected/compare-validation-target400.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-test-target400.json chapters/ch07/expected/test-ltr_global-rerun.json chapters/ch07/expected/test-ltr_global-t400.json > chapters/ch07/expected/compare-test-target400.block.md
chapters/ch07/expected/compare-test-target400.json, chapters/ch07/expected/compare-test-target400.block.md

.venv/bin/python -c "import json; d=json.load(open('chapters/ch07/expected/validation-ltr_global-rerun.json')); d['label']='ltr_global_rerun'; json.dump(d, open('<scratch>/validation-ltr_global-rerun-relabelled.json', 'w'), indent=2)"
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-rerun-drift.json chapters/ch07/expected/validation-ltr_global.json <scratch>/validation-ltr_global-rerun-relabelled.json > chapters/ch07/expected/compare-validation-rerun-drift.block.md
chapters/ch07/expected/compare-validation-rerun-drift.json, chapters/ch07/expected/compare-validation-rerun-drift.block.md

.venv/bin/python -c "import json; d=json.load(open('chapters/ch07/expected/test-ltr_global-rerun.json')); d['label']='ltr_global_rerun'; json.dump(d, open('<scratch>/test-ltr_global-rerun-relabelled.json', 'w'), indent=2)"
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-test-rerun-drift.json chapters/ch07/expected/test-ltr_global.json <scratch>/test-ltr_global-rerun-relabelled.json > chapters/ch07/expected/compare-test-rerun-drift.block.md
chapters/ch07/expected/compare-test-rerun-drift.json, chapters/ch07/expected/compare-test-rerun-drift.block.md

.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/compare-validation-latency-target400.json chapters/ch07/expected/validation-phased-h10-t400.json chapters/ch07/expected/validation-ltr_global-rerun.json chapters/ch07/expected/validation-ltr_global-t400.json > chapters/ch07/expected/compare-validation-latency-target400.block.md
chapters/ch07/expected/compare-validation-latency-target400.json, chapters/ch07/expected/compare-validation-latency-target400.block.md

# Three more brackets against the shipped 400-hit `phased` row, so the t400 and
# ten-hit-shape effects can be read on their own.
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-t400-vs-phased.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global-t400.json > chapters/ch07/expected/compare-validation-t400-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-test-t400-vs-phased.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-ltr_global-t400.json > chapters/ch07/expected/compare-test-t400-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-phased-h10-vs-phased.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-phased-h10-t400.json > chapters/ch07/expected/compare-validation-phased-h10-vs-phased.block.md
chapters/ch07/expected/compare-{validation,test}-t400-vs-phased.*, chapters/ch07/expected/compare-validation-phased-h10-vs-phased.*

# 2026-10-05, re-run 2026-11-22 (the files hold that run): the two ten-hit rows against each other (the same request; the `phased_h10` rows from an earlier session on another container; validation only).
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_h10 --out chapters/ch07/expected/compare-validation-t400-vs-phased-h10.json chapters/ch07/expected/validation-phased-h10-t400.json chapters/ch07/expected/validation-ltr_global-t400.json > chapters/ch07/expected/compare-validation-t400-vs-phased-h10.block.md
chapters/ch07/expected/compare-validation-t400-vs-phased-h10.json, chapters/ch07/expected/compare-validation-t400-vs-phased-h10.block.md   # the 2026-11-22 run: +0.008 [-0.000, +0.016], the lower end just below zero

What the runs say (this run's figures, as the section's note says):

| row | validation ndcg@10 | test ndcg@10 | validation p50 / p95 (ms) |
|---|---|---|---|
| `ltr_global`, shipped (earlier container, `hits` 10, `targetHits` 10) | 0.5102 | 0.5037 | 913.5 / 922.1 |
| `ltr_global`, rerun (this container, `hits` 10, `targetHits` 10) | 0.5110 | 0.5028 | 921.3 / 934.1 |
| `ltr_global_t400` (this container, `hits` 10, `targetHits` 400) | 0.5094 | 0.5007 | 922.1 / 940.0 |
| `phased_h10` (this container, `hits` 10, `targetHits` 400) | 0.5009 | not run | 927.8 / 940.2 |
| `phased`, shipped (earlier container, `hits` 400) | 0.5023 | 0.4993 | 947.3 / 970.2 |

| difference in ndcg@10 (95% bootstrap interval) | validation | test |
|---|---|---|
| `ltr_global_t400` − `ltr_global` rerun (the vector arm's depth, one container) | −0.002 [−0.005, +0.001] | −0.002 [−0.004, +0.000] |
| `ltr_global` rerun − shipped (container to container, same configuration) | +0.001 [−0.000, +0.002] | −0.001 [−0.002, +0.000] |
| `ltr_global_t400` − shipped `phased` (400 hits) | +0.007 [−0.001, +0.015] | +0.001 [−0.005, +0.008] |
| `ltr_global_t400` − `phased_h10` (same response size, same candidates) | +0.008 [+0.000, +0.017] | not run |
| `phased_h10` − shipped `phased` (response size only) | −0.001 [−0.004, +0.001] | not run |

Latency p50 / p95 on this container (median of three warm passes, validation):
`phased_h10` 927.8 / 940.2 ms, `ltr_global` 921.3 / 934.1 ms,
`ltr_global_t400` 922.1 / 940.0 ms.

## 2026-10-05 (the ten-hit pair's test half)

_The `ltr_global_t400` reports and the comparisons this section names were taken again on 2026-11-22 (that section, at the end of this file); the figures below are this run's._

One loose end from the re-measurement above: the `phased_h10` row on the test split, so the ten-hit pair has a test bracket as well as a validation one. The container had to go back to chapter 7's state for it and was rebuilt for later work afterwards. The `phased_h10` test row's figures below are this run's; that report and the comparisons that read it were taken again on 2026-11-10 and overwritten (the 2026-11-10 subsection of the 2026-11-10 section below): its ndcg@10, recall@10, mrr and both comparisons read as below, its p50 / p95 now 933.5 / 949.0 ms.

# A. A chapter-7 container (the container held a later state; removed, then rebuilt from the cached corpus).
docker rm -f vespa-book
./bootstrap.sh ch07
(embedder=BAAI/bge-small-en-v1.5@5c38ec7c colbert=colbert-ir/colbertv2.0@c1e84128; 101,341 documents; feed 29m 14s, whole command about 31 min; log `chapters/ch07/review/bootstrap-d138-2026-10-05.txt`)
The bootstrap rewrote the shipped `chapters/ch07/expected/feed.json`; it was restored with `git checkout -- chapters/ch07/expected/feed.json`. `ltr_second`, `ltr_global` and `phased` answered at ten hits with `timeout=30s`.

# B1. The `phased_h10` test row (`--passes 1`: quality only).
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 10 --target-hits 400 --passes 1 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased_h10 --block headline --out chapters/ch07/expected/test-phased-h10-t400.json > chapters/ch07/expected/test-phased-h10-t400.block.md
chapters/ch07/expected/test-phased-h10-t400.json, chapters/ch07/expected/test-phased-h10-t400.block.md
(34m 36s)

# B2. The two comparisons.
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_h10 --out chapters/ch07/expected/compare-test-t400-vs-phased-h10.json chapters/ch07/expected/test-phased-h10-t400.json chapters/ch07/expected/test-ltr_global-t400.json > chapters/ch07/expected/compare-test-t400-vs-phased-h10.block.md
chapters/ch07/expected/compare-test-t400-vs-phased-h10.json, chapters/ch07/expected/compare-test-t400-vs-phased-h10.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-test-phased-h10-vs-phased.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-phased-h10-t400.json > chapters/ch07/expected/compare-test-phased-h10-vs-phased.block.md
chapters/ch07/expected/compare-test-phased-h10-vs-phased.json, chapters/ch07/expected/compare-test-phased-h10-vs-phased.block.md
(a few seconds each)

What the runs say (this run's figures, as the section's note says):

| row | test ndcg@10 | validation ndcg@10 |
|---|---|---|
| `phased_h10` (this container, `hits` 10, `targetHits` 400) | 0.498 (recall@10 0.351, mrr 0.796; 1 pass, p50 / p95 983.2 / 1000.6 ms) | 0.5009 |

| difference in ndcg@10 (95% bootstrap interval) | test | validation (from the section above) |
|---|---|---|
| `ltr_global_t400` − `phased_h10` (same response size; test across two containers, validation on one) | +0.003 [−0.004, +0.009] | +0.008 [+0.000, +0.017] |
| `phased_h10` − shipped `phased` (response size only) | −0.001 [−0.004, +0.002] | −0.001 [−0.004, +0.001] |

# C. The container was then rebuilt for later work; nothing in this chapter reads it afterwards.

## 2026-11-10 re-measurement (the rows below a hundred neighbours)

_Every `ltr_global*` report this section and its subsection name, the worked-query blocks and the benchmark were taken again on 2026-11-22, with every model retrained (that section, at the end of this file); the `phased_h10` reports were not. The rows of this section (not its subsection's) were taken again on 2026-11-23, with `minTargetHits` below a hundred (the last section). The figures below are this run's._

The tools now send the vector arm's depth as `totalTargetHits`, and the engine
answers any value below a hundred with a hundred, so every row above that
asked for fewer than a hundred neighbours was taken again with the same
command: the twelve `--hits 10` evaluations (Core items 15, 17, 18, 19 and the
two rerun rows of the 2026-10-04 section), the 25-hit row (item 20), the three
worked-query blocks (items 13, 13b) and the benchmark (item 14, whose 10- and
25-candidate requests build the request at that depth), each in this file's
order, with the same `--passes`, every comparison that reads one of them
rendered again by its own command. One container, this chapter's package
deployed on `vespaengine/vespa:8.751.13` and fed once by `./bootstrap.sh ch07`
(101,341 documents, `embedder=BAAI/bge-small-en-v1.5@5c38ec7c
colbert=colbert-ir/colbertv2.0@c1e84128`; feed 29m 38s, whole command 31m 36s;
the bootstrap rewrote `expected/feed.json`, which was restored). The rows that
ask for 100 neighbours or more (`--target-hits 400`, every `--hits 400` row,
the parity runs) were not taken again.

| row | wall |
|---|---|
| three worked-query blocks | 2 s |
| `benchmark-inference` | 22m 56s |
| `validation-ltr_global` | 47m 08s |
| `validation-ltr_global_200` | 47m 33s |
| `test-ltr_global` | 1h 04m 52s |
| `test-ltr_global-rerank` | 33m 06s |
| `validation-ltr_global_onnx` | 47m 32s |
| `test-ltr_global_onnx` | 1h 08m 00s |
| `test-ltr_global_onnx-rerank` | 33m 44s |
| `validation-ltr_global-rerank` | 22m 41s |
| `validation-ltr_global_200-rerank` | 22m 21s |
| `validation-ltr_global_onnx-rerank` | 22m 21s |
| `validation-ltr_global-g25` | 53m 31s |
| `validation-ltr_global-rerun` | 45m 15s |
| `test-ltr_global-rerun` | 32m 15s |
| every comparison | 2 s or less each |

9h 23m 30s from the first command to the last.

What the runs say (this run's figures, as the section's note says):

| row | validation ndcg@10 | test ndcg@10 | validation p50 / p95 (ms) |
|---|---|---|---|
| `ltr_global` (`hits` 10, a hundred neighbours) | 0.5091 | 0.5017 | 966.9 / 975.3 |
| `ltr_global`, rerun (the same container, the same request) | 0.5091 | 0.5017 | 921.2 / 931.3 |
| `ltr_global_200` | 0.5083 | — | 967.5 / 977.1 |
| `ltr_global_onnx` | 0.5091 | 0.5017 | 968.7 / 977.9 |
| `ltr_global_g25` (`hits` 25, one pass) | 0.5217 | — | 2,182.2 / 2,212.3 |

The rerun returns the same ndcg@10 as the first run for every query on both
splits (`compare-{validation,test}-rerun-drift`, +0.000 [+0.000, +0.000]); its
latency is 46 ms lower, hours later on the same container. The five rerank-mode
rows print the same headline block as before. The `--target-hits 400` rows,
taken on another container, read +0.000 [-0.002, +0.003] on validation and
-0.001 [-0.003, +0.001] on test against the rerun
(`compare-{validation,test}-target400`, baseline the rerun).


### 2026-11-10: the four `--target-hits 400` rows on the same container

The rows the 2026-10-04 and 2026-10-05 sections took on other containers —
the two `ltr_global_t400` rows and the two `phased_h10` rows — were taken
again on the container of the section above (no new bootstrap, nothing fed;
`expected/feed.json` unchanged, sha256 before and after), so the 100-vs-400
pair and the ten-hit pair each sit on one container. The commands are the
2026-10-04 section's (validation `--passes 3`, test `--passes 1`) and the
2026-10-05 section's B1, in this order, then every comparison that reads one
of the four reports, each with its own command from those sections:
`compare-{validation,test}-target400`, `compare-validation-latency-target400`,
`compare-{validation,test}-t400-vs-phased`, `compare-validation-phased-h10-vs-phased`,
`compare-{validation,test}-t400-vs-phased-h10`, `compare-test-phased-h10-vs-phased`.

| row | wall |
|---|---|
| `validation-ltr_global-t400` | 47m 56s |
| `test-ltr_global-t400` | 32m 27s |
| `validation-phased-h10-t400` | 45m 58s |
| `test-phased-h10-t400` | 32m 43s |
| every comparison | 1 s or less each |

2h 39m 19s from the first command to the last (00:20:52–03:00:11).

What the runs say (this run's figures, as the section's note says):

| row | validation ndcg@10 | test ndcg@10 | validation p50 / p95 (ms) |
|---|---|---|---|
| `ltr_global_t400` | 0.5093 (was 0.5094) | 0.5006 (was 0.5007) | 983.6 / 1,009.3 (was 922.1 / 940.0) |
| `phased_h10` | 0.5009 (unchanged) | 0.4980 (unchanged) | 934.7 / 967.3 (was 927.8 / 940.2) |

Every comparison block reads as before, to the digit:
`compare-{validation,test}-target400` +0.000 [-0.002, +0.003] / -0.001 [-0.003, +0.001],
now on one container; `compare-validation-t400-vs-phased-h10` +0.008 [+0.000, +0.017],
`compare-test-t400-vs-phased-h10` +0.003 [-0.004, +0.009], now on one container
on test as well. Only the latency block moved: `phased_h10` 934.7 ms,
`ltr_global` (the rerun) 921.2 ms, `ltr_global_t400` 983.6 ms p50.

## 2026-10-04 regeneration (the funnel's feature logs)

_Run when the funnel was chapter 6; the `bootstrap.sh ch06` named below deployed the package this chapter now carries._

The three feature logs were written again on a fresh chapter-6 container
(`docker rm -f vespa-book`, then `./bootstrap.sh ch06`: package deployed,
101,341 documents fed in 29m 20s, both embedders present; the container before
it held a later chapter), with `features_log.py` sending `input.query(qt_cross)`.
The commands are the four under *Ours* above, run verbatim and in order; the
shipped logs had been written before the tool sent that input, so their
`cross_logit` column had been computed against a zero-filled query.

Wall times: train 51m 46s, validation 21m 51s, test 31m 46s; the block render
under a second. The counts in `expected/funnel/features-log.block.md` are unchanged
(1,715 / 735 / 1,050 queries; 35,019 / 14,926 / 21,503 pairs, every one retrieved
by the union arm; E / S / C / I as before; 56 columns). Only the sha256 changed:

| split | sha256 before | sha256 after |
|---|---|---|
| train | 2fb774b22e72 | 6d24c0ac3874 |
| validation | 81753bb55c2c | fe3e027edc46 |
| test | 2fdeba3a906b | cec44125d6e2 |

`cross_logit` now carries values: among the first 1,000 rows of each log it has
998 (train), 992 (validation) and 1,000 (test) distinct values.

## 2026-11-10 the second phase alone (the funnel)

_Run when the funnel was chapter 6; same package, same commands, now under this chapter's paths._

The second phase alone (`phased` with `ranking.globalPhase.rerankCount=0`:
MaxSim over 25 candidates, no cross-encoder) on both splits, and `phased_title`
/ `phased` compared against it, for *What the cross-encoder is given to read*.
Taken on a separately fed scratch container of this chapter's package:
`docker stop vespa-book` (kept), then
`CONTAINER=vespa-book-ch06 VESPA_IMAGE=vespaengine/vespa:8.751.13 ./bootstrap.sh ch06`,
10:14-10:44 CST (101,341 documents fed, 0 failed, in 1,775.7 s, 57 docs/s;
transcript `review/maxsim-only-2026-11-09/bootstrap-ch06.txt`). The bootstrap
rewrote `expected/feed.json`; the shipped one was restored from the copy kept
aside (`review/maxsim-only-2026-11-09/aside/`). Warm, three passes. The
baselines `phased` and `phased_title` are the shipped reports, taken on the
chapter's own container in 2026-09, so the brackets cross containers.
Afterwards `vespa-book-ch06` was stopped (kept) and `vespa-book` started again.
Wall times (ours, one machine, Apple M4 Pro, 4 CPU / 10 GB container VM,
Rancher Desktop): validation 361.7 s (6m 02s), test 503.9 s (8m 24s), each
compare a few seconds.

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --param ranking.globalPhase.rerankCount=0 --label phased_maxsim_only --block headline --out chapters/ch07/expected/funnel/validation-phased-maxsim-only.json > chapters/ch07/expected/funnel/validation-phased-maxsim-only.block.md
chapters/ch07/expected/funnel/validation-phased-maxsim-only.json, chapters/ch07/expected/funnel/validation-phased-maxsim-only.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --param ranking.globalPhase.rerankCount=0 --label phased_maxsim_only --block headline --out chapters/ch07/expected/funnel/test-phased-maxsim-only.json > chapters/ch07/expected/funnel/test-phased-maxsim-only.block.md
chapters/ch07/expected/funnel/test-phased-maxsim-only.json, chapters/ch07/expected/funnel/test-phased-maxsim-only.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_maxsim_only --out chapters/ch07/expected/funnel/compare-validation-vs-maxsim-only.json chapters/ch07/expected/funnel/validation-phased-maxsim-only.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-vs-maxsim-only.block.md
chapters/ch07/expected/funnel/compare-validation-vs-maxsim-only.json, chapters/ch07/expected/funnel/compare-validation-vs-maxsim-only.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_maxsim_only --out chapters/ch07/expected/funnel/compare-test-vs-maxsim-only.json chapters/ch07/expected/funnel/test-phased-maxsim-only.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-vs-maxsim-only.block.md
chapters/ch07/expected/funnel/compare-test-vs-maxsim-only.json, chapters/ch07/expected/funnel/compare-test-vs-maxsim-only.block.md


## 2026-11-22 the four average field lengths pinned, every model retrained

_The rows below a hundred neighbours this section took again (every ten-hit `ltr_global*` row and the rerun pair, the 25-hit row, the three worked-query blocks, `benchmark-inference`) were taken again on 2026-11-23, with `minTargetHits` (the next section); the table's `ltr_global_t400` vs rerun row and the `ltr_global` / rerun p50 figures are this run's, the current ones are in the next section._

`chapters/ch07/app/schemas/product/features.profile` carries the
`rank-properties` block that pins BM25's four average field lengths to
chapter 6's values (title 17.44063547195666, bullets 101.3920608535558,
description 77.84374896455833, brand 1.454900981125598): past 100,000
documents the engine keeps each average as a moving average that weights the
latest arrivals, so on this catalogue (101,341) it moves with the order a feed
delivers the documents in, and every BM25 column of a log with it. On one
container (this chapter's package, 101,341 documents, the feed skipped,
`embedder=BAAI/bge-small-en-v1.5@5c38ec7c colbert=colbert-ir/colbertv2.0@c1e84128`),
the README run sheet's three `features_log.py` commands (with `--profile`), its
six training commands and two exports, and the large shape's command under
*Extended - the retrain's* were run again. Every model file but
`ltr_text.json` (chapter 6's, byte-identical) came out different, so every
row that reads one was taken again with its own command, in this file's
order: every `ltr_second*` and `ltr_global*` evaluation, the native-vs-ONNX
comparisons, the five parity runs, `benchmark-inference`, the three
worked-query blocks, every comparison that reads one of them, the 25-hit row,
and the rerun and `ltr_global_t400` rows of the 2026-10-04 and 2026-11-10
sections with their comparisons. The `first_stage`, `phased` and `phased_h10`
reports were not taken again. 12 h 44 min from the first row to the last; no
row timed out.

What the runs say (every figure is in the reports and blocks above):

| what | now |
|---|---|
| offline grid, second phase (`train-second-grid`) | picks 3 x 300, 0.7478 |
| offline grid, global phase (`train-global-grid`) | picks 3 x 100, 0.7579; 3 x 200 0.7577 |
| validation ndcg@10, `ltr_second` / `_mid` / `_large` / `ltr_global` | 0.495 / 0.469 / 0.393 / 0.509 |
| test ndcg@10, `ltr_second` / `ltr_global` | 0.495 / 0.502 |
| `ltr_second_mid` vs `first_stage`, validation | -0.013 [-0.024, -0.002], real |
| `ltr_second_large` vs `first_stage`, validation | -0.089 [-0.103, -0.074], real |
| `ltr_global_t400` vs `phased_h10`, validation | +0.008 [-0.000, +0.016], inside the noise |
| `ltr_global_t400` vs `ltr_global` rerun, validation / test | -0.000 [-0.003, +0.002] / -0.001 [-0.003, +0.001] |
| ONNX parity, max abs diff, `ltr_second_onnx` / `ltr_global_onnx` | 7.15256e-07 / 9.53674e-07 |
| validation p50, `ltr_second` / `ltr_global` / rerun / `ltr_global_t400` | 105.3 / 930.5 / 926.1 / 926.1 ms |

Two readings changed side: `ltr_second_mid` against the first stage (inside
the noise before) and `ltr_global_t400` against `phased_h10` (real before, at
the zero edge). The second-phase grid's pick moved from 3 x 200 to 3 x 300.
Every other verdict reads as before. The two drift demonstrations under *Ours,
not for the reader* were not taken again (their CSVs are not kept); they are
records.

## 2026-11-23 the rows below a hundred neighbours, with `minTargetHits`

`shared/tools/evaluate.py` (`depth_annotations`, used by `build_request`) now
sends `minTargetHits` at the same number as `totalTargetHits` whenever the
vector arm's depth is below a hundred: each content node otherwise looks for
at least `minTargetHits` neighbours, whose default is a hundred, so a ten-hit
request looked for a hundred. At a hundred and above nothing is added. Every
command in this file whose request asks for fewer than a hundred was run
again, verbatim, in this file's order, on the container of the 2026-11-22
section (this chapter's package, nothing fed; `embedder=BAAI/bge-small-en-v1.5@5c38ec7c
colbert=colbert-ir/colbertv2.0@c1e84128`), 13:13 to 22:19, every one exit
code 0: the four funnel worked queries and the three learned ones, the
benchmark, the ten `ltr_global*` ten-hit rows (items 15, 17, 18, 19), the
25-hit row and the rerun pair of the 2026-10-04 section. Then every comparison
whose inputs include one of their reports was rendered again by its own
command (items 16 and 21, `compare-validation-latency-extended`, and the
2026-10-04 section's `target400`, `rerun-drift` and `latency-target400`
comparisons). The rows at a hundred or more (`--target-hits 400`, every
`--hits 400` row, the parity runs) and the `phased_h10` rows were not taken
again.

| row | wall |
|---|---|
| seven worked-query blocks | 1 s or less each |
| `benchmark-inference` | 22m 42s |
| `validation-ltr_global` | 44m 44s |
| `validation-ltr_global_200` | 44m 43s |
| `test-ltr_global` | 1h 04m 42s |
| `test-ltr_global-rerank` | 31m 57s |
| `validation-ltr_global_onnx` | 44m 49s |
| `test-ltr_global_onnx` | 1h 04m 37s |
| `test-ltr_global_onnx-rerank` | 31m 48s |
| `validation-ltr_global-rerank` | 22m 14s |
| `validation-ltr_global_200-rerank` | 22m 13s |
| `validation-ltr_global_onnx-rerank` | 22m 13s |
| `validation-ltr_global-g25` | 52m 58s |
| `validation-ltr_global-rerun` | 44m 39s |
| `test-ltr_global-rerun` | 31m 58s |
| every comparison | 2 s or less each |

What the runs say (every figure is in the reports and blocks above):

| what | now |
|---|---|
| validation ndcg@10, `ltr_global` / `_200` / `_onnx` / rerun | 0.509 / 0.508 / 0.509 / 0.509 |
| test ndcg@10 / mrr, `ltr_global` and `_onnx` | 0.502 / 0.806 (mrr 0.807 before) |
| `ltr_global_g25`, validation ndcg@10, p50 | 0.521, 2,160.8 ms (0.522, 2,191.3 ms before) |
| validation p50, `ltr_global` / rerun | 911.8 / 910.1 ms (930.5 / 926.1 before) |
| `ltr_global` vs `first_stage`, validation / test | +0.028 [+0.018, +0.037] / +0.013 [+0.004, +0.021], real |
| `ltr_global` vs `phased`, validation / test | +0.007 [-0.001, +0.016] / +0.003 [-0.004, +0.009], inside the noise |
| `ltr_global_t400` vs `ltr_global` rerun, validation / test | -0.001 [-0.004, +0.002] / -0.001 [-0.004, +0.002], inside the noise |
| rerun vs shipped (drift), both splits | +0.000 [+0.000, +0.000] |
| external minus in-engine p50, N = 10 / 25 / 100 | 6.8 / 6.3 / 6.7 ms |

No verdict changed side. In the worked queries the scores move in the third
decimal; two tied rows of `ltr_second` and `ltr_global` (the same shoe in black
and in white) and two near-equal rows of `hybrid_linear` changed places, and the
funnel's worked queries, taken on this container, now print the same `lexical`
values as the learned ones.

## 2026-12-02 counts past four hundred, the model as the first phase, the depth grid; the funnel measured again on one feed

_The authors asked why the second phase reranks four hundred and not many
more, and what scoring every candidate with the model would cost. Every
command below ran on `vespa-book-ch07k`, this chapter's package, fed once
(deploy only, nothing fed; `embedder=BAAI/bge-small-en-v1.5@5c38ec7c
colbert=colbert-ir/colbertv2.0@c1e84128`), validation only, three warm
passes, every one exit code 0, no query degraded. The figures are the
README's._

The rows measured new (2026-12-02, 11:43 to 13:10):

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second-before --block headline --out chapters/ch07/expected/validation-ltr_second-before.json
chapters/ch07/expected/validation-ltr_second-before.json

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage-again --block headline --out chapters/ch07/expected/validation-first_stage-again.json
chapters/ch07/expected/validation-first_stage-again.json

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_first --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_first --block headline --out chapters/ch07/expected/validation-ltr_second_first.json > chapters/ch07/expected/validation-ltr_second_first.block.md
chapters/ch07/expected/validation-ltr_second_first.json, chapters/ch07/expected/validation-ltr_second_first.block.md

.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --profile ltr_second --phase second --counts 0 400 1000 2000 5000 --reference-count 400 --out chapters/ch07/expected/validation-rerank-ltr_second-past400.json
chapters/ch07/expected/validation-rerank-ltr_second-past400.json

.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --profile ltr_second --phase second --from chapters/ch07/expected/validation-rerank-ltr_second-past400.json --block rerank-sweep > chapters/ch07/expected/validation-rerank-ltr_second-past400.block.md
chapters/ch07/expected/validation-rerank-ltr_second-past400.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second-after --block headline --out chapters/ch07/expected/validation-ltr_second-after.json
chapters/ch07/expected/validation-ltr_second-after.json

.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_first.json > chapters/ch07/expected/compare-validation-first-vs-ltr_second.block.md
chapters/ch07/expected/compare-validation-first-vs-ltr_second.block.md

.venv/bin/python shared/tools/compare.py --block candidates chapters/ch07/expected/validation-ltr_second-before.json > chapters/ch07/expected/candidates-validation.block.md
chapters/ch07/expected/candidates-validation.block.md

.venv/bin/python shared/tools/compare.py --block latency-tail chapters/ch07/expected/validation-first_stage-again.json chapters/ch07/expected/validation-ltr_second-before.json chapters/ch07/expected/validation-ltr_second_first.json chapters/ch07/expected/validation-ltr_second-after.json > chapters/ch07/expected/latency-tail-validation.block.md
chapters/ch07/expected/latency-tail-validation.block.md
```

| row | wall |
|---|---|
| `validation-ltr_second-before` | 4m 45s |
| `validation-first_stage-again` | 5m 33s |
| `validation-ltr_second_first` | 6m 27s |
| `validation-rerank-ltr_second-past400` | 29m 14s |
| `validation-ltr_second-after` | 4m 32s |
| every block | 1 s or less each |

`ltr_second-before` and `ltr_second-after` equal `validation-ltr_second.json`
per query (ndcg@10 and recall@100, all 735), as does the sweep's 400 row.

The depth grid, offline (no container; 25.5 s):

```
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --depth-grid --out chapters/ch07/expected/train-second-depth-grid.json
chapters/ch07/expected/train-second-depth-grid.json

.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-second-depth-grid.json --block depth-grid > chapters/ch07/expected/train-second-depth-grid.block.md
chapters/ch07/expected/train-second-depth-grid.block.md
```

The funnel measured again (2026-12-02, 08:04 to 21:42). The funnel's reports
had been taken on a container whose catalogue was fed twice; the `phased`
family and the profiles carried from chapter 5 read BM25 with the averages
the engine computes from the index, which follow the feed, so on a container
fed once — the reader's path — about one query in twenty ranks differently.
Every Core command above that writes one of those reports, both splits, was
run again verbatim on this container, in this file's order, and every
comparison and block made from them rendered again by its own command: 22
reports, 10 comparisons, 32 blocks. The second-phase count sweep was run
once with its counts extended past four hundred (the Core command now names
`--counts 0 5 25 50 100 200 400 1000 2000 5000 --reference-count 100`; the
seven earlier counts and the reference are the tool's defaults). Not run
again: `semantic` (it reads no BM25), the depth-100 rows and the second
phase alone (both taken on containers fed once), the feature logs, the memory
readings and the worked queries (already taken on this container).

| row | wall |
|---|---|
| `validation-weight-sim` | 20m 13s |
| `validation-rerank-colbert` (0 to 5,000) | 1h 04m 07s |
| `{validation,test}-hybrid_linear` | 1m 20s / 1m 55s |
| `{validation,test}-hybrid_rrf` | 1m 20s / 1m 55s |
| `{validation,test}-bm25_tuned` | 39 s / 54 s |
| `{validation,test}-first_stage` | 5m 34s / 7m 57s |
| `validation-weight-sim-fine` | 16m 58s |
| `validation-rerank-cross` | 1h 22m 27s |
| `{validation,test}-phased` | 46m 06s / 1h 05m 50s |
| `{validation,test}-phased_title` | 15m 44s / 22m 18s |
| `validation-funnel-budget` | 57m 45s |
| `{validation,test}-wider-net` | 9m 37s / 13m 26s |
| `validation-rerank-colbert-replace` | 37m 49s |
| `validation-weight-cross` | 2h 23m 00s |
| `validation-rerank-cross-extended` | 3h 20m 33s |
| every comparison and block | 1 s or less each |

No verdict changed side and no table changed its order of rows. Printed
means moved by a thousandth at most (`hybrid_rrf` validation ndcg@10 0.466 →
0.467, `bm25_tuned` test 0.443 → 0.442; recall@100 0.691 → 0.690 on
validation and 0.705 → 0.706 on test for every row that reads BM25), brackets
by a thousandth at an edge, the wider-net counts by up to 19 (validation
keyword-only in the top ten: `phased` 74 → 60, `hybrid_linear` 46 → 31,
`hybrid_rrf` 41 → 32), and every latency row, as a re-run does.

`semantic` measured again (2026-12-03, 01:16 to 01:19), on the same container,
so every funnel row comes from a container fed once: the two Core `semantic`
commands, both splits, run again verbatim, then the six comparisons that read
them (`compare-{validation,test}-{evaluations,latency,vs-first-stage}`) by
their own commands. `{validation,test}-semantic` took 1m 17s / 1m 42s, each
comparison 2 s or less. No verdict changed side and no row moved in any
table; the two reports' printed figures are unchanged, validation recall@100
against the first stage reads -0.010 [-0.021, +0.001] (was -0.011 [-0.022,
+0.001]), and the latency rows moved as a re-run does (p50 / p95 23.6 / 30.1 →
23.9 / 30.2 ms validation, 24.9 / 31.6 → 23.5 / 29.2 ms test).
