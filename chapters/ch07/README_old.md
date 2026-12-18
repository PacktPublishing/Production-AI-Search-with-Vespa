# Chapter 7 — Adding neural rerankers

Every number below names the file it came from. If you cannot find a number's source in `expected/`, it should not be here — say so instead of trusting it.

This chapter puts two neural rerankers on top of the first stage — a cross-encoder in the global phase and a late-interaction model in the second phase — combines them into one funnel, and then hands their scores to a learned model. It puts these questions to the data, in this order: *The cross-encoder alone in the global phase*; *MaxSim in the second phase: replace or carry, and how many*; *What the token storage costs: binarization and the pair of readings*; *The funnel: blending, and the budget stage by stage*; *The retrain: the scores handed to the model*; *The shape, chosen in the engine*; *Whether the engine scores the file you trained*; *What each placement costs in latency and memory*; and *The same file behind an external service*.

*Reader-facing from here to the line; author-facing after it.*

## The scenario

You left chapter 6 with two ways of ranking the same request. The first stage — chapter 5's bounded `lexical / (1 + lexical) + vector`, scored on everything the union of a keyword arm and a vector arm retrieves — puts its four hundred best candidates in order. On top of it, chapter 6 trained a small model of gradient-boosted trees on a log of fifty text features the engine computes for every judged product, and served it as a learned second phase, `ltr_text`. On this catalogue it did not beat the first stage by a margin either split could see (`chapters/ch06/README.md`, *The learned second phase against the first phase alone*). <!-- C10 --> The fifty features were the engine's own readings of the same title and the same vector the first stage already scores.

This chapter adds two models that read the text in ways nothing earlier does. A cross-encoder reads the query and a product's title and bullets together and scores the pair; a late-interaction model compares every word of the query with every word of the title. Both cost far more than the first stage, and in opposite ways: one pays for every candidate it reads, the other mostly once per query. So the first questions are where each belongs — the second phase, which runs over the first stage's survivors on the content node, or the global phase, which runs once over what is left — how many candidates each gets, what each buys, and what it costs to store what they read.

A shopper still types `running shoes` into the same search box. The question this chapter then puts to the data is the one chapter 6 left open: hand the two rerankers' scores to the same kind of learned model, beside the fifty text features, and does the win come out? And once a trained file, not a formula, decides the order, how do you check that the engine is scoring the file you trained, and what does each place you could run it cost?

## What this chapter shows

- *The cross-encoder alone in the global phase* — A cross-encoder over the first stage alone is expensive per document and still climbing at every count measured, so its count is a latency budget; what it is given to read decides whether it adds anything at all. <!-- C1 --> <!-- C2 -->
  - *Where the cross-encoder's cost falls, and how many candidates it gets* — The cross-encoder is cheap to start and expensive per document, and its curve is still climbing everywhere this chapter measured it — ten candidates is not a point where quality plateaus, it is the best row of a core grid (0, 5, 10); twenty-five candidates, measured too, costs more and gains more, and is reported under Notes rather than chosen. <!-- C1 -->
  - *What the cross-encoder is given to read* — What the expensive model is given to read matters as much as how many candidates it gets — the same cross-encoder, reading only the title the cheap phase already read, adds nothing over the second phase alone on either split; reading the title and the bullets together, it adds to the second phase — real on validation, inside the noise on test — and beats the title-only reading on both splits. <!-- C2 -->
- *MaxSim in the second phase: replace or carry, and how many* — Late interaction helps only when its score is added to the first phase's at a hand-picked scale, and then its count is read off a knee, at a cost that falls on the query rather than on each document. <!-- C3 --> <!-- C4 --> <!-- C5 -->
  - *A second phase that replaces the first-phase score, or adds to it* — A second-stage reranker only helps when its own score is added to the score the stage before it already computed — the same reranker, scoring the same candidates, never beats reranking nothing, and loses outright from a hundred candidates up, when its expression throws the earlier score away instead. <!-- C3 --> <!-- C4 -->
  - *How many candidates the second phase reranks* — The late-interaction reranker's curve flattens into a plateau, so its count is chosen from where quality stops moving. <!-- C5 -->
  - *Where late interaction's cost falls* — Going from 0 to 400 reranked documents in the second-phase count sweep adds only about 6 ms to p50 (115.0 → 120.9 ms) — the per-document cost of late interaction is close to free once the request's per-query cost is already paid. <!-- C5 -->
- *What the token storage costs: binarization and the pair of readings* — Storing every title token in sixteen bytes, and the cross-encoder's two token fields beside it, is what the rerankers cost before a single query runs: about 342 MB of settled memory over chapter 6's index, and a feed that runs three models instead of one. <!-- C6 -->
- *The funnel: blending, and the budget stage by stage* — Blended over the second phase, the cross-encoder adds a further real gain, and the whole funnel's gain over the first stage is real on both splits, split about evenly between the two phases while nearly all of its latency is spent in the global phase; at these counts the second phase reorders twenty-five and the global phase ten of the hundred the first stage already found, so recall@100 does not move. <!-- C7 --> <!-- C8 --> <!-- C9 -->
  - *Blending the cross-encoder's score with the second-phase order* — Blending the cross-encoder's judgement with the score the second phase already carried beats the second-phase order alone, real; against the cross-encoder's logit alone over the same ten it is indistinguishable. <!-- C7 -->
  - *The funnel's budget, stage by stage* — On validation, the second phase buys a real gain for essentially no added latency, and the global phase buys a further real gain for nearly all of the latency the funnel adds, at only ten reranked documents. <!-- C8 -->
  - *Every profile on both splits, test reported once* — Test, read once at the values validation chose, keeps the funnel's gain over the first stage real, at half its validation size. <!-- C8 -->
  - *Who moved into the top ten* — The funnel's gain over chapter 5's fusion goes with a change in which **kind** of relevant product reaches the top ten: the deeper union widened the hundred but on its own barely moved the top ten, and at the chosen counts the rerankers do not change who is in the hundred — the products only vector search found still mostly stay outside the top ten after reranking, and what moves up is products only keyword search found. <!-- C9 -->
  - *Three scores on three scales, one worked query* — `lexical` runs 11.3–12.3 across this worked query, `vector` 0.80–0.82, `max_sim` 119–129 — three signals on three completely different scales, sitting side by side in the same `match-features` block, none of them the number `phased`'s own `relevance` column ranks by (a normalised blend, 0.00–0.89 here). <!-- C9 -->
- *The retrain: the scores handed to the model* — Handed the rerankers' scores, the learned model that could not beat the first stage on text features alone beats it — on validation in the second phase, on both splits once the cross-encoder's score is in; the global model leans hardest on the newest signal, the cross-encoder's logit, while the second-phase model still leans on `vector` first, with `max_sim` third. <!-- C10 --> <!-- C11 -->
  - *A learned second phase against the hand-written first phase* — A model trained on the rank-feature log beats the hand-written first phase in the task that log describes — ranking only the products a person judged — on both splits, and beats it in the harder task of ranking everything the engine actually retrieves only on the validation split it was chosen on. <!-- C10 -->
  - *A fully learned funnel against the hand-tuned one* — Placed as a fully learned funnel — the same model as a second phase, plus a second, learned model reading the cross-encoder's own score as a global phase — the result comes out essentially level with the hand-tuned funnel `phased`, a small edge too narrow for either split to call real, while clearing the plain first phase by a real margin on both. <!-- C10 -->
- *The shape, chosen in the engine* — The shape is chosen where the task is run — in the engine — and a small tree's scores tie, so the order inside a tie is not the model's. <!-- C12 --> <!-- C13 -->
  - *Inside the trained model: its shape* — Why the offline grid and the engine pick different shapes is itself a finding: the log holds a judgement for about twenty products a query, and every candidate outside that set counts as not relevant the moment a model ranks the whole retrieved set, so the shape that fits the judged distribution most closely is not the shape that orders the rest of the four hundred best. <!-- C12 -->
  - *The second global shape, and the tie-break* — The offline grid picks 3 × 100, and in the engine it and the runner-up, 3 × 200, cannot be told apart, so the rule for a tie — keep the smaller — lands on the same shape, `ltr_global`. <!-- C12 -->
  - *What a small tree does to ties* — Where two scores print the same, the order between them is not the model's choice — it is not guaranteed, whatever order the engine returns them in. <!-- C13 -->
- *Whether the engine scores the file you trained* — The engine scores exactly the file that was trained: the native files to the last digit, the ONNX exports within about a millionth; both files give the same ndcg@10 on every query of both splits, and the same recall@100 on the second-phase pair (the ten-hit global rows do not report it). <!-- C14 -->
  - *The second-phase file, native and as ONNX* — The engine and the native file give the same score on every one of the 14,926 validation pairs; the ONNX profile and `onnxruntime` differ by less than a millionth. <!-- C14 -->
  - *The global-phase file, native and as ONNX* — Every global-phase profile checked here scores what its trained file scores to within a millionth, native or ONNX. <!-- C14 -->
- *What each placement costs in latency and memory* — Inside the engine every second-phase model is slower than the plain first stage by up to twenty milliseconds (Vespa-reported p50 28–37 ms against 19 ms); end to end it is level with it (105.3–117.6 ms against 115.9 ms). Every global-phase model costs close to what `phased` already costs, because the same cross-encoder still runs for the candidates it reranks. The index, with the model files deployed beside it, settles at 1,274 MB. <!-- C15 --> <!-- C17 -->
- *The same file behind an external service* — The same model, scored the same way, costs about six to seven extra milliseconds per query as an external round trip over scoring in place — shipping the features out and scoring them is two to three of those, the fetch's own overhead the rest. <!-- C16 -->

## Before you start

Both entrances need what chapter 6 already listed:

- A container runtime that speaks the Docker Engine API — Docker Engine, Docker Desktop, Rancher Desktop or Podman — with **4 CPUs and 10 GB** given to its VM (`docs/pins.md`) — the reference condition every cost figure below is measured under, on Rancher Desktop.
- The Vespa CLI, pinned at **8.562.17** (`docs/pins.md`), against the server image `vespaengine/vespa:8.751.13` — the image this chapter's numbers were taken on; the state block below prints the image it ran on, and a newer image runs the same commands and may give other numbers.
- Python **3.11.13**, available to build the venv `bootstrap.sh` creates.
- Network access to Hugging Face — needed the first time this chapter's own model is fetched: the late-interaction model `colbert-ir/colbertv2.0` at commit `c1e84128e85ef755c096a95bdb06b47793b13acf`, and the cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` at commit `233902d25c440f23af6f7d6e94d2946bac0bee0a` (`docs/pins.md`) — the retrieval embedder, `BAAI/bge-small-en-v1.5`, is already cached from an earlier chapter.
- The repository, checked out.

This chapter's own entrance-specific requirement: **coming from chapter 6**, a container already running chapter 6's package, 101,341 documents, and `title_embedding` populated (`chapters/ch06/README.md`'s exit state). **Starting here**, nothing beyond the list above; `./bootstrap.sh ch07 --fresh` builds everything from nothing, container included.

The quality measures this chapter reports (ndcg@10, recall@10 and @100, mrr), ESCI's relevance grades, the bracket and the warm p50 / p95 latency readings are explained in chapter 3; embeddings in chapter 4; `match-features`, `rerank-count` and the union request in chapter 5; the second phase, the rank-feature log, `lambdarank`, a model's shape, and retrieval and rerank mode in chapter 6.

One retrieval embedder still does the retrieving: `BAAI/bge-small-en-v1.5`, pinned by commit, with its query prefix living in one place (`evaluate.QUERY_PREFIX`). The late-interaction model and the cross-encoder this chapter adds never retrieve anything — they are pinned add-on components that only rerank candidates the retrieval embedder and the keyword index already found.

The retrain's tools need six Python packages — `lightgbm`, `onnxmltools`, `onnx`, `onnxruntime`, `scikit-learn` and `skl2onnx` — pinned in `docs/pins.md` (headline versions: lightgbm 4.7.0, onnxmltools 1.16.0, onnx 1.22.0, onnxruntime 1.30.0) and installed by `./bootstrap.sh ch07` on both entrances as the `ml` requirements group, the group chapter 6's training already needed. The deployed application itself needs none of them — only the model files these tools produce, which `lightgbm(...)` and `onnx(...)` read directly.

The retrain also needs a rank-feature log: three CSVs under `builds/<build>/features/`, one row per judged (query, product) pair, fifty-six columns wide (four identifying columns — query, product, label, and whether the union retrieved the pair — plus fifty-two rank features — the `features` profile here is chapter 6's fifty text features grown by `max_sim` and `cross_logit`), written by `chapters/ch06/features_log.py` and gitignored rather than committed — only the JSON report of each run (row counts, the exact column list, a sha256 of the CSV) is. The run sheet in *Notes*, below, writes all three before training anything.

The application package, `app/`, is chapter 6's, with four of its profiles left out and this chapter's additions: three indexing-time fields (`colbert`, `title_tokens`, `text_tokens`) and the three components that fill or read them — a late-interaction embedder and the cross-encoder's tokenizer in `services.xml`, the cross-encoder model declared once in the schema; the funnel's profiles (`phased`, `phased_title`, `phased_replace`); the `features` logging profile, grown to fifty-two features and carrying chapter 6's four pinned average field lengths, so the log it writes is the same on every feed (`chapters/ch06/README.md`, *What the engine can compute for a candidate, and the log that records it*, tells why) — the learned profiles inherit that pin through `features`, while the `phased` family and the funnel's other profiles read the engine's own averages (the learned rows were taken on one container, the two baselines' rows on another, whose averages are not recorded — *Reading these measurements*); the learned profiles and their nine model files; and `ltr_text`, chapter 6's learned model carried unchanged for the contrast row under *The retrain: the scores handed to the model*. Chapter 6's `first_stage` profile and its three comparison shapes (`ltr_text_3x50`, `ltr_text_3x200`, `ltr_text_grid`, with their model files) are not in this package: the contrast row serves `ltr_text` only, and this chapter's baseline is `phased` at both rerank counts 0. Each part is explained in the section that first needs it.

### Coming from chapter 6

```
./bootstrap.sh ch07
```

Against the container chapter 6 left running — 101,341 documents, `title_embedding` populated, no `colbert`, `title_tokens` or `text_tokens` yet — this fetches the pinned cross-encoder model into `chapters/ch07/app/models/` if it is not already cached and verified by its sha256, deploys this chapter's application package, and then feeds the whole corpus once. The three new fields are filled at indexing time, each computed from a document's own title and bullets as the document is written, so a deploy alone leaves them empty on every document already in the index and the bootstrap feeds the catalogue again to fill them; the deploy says as much, with a warning that the three fields "may be populated by reindexing". `colbert` is a mapped tensor with no HNSW index, so it cannot answer the nearest-neighbour check chapter 4 introduced for `title_embedding`; this chapter's bootstrap instead sends one query under the `phased` profile, reranking a single document, and checks whether its `max_sim` match-feature comes back non-zero — zero means no document carries the field yet, and a feed is needed. On this container the feed took 1,847.6 s at 55 docs/s (`review/bootstrap-continue.txt`). <!-- C6 --> The deploy also warns about the `context` document summary reading a non-attribute field from disk; that warning is harmless.

### Starting here

```
./bootstrap.sh ch07 --fresh
```

From nothing — no venv, no container — this builds the venv (all three requirements groups, including `ml`), brings up a fresh container, fetches and verifies the pinned models, deploys this chapter's package, and feeds the whole corpus once, computing every indexing-time field (the retrieval vector, the late-interaction tensor, and the cross-encoder's two token fields) as each document is written. On a new container, with the venv and the corpus build already on disk, the feed took 1,894.7 s at 53 docs/s (`review/bootstrap-fresh.txt`). <!-- C6 -->

The first time this runs on a machine with no corpus build and no cached models on disk, `./bootstrap.sh ch07 --fresh` first streams and scans the dataset from Hugging Face and then downloads the pinned cross-encoder for real, verifying the download against its sha256 before deploying — the schema declares this model by `file:`, so the file has to exist on disk before `vespa deploy` can succeed, unlike the retrieval embedder, which Vespa fetches by `url:` itself.

Both entrances end in the same state:

```
== at the start of ch07
   build      builds/esci-us-hard-book-s42-kdd-v4
   image      vespaengine/vespa:8.751.13
   documents  101341
   embedders  embedder=BAAI/bge-small-en-v1.5@5c38ec7c colbert=colbert-ir/colbertv2.0@c1e84128
```

- `expected/feed.json` — the feed report; every bootstrap run that feeds writes its own report to this same path, replacing the shipped one.
- `review/bootstrap-{continue,fresh}.txt` — the two entrances' transcripts, which the feed times above cite.

## The cross-encoder alone in the global phase

*A cross-encoder over the first stage alone is expensive per document and still climbing at every count measured, so its count is a latency budget; what it is given to read decides whether it adds anything at all.* <!-- C1 --> <!-- C2 -->

The first stage gives every candidate one cheap score. This section and the next put a more expensive model on top of it, one at a time, before *The funnel: blending, and the budget stage by stage* combines the two.

**Two ways to be expensive, and why each gets its own phase.** A request that retrieves four hundred candidates and wants to show ten of them has to pay for judgement somewhere. One kind of model — a late-interaction reranker — is expensive once per query and then almost free per candidate: it has to turn the query itself into a richer representation before it can score anything, and that one-time cost is paid whether it then reranks five candidates or four hundred. The other kind — a cross-encoder — is the opposite: cheap to start a query with, and then it pays a real, roughly constant cost for every single candidate it is asked to read.

Vespa gives each of these its own place to run. A **second-phase** reranker runs once per content node, on the survivors of the first phase, before the node's own results are merged with any other node's; a **global-phase** reranker runs once, after the merge, over the survivors of whatever the second phase kept. A late-interaction reranker fits the second phase because each extra candidate costs it almost nothing and the token vectors it reads are stored on the content node; a cross-encoder belongs in the global phase, where the request already knows exactly how many candidates survived everything before it and can budget accordingly. On a single content node — the shape every measurement in this chapter is taken against — "after merging" changes nothing observable, but the two knobs still exist and still mean different things: `ranking.rerankCount` overrides the second phase's own count, `ranking.globalPhase.rerankCount` overrides the global phase's.

**The two knobs, and the silent-wrong-knob trap.** Sending the wrong one is not an error. The query still returns 200, the ranking still runs, and the sweep quietly varies whatever the wrong knob reaches — on `phased`, which has both phases, the other reranker's count — while the count it meant to vary stays at the profile's own default: a plausible curve about the wrong reranker. Nothing in the response says which knob, if either, actually reached the phase it was meant for. This chapter's own sweep tool refuses to guess: it maps a profile to the one knob that phase reads, pins the other phase's knob to zero, and prints which knob it used in every block below, so a sweep of the wrong phase is visible rather than mistaken for the right one.

**On brackets.** Every bracket below is worked out exactly as chapter 3 explains it (`chapters/ch03/README.md`): resampling the measured queries 2,000 times to see how much a difference could move by chance, keeping the middle 95% of those resampled differences. When that range stays on one side of zero the difference is **real**; when it straddles zero, this evaluation set cannot rule out that the true difference is nothing, and it is called **inside the noise**.

Every sweep, comparison and funnel row below is measured at candidate depth 400 — the vector arm's `totalTargetHits: 400`, and 400 hits returned — at least the largest rerank count any sweep uses, printed in every sweep block's caption; the counts under *Who moved into the top ten* are taken at chapter 5's depth, 100, and the worked query returns 10, its vector arm sent as `totalTargetHits: 10`, which Vespa raises to 100. The floor most differences below are taken against is **the first stage alone**: `phased` at both rerank counts 0, which is chapter 5's own bounded first phase (`lexical / (1 + lexical) + vector`), unchanged. "First phase" (the Vespa term for that ranking expression) and "first stage" (the funnel term, and the label `first_stage` on every report) name the same thing in this chapter.

**Choosing a count or a weight: the smallest value that a validation set cannot tell apart from the best.** Every knob this chapter tunes — `w_sim`, the cross-encoder's blend weight `w_cross` (shown with the global phase), the second-phase count, the global-phase count — is chosen the same way, on validation only and on the first grid it was swept over: among the values that beat reranking nothing by a real margin, take the smallest one whose bracket against the best row crosses zero (a count sweep's block brackets every row against a named reference count, which ties the best row; read that column); a finer grid afterwards only checks that the winner sits on a plateau and does not re-open the choice. That is not "the value that scored highest" — it is the cheapest value indistinguishable from whatever did score highest, so a stage is paid for only while its own gain is still large enough for this evaluation set to see; for a weight, the smallest value is the one that departs least from the stage before it. Test is run once, at whatever validation chose, and decides nothing.

### Where the cross-encoder's cost falls, and how many candidates it gets

*The cross-encoder is cheap to start and expensive per document, and its curve is still climbing everywhere this chapter measured it — ten candidates is not a point where quality plateaus, it is the best row of a core grid (0, 5, 10); twenty-five candidates, measured too, costs more and gains more, and is reported under Notes rather than chosen.* <!-- C1 -->

**A cross-encoder reads the query and the document together, which is what makes it expensive and what makes it able to add something a stored vector cannot.** Semantic search and late interaction both precompute a representation of the document ahead of query time and only combine it with the query afterward. A cross-encoder does the opposite: it takes the query's tokens and the document's tokens *together*, as one input, and produces a single score for the pair — which means nothing about it can be reduced to a vector stored once per document, only the tokenisation of the document's own text can be precomputed. `tokenInputIds`, `tokenTypeIds` and `tokenAttentionMask` assemble that combined input from the query's tokens (`query(qt_cross)`) and a field holding the document's tokens (`title_tokens`, 96 tokens, or `text_tokens`, 256 tokens — read through an input window of 96 or 320 tokens shared with the query's own 32 and the separators: the 320-token window fits them all, the 96-token one cuts a long title short), and `onnx(cross).logits{d0:0,d1:0}` reads the model's one output number back out — its raw relevance score for the pair, the *logit*: any real number, larger meaning more relevant.

**`phased` (`schemas/product/phased.profile`), inheriting `hybrid_rrf`, this chapter's headline funnel, in full:**

```
rank-profile phased inherits hybrid_rrf {
    inputs {
        query(q) tensor<float>(x[384])
        query(qt) tensor<float>(querytoken{}, v[128])
        query(qt_cross) tensor<float>(d0[32])
        query(w_sim) double: 0.002
        query(w_cross) double: 0.7
    }

    function max_sim() {
        expression {
            sum(
                reduce(
                    sum(
                        query(qt) * unpack_bits(attribute(colbert)), v
                    ),
                    max, token
                ),
                querytoken
            )
        }
    }

    function input_ids() {
        expression: tokenInputIds(320, query(qt_cross), attribute(text_tokens))
    }
    function token_type_ids() {
        expression: tokenTypeIds(320, query(qt_cross), attribute(text_tokens))
    }
    function attention_mask() {
        expression: tokenAttentionMask(320, query(qt_cross), attribute(text_tokens))
    }

    function cross_logit() {
        expression: onnx(cross).logits{d0:0,d1:0}
    }

    match-features {
        lexical
        vector
        max_sim
    }

    second-phase {
        rerank-count: 25
        expression: firstPhase + query(w_sim) * max_sim
    }

    global-phase {
        rerank-count: 10
        expression {
            query(w_cross) * normalize_linear(cross_logit) +
            (1 - query(w_cross)) * normalize_linear(secondPhase)
        }
    }
}
```

The `max_sim` function, `w_sim` and the `second-phase` block are the late-interaction reranker's, explained under *A second phase that replaces the first-phase score, or adds to it*; this section reads only the token functions, `cross_logit` and `global-phase`. The three token functions feed the model, `cross_logit()` reads its one output number back, and `global-phase` blends that logit with the second phase's score. `secondPhase` is Vespa's own name for whatever the `second-phase` block computed for this candidate — inside `global-phase` it means "whatever the line above just computed", which is how the global phase's blend reaches back to the second phase's score, which already carries the first phase's, without repeating its expression. `rerank-count: 10` is the validation-chosen count <!-- C1 --> and `query(w_cross) double: 0.7` the validation-chosen weight <!-- C7 -->, chosen by the sweep in this section and the one under *Blending the cross-encoder's score with the second-phase order*.

**One shared model declaration, not one per profile:**

```
onnx-model cross {
    file: models/cross_encoder.onnx
    input input_ids: input_ids
    input attention_mask: attention_mask
    input token_type_ids: token_type_ids
    output logits: logits
}
```

Declared once at schema level, referenced by every rank profile that scores with it (`phased`, `phased_title` through inheritance, `phased_replace`, `features`, and every profile that inherits `features`). Vespa allows one `onnx-model` of a given name per schema, and every profile that scores with this model refers to this one declaration by name. The `input_ids` / `token_type_ids` / `attention_mask` functions still live per profile, unchanged, because each profile still decides for itself which field — `title_tokens` or `text_tokens`, through a 96- or 320-token input window — it hands the model to read.

```
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --counts 0 5 10 --reference-count 10 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-rerank-cross.json
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --from chapters/ch07/expected/funnel/validation-rerank-cross.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-cross.block.md
```

`--phase global` pins the second-phase knob to zero while the global-phase count varies — this measures the cross-encoder with no second phase underneath it, the curve *How many candidates the second phase reranks* later sets beside its own late-interaction curve.

The `w_cross` value this sweep passes, 0.7, is the blend weight chosen under *Blending the cross-encoder's score with the second-phase order*; with the second phase pinned to zero it blends the cross-encoder's score with the first stage's.

- `expected/funnel/validation-rerank-cross.json`, `.block.md` — the global-phase count sweep, core grid.

```
_Profile `phased`, phase `global` (`ranking.globalPhase.rerankCount`), candidate depth 400, other phase (`ranking.rerankCount`) pinned at 0, reference count 10_

| rerank count | ndcg@10 | ndcg@10 vs floor (0) | ndcg@10 vs reference (10) | recall@10 | recall@100 | mrr | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.482 | — | -0.014 [-0.019, -0.007], real | 0.332 | 0.691 | 0.778 | 112.7 ms | 122.7 ms | 132.4 ms |
| 5 | 0.489 | +0.007 [+0.002, +0.012], real | -0.007 [-0.009, -0.004], real | 0.332 | 0.691 | 0.798 | 515.8 ms | 527.0 ms | 532.9 ms |
| 10 | 0.495 | +0.014 [+0.007, +0.019], real | — | 0.332 | 0.691 | 0.804 | 942.4 ms | 953.7 ms | 967.3 ms |
```

(`expected/funnel/validation-rerank-cross.block.md`, this chapter's core grid — a cross-encoder over the bounded first stage alone, with no second phase underneath.) Five documents buy a real gain at a p50 over half a second; ten buy a further real gain at 1.8× that. Roughly 81–85 ms of that climb, per additional document, is the cross-encoder's own cost — thousands of times more expensive per candidate than late interaction (about 0.015 ms per document: 6 ms over 400 documents, under *Where late interaction's cost falls*), and paid on every candidate reranked, not once per query. <!-- C1 --> **Chosen global-phase (cross-encoder) count = 10** — the best row of the core grid (0, 5, 10), a grid kept that small so a full three-pass validation sweep stays affordable in wall time. <!-- C1 --> Twenty-five was measured too, in a separate sweep that took 3h 11m 47s here: a further +0.016 [+0.009, +0.023] over ten, real, at 2,224.7 ms p50 (*Reproducing the extended sweeps*, `expected/funnel/validation-rerank-cross-extended.block.md`). <!-- C1 -->

### What the cross-encoder is given to read

*What the expensive model is given to read matters as much as how many candidates it gets — the same cross-encoder, reading only the title the cheap phase already read, adds nothing over the second phase alone on either split; reading the title and the bullets together, it adds to the second phase — real on validation, inside the noise on test — and beats the title-only reading on both splits.* <!-- C2 -->

**What the model is given to read decides what it can add, and this is one of the two conditions a reranker has to meet on this data — the other is under *A second phase that replaces the first-phase score, or adds to it*.** Against the bounded first stage alone, the funnel whose cross-encoder reads only the title — text the bounded first phase has already scored with BM25 (plus a title-completeness bonus and a brand match) — clears it on validation and not on test <!-- C2 -->. The funnel whose cross-encoder reads the title together with the bullets, text no earlier stage scores (the keyword arm can match a query word in them, but no earlier phase ranks by them), clears it on both splits, and beats the title-only funnel on both splits too <!-- C2 -->. Both funnels also carry a second reranker under the cross-encoder — a late-interaction score, MaxSim, over twenty-five candidates in the second phase, which *MaxSim in the second phase: replace or carry, and how many* explains and chooses; it is held fixed here, so those gains over the first stage are the whole funnel's, and "the second phase alone" below means `phased` with the cross-encoder switched off. Against the second phase alone, the title-reading cross-encoder adds nothing on either split (−0.001 [−0.005, +0.003] validation, −0.002 [−0.006, +0.002] test, inside the noise); the title-and-bullets reading adds a real gain on validation (+0.009 [+0.004, +0.013]) and +0.004 [−0.000, +0.008] on test — inside the noise, the interval's lower edge at zero <!-- C2 -->. On this data, with rerankers that read a short product title, a model that cannot see anything beyond what the cheap phase already scored has little left to contribute; a corpus with longer documents, or a reranker reading a passage the first phase never indexed at all, could make even a title-only pass worth its cost.

**`phased_title` (`schemas/product/phased_title.profile`), inheriting `phased`, this chapter's control for what the reranker reads:**

```
rank-profile phased_title inherits phased {
    function input_ids() {
        expression: tokenInputIds(96, query(qt_cross), attribute(title_tokens))
    }
    function token_type_ids() {
        expression: tokenTypeIds(96, query(qt_cross), attribute(title_tokens))
    }
    function attention_mask() {
        expression: tokenAttentionMask(96, query(qt_cross), attribute(title_tokens))
    }
}
```

Every phase, weight and count is inherited unchanged from `phased`; only the three token functions are overridden, back to a 96-token window over `title_tokens` instead of a 320-token window over `text_tokens`. This is the whole point of building it: the only thing that can move between `phased_title` and `phased` is what the cross-encoder is given to read, which is what isolates this section's claim from every other setting this chapter chose <!-- C2 -->.

**`phased` and `phased_title`, both splits, at the chosen defaults — the schema already carries the chosen weights and counts, so no knob is passed:**

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/validation-phased.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/test-phased.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased_title --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased_title --block headline --out chapters/ch07/expected/funnel/validation-phased_title.json > chapters/ch07/expected/funnel/validation-phased_title.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased_title --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased_title --block headline --out chapters/ch07/expected/funnel/test-phased_title.json > chapters/ch07/expected/funnel/test-phased_title.block.md
```

Only the two reranker-input tensors are supplied; `ranking.rerankCount`, `ranking.globalPhase.rerankCount`, `query(w_sim)` and `query(w_cross)` all come from the profile's own deployed defaults, which are the values the sweeps in the sections around this one chose.

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/funnel/compare-validation-vs-first-stage.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_title --out chapters/ch07/expected/funnel/compare-validation-phased-vs-title.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-phased-vs-title.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/funnel/compare-test-vs-first-stage.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_title --out chapters/ch07/expected/funnel/compare-test-phased-vs-title.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-phased-vs-title.block.md
```

The `phased-vs-title` blocks pass `compare.py` only the two reports they compare; it prints whatever it is given.

- `expected/funnel/compare-{validation,test}-vs-first-stage.json`, `.block.md` — every other profile against the bounded first stage alone.
- `expected/funnel/compare-{validation,test}-phased-vs-title.json`, `.block.md` — `phased` against `phased_title`, isolating what the cross-encoder is given to read.

```
phased          ndcg@10 +0.021 [+0.013, +0.028], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
phased_title    ndcg@10 +0.011 [+0.004, +0.019], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
hybrid_linear   ndcg@10 +0.001 [-0.002, +0.004], inside the noise   recall@100 +0.000 [+0.000, +0.000], inside the noise
hybrid_rrf      ndcg@10 -0.015 [-0.022, -0.009], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
semantic        ndcg@10 -0.028 [-0.037, -0.019], real   recall@100 -0.011 [-0.022, +0.000], inside the noise
bm25_tuned      ndcg@10 -0.044 [-0.056, -0.032], real   recall@100 -0.061 [-0.071, -0.052], real
```

(`expected/funnel/compare-validation-vs-first-stage.block.md`, every profile against the bounded first stage alone.)

```
phased          ndcg@10 +0.010 [+0.004, +0.016], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
phased_title    ndcg@10 +0.004 [-0.002, +0.010], inside the noise   recall@100 +0.000 [+0.000, +0.000], inside the noise
hybrid_linear   ndcg@10 -0.001 [-0.005, +0.002], inside the noise   recall@100 +0.000 [+0.000, +0.000], inside the noise
hybrid_rrf      ndcg@10 -0.019 [-0.024, -0.013], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
semantic        ndcg@10 -0.033 [-0.042, -0.025], real   recall@100 -0.022 [-0.033, -0.012], real
bm25_tuned      ndcg@10 -0.047 [-0.057, -0.037], real   recall@100 -0.057 [-0.064, -0.049], real
```

(`expected/funnel/compare-test-vs-first-stage.block.md`.) With the cross-encoder reading only the title — through a 96-token window shared with the query, the same text the bounded first phase already scores with BM25 — the funnel's gain over the first stage is real but small on validation and not measurable on test. <!-- C2 --> With the cross-encoder reading the title with the bullets together (`phased`'s 320-token window over `text_tokens`), the funnel's gain is real on both splits, and larger on both. <!-- C2 --> These are the whole funnel's gains — the second phase's MaxSim and the cross-encoder together; what the cross-encoder adds on its own is read against the second phase alone, next.

**The second phase alone: the reference the cross-encoder's own increment is read against.** Both funnels are the second phase's MaxSim over twenty-five candidates with the cross-encoder on top over ten. Running `phased` with `ranking.globalPhase.rerankCount=0` — the global-phase count, which the sweep under *How many candidates the second phase reranks* pinned at 0 while it moved the second phase's count — leaves MaxSim over twenty-five candidates and nothing after it: the second phase alone. On validation it reads 0.494, the figure that sweep reads at twenty-five; on test, 0.495:

| measurement | value |
|---|---|
| ndcg@10 | **0.494** |
| recall@10 | 0.337 |
| recall@100 | 0.690 |
| mrr | 0.786 |

(`expected/funnel/validation-phased-maxsim-only.block.md`, the second phase alone on validation.)

| measurement | value |
|---|---|
| ndcg@10 | **0.495** |
| recall@10 | 0.352 |
| recall@100 | 0.706 |
| mrr | 0.798 |

(`expected/funnel/test-phased-maxsim-only.block.md`, the same on test.) Written by the chapter's `phased` command with one parameter added, and compared against `phased_title` and `phased`:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --param ranking.globalPhase.rerankCount=0 --label phased_maxsim_only --block headline --out chapters/ch07/expected/funnel/validation-phased-maxsim-only.json > chapters/ch07/expected/funnel/validation-phased-maxsim-only.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --param ranking.globalPhase.rerankCount=0 --label phased_maxsim_only --block headline --out chapters/ch07/expected/funnel/test-phased-maxsim-only.json > chapters/ch07/expected/funnel/test-phased-maxsim-only.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_maxsim_only --out chapters/ch07/expected/funnel/compare-validation-vs-maxsim-only.json chapters/ch07/expected/funnel/validation-phased-maxsim-only.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-vs-maxsim-only.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_maxsim_only --out chapters/ch07/expected/funnel/compare-test-vs-maxsim-only.json chapters/ch07/expected/funnel/test-phased-maxsim-only.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-vs-maxsim-only.block.md
```

- `expected/funnel/{validation,test}-phased-maxsim-only.json`, `.block.md` — the second phase alone, both splits.
- `expected/funnel/compare-{validation,test}-vs-maxsim-only.json`, `.block.md` — `phased_title` and `phased` against the second phase alone.

```
phased         ndcg@10 +0.009 [+0.004, +0.013], real   recall@100 +0.000 [-0.000, +0.000], inside the noise
phased_title   ndcg@10 -0.001 [-0.005, +0.003], inside the noise   recall@100 +0.000 [-0.000, +0.000], inside the noise
```

(`expected/funnel/compare-validation-vs-maxsim-only.block.md`, both funnels against the second phase alone, validation.)

```
phased         ndcg@10 +0.004 [-0.000, +0.008], inside the noise   recall@100 -0.000 [-0.000, +0.000], inside the noise
phased_title   ndcg@10 -0.002 [-0.006, +0.002], inside the noise   recall@100 -0.000 [-0.000, +0.000], inside the noise
```

(`expected/funnel/compare-test-vs-maxsim-only.block.md`, the same on test.) Reading only the title, the cross-encoder adds nothing to the second phase on either split: the title-only funnel's gain over the first stage is the second phase's own. <!-- C2 --> Reading the title with the bullets, it adds a real gain on validation; on test the gain, +0.004 [−0.000, +0.008], is inside the noise by this chapter's rule — the interval's lower edge sits at zero. <!-- C2 --> Comparing the two funnels directly, not each against the first stage or the second phase alone:

```
phased   ndcg@10 +0.009 [+0.006, +0.013], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
```

validation, and

```
phased   ndcg@10 +0.006 [+0.003, +0.009], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
```

test (`expected/funnel/compare-{validation,test}-phased-vs-title.block.md`) — reading the bullets earns a further real win over reading the title alone, on both splits, even on test where the title-only funnel did not clear the bounded first stage. <!-- C2 --> The extra text costs latency too: `phased_title` (a 96-token window, 10 reranked documents) runs 323.9–324.4 ms p50, `phased` (a 320-token window, the same 10 documents) 947.9–949.8 ms (`expected/funnel/compare-{validation,test}-latency.block.md`) — reading more is not free, it is worth its cost only because it is text the cheap phase never scored. <!-- C2 -->

## MaxSim in the second phase: replace or carry, and how many

*Late interaction helps only when its score is added to the first phase's at a hand-picked scale, and then its count is read off a knee, at a cost that falls on the query rather than on each document.* <!-- C3 --> <!-- C4 --> <!-- C5 -->

The cross-encoder above paid for every candidate it read. The second kind of reranker pays mostly once per query, which is what lets it run in the second phase, over many more of the first phase's survivors than the cross-encoder can afford.

### A second phase that replaces the first-phase score, or adds to it

*A second-stage reranker only helps when its own score is added to the score the stage before it already computed — the same reranker, scoring the same candidates, never beats reranking nothing, and loses outright from a hundred candidates up, when its expression throws the earlier score away instead.* <!-- C3 --> <!-- C4 -->

A more expensive model that reranks only the candidates the cheap first phase kept still has to decide what to do with the score that phase already computed: throw it away and score with its own judgement alone, or add its judgement to what was already there.

**Late interaction: comparing every token, not one vector.** Chapter 4's semantic search compares one vector for the whole query against one vector for the whole title — fast, but it collapses "running", "shoes" and every other word into a single point before anything is compared. Late interaction keeps a vector *per token* on both sides and compares all of them: for the query "running shoes for men", each query token is compared against every token the title has, and each query token keeps only its best match — "running" might match best against a title's own "Running", "men" against "Men's" — and those best-match scores are added together. That per-token comparison is why this cannot be an index the way `title_embedding` is: there is no single vector to look up ahead of time, only a token-by-token comparison that has to happen once the candidates are known. The document side of that comparison is the `colbert` field, `tensor<int8>(token{}, v[16])` — for every title token, each of the 128 numbers in its vector kept as a single bit (whether it is above zero) and the 128 bits packed into 16 bytes, so a document with a dozen title tokens costs a few hundred bytes rather than a few kilobytes; `unpack_bits` (a built-in Vespa ranking function that expands each packed byte into its eight bits) turns those 16 bytes back into 128 ones and zeros, which the query token's own 128 numbers are multiplied against at query time. On the worked query later in this chapter, a matching title's MaxSim score runs roughly 119–129 <!-- C9 -->, nothing at all like the bounded first phase's own 1-or-so.

**Carrying the score forward, not replacing it — and the two conditions that make a reranker worth adding.** This chapter measured the first of those two shapes, throwing the earlier score away, and it never won: a second phase that scores with MaxSim alone, on top of this chapter's fused first stage, never beats reranking nothing at any candidate count, and at a hundred candidates and beyond it is a real loss <!-- C3 -->. The same expression, changed only to add the MaxSim score to the first phase's own score instead of replacing it, wins from a count of twenty-five upward <!-- C4 -->. Two conditions follow from that, both stated with where they were measured and where they might not hold: **a reranker has to carry the earlier stage's score forward, not replace it** — that is what this data showed, but a corpus whose first stage is weaker, or a reranker strong enough to out-rank that first stage on its own, could make replacement win instead. **A reranker has to read something the cheap phase could not**, which *What the cross-encoder is given to read* takes up.

**Adding two scores that were never built to be compared needs a hand-picked scale, because `normalize_linear` only exists in the global phase.** Chapter 5's global phase could call `normalize_linear` because by the time it runs, every candidate's score for this query is already known, so "best" and "worst" can be worked out across the whole set. The second phase runs candidate by candidate, one document at a time, with no view of the others — there is nothing to normalise against yet. So carrying the score forward here means picking a plain multiplier by hand: `firstPhase + query(w_sim) * max_sim`. Since MaxSim runs roughly 119–129 on that worked query's top ten and the bounded first phase roughly 1–2 on the same products, adding them unscaled would let MaxSim's hundred-point score simply override the first phase — which is what a replace design does under a different name. `query(w_sim)` brings MaxSim down onto the first phase's own scale before the two are added; a validation sweep across 0, 0.002, 0.005, 0.01, 0.02 and 0.05 found only one value that beats reranking nothing, real: 0.002 <!-- C4 -->.

**`phased` (`schemas/product/phased.profile`), inheriting `hybrid_rrf`, this chapter's headline funnel — the cross-encoder's lines are left out here and shown in full under *Where the cross-encoder's cost falls, and how many candidates it gets*:**

```
rank-profile phased inherits hybrid_rrf {
    inputs {
        query(q) tensor<float>(x[384])
        query(qt) tensor<float>(querytoken{}, v[128])
        ...
        query(w_sim) double: 0.002
        ...
    }

    function max_sim() {
        expression {
            sum(
                reduce(
                    sum(
                        query(qt) * unpack_bits(attribute(colbert)), v
                    ),
                    max, token
                ),
                querytoken
            )
        }
    }

    ...

    match-features {
        lexical
        vector
        max_sim
    }

    second-phase {
        rerank-count: 25
        expression: firstPhase + query(w_sim) * max_sim
    }

    ...
}
```

The first phase is not redeclared: `phased` inherits `hybrid_rrf`'s own `lexical / (1 + lexical) + vector`, unchanged from chapter 5, because this chapter's argument is what happens after the first phase, not a replacement for it. Only `hybrid_rrf`'s first phase is kept: its global phase, chapter 5's reciprocal-rank fusion, is replaced by `phased`'s own, which is why the `hybrid_rrf` row in the funnel's tables scores differently from the first stage alone. Inside `max_sim()`, `sum(query(qt) * unpack_bits(attribute(colbert)), v)` is the query-token-against-document-token comparison for every pair at once — `v` is the 128-dimension axis each token vector lives on once unpacked — `reduce(..., max, token)` keeps only each query token's single best-matching document token, and the outer `sum(..., querytoken)` adds every query token's best match into one number: exactly the "each query token keeps its best match" MaxSim described above, written as one tensor expression. `firstPhase` is Vespa's own name for whatever the `first-phase` block computed for this candidate — `firstPhase` inside `second-phase` here means "the bounded sum this candidate already scored". `rerank-count: 25` is the validation-chosen count <!-- C5 --> and `query(w_sim) double: 0.002` the validation-chosen weight <!-- C4 -->, both written here because a validation sweep chose them (below), the same way `hybrid_linear`'s `alpha` carried its own chosen default in chapter 5 — a request can still override either.

**`phased_replace` (`schemas/product/phased_replace.profile`), inheriting `hybrid_rrf`, this chapter's negative example:**

```
rank-profile phased_replace inherits hybrid_rrf {
    ...
    second-phase {
        rerank-count: 100
        expression: max_sim
    }

    global-phase {
        rerank-count: 50
        expression: onnx(cross).logits{d0:0,d1:0}
    }
}
```

Kept beside `phased` on purpose, not deleted once it lost: its second phase scores with MaxSim *alone*, discarding the first phase's score, which is the shape already named above as the one this chapter's data rejects. Its global phase, which no sweep here measures, scores with the cross-encoder's logit alone (`onnx(cross).logits{d0:0,d1:0}`, explained under *Where the cross-encoder's cost falls, and how many candidates it gets*). It reads `title_tokens` (96 tokens), the same field the title-only control `phased_title` reads (shown above) — the negative result is about the score being replaced, not about what text was read.

`phased_replace`'s full curve is this chapter's own measurement, one machine, and its table is under *Reproducing the extended sweeps* in *Notes* (`expected/funnel/validation-rerank-colbert-replace.block.md`). No count beats reranking nothing: the floor (0.482) is the best row on that curve, and every count of a hundred or more is a real loss against it, -0.014 [-0.026, -0.002] at a hundred and two hundred and -0.014 [-0.027, -0.002] at four hundred — a phase that competes with the stage before it instead of building on it. <!-- C3 -->

Both knobs below are chosen by the rule under *The cross-encoder alone in the global phase*: the smallest value validation cannot tell apart from the best.

**Choosing `w_sim` and the second-phase count (validation only):**

```
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.002 0.005 0.01 0.02 0.05 --second 100 --global 0 --passes 1 --out chapters/ch07/expected/funnel/validation-weight-sim.json
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.002 0.005 0.01 0.02 0.05 --from chapters/ch07/expected/funnel/validation-weight-sim.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-sim.block.md
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.001 0.002 0.003 0.005 --second 100 --global 0 --passes 1 --out chapters/ch07/expected/funnel/validation-weight-sim-fine.json
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.001 0.002 0.003 0.005 --from chapters/ch07/expected/funnel/validation-weight-sim-fine.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-sim-fine.block.md
```

`--second 100 --global 0` pins the count each phase reranks with while `w_sim` varies, so the weight sweep measures the weight alone.

- `expected/funnel/validation-weight-sim.json`, `.block.md`, `validation-weight-sim-fine.json`, `.block.md` — the second-phase weight sweep, coarse grid then a plateau close-up.

```
_Profile `phased`, input `query(w_sim)`, second-phase count 100 (`ranking.rerankCount`), global-phase count 0 (`ranking.globalPhase.rerankCount`), candidate depth 400_

| w_sim | ndcg@10 | ndcg@10 vs floor (0.0) | ndcg@10 vs best (0.002) | recall@10 | recall@100 | mrr | p50 |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.482 | — | -0.013 [-0.019, -0.007], real | 0.332 | 0.691 | 0.778 | 113.9 ms |
| 0.002 | 0.494 | +0.013 [+0.007, +0.019], real | — | 0.338 | 0.691 | 0.785 | 115.1 ms |
| 0.005 | 0.488 | +0.007 [-0.002, +0.015], inside the noise | -0.006 [-0.010, -0.001], real | 0.333 | 0.691 | 0.782 | 115.6 ms |
| 0.01 | 0.481 | -0.000 [-0.010, +0.010], inside the noise | -0.013 [-0.019, -0.007], real | 0.328 | 0.691 | 0.775 | 116.3 ms |
| 0.02 | 0.477 | -0.005 [-0.016, +0.006], inside the noise | -0.018 [-0.026, -0.010], real | 0.324 | 0.691 | 0.775 | 116.2 ms |
| 0.05 | 0.472 | -0.010 [-0.021, +0.002], inside the noise | -0.023 [-0.031, -0.014], real | 0.321 | 0.691 | 0.773 | 116.1 ms |
```

(`expected/funnel/validation-weight-sim.block.md`.) The same MaxSim score, added to the first phase instead of replacing it, wins: only `w_sim = 0.002` beats the floor real, +0.013 [+0.007, +0.019], and every larger weight in this grid is worse — none of them beats the floor by a margin this set can see, and 0.005, 0.01, 0.02 and 0.05 are all real losses against 0.002. <!-- C4 --> MaxSim runs roughly 119–129 on a matching candidate (the worked query below), the first phase roughly 1–2 <!-- C4 -->; `w_sim` is not a taste parameter, it is the unit conversion that keeps a hundred-point score from simply overriding a two-point one. <!-- C4 -->

A finer grid around the winner confirms it is a narrow plateau, not a single spike:

```
_Profile `phased`, input `query(w_sim)`, second-phase count 100 (`ranking.rerankCount`), global-phase count 0 (`ranking.globalPhase.rerankCount`), candidate depth 400_

| w_sim | ndcg@10 | ndcg@10 vs floor (0.0) | ndcg@10 vs best (0.002) | recall@10 | recall@100 | mrr | p50 |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.482 | — | -0.013 [-0.019, -0.007], real | 0.332 | 0.691 | 0.778 | 115.9 ms |
| 0.001 | 0.491 | +0.010 [+0.005, +0.015], real | -0.003 [-0.006, +0.001], inside the noise | 0.337 | 0.691 | 0.783 | 114.7 ms |
| 0.002 | 0.494 | +0.013 [+0.007, +0.019], real | — | 0.338 | 0.691 | 0.785 | 118.5 ms |
| 0.003 | 0.491 | +0.010 [+0.003, +0.017], real | -0.003 [-0.005, -0.000], real | 0.336 | 0.691 | 0.782 | 115.5 ms |
| 0.005 | 0.488 | +0.007 [-0.002, +0.015], inside the noise | -0.006 [-0.010, -0.001], real | 0.333 | 0.691 | 0.782 | 114.2 ms |
```

(`expected/funnel/validation-weight-sim-fine.block.md`.) 0.001 through 0.003 all beat the floor real and 0.001 cannot be told apart from 0.002, though 0.003 is already a small real loss against it. <!-- C4 --> **Chosen `w_sim = 0.002`.**

### How many candidates the second phase reranks

*The late-interaction reranker's curve flattens into a plateau, so its count is chosen from where quality stops moving.* <!-- C5 -->

**Candidate depth has to be at least the largest rerank count, or a sweep silently measures nothing past its own retrieval limit.** A rerank count of two hundred means nothing if only a hundred candidates were ever retrieved — the profile reranks the hundred it has and every count above a hundred prints an identical row, not because the reranker plateaued but because there was nothing left to add. Every sweep in this chapter asks the vector arm for four hundred candidates (`totalTargetHits: 400`) and returns four hundred hits, and every sweep block prints that depth beside its numbers, so a count sweep that silently ran out of candidates would be visible rather than mistaken for a genuine plateau.

```
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --param 'input.query(w_sim)=0.002' --out chapters/ch07/expected/funnel/validation-rerank-colbert.json
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --from chapters/ch07/expected/funnel/validation-rerank-colbert.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-colbert.block.md
```

`--phase second` on `rerank_sweep.py` pins the global-phase count to zero while the second-phase count varies at the chosen `w_sim`. The weight lands on 0.002 first (from the coarse grid), the count on 25 (the smallest count indistinguishable from the plateau at that weight).

- `expected/funnel/validation-rerank-colbert.json`, `.block.md`, `validation-rerank-colbert-replace.json`, `.block.md` — the second-phase count sweep, carried-forward design and the replace design.

```
_Profile `phased`, phase `second` (`ranking.rerankCount`), candidate depth 400, other phase (`ranking.globalPhase.rerankCount`) pinned at 0, reference count 100_

| rerank count | ndcg@10 | ndcg@10 vs floor (0) | ndcg@10 vs reference (100) | recall@10 | recall@100 | mrr | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.482 | — | -0.013 [-0.019, -0.007], real | 0.332 | 0.691 | 0.778 | 115.0 ms | 125.3 ms | 132.6 ms |
| 5 | 0.485 | +0.003 [-0.000, +0.007], inside the noise | -0.009 [-0.014, -0.005], real | 0.332 | 0.691 | 0.786 | 115.5 ms | 127.0 ms | 137.1 ms |
| 25 | 0.494 | +0.012 [+0.006, +0.018], real | -0.000 [-0.001, +0.001], inside the noise | 0.338 | 0.691 | 0.785 | 115.0 ms | 125.5 ms | 132.8 ms |
| 50 | 0.494 | +0.013 [+0.007, +0.019], real | +0.000 [-0.000, +0.000], inside the noise | 0.338 | 0.691 | 0.785 | 115.1 ms | 125.5 ms | 134.7 ms |
| 100 | 0.494 | +0.013 [+0.007, +0.019], real | — | 0.338 | 0.691 | 0.785 | 115.7 ms | 126.5 ms | 134.6 ms |
| 200 | 0.494 | +0.012 [+0.006, +0.019], real | -0.000 [-0.000, +0.000], inside the noise | 0.338 | 0.695 | 0.785 | 117.2 ms | 127.9 ms | 136.1 ms |
| 400 | 0.494 | +0.012 [+0.007, +0.019], real | -0.000 [-0.000, +0.000], inside the noise | 0.338 | 0.696 | 0.785 | 120.9 ms | 135.6 ms | 140.9 ms |
```

(`expected/funnel/validation-rerank-colbert.block.md`.) At the chosen weight, every count from twenty-five onward is a real gain over the floor (+0.012 [+0.006, +0.018] at twenty-five; the block's rows above for the rest), and every one of them is indistinguishable from a hundred (the block's reference count, tied best with 50) — this is a knee, not a peak: quality rises sharply to twenty-five and then stays flat all the way to four hundred, rather than rising to a best count and declining past it. <!-- C5 --> **Chosen second-phase count = 25** — the cheapest point on the plateau. <!-- C5 -->

**Two curves, two reasons to stop.** Both curves answer the same question — how many candidates to rerank — and they answer it differently because the two rerankers are expensive in different places: late interaction's curve has a knee, quality climbing to twenty-five candidates and then going flat all the way to four hundred <!-- C5 -->; the cross-encoder's is still climbing at ten, the last count of its core grid. <!-- C1 --> Late interaction's count is read off a quality curve that has stopped moving; the cross-encoder's curve has not stopped, so its count has to come from a cost the application accepts — each further document costs roughly 81–85 ms here; this chapter's ten is the best row of its core grid (0, 5, 10). <!-- C1 -->

### Where late interaction's cost falls

*Going from 0 to 400 reranked documents in the second-phase count sweep adds only about 6 ms to p50 (115.0 → 120.9 ms) — the per-document cost of late interaction is close to free once the request's per-query cost is already paid.* <!-- C5 -->

The count sweep in the previous section printed a p50 beside every count; this section reads those numbers, and the latency table of every profile, for where late interaction's cost actually falls.

```
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/funnel/compare-validation-latency.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-latency.block.md
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/funnel/compare-test-latency.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-latency.block.md
```

- `expected/funnel/compare-{validation,test}-latency.json`, `.block.md` — p50/p95 for all seven profiles, per split.

The two bottom rows are the full funnel with and without the bullets, which *What the cross-encoder is given to read* compares; this section reads the `first_stage` row against `hybrid_linear`.

```
| run | p50 | p95 |
|---|---|---|
| bm25_tuned | 15.3 ms | 21.1 ms |
| semantic | 23.6 ms | 30.1 ms |
| hybrid_rrf | 27.6 ms | 35.6 ms |
| hybrid_linear | 28.4 ms | 36.2 ms |
| first_stage | 114.5 ms | 125.0 ms |
| phased_title | 323.9 ms | 337.4 ms |
| phased | 947.9 ms | 969.0 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.
```

(`expected/funnel/compare-validation-latency.block.md`, Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop), median of 3 warm passes, client-measured, 735 queries — your own machine gives a different number. Every row here returns 400 hits; at chapter 5's 100 the same `hybrid_linear` request reads 14.65 ms on this container (`expected/funnel/validation-hybrid_linear-depth100.json`), where chapter 5 printed 14.6 ms; the first-stage row reads 112.7–115.0 ms in the funnel's count-sweep and latency blocks and 113.9 and 115.9 ms in the two single-pass `w_sim` sweeps, and the retrain measures it again at 115.9 ms (*What each placement costs in latency and memory*).) The bounded first stage alone already costs 114.5 ms, against 28.4 ms for `hybrid_linear` on the same request. The difference is what every `phased`-family request carries at rerank count 0: the late-interaction model encoding the query; `max_sim` computed as a match-feature on each of the 400 returned hits; the cross-encoder's query tokenisation; and the larger response those hits carry, since the global phase's inputs ride along with every hit. Vespa's own search time puts only 4 ms of the gap inside the engine (`latency_ms_vespa_reported` p50 18 against 14 ms in `expected/funnel/validation-first_stage.json` and `expected/funnel/validation-hybrid_linear.json`); the rest is paid before and after it. This chapter ships no measurement that times the parts apart. <!-- C5 --> Going from 0 to 400 reranked documents in the count sweep above adds only about 6 ms to p50 (115.0 → 120.9 ms) — the per-document cost of late interaction is close to free once the request's per-query cost is already paid. <!-- C5 -->

Test agrees to within 2 ms at p50 and 5 ms at p95 on every row:

```
| run | p50 | p95 |
|---|---|---|
| bm25_tuned | 15.1 ms | 21.1 ms |
| semantic | 24.9 ms | 31.6 ms |
| hybrid_rrf | 27.7 ms | 35.6 ms |
| hybrid_linear | 28.3 ms | 36.3 ms |
| first_stage | 114.4 ms | 125.0 ms |
| phased_title | 324.4 ms | 338.0 ms |
| phased | 949.8 ms | 973.9 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.
```

(`expected/funnel/compare-test-latency.block.md`, 1,050 queries.)

## What the token storage costs: binarization and the pair of readings

*Storing every title token in sixteen bytes, and the cross-encoder's two token fields beside it, is what the rerankers cost before a single query runs: about 342 MB of settled memory over chapter 6's index, and a feed that runs three models instead of one.* <!-- C6 -->

Both rerankers read something stored ahead of time on every document: late interaction a vector for each title token, the cross-encoder the document's own tokens. Storing them costs memory on the content node and time at feed, before a single query runs — this section reads both.

Chapter 5's `product.sd` is not rewritten, only added to: three new fields, all filled at feed time, and one shared model declaration, shown where the cross-encoder is explained.

**Three new fields (`schemas/product.sd`):**

```
field colbert type tensor<int8>(token{}, v[16]) {
    indexing: input title | embed colbert | attribute
}

field title_tokens type tensor<float>(d0[96]) {
    indexing: input title | embed tokenizer | attribute
}

field text_tokens type tensor<float>(d0[256]) {
    indexing: (input title || "") . " . " . (input bullets | join " ") | embed tokenizer | attribute
}
```

`colbert` is the late-interaction field explained above: 16 bytes of packed bits per title token, `embed colbert` doing the per-token embedding the way `embed embedder` does the whole-title embedding for `title_embedding`. The names after `embed` are components declared in `services.xml` beside the retrieval embedder: `colbert` is a `colbert-embedder` running the pinned late-interaction model, and `tokenizer` is a `hugging-face-tokenizer` pinned to the same commit as the cross-encoder, which turns text into that model's own token ids — stored once per document here, so at query time only the query is tokenised. `title_tokens` is the cross-encoder's title-only reading, 96 tokens of budget; `text_tokens` is the same model's title-and-bullets reading, 256 tokens, built by concatenating the title and the bullets (joined with spaces) before tokenising — the field this chapter's own headline profile reads, and `title_tokens` is kept as the control that isolates what reading more text is worth <!-- C2 -->.

**Binarization: one bit per number, sixteen bytes per token.** The late-interaction model turns every title token into 128 numbers. Stored as they come out, as 4-byte floats, that is 512 bytes a token; a dozen-token title would carry about six kilobytes, and every product in the catalogue carries one. `colbert`'s type, `tensor<int8>(token{}, v[16])`, keeps one bit of each number instead — whether it is above zero — and packs the 128 bits into 16 bytes, a thirty-second of the float size: the dozen-token title costs 192 bytes. What is lost is each number's size; what survives is its sign, and MaxSim compares a query token's own 128 full-precision numbers against those signs (`unpack_bits` in the expression above), so a document token that points the same way as the query token still scores high. The choice fits this data because the late-interaction score only reorders twenty-five candidates the first stage already found (*How many candidates the second phase reranks*) and is added to the first phase's score at a small weight, while the field is held in memory for all 101,341 products — at that scale the bytes per token are what count; this chapter does not measure a `colbert` field stored as floats against the binarized one. The two token fields are not binarized: they hold token ids, whole numbers the cross-encoder needs exactly, 96 and 256 of them a document.

**Memory, on the idle, freshly-fed container, before anything else runs:**

```
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch07/expected/memory.json
.venv/bin/python shared/tools/memory.py --from chapters/ch07/expected/memory.json > chapters/ch07/expected/memory.block.md
```

Two readings ten minutes apart, agreeing within 1%, before any query runs against the container. Only a container built by `./bootstrap.sh ch07 --fresh` reproduces the reading below; a container continued from chapter 6 has had its index fed twice, once by each chapter's bootstrap.

- `expected/memory.json` / `.block.md` — settled memory reading.

```
| what | memory | how |
|---|---|---|
| the vectors, by hand | 156 MB | 101,341 x 384 x 4 bytes |
| the index, measured | 1,274 MB | settled: two readings ten minutes apart agreed |
| everything else | 1,118 MB | 7.2x the vectors |
```

(`expected/memory.block.md`, settled reading on an idle container that was bootstrapped, fed once and never redeployed.) The hand figure counts the retrieval vectors only; the three fields this chapter adds are inside 'everything else'. The schema's other 384-number field, `title_embedding_precomputed` (chapter 4's vectors computed outside Vespa and fed as a partial update), adds nothing to either figure: no feed on this chapter's path carries it, so it was empty on every document of this container when the reading was taken. The reading above is this chapter's own, on a fresh container: Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop), settled (two readings ten minutes apart agreed). <!-- C6 -->

Chapter 6's index — chapter 5's schema and the same 101,341 documents, with none of the three fields — read the same way, with the same command and the same settle rule on a fresh container, on the same machine:

```
| what | memory | how |
|---|---|---|
| the vectors, by hand | 156 MB | 101,341 x 384 x 4 bytes |
| the index, measured | 932 MB | settled: two readings ten minutes apart agreed |
| everything else | 776 MB | 5.0x the vectors |
```

(`chapters/ch06/expected/memory.block.md`, chapter 6's settled reading, under *What the second phase costs* in `chapters/ch06/README.md`.) The index with the three indexing-time fields settles at 1,274 MB and the same index without them at 932 MB: the three fields' storage is about 342 MB, 2.2 times the 156 MB the retrieval vectors take by hand. <!-- C6 --> Writing them costs at feed time as well: the feed with the three models runs 1,894.7 s on a fresh container, against chapter 6's 513 s with the retrieval embedder alone (`expected/feed.json`, `chapters/ch06/expected/feed.json`). <!-- C6 --> Both memory readings and both feeds are this book's own, Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop), one run each — yours will read differently.

## The funnel: blending, and the budget stage by stage

*Blended over the second phase, the cross-encoder adds a further real gain, and the whole funnel's gain over the first stage is real on both splits, split about evenly between the two phases while nearly all of its latency is spent in the global phase; at these counts the second phase reorders twenty-five and the global phase ten of the hundred the first stage already found, so recall@100 does not move.* <!-- C7 --> <!-- C8 --> <!-- C9 -->

The two rerankers were each measured alone above. This section puts them in one profile, `phased` — late interaction over twenty-five candidates in the second phase, the cross-encoder over ten in the global phase — and charges each stage for what it adds.

### Blending the cross-encoder's score with the second-phase order

*Blending the cross-encoder's judgement with the score the second phase already carried beats the second-phase order alone, real; against the cross-encoder's logit alone over the same ten it is indistinguishable.* <!-- C7 -->

The second phase had to scale MaxSim by hand, with `w_sim`, because it scores one candidate at a time and cannot see the whole candidate set (*A second phase that replaces the first-phase score, or adds to it*). The global phase can: it normalises the cross-encoder's logit and the second phase's carried-forward score with `normalize_linear` and blends the two with one weight, `query(w_cross)` — the cross-encoder's share of the blend, from 0 (the second-phase order alone) to 1 (the logit alone) — chosen, like `w_sim`, from a validation sweep.

**Choosing `w_cross` (validation only):**

```
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_cross --values 0 0.3 0.5 0.7 1.0 --second 25 --global 10 --passes 1 --param 'input.query(w_sim)=0.002' --out chapters/ch07/expected/funnel/validation-weight-cross.json
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_cross --values 0 0.3 0.5 0.7 1.0 --from chapters/ch07/expected/funnel/validation-weight-cross.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-cross.block.md
```

The weight sweep ran at a global-phase count of ten and the count sweep in *Where the cross-encoder's cost falls, and how many candidates it gets* ran at `w_cross = 0.7`: the weight was chosen first, at ten, the top of the core count grid, and the count sweep, run at that weight, found ten the best row of its grid. This sweep took 2h 19m 17s here — Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop), one pass.

- `expected/funnel/validation-weight-cross.json`, `.block.md` — the global-phase blend-weight sweep.

```
_Profile `phased`, input `query(w_cross)`, second-phase count 25 (`ranking.rerankCount`), global-phase count 10 (`ranking.globalPhase.rerankCount`), candidate depth 400_

| w_cross | ndcg@10 | ndcg@10 vs floor (0.0) | ndcg@10 vs best (0.7) | recall@10 | recall@100 | mrr | p50 |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.494 | — | -0.009 [-0.013, -0.004], real | 0.338 | 0.691 | 0.785 | 945.6 ms |
| 0.3 | 0.498 | +0.004 [+0.001, +0.006], real | -0.005 [-0.008, -0.001], real | 0.338 | 0.691 | 0.789 | 944.6 ms |
| 0.5 | 0.499 | +0.005 [+0.002, +0.009], real | -0.003 [-0.006, -0.001], real | 0.338 | 0.691 | 0.793 | 946.1 ms |
| 0.7 | 0.502 | +0.009 [+0.004, +0.013], real | — | 0.338 | 0.691 | 0.800 | 945.8 ms |
| 1.0 | 0.500 | +0.006 [+0.001, +0.013], real | -0.002 [-0.005, +0.001], inside the noise | 0.338 | 0.691 | 0.798 | 947.0 ms |
```

(`expected/funnel/validation-weight-cross.block.md`.) `w_cross = 0.0` is the second-phase order alone, carried into the global phase untouched; every non-zero weight beats it, real, and 0.7 is the best row — real against 0.0, 0.3 and 0.5, indistinguishable only from 1.0 (the cross-encoder's logit alone over the ten). <!-- C7 --> p50 is flat across the whole grid, 944.6–947.0 ms: once ten documents are being read by the cross-encoder, the blend weight itself costs nothing further. <!-- C7 --> **Chosen `w_cross = 0.7`.**

### The funnel's budget, stage by stage

*On validation, the second phase buys a real gain for essentially no added latency, and the global phase buys a further real gain for nearly all of the latency the funnel adds, at only ten reranked documents.* <!-- C8 -->

The sweeps above chose each knob one at a time; this section runs the funnel at all four chosen values and charges each stage for what it adds over the stage before.

**The funnel's per-phase budget and who moved:**

```
.venv/bin/python chapters/ch07/funnel_budget.py --split validation --second 25 --global 10 --hits 400 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-funnel-budget.json
.venv/bin/python chapters/ch07/funnel_budget.py --split validation --from chapters/ch07/expected/funnel/validation-funnel-budget.json --block funnel-budget > chapters/ch07/expected/funnel/validation-funnel-budget.block.md
```

`funnel_budget.py` measures three fixed configurations — the first stage alone, plus the second phase, plus the global phase, each at the chosen counts and weights — and brackets each one against the stage immediately before it, not against the floor.

- `expected/funnel/validation-funnel-budget.json`, `.block.md` — the per-phase cost table at the chosen counts and weights.

```
_Candidate depth 400, second-phase count 25 (`ranking.rerankCount`), global-phase count 10 (`ranking.globalPhase.rerankCount`)_

| stage | ndcg@10 | ndcg@10 vs previous | recall@100 | p50 | p95 | Δp50 vs previous |
|---|---|---|---|---|---|---|
| first stage alone | 0.482 | — | 0.691 | 114.1 ms | 124.7 ms | — |
| + second phase | 0.494 | +0.012 [+0.006, +0.018], real | 0.691 | 114.2 ms | 125.0 ms | +0.1 ms |
| + global phase | 0.502 | +0.009 [+0.004, +0.013], real | 0.691 | 947.6 ms | 969.0 ms | +833.3 ms |
```

(`expected/funnel/validation-funnel-budget.block.md`, at the chosen counts and weights, each row bracketed against the stage immediately before it.) recall@100 is 0.691 at every stage: at counts of 25 and 10 both rerankers reorder candidates already inside the hundred, so only its order changes (the late-interaction count sweep's 200 and 400 rows show recall@100 moving, to 0.695 and 0.696, once a reranker reaches past it). <!-- C8 --> The first-stage row already carries the cost every `phased`-family request pays at count 0 — about 86 ms over the 28.4 ms `hybrid_linear` request, whose parts *Where late interaction's cost falls* lists. <!-- C5 --> The second phase buys a real gain for essentially no added latency; the global phase buys a further real gain for nearly all of the latency the funnel adds, at only ten reranked documents. <!-- C8 --> This is the chapter's opening question in one table: the cheap function decides who the hundred are — at these counts nothing after it can change that — and the rerankers improve who the ten are, the two ways of buying a better ten costing in opposite currencies.

### Every profile on both splits, test reported once

*Test, read once at the values validation chose, keeps the funnel's gain over the first stage real, at half its validation size.* <!-- C8 -->

Validation chose every weight and count above; this section sets every profile side by side on both splits at those values, test once.

**Reference rows and the bounded first stage, both splits:**

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 400 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/validation-hybrid_linear.json > chapters/ch07/expected/funnel/validation-hybrid_linear.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 400 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/test-hybrid_linear.json > chapters/ch07/expected/funnel/test-hybrid_linear.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_rrf --hits 400 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/validation-hybrid_rrf.json > chapters/ch07/expected/funnel/validation-hybrid_rrf.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_rrf --hits 400 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/test-hybrid_rrf.json > chapters/ch07/expected/funnel/test-hybrid_rrf.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever semantic --ranking semantic --hits 400 --label semantic --block headline --out chapters/ch07/expected/funnel/validation-semantic.json > chapters/ch07/expected/funnel/validation-semantic.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever semantic --ranking semantic --hits 400 --label semantic --block headline --out chapters/ch07/expected/funnel/test-semantic.json > chapters/ch07/expected/funnel/test-semantic.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever lexical --ranking bm25_tuned --hits 400 --label bm25_tuned --block headline --out chapters/ch07/expected/funnel/validation-bm25_tuned.json > chapters/ch07/expected/funnel/validation-bm25_tuned.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever lexical --ranking bm25_tuned --hits 400 --label bm25_tuned --block headline --out chapters/ch07/expected/funnel/test-bm25_tuned.json > chapters/ch07/expected/funnel/test-bm25_tuned.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/funnel/validation-first_stage.json > chapters/ch07/expected/funnel/validation-first_stage.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/funnel/test-first_stage.json > chapters/ch07/expected/funnel/test-first_stage.block.md
```

`--reranker-input qt=colbert --reranker-input qt_cross=tokenizer` populates the two tensors `phased`'s functions read (`input.query(qt)=embed(colbert, "<the query text>")` and the same for `qt_cross`); passed even at rerank count 0, so the first-stage row sends exactly the request every `phased` row sends and differs from them only in the two counts. `hybrid_linear`, `hybrid_rrf`, `semantic` and `bm25_tuned` are re-evaluated on this chapter's own container rather than copied from chapter 5's report, at depth 400 — the depth of every sweep and profile row in this chapter except the wider-net counts, printed in every sweep block above, so a difference between these rows is never a difference in how many candidates were even considered. Writes eight reference reports and the bounded first stage's own two reports, every profile's report carrying `build`, `deployed_embedders` and `host`.

- `expected/funnel/{validation,test}-{bm25_tuned,semantic,hybrid_rrf,hybrid_linear,first_stage}.json`, `.block.md` — ndcg@10, recall@10, recall@100, mrr and latency, both splits, five profiles including the bounded first stage alone (`phased` at both rerank counts 0).

**Comparison blocks, both splits:**

```
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/funnel/compare-validation-evaluations.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-evaluations.block.md
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/funnel/compare-test-evaluations.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-evaluations.block.md
```

- `expected/funnel/compare-{validation,test}-evaluations.json`, `.block.md` — the seven-profile quality table, per split, reading these five profiles' reports and the `phased` / `phased_title` reports *What the cross-encoder is given to read* wrote.

```
| run | ndcg@10 | recall@10 | recall@100 | mrr |
|---|---|---|---|---|
| bm25_tuned | 0.437 | 0.297 | 0.629 | 0.745 |
| semantic | 0.454 | 0.310 | 0.680 | 0.751 |
| hybrid_rrf | 0.466 | 0.322 | 0.691 | 0.759 |
| hybrid_linear | 0.483 | 0.333 | 0.691 | 0.778 |
| first_stage | 0.482 | 0.332 | 0.691 | 0.778 |
| phased_title | 0.493 | 0.338 | 0.691 | 0.789 |
| phased | 0.502 | 0.338 | 0.691 | 0.800 |
```

(`expected/funnel/compare-validation-evaluations.block.md`.)

```
| run | ndcg@10 | recall@10 | recall@100 | mrr |
|---|---|---|---|---|
| bm25_tuned | 0.443 | 0.312 | 0.649 | 0.754 |
| semantic | 0.456 | 0.320 | 0.683 | 0.752 |
| hybrid_rrf | 0.470 | 0.335 | 0.705 | 0.781 |
| hybrid_linear | 0.488 | 0.345 | 0.705 | 0.787 |
| first_stage | 0.489 | 0.347 | 0.705 | 0.790 |
| phased_title | 0.493 | 0.352 | 0.705 | 0.791 |
| phased | 0.499 | 0.352 | 0.705 | 0.799 |
```

(`expected/funnel/compare-test-evaluations.block.md`.) `phased` beats the first stage alone on test, +0.010 [+0.004, +0.016], against +0.021 [+0.013, +0.028] on validation — real both times, half the size on test (both brackets from `expected/funnel/compare-{validation,test}-vs-first-stage.block.md`, under *What the cross-encoder is given to read*). <!-- C8 --> Test decided none of the weights or counts above; it is reported once, at whatever validation chose.

### Who moved into the top ten

*The funnel's gain over chapter 5's fusion goes with a change in which **kind** of relevant product reaches the top ten: the deeper union widened the hundred but on its own barely moved the top ten, and at the chosen counts the rerankers do not change who is in the hundred — the products only vector search found still mostly stay outside the top ten after reranking, and what moves up is products only keyword search found.* <!-- C9 -->

Chapter 5 left one question open — whether reranking is the step that carries the vector arm's wider net into the top ten — and this section puts it to the funnel.

```
.venv/bin/python chapters/ch07/wider_net.py --split validation --profiles phased hybrid_linear hybrid_rrf semantic --alpha 0.3 --out chapters/ch07/expected/funnel/validation-wider-net.json
.venv/bin/python chapters/ch07/wider_net.py --from chapters/ch07/expected/funnel/validation-wider-net.json --block wider-net > chapters/ch07/expected/funnel/validation-wider-net.block.md
.venv/bin/python chapters/ch07/wider_net.py --split test --profiles phased hybrid_linear hybrid_rrf semantic --alpha 0.3 --out chapters/ch07/expected/funnel/test-wider-net.json
.venv/bin/python chapters/ch07/wider_net.py --from chapters/ch07/expected/funnel/test-wider-net.json --block wider-net > chapters/ch07/expected/funnel/test-wider-net.block.md
```

`wider_net.py` recomputes, against this live container, which relevant products only the vector arm or only the keyword arm reaches at depth 100, then ranks each profile at that same depth — chapter 5's, the tool's default — and counts how many of each set land in each profile's own top 10 / top 100.

- `expected/funnel/{validation,test}-wider-net.json`, `.block.md` — how many vector-only and keyword-only relevant products each profile places in its own top 10 / top 100.

```
vector-only relevant products      1,623
keyword-only relevant products       908

| profile | vector-only in top 10 | vector-only in top 100 | keyword-only in top 10 | keyword-only in top 100 |
|---|---|---|---|---|
| phased | 76 | 627 | 74 | 751 |
| hybrid_linear | 105 | 627 | 46 | 751 |
| hybrid_rrf | 36 | 627 | 41 | 751 |
| semantic | 314 | 1,608 | 10 | 42 |
```

(`expected/funnel/validation-wider-net.block.md`; the vector-only set comes from the vector arm's own hundred, while the `semantic` row ranks the union request, so its hundred holds 1,608 of those 1,623 products, not all of them.)

```
vector-only relevant products      2,158
keyword-only relevant products     1,303

| profile | vector-only in top 10 | vector-only in top 100 | keyword-only in top 10 | keyword-only in top 100 |
|---|---|---|---|---|
| phased | 75 | 799 | 138 | 1,098 |
| hybrid_linear | 112 | 799 | 80 | 1,098 |
| hybrid_rrf | 25 | 799 | 79 | 1,098 |
| semantic | 419 | 2,133 | 32 | 60 |
```

(`expected/funnel/test-wider-net.block.md`. Chapter 5's own run of its version of this tool (`chapters/ch05/wider_net.py`) printed 1,617 / 917 and 2,158 / 1,291 for the two sets and 55 / 74 for `hybrid_linear`'s keyword-only top ten (`chapters/ch05/expected/{validation,test}-wider-net.json`); the sets and the small cells move by up to a dozen units between chapter 5's run and this one, the fused top ten itself on one validation query in 735 — `hybrid_linear`'s per-query ndcg@10 at depth 100 in `chapters/ch05/expected/validation-hybrid_linear.json` against `expected/funnel/validation-hybrid_linear-depth100.json`.) <!-- C22 --> The top-100 sets are identical for the three fused profiles here on each split — at these counts reranking reorders the hundred rather than changing who is in it, the same fact the funnel-budget table's recall@100 column already showed. <!-- C9 --> Against `hybrid_linear`, `phased` places *fewer* vector-only relevant products in its own top ten (76 vs 105 on validation, 75 vs 112 on test) but far more keyword-only ones (74 vs 46, 138 vs 80). <!-- C9 --> One reading, not tested here: the two rerankers — a late-interaction score built from title tokens, a cross-encoder reading title-and-bullets tokens — both read the product's text token by token, and they promote products a keyword search already had reason to like more often than products only a vector search found. Is reranking the step that carries vector search's wider net into the top ten? On this data, **no**: the great majority of vector-only relevant products stay outside the top ten, on both splits, even after this chapter's full funnel runs — what moves up is better judgement on text every candidate already carried, not deeper candidates than the first stage already had. <!-- C9 -->

### Three scores on three scales, one worked query

*`lexical` runs 11.3–12.3 across this worked query, `vector` 0.80–0.82, `max_sim` 119–129 — three signals on three completely different scales, sitting side by side in the same `match-features` block, none of them the number `phased`'s own `relevance` column ranks by (a normalised blend, 0.00–0.89 here).* <!-- C9 -->

`w_sim` was called a unit conversion above; this is the query that shows the units.

**The worked query:**

```
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking phased --hits 10 --block features --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' > chapters/ch07/expected/funnel/features-running-shoes-phased.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking phased_title --hits 10 --block features --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' > chapters/ch07/expected/funnel/features-running-shoes-phased_title.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking phased_replace --hits 10 --block features --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' > chapters/ch07/expected/funnel/features-running-shoes-phased_replace.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking hybrid_linear --hits 10 --param 'input.query(alpha)=0.3' --block features > chapters/ch07/expected/funnel/features-running-shoes-hybrid_linear.block.md
```

The two `--param 'input.query(qt...)=embed(...)'` lines are needed on every `phased`-family query, exactly as the reference-row commands above needed `--reranker-input` — `query.py` and `evaluate.py` populate the same two tensors two different ways, but no `phased`-family profile can score without them. `query.py` and `evaluate.py` both send a 30-second request timeout by default; a bare `curl` at Vespa's own default timeout does not carry enough budget for `phased`'s two rerankers over even a few candidates — see *Notes*.

- `expected/funnel/features-running-shoes-{phased,phased_title,phased_replace,hybrid_linear}.block.md` — one worked query's raw and fused scores under four profiles.

Printed by `query.py --block features` for "running shoes" (an example, not a measurement). Under `hybrid_linear`, chapter 5's own fusion:

```
_Query 'running shoes', rank profile `hybrid_linear`, deployed_embedders: embedder=BAAI/bge-small-en-v1.5@5c38ec7c, colbert=colbert-ir/colbertv2.0@c1e84128_

| rank | relevance | title | lexical | vector |
|---|---|---|---|---|
| 1 | 0.901 | Haforever Men’s Running Shoes, Lightweight Casual Sneakers Workout Spo | 11.921 | 0.819 |
| 2 | 0.757 | Nike Kids' Preschool Flex Runner Running Shoes (Light Thistle/White-Li | 11.521 | 0.815 |
| 3 | 0.740 | Women's Running Shoes Lightweight Athletic Breathable Sport Air Cushio | 11.309 | 0.816 |
| 4 | 0.721 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers Black | 11.632 | 0.812 |
| 5 | 0.680 | Running Shoes for Men Fashion Tennis Shoes Men's Sneakers Slip on Ligh | 11.745 | 0.809 |
| 6 | 0.672 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers White | 11.632 | 0.810 |
| 7 | 0.669 | Nike Women's Running Shoes, Black/White, 5 us | 12.251 | 0.805 |
| 8 | 0.639 | Nike Men's Running Shoes, Green (Electric Green/Black/Vapor Green/Phan | 11.632 | 0.808 |
| 9 | 0.571 | Nike Women's Running Shoes, Black/Gunsmoke/Oil Grey/White, 7.5 Wide | 11.747 | 0.804 |
| 10 | 0.525 | Brooks Womens Glycerin 16 Running Shoe - White/Blue/Pink - B - 7.5 | 11.867 | 0.801 |
```

(`expected/funnel/features-running-shoes-hybrid_linear.block.md`.) `lexical` and `vector` are the only two scores this profile ever sees; `relevance` is `hybrid_linear`'s own normalised blend of them.

Under `phased`, this chapter's headline funnel, a third scale appears:

```
_Query 'running shoes', rank profile `phased`, deployed_embedders: embedder=BAAI/bge-small-en-v1.5@5c38ec7c, colbert=colbert-ir/colbertv2.0@c1e84128_

| rank | relevance | title | lexical | max_sim | vector |
|---|---|---|---|---|---|
| 1 | 0.893 | Women's Running Shoes Lightweight Athletic Breathable Sport Air Cushio | 11.309 | 125.591 | 0.816 |
| 2 | 0.646 | Nike Shox Gravity Men's Running Shoe (10.5 M US, Black/Black - Multi-C | 11.521 | 122.275 | 0.801 |
| 3 | 0.630 | Running Shoes for Men Fashion Tennis Shoes Men's Sneakers Slip on Ligh | 11.745 | 126.227 | 0.809 |
| 4 | 0.469 | Haforever Men’s Running Shoes, Lightweight Casual Sneakers Workout Spo | 11.921 | 128.411 | 0.819 |
| 5 | 0.356 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers Black | 11.632 | 127.624 | 0.812 |
| 6 | 0.352 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers White | 11.632 | 128.961 | 0.810 |
| 7 | 0.277 | Soulsfeng Running Shoes Men Sneakers Fashion Lightweight Breathable Me | 12.240 | 129.473 | 0.797 |
| 8 | 0.225 | Nike Men's Running Shoes, Green (Electric Green/Black/Vapor Green/Phan | 11.632 | 121.257 | 0.808 |
| 9 | 0.214 | Nike Women's Running Shoes, Black/White, 5 us | 12.251 | 125.508 | 0.805 |
| 10 | 0.000 | Nike Women's Running Shoes, Black/Gunsmoke/Oil Grey/White, 7.5 Wide | 11.747 | 118.814 | 0.804 |
```

(`expected/funnel/features-running-shoes-phased.block.md`.) `lexical` runs 11.3–12.3 across this worked query, `vector` 0.80–0.82, `max_sim` 119–129 — three signals on three completely different scales, sitting side by side in the same `match-features` block, none of them the number `phased`'s own `relevance` column ranks by (a normalised blend, 0.00–0.89 here). <!-- C9 -->

Under `phased_title` — the same funnel, the cross-encoder reading `title_tokens` instead of `text_tokens` — the candidate scores are identical (`lexical`, `max_sim` and `vector` do not depend on what the cross-encoder reads) but the order they produce differs, because the cross-encoder's own logit, folded into the global phase, is reading less text:

```
_Query 'running shoes', rank profile `phased_title`, deployed_embedders: embedder=BAAI/bge-small-en-v1.5@5c38ec7c, colbert=colbert-ir/colbertv2.0@c1e84128_

| rank | relevance | title | lexical | max_sim | vector |
|---|---|---|---|---|---|
| 1 | 0.915 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers Black | 11.632 | 127.624 | 0.812 |
| 2 | 0.874 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers White | 11.632 | 128.961 | 0.810 |
| 3 | 0.739 | Women's Running Shoes Lightweight Athletic Breathable Sport Air Cushio | 11.309 | 125.591 | 0.816 |
| 4 | 0.702 | Nike Shox Gravity Men's Running Shoe (10.5 M US, Black/Black - Multi-C | 11.521 | 122.275 | 0.801 |
| 5 | 0.546 | Nike Men's Running Shoes, Green (Electric Green/Black/Vapor Green/Phan | 11.632 | 121.257 | 0.808 |
| 6 | 0.488 | Running Shoes for Men Fashion Tennis Shoes Men's Sneakers Slip on Ligh | 11.745 | 126.227 | 0.809 |
| 7 | 0.469 | Haforever Men’s Running Shoes, Lightweight Casual Sneakers Workout Spo | 11.921 | 128.411 | 0.819 |
| 8 | 0.337 | Soulsfeng Running Shoes Men Sneakers Fashion Lightweight Breathable Me | 12.240 | 129.473 | 0.797 |
| 9 | 0.217 | Nike Women's Running Shoes, Black/Gunsmoke/Oil Grey/White, 7.5 Wide | 11.747 | 118.814 | 0.804 |
| 10 | 0.146 | Nike Women's Running Shoes, Black/White, 5 us | 12.251 | 125.508 | 0.805 |
```

(`expected/funnel/features-running-shoes-phased_title.block.md`.)

Under `phased_replace`, the negative example, the column labelled `relevance` *is* the raw cross-encoder logit rather than a normalised blend, because that profile's global phase replaces the score instead of normalising and blending it:

```
_Query 'running shoes', rank profile `phased_replace`, deployed_embedders: embedder=BAAI/bge-small-en-v1.5@5c38ec7c, colbert=colbert-ir/colbertv2.0@c1e84128_

| rank | relevance | title | lexical | max_sim | vector |
|---|---|---|---|---|---|
| 1 | 7.842 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers Black | 11.632 | 127.624 | 0.812 |
| 2 | 7.797 | Nike Shox Gravity Men's Running Shoe (10.5 M US, Black/Black - Multi-C | 11.521 | 122.275 | 0.801 |
| 3 | 7.726 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers White | 11.632 | 128.961 | 0.810 |
| 4 | 7.714 | adidas Men's Pureboost GO Running Shoe, Black/Grey/Grey, 10.5 M US | 11.632 | 118.887 | 0.787 |
| 5 | 7.581 | Nike Men's Shox Gravity Ankle-High Running Shoe - 11M - Black/Black -  | 11.632 | 117.550 | 0.786 |
| 6 | 7.504 | Nike Men's Swift Running Shoe, Black/White-Dark Grey, 8 Regular US | 11.747 | 126.197 | 0.797 |
| 7 | 7.422 | Women's Running Shoes Lightweight Athletic Breathable Sport Air Cushio | 11.309 | 125.591 | 0.816 |
| 8 | 7.337 | Nike ZoomX Vaporfly Next% Running Shoes (M5.0/W6.5, Green/Black) | 11.867 | 121.726 | 0.794 |
| 9 | 7.239 | adidas Originals Men's U_Path Running Shoe, Scarlet/White/shock Red, 1 | 11.521 | 123.199 | 0.786 |
| 10 | 7.226 | Nike Men's Running Shoes, Green (Electric Green/Black/Vapor Green/Phan | 11.632 | 121.257 | 0.808 |
```

(`expected/funnel/features-running-shoes-phased_replace.block.md`.) 7.8 at rank one, on a scale nothing else in this table shares. <!-- C9 -->

## The retrain: the scores handed to the model

*Handed the rerankers' scores, the learned model that could not beat the first stage on text features alone beats it — on validation in the second phase, on both splits once the cross-encoder's score is in; the global model leans hardest on the newest signal, the cross-encoder's logit, while the second-phase model still leans on `vector` first, with `max_sim` third.* <!-- C10 --> <!-- C11 -->

Chapter 6 showed how a ranking function is learned rather than hand-tuned: log the rank features the engine computes for every judged (query, product) pair, train a small model of gradient-boosted trees on the train split with LightGBM's `lambdarank` objective — which weights each pair of candidates the model has in the wrong order by how much ndcg@10 would gain if they swapped — choose its shape on validation, and read test once (`chapters/ch06/README.md`, *What the engine can compute for a candidate, and the log that records it* and *Learning a second phase from the log*). This section does exactly that again, with one difference: the log now also carries the two rerankers' scores.

### A learned second phase against the hand-written first phase

*A model trained on the rank-feature log beats the hand-written first phase in the task that log describes — ranking only the products a person judged — on both splits, and beats it in the harder task of ranking everything the engine actually retrieves only on the validation split it was chosen on.* <!-- C10 -->

The method is chapter 6's and is not taught again here. Two of its terms are used below (`chapters/ch06/README.md`, *The learned second phase against the first phase alone*): a model's **shape** is its number of leaves per tree (three leaves means two yes/no questions) by its number of trees, or rounds; and a profile is measured in two modes — **retrieval mode**, ranking everything the request retrieves, the task a served profile actually runs, and **rerank mode**, ranking only a query's judged products, the task the log itself describes.

**A candidate's feature is only there if the phase that reads it can afford to run for every candidate that phase sees.** `cross_logit`, the cross-encoder's own reading of the query against the title and bullets, costs a document's worth of transformer inference to produce — *Where the cross-encoder's cost falls, and how many candidates it gets* measured that at roughly 81–85 ms a document (Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop)). <!-- C1 --> A second phase runs on each content node against the top `rerank-count` candidates there — four hundred for the learned profiles below — so a feature that costs roughly 81–85 ms a candidate cannot live there; a global phase runs once, after the merge, over whatever the second phase kept, which this book has always kept small. That is a cost rule, not a preference: at four hundred candidates a model that reads `cross_logit` would pay that cost four hundred times a query, so here it can only be a global-phase model, over however few candidates the phase in front of it left behind, and a model trained on every feature except that one can run a second phase over all four hundred candidates a request returns here.

The retrain adds no field beyond the three above — every input a trained model reads is already a rank feature this chapter's schema computes — only new rank profiles under `schemas/product/` and nine trained model files under `app/models/`: five files for the placement that never reads `cross_logit` (the second-phase model: one chosen shape and four comparison points on the same shape curve), two files for the placement that does (the global-phase model: the chosen shape and one runner-up), and two ONNX exports, one of each chosen shape — the same trees written in a portable format a second runtime can score, explained in *Whether the engine scores the file you trained*. Every one of them is committed to the repository rather than downloaded — the point of this chapter is the trees themselves, not a pretrained third party's. From here on the second-phase model is called M1 and the global-phase model M2, the names the bold labels below use.

**The placement that reranks every candidate (`schemas/product/ltr_second.profile`):**

```
rank-profile ltr_second inherits features {
    function ltr_score() {
        expression: lightgbm("ltr_second.json")
    }

    match-features {
        lexical
        vector
        max_sim
        ltr_score
    }

    second-phase {
        rerank-count: 400
        expression: ltr_score
    }

    global-phase {
        rerank-count: 0
        expression: secondPhase
    }
}
```

`inherits features`, not `phased` or `hybrid_rrf`: `features` is the logging profile, and it already carries every rank-feature function this model was trained to read, under the exact names the training log used to map a model's `feature_names` to a rank feature by name. Both later phases are overridden here because `features` itself inherits `hybrid_rrf`'s own fusion global phase, which would otherwise re-sort whatever this profile's second phase already ranked: a profile that inherits another inherits its phases too, unless it overrides them. `second-phase { rerank-count: 400 }` reranks the first phase's four hundred best — the same depth a `--hits 400` request returns on this one content node — from the union retrieval, chapter 5's keyword arm and vector arm `or`-ed into one request, because this placement's whole point is that it can afford every candidate, not a shrinking slice of them; the global phase is switched off, carrying the second phase's own score straight through. `ltr_score` is exposed as a match-feature, not only used internally, so the parity check below can read exactly the number the engine used to rank.

A shape can be chosen in two places — offline, from LightGBM's own table over the judged pairs, or in the engine, from a served profile's validation score — and *Inside the trained model: its shape*, under *The shape, chosen in the engine*, compares the two. Five profiles, this one among them, are written the same way and trained the same way, differing only in which file `lightgbm(...)` reads — the shape curve this chapter's shape decision was measured against: `ltr_second` (3 leaves × 100 rounds, the shape chosen in the engine, described below), `ltr_second_tiny` (3 × 50), `ltr_second_offline` (3 × 300, the shape the offline grid alone would have picked), `ltr_second_mid` (15 × 200) and `ltr_second_large` (31 × 800, the largest shape this book's own grid considered).

**The feature log, regenerated on this container before anything trains on it:**

```
.venv/bin/python chapters/ch06/features_log.py --split train --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/features-train.json
.venv/bin/python chapters/ch06/features_log.py --split validation --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/features-validation.json
.venv/bin/python chapters/ch06/features_log.py --split test --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/features-test.json
```

This is chapter 6's own tool, run against this chapter's `features` profile and pointed at this chapter's own report paths — it retrieves each split's judged pairs through the union request, restricted to the judged ids, and writes one CSV row per pair under `builds/<build>/features/` (gitignored) plus a committed JSON report per split. The `vector` and `max_sim` columns can differ from a run taken on a different container — the drift *Reading these measurements* describes; the BM25-based columns do not, because the profile pins the four average field lengths BM25 reads. This chapter trains and evaluates on the log its own container just wrote, so that drift never crosses between training and serving here; the CSVs go to the same three paths chapter 6's log uses, so going back to chapter 6 afterwards means logging again there before retraining. 1,715 / 735 / 1,050 queries, 35,019 / 14,926 / 21,503 pairs (`expected/features-{train,validation,test}.json`).

Every difference below is taken against the first stage alone, as in the funnel's sections; the second baseline, `phased` itself, is always called by its name.

**The two baselines, retrieval mode and rerank mode, both splits:**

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

`--param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0'` turns `phased` into the plain first stage — both rerankers switched off, the way *The cross-encoder alone in the global phase* measured that baseline. Rerank mode restricts the union request to just each query's judged ids and runs a single pass — the task the feature log itself describes, not the retrieval task every other command here measures. All eight baseline reports — two baselines, two splits, two modes — are what every later comparison in this chapter is bracketed against.

- `expected/{validation,test}-first_stage{,-rerank}.json` / `.block.md` — the plain first phase, retrieval and rerank mode, measured again for the retrain.
- `expected/{validation,test}-phased{,-rerank}.json` / `.block.md` — the hand-tuned funnel, measured again the same way.

The four training commands below, the two global-phase ones in *A fully learned funnel against the hand-tuned one* and the two exports in *Whether the engine scores the file you trained* rewrite the very files the deployed package already contains — `chapters/ch07/app/models/*.json` and `app/models/onnx/*.onnx`. With the fixed seed and the same log they come out byte for byte the same as the committed ones (each report records the file's sha256), so nothing needs redeploying and every evaluation below queries a container that is already serving them. The `features` profile pins the four average field lengths BM25 reads to chapter 6's values, the same four lines, so a log taken on the same catalogue and build matches ours in its BM25 columns on any feed; the one way left for your log to differ is the `vector` and `max_sim` columns, and trees split on those columns too, so your trained files can differ: if a sha256 in your `train-*.json` or `export-*.json` differs from the committed report, run all eight commands (six training, two exports) first, then `vespa deploy --wait 300 chapters/ch07/app` once, before any evaluation, so the engine serves the model you trained and the parity check in *Whether the engine scores the file you trained* compares your file with your engine rather than with ours.

**Training, one shape at a time, from the train split alone:**

```
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 100 --out chapters/ch07/expected/train-second.json --model-out chapters/ch07/app/models/ltr_second.json --native-out chapters/ch07/models_native/ltr_second.lgb
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --grid --out chapters/ch07/expected/train-second-offline.json --model-out chapters/ch07/app/models/ltr_second_offline.json --native-out chapters/ch07/models_native/ltr_second_offline.lgb
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 50 --out chapters/ch07/expected/train-second-tiny.json --model-out chapters/ch07/app/models/ltr_second_tiny.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 15 --rounds 200 --out chapters/ch07/expected/train-second-mid.json --model-out chapters/ch07/app/models/ltr_second_mid.json
```

`--model second` trains on the fifty-one columns that are not `cross_logit`; `--model global` on all fifty-two. `--grid` runs LightGBM's own leaves-by-rounds search and keeps the best cell by the log's own validation ndcg@10 — the offline pick that *Inside the trained model: its shape*, below, says this chapter distrusts for shape selection; `--leaves`/`--rounds` trains one named shape directly, for every other row this chapter serves. `ltr_second_large` (31 leaves × 800 rounds) is this chapter's own overfitting example, trained on this log and served as it is; its command is not on your run sheet, which trains the shapes the chapter argues from (the command is under *Reproducing the extended sweeps*, below). Writes each model's training report, the served JSON, and, where `--native-out` is given, LightGBM's own save of the same trees, which the exporter and the parity check read.

- `expected/train-{second,second-tiny,second-mid,second-offline}.json` — one training report per model file, each with the chosen shape, the model file's own sha256 and byte count, and (for the `--grid` run) the full leaves-by-rounds table.

**The M1 shape curve, retrieval mode, validation:**

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_tiny --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_tiny --block headline --out chapters/ch07/expected/validation-ltr_second_tiny.json > chapters/ch07/expected/validation-ltr_second_tiny.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/validation-ltr_second.json > chapters/ch07/expected/validation-ltr_second.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_offline --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_offline --block headline --out chapters/ch07/expected/validation-ltr_second_offline.json > chapters/ch07/expected/validation-ltr_second_offline.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_mid --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_mid --block headline --out chapters/ch07/expected/validation-ltr_second_mid.json > chapters/ch07/expected/validation-ltr_second_mid.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_large --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_large --block headline --out chapters/ch07/expected/validation-ltr_second_large.json > chapters/ch07/expected/validation-ltr_second_large.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_onnx --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/validation-ltr_second_onnx.json > chapters/ch07/expected/validation-ltr_second_onnx.block.md
```

Every row at the same candidate depth as the two baselines (400), so a difference between shapes is never a difference in how many candidates were even considered.

**M1's chosen shape, test — only the shape validation chose spends test:**

```
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/test-ltr_second.json > chapters/ch07/expected/test-ltr_second.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second_onnx --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/test-ltr_second_onnx.json > chapters/ch07/expected/test-ltr_second_onnx.block.md
```

**M1, rerank mode, both splits, plus the offline shape's own rerank-mode row on validation:**

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/validation-ltr_second-rerank.json > chapters/ch07/expected/validation-ltr_second-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_onnx --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/validation-ltr_second_onnx-rerank.json > chapters/ch07/expected/validation-ltr_second_onnx-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/test-ltr_second-rerank.json > chapters/ch07/expected/test-ltr_second-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second_onnx --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/test-ltr_second_onnx-rerank.json > chapters/ch07/expected/test-ltr_second_onnx-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_offline --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_offline --block headline --out chapters/ch07/expected/validation-ltr_second_offline-rerank.json > chapters/ch07/expected/validation-ltr_second_offline-rerank.block.md
```

- `expected/validation-ltr_second{,_tiny,_offline,_mid,_large,_onnx}.json`, `expected/test-ltr_second{,_onnx}{,-rerank}.json`, `expected/validation-ltr_second{,_onnx,_offline}-rerank.json` / `.block.md` — every second-phase shape on validation in retrieval mode, the chosen shape and its ONNX sibling on test in both modes, and the rerank-mode rows on validation (the shape curve is validation-only; only the chosen shape and its ONNX sibling spend test).

**Comparisons completing the picture.** The `ltr_global*` reports these read are written in later sections: run in the order of the run sheet in *Notes*, below, every report exists by the time these run; run in reading order, the `ltr_global*` rows they compare are the reports committed under `expected/`, not yours:

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-test-vs-first-stage.json chapters/ch07/expected/test-first_stage.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_second_onnx.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-validation-rerank-vs-first-stage.json chapters/ch07/expected/validation-first_stage-rerank.json chapters/ch07/expected/validation-ltr_second-rerank.json chapters/ch07/expected/validation-ltr_second_onnx-rerank.json chapters/ch07/expected/validation-ltr_second_offline-rerank.json chapters/ch07/expected/validation-ltr_global-rerank.json chapters/ch07/expected/validation-ltr_global_200-rerank.json chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-validation-rerank-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-test-rerank-vs-first-stage.json chapters/ch07/expected/test-first_stage-rerank.json chapters/ch07/expected/test-ltr_second-rerank.json chapters/ch07/expected/test-ltr_second_onnx-rerank.json chapters/ch07/expected/test-ltr_global-rerank.json chapters/ch07/expected/test-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-test-rerank-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/compare-validation-evaluations.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-evaluations.block.md
```

- `expected/compare-{test-vs-first-stage,validation-rerank-vs-first-stage,test-rerank-vs-first-stage,validation-evaluations}.json` / `.block.md` — the four comparisons above, built by the same `compare.py` the funnel's sections used.

Of the blocks below, this section reads only the two baselines' rows and the `ltr_second` rows, in retrieval and in rerank mode; every other row is read in the section that serves it.

**Every profile, retrieval mode, validation — quality, you reproduce this table:**

```
| run | ndcg@10 | recall@10 | recall@100 | mrr |
|---|---|---|---|---|
| first_stage | 0.482 | 0.332 | 0.690 | 0.778 |
| ltr_second_tiny | 0.492 | 0.335 | 0.695 | 0.786 |
| ltr_second | 0.495 | 0.337 | 0.698 | 0.787 |
| ltr_second_offline | 0.490 | 0.329 | 0.691 | 0.779 |
| ltr_second_mid | 0.469 | 0.313 | 0.678 | 0.762 |
| ltr_second_large | 0.393 | 0.251 | 0.614 | 0.683 |
| ltr_second_onnx | 0.495 | 0.337 | 0.698 | 0.787 |
| phased | 0.502 | 0.337 | 0.690 | 0.801 |
| ltr_global | 0.509 | 0.339 | — | 0.811 |
| ltr_global_200 | 0.508 | 0.339 | — | 0.808 |
| ltr_global_onnx | 0.509 | 0.339 | — | 0.811 |
```

(`expected/compare-validation-evaluations.block.md` — every profile this chapter serves, one command, no hand-merging; the three `ltr_global*` rows are the second placement, explained in *A fully learned funnel against the hand-tuned one*.) Both baselines — the first stage alone at 0.482 and `phased` at 0.502 — are the funnel's requests measured again for the retrain — they agree with the funnel's rows within 0.0002 in ndcg@10, 0.0005 in mrr, 0.0003 in recall@10 and 0.0001 in recall@100 — so every comparison below is bracketed against these rows rather than the rows under `expected/funnel/`. Rerank mode, validation, judged pairs only, each its own file:

```
| measurement | value |
|---|---|
| ndcg@10 | **0.732** |
| recall@10 | 0.598 |
| recall@100 | 1.000 |
| mrr | 0.957 |
```

(`expected/validation-first_stage-rerank.block.md`.)

```
| measurement | value |
|---|---|
| ndcg@10 | **0.740** |
| recall@10 | 0.596 |
| recall@100 | 1.000 |
| mrr | 0.961 |
```

(`expected/validation-phased-rerank.block.md`.) Test, retrieval mode, each its own file:

```
| measurement | value |
|---|---|
| ndcg@10 | **0.489** |
| recall@10 | 0.347 |
| recall@100 | 0.706 |
| mrr | 0.790 |
```

(`expected/test-first_stage.block.md`.)

```
| measurement | value |
|---|---|
| ndcg@10 | **0.499** |
| recall@10 | 0.352 |
| recall@100 | 0.706 |
| mrr | 0.799 |
```

(`expected/test-phased.block.md`.) Test, rerank mode:

```
| measurement | value |
|---|---|
| ndcg@10 | **0.723** |
| recall@10 | 0.601 |
| recall@100 | 1.000 |
| mrr | 0.958 |
```

(`expected/test-first_stage-rerank.block.md`.)

```
| measurement | value |
|---|---|
| ndcg@10 | **0.728** |
| recall@10 | 0.604 |
| recall@100 | 1.000 |
| mrr | 0.954 |
```

(`expected/test-phased-rerank.block.md`.)

**Every profile that spent test, against the first stage — quality (this section reads the two `ltr_second` rows; the `ltr_global` rows are the second placement, in *A fully learned funnel against the hand-tuned one*):**

```
ltr_global        ndcg@10 +0.013 [+0.004, +0.021], real   recall@100 —
ltr_global_onnx   ndcg@10 +0.013 [+0.004, +0.021], real   recall@100 —
phased            ndcg@10 +0.010 [+0.004, +0.016], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
ltr_second        ndcg@10 +0.005 [-0.002, +0.013], inside the noise   recall@100 +0.008 [+0.002, +0.014], real
ltr_second_onnx   ndcg@10 +0.005 [-0.002, +0.013], inside the noise   recall@100 +0.008 [+0.002, +0.014], real
```

(`expected/compare-test-vs-first-stage.block.md`.) Rerank mode, judged pairs only, validation:

```
ltr_global           ndcg@10 +0.021 [+0.013, +0.030], real   recall@100 —
ltr_global_onnx      ndcg@10 +0.021 [+0.013, +0.030], real   recall@100 —
ltr_global_200       ndcg@10 +0.020 [+0.012, +0.029], real   recall@100 —
ltr_second_offline   ndcg@10 +0.015 [+0.007, +0.024], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
ltr_second           ndcg@10 +0.013 [+0.006, +0.021], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
ltr_second_onnx      ndcg@10 +0.013 [+0.006, +0.021], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
```

(`expected/compare-validation-rerank-vs-first-stage.block.md`.) The recall@100 column reads +0.000 in every row that prints one (the three `ltr_global*` rows print a dash) because a rerank-mode request returns only a query's judged products, and recall@100 prints 1.000 for both baselines in the rerank-mode blocks above. Rerank mode, test:

```
ltr_global        ndcg@10 +0.014 [+0.007, +0.022], real   recall@100 —
ltr_global_onnx   ndcg@10 +0.014 [+0.007, +0.022], real   recall@100 —
ltr_second        ndcg@10 +0.008 [+0.001, +0.014], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
ltr_second_onnx   ndcg@10 +0.008 [+0.001, +0.014], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
```

(`expected/compare-test-rerank-vs-first-stage.block.md`.) The chosen second-phase model beats the plain first phase in the task the training log itself describes — ranking judged products only — real on both splits (+0.013 [+0.006, +0.021] validation; +0.008 [+0.001, +0.014] test, its lower end just above zero); in the harder retrieval task it clears the first stage real only on the split it was chosen against (+0.013 [+0.005, +0.021] validation, `expected/compare-validation-vs-first-stage.block.md`, printed under *Inside the trained model: its shape*), and sits inside the noise on test (+0.005 [-0.002, +0.013]) <!-- C10 -->.

**Training-side block, re-rendered from a committed report — no training, nothing under `app/` touched:**

```
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-second.json --block importance > chapters/ch07/expected/train-second-importance.block.md
```

- `expected/train-second-importance.block.md` — the feature-importance table, rendered from the training report above.

**Feature importance, the chosen second-phase model — quality, your own retrain reproduces this table:**

```
| feature | gain |
|---|---|
| `vector` | 3456.4 |
| `fieldMatch(title).completeness` | 1738.0 |
| `max_sim` | 1436.9 |
| `textSimilarity(title).score` | 212.3 |
| `fieldMatch(title)` | 157.9 |
| `brand_score` | 143.4 |
| `elementCompleteness(bullets).completeness` | 88.1 |
| `fieldMatch(title).significance` | 71.4 |
| `fieldMatch(title).head` | 67.9 |
| `nativeRank` | 65.5 |
| `textSimilarity(title).fieldCoverage` | 60.5 |
| `nativeProximity` | 57.4 |
| `fieldMatch(title).earliness` | 37.9 |
| `elementCompleteness(bullets).fieldCompleteness` | 34.6 |
| `fieldMatch(title).fieldCompleteness` | 30.3 |
| `bullets_score` | 29.5 |
| `nativeFieldMatch` | 19.6 |
| `fieldMatch(title).gapLength` | 16.4 |
| `fieldMatch(title).proximity` | 16.4 |
| `fieldMatch(title).longestSequenceRatio` | 14.9 |
| `lexical` | 8.0 |
| `fieldMatch(description).completeness` | 7.5 |
| `textSimilarity(title).proximity` | 6.5 |
| every remaining feature (28 rows) | 0.0 |
```

(`expected/train-second-importance.block.md`, every non-zero row; the remaining twenty-eight rows this model never split on, all 0.0, are collapsed into the last line here rather than retyped one by one.) Gain is LightGBM's own accounting of how much a feature reduced the training loss, summed across every split that used it — `vector` alone carries 3,456.4 of 7,777.0 total gain, 44%, `fieldMatch(title).completeness` 22% and `max_sim` 18%, and twenty-eight of the fifty-one columns are never used at all. <!-- C11 -->

### A fully learned funnel against the hand-tuned one

*Placed as a fully learned funnel — the same model as a second phase, plus a second, learned model reading the cross-encoder's own score as a global phase — the result comes out essentially level with the hand-tuned funnel `phased`, a small edge too narrow for either split to call real, while clearing the plain first phase by a real margin on both.* <!-- C10 -->

**A model's score, exposed for checking, is computed for every hit a response returns — not only the ones a later phase reranks.** Vespa computes a declared `match-features` value for every hit that comes back in the response, and for every candidate the global phase rescored, whichever set is larger. A global-phase model whose score is exposed this way is priced by whichever is larger — the hits the request asks for or the global phase's own `rerank-count` — and asking for far more hits than the phase actually reranks would silently multiply the cost of every feature that phase's score depends on. So a request against a profile whose global phase scores with a model that reads `cross_logit` asks for as many hits as the global phase reranks — ten by default, the number a production response returns anyway; the parity checks (*Whether the engine scores the file you trained*) and the twenty-five-hit row under *Notes* widen both counts together <!-- C15 -->. One consequence follows from that directly: recall@100 is the share of a query's relevant products that appear anywhere in a profile's own top hundred hits, and a global phase over ten hits never touches which hundred candidates survived the second phase in front of it — so recall@100 on a profile like that is not a new number, it is its own second phase's, and this chapter's reports print a dash there rather than a number <!-- C15 -->.

**The placement that adds the cross-encoder's own reading (`schemas/product/ltr_global.profile`):**

```
rank-profile ltr_global inherits ltr_second {
    function ltr_score_global() {
        expression: lightgbm("ltr_global.json")
    }

    match-features {
        lexical
        vector
        max_sim
        ltr_score
        ltr_score_global
    }

    global-phase {
        rerank-count: 10
        expression: ltr_score_global
    }
}
```

`inherits ltr_second`, not `features` again: this keeps the second phase above untouched — four hundred candidates, scored by the same model `ltr_second` serves — because this profile is only asking what a *second*, learned model adds on top of it, the way `phased`'s own global phase added a cross-encoder on top of a hand-written second phase. That is also why the new model gets its own function name, `ltr_score_global`, rather than redefining `ltr_score`: the inherited second phase already reads `ltr_score` by name, and overwriting it here would silently swap the model the second phase reranks with out from under it. `global-phase { rerank-count: 10 }` reranks the ten survivors of the second phase above with the model that can see `cross_logit` — the feature this placement exists for, because the cross-encoder only ran on the candidates the global phase touches. `ltr_score_global` is exposed as a match-feature for the same reason `ltr_score` is above — but for a model that reads `cross_logit`, that carries the cost rule above: the score is computed for every hit the response returns, so this profile and its ONNX sibling are queried for as many hits as the phase itself reranks — ten, except in the parity runs and the twenty-five-hit row, which widen both counts together. A ten-hit request also asks the vector arm for ten nearest neighbours rather than four hundred (`evaluate.py` asks for as many as `--hits` by default, sent as `totalTargetHits`, and below a hundred it also sends `minTargetHits` at the same number, because otherwise the engine looks for at least a hundred), so the candidates this profile's second phase reranks are not exactly `ltr_second`'s (measured below, with the union kept at four hundred).

**The global-phase model, trained the same way — `--grid` picks 3 leaves × 100 rounds; here the grid's own pick is the served model, checked in the engine against its runner-up in *The second global shape, and the tie-break*, below; the second command trains the runner-up, 3 × 200:**

```
.venv/bin/python chapters/ch06/train_ltr.py --split train --model global --grid --out chapters/ch07/expected/train-global.json --model-out chapters/ch07/app/models/ltr_global.json --native-out chapters/ch07/models_native/ltr_global.lgb
.venv/bin/python chapters/ch06/train_ltr.py --split train --model global --leaves 3 --rounds 200 --out chapters/ch07/expected/train-global-200.json --model-out chapters/ch07/app/models/ltr_global_200.json --native-out chapters/ch07/models_native/ltr_global_200.lgb
```

- `expected/train-{global,global-200}.json` — one training report per model file, each with the chosen shape, the model file's own sha256 and byte count, and (for the `--grid` run) the full leaves-by-rounds table.

**Its training-side block, re-rendered the same way:**

```
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-global.json --block importance > chapters/ch07/expected/train-global-importance.block.md
```

- `expected/train-global-importance.block.md` — the feature-importance table for the global-phase model, rendered from the training report above.

**M2, retrieval mode, validation, both shapes:**

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/validation-ltr_global.json > chapters/ch07/expected/validation-ltr_global.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_200 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_200 --block headline --out chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/validation-ltr_global_200.block.md
```

**M2's chosen shape, test, both modes:**

```
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/test-ltr_global.json > chapters/ch07/expected/test-ltr_global.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/test-ltr_global-rerank.json > chapters/ch07/expected/test-ltr_global-rerank.block.md
```

**M2, rerank mode, validation, all three profiles:**

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/validation-ltr_global-rerank.json > chapters/ch07/expected/validation-ltr_global-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_200 --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_200 --block headline --out chapters/ch07/expected/validation-ltr_global_200-rerank.json > chapters/ch07/expected/validation-ltr_global_200-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_onnx --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/validation-ltr_global_onnx-rerank.block.md
```

Ten hits here too, although a validation query carries about twenty judged ids on average (14,926 pairs over 735 queries, `expected/features-validation.json`) — for the reason given at the start of this section.

- `expected/{validation,test}-ltr_global{,-rerank}.json`, `expected/validation-ltr_global_200{,-rerank}.json`, `expected/validation-ltr_global_onnx-rerank.json` / `.block.md` — both global-phase shapes on validation and the chosen one on test, retrieval and rerank mode, plus the ONNX sibling's rerank-mode row on validation.

**The comparisons this section reads:**

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-vs-phased.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-test-vs-phased.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-validation-global-vs-second.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_global.json > chapters/ch07/expected/compare-validation-global-vs-second.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-rerank-vs-phased.json chapters/ch07/expected/validation-phased-rerank.json chapters/ch07/expected/validation-ltr_global-rerank.json chapters/ch07/expected/validation-ltr_global_200-rerank.json chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-validation-rerank-vs-phased.block.md
```

**The fully learned funnel against the hand-tuned one — quality:**

```
| measurement | value |
|---|---|
| ndcg@10 | **0.509** |
| recall@10 | 0.339 |
| recall@100 | — |
| mrr | 0.811 |
```

(`expected/validation-ltr_global.block.md` — validation.)

```
| measurement | value |
|---|---|
| ndcg@10 | **0.502** |
| recall@10 | 0.346 |
| recall@100 | — |
| mrr | 0.806 |
```

(`expected/test-ltr_global.block.md` — test.)

```
ltr_global        ndcg@10 +0.007 [-0.001, +0.016], inside the noise   recall@100 —
ltr_global_onnx   ndcg@10 +0.007 [-0.001, +0.016], inside the noise   recall@100 —
ltr_second        ndcg@10 -0.008 [-0.016, +0.001], inside the noise   recall@100 +0.007 [+0.002, +0.013], real
```

(`expected/compare-validation-vs-phased.block.md`.)

```
ltr_global        ndcg@10 +0.003 [-0.004, +0.009], inside the noise   recall@100 —
ltr_global_onnx   ndcg@10 +0.003 [-0.004, +0.009], inside the noise   recall@100 —
ltr_second        ndcg@10 -0.005 [-0.011, +0.003], inside the noise   recall@100 +0.008 [+0.002, +0.014], real
```

(`expected/compare-test-vs-phased.block.md`.) The recall@100 dash is not a missing number — a global phase over ten hits cannot change which hundred candidates the second phase in front of it already decided, so this row carries the recall@100 its own second phase would print — not exactly `ltr_second`'s, already printed above, because a ten-hit request also asks the vector arm for ten nearest neighbours rather than four hundred (the blocks below) <!-- C15 -->. Against the plain first stage the same model is real on both splits (the test table above, under *A learned second phase against the hand-written first phase*; the validation table below, under *Inside the trained model: its shape*); against `ltr_second` served on its own — a comparison that also carries the shallower vector arm just described — the global-phase row reads:

```
ltr_global   ndcg@10 +0.015 [+0.008, +0.021], real   recall@100 —
```

(`expected/compare-validation-global-vs-second.block.md`, baseline `ltr_second`.)

**The same profile with the union kept at four hundred — quality:**

```
ltr_global_t400   ndcg@10 -0.001 [-0.004, +0.002], inside the noise   recall@100 —
```

(`expected/compare-validation-target400.block.md`, baseline `ltr_global` as shipped, run a second time — validation.)

```
ltr_global_t400   ndcg@10 -0.001 [-0.004, +0.002], inside the noise   recall@100 —
```

(`expected/compare-test-target400.block.md`, baseline the same — test.)

`phased`'s rows return 400 hits, the M2 rows 10, and with `--target-hits 400` both ask for the same four-hundred-candidate union. `--target-hits` keeps the vector arm at four hundred nearest neighbours while the request still returns ten; `ltr_global_t400` is `ltr_global` asked that way, and against the same profile run as shipped it moves by nothing either split can call real. Nothing but the depth lies between the two rows; no query's ndcg@10 moves from one run to the next — the shipped configuration run a second time returns the same ndcg@10 for every query, +0.000 [+0.000, +0.000] on both splits (`expected/compare-{validation,test}-rerun-drift.block.md`, where the second run carries the label `ltr_global_rerun`). With the union at four hundred, the learned funnel against `phased` reads +0.006 [−0.002, +0.015] on validation and +0.002 [−0.005, +0.008] on test, inside the noise like the shipped rows (`expected/compare-{validation,test}-t400-vs-phased.block.md`), and `phased` itself, asked for ten hits with the same union, reads −0.001 [−0.004, +0.001] against its 400-hit row on validation, inside the noise (`expected/compare-validation-phased-h10-vs-phased.block.md`). Set the two ten-hit rows against each other — the same request (ten hits, and four hundred nearest neighbours asked of the vector arm), though `phased_h10` was taken in an earlier session, on another container — and the learned funnel's edge over `phased` on validation reads

```
ltr_global_t400   ndcg@10 +0.008 [-0.000, +0.016], inside the noise   recall@100 —
```

(`expected/compare-validation-t400-vs-phased-h10.block.md`, baseline `phased_h10` — validation; even with the same request, the lower end of the bracket sits just below zero, so the tool marks it inside the noise, like every other retrieval-mode comparison of the learned funnel against `phased`. On test, the pairing reads +0.003 [−0.004, +0.009], inside the noise (`expected/compare-test-t400-vs-phased-h10.block.md`), and `phased` asked for ten hits against its own 400-hit test row reads −0.001 [−0.004, +0.002] (`expected/compare-test-phased-h10-vs-phased.block.md`); against the 400-hit `phased` rows, too, it stays inside the noise on both splits.)

In rerank mode, against `phased`:

```
ltr_global        ndcg@10 +0.014 [+0.007, +0.021], real   recall@100 —
ltr_global_onnx   ndcg@10 +0.014 [+0.007, +0.021], real   recall@100 —
ltr_global_200    ndcg@10 +0.013 [+0.006, +0.020], real   recall@100 —
```

(`expected/compare-validation-rerank-vs-phased.block.md`.) The fully learned funnel comes out level with the hand-tuned one it replaces — a small edge too narrow for either split to call real — while clearing the plain first phase by a real margin everywhere it was measured, and reading a real gain over `ltr_second` served on its own, a comparison that also carries the ten-hit request's shallower vector arm <!-- C10 -->.

**What the global phase's model actually reads — quality, your own retrain reproduces this table:**

```
| feature | gain |
|---|---|
| `cross_logit` | 4717.3 |
| `vector` | 2137.2 |
| `fieldMatch(title).completeness` | 646.2 |
| `textSimilarity(title).score` | 160.7 |
| `brand_score` | 134.5 |
| `fieldMatch(title)` | 75.9 |
| `fieldMatch(title).significance` | 57.1 |
| `textSimilarity(title).fieldCoverage` | 47.4 |
| `fieldMatch(description).completeness` | 31.3 |
| `fieldMatch(title).head` | 27.6 |
| `fieldMatch(title).tail` | 26.6 |
| `elementCompleteness(bullets).queryCompleteness` | 25.5 |
| `lexical` | 25.5 |
| `fieldMatch(title).weightedOccurrence` | 24.9 |
| `elementCompleteness(bullets).fieldCompleteness` | 18.0 |
| `elementCompleteness(bullets).completeness` | 17.2 |
| `bullets_score` | 15.9 |
| `fieldMatch(title).importance` | 13.9 |
| `nativeFieldMatch` | 13.9 |
| `nativeProximity` | 8.9 |
| `nativeRank` | 7.3 |
| `fieldMatch(title).occurrence` | 7.1 |
| every remaining feature (30 rows, incl. `max_sim`) | 0.0 |
```

(`expected/train-global-importance.block.md`, every non-zero row; the thirty zero rows collapsed the same way as above — notably including `max_sim`, which this model never split on even though its sibling second-phase model relies on it heavily.) `cross_logit` alone accounts for 4717.3 of 8240.1 total gain — 57% — the single feature only this placement can afford to read <!-- C11 -->.

Validation chose both models — the global-phase shape by the comparison in the next section — and only then did each run on test; the table below gathers every profile's test row in one place, the second-phase model's included.

**Test, every profile in one table — read this table alone if you only want the final numbers:**

```
| run | ndcg@10 | recall@10 | recall@100 | mrr |
|---|---|---|---|---|
| first_stage | 0.489 | 0.347 | 0.706 | 0.790 |
| ltr_second | 0.495 | 0.347 | 0.713 | 0.796 |
| ltr_second_onnx | 0.495 | 0.347 | 0.713 | 0.796 |
| phased | 0.499 | 0.352 | 0.706 | 0.799 |
| ltr_global | 0.502 | 0.346 | — | 0.806 |
| ltr_global_onnx | 0.502 | 0.346 | — | 0.806 |
```

(Assembled from `expected/test-{first_stage,ltr_second,ltr_second_onnx,phased,ltr_global,ltr_global_onnx}.block.md`, each one this chapter's own single-profile block on its own file — test has no combined-evaluations report the way validation does.) The second-phase model is +0.005 [-0.002, +0.013] inside the noise against the first stage and its recall@100 gain is real, +0.008 [+0.002, +0.014] (0.713 against 0.706); the fully learned funnel is +0.003 [-0.004, +0.009] inside the noise against `phased` and +0.013 [+0.004, +0.021] real against the first stage; every ONNX pair matches its native sibling to the printed digit <!-- C10 -->.

**The contrast row: the same kind of model without the rerankers' scores.** Chapter 6's `ltr_text` is the same method on the same corpus — fifty text features, the same 3 × 100 shape, trained the same way — and its rows against the first stage read:

```
ltr_text         ndcg@10 +0.008 [-0.001, +0.016], inside the noise   recall@100 +0.001 [-0.004, +0.007], inside the noise
ltr_text_3x50    ndcg@10 +0.007 [-0.001, +0.014], inside the noise   recall@100 -0.001 [-0.007, +0.005], inside the noise
ltr_text_3x200   ndcg@10 +0.007 [-0.002, +0.015], inside the noise   recall@100 -0.004 [-0.009, +0.002], inside the noise
ltr_text_grid    ndcg@10 +0.006 [-0.003, +0.014], inside the noise   recall@100 -0.005 [-0.011, +0.001], inside the noise
```

(`chapters/ch06/expected/compare-validation-vs-first-stage.block.md`, chapter 6's validation rows; the row to read is `ltr_text`.)

```
ltr_text   ndcg@10 +0.001 [-0.006, +0.008], inside the noise   recall@100 +0.003 [-0.002, +0.009], inside the noise
```

(`chapters/ch06/expected/compare-test-vs-first-stage.block.md`, chapter 6's test row.) Chapter 6's model on the same corpus reads +0.008 [−0.001, +0.016] on validation and +0.001 [−0.006, +0.008] on test against the first stage, inside the noise on both; given the new signals, the win comes out — `ltr_second`, which adds `max_sim`, is real on validation (+0.013 [+0.005, +0.021]) and inside the noise on test (+0.005 [−0.002, +0.013]), and `ltr_global`, which adds `cross_logit`, is real on both splits against the first stage (+0.028 [+0.018, +0.037], +0.013 [+0.004, +0.021]) and inside the noise against `phased`. <!-- C10 -->

## The shape, chosen in the engine

*The shape is chosen where the task is run — in the engine — and a small tree's scores tie, so the order inside a tie is not the model's.* <!-- C12 --> <!-- C13 -->

Chapter 6 explained why a shape picked from LightGBM's own offline grid, which scores judged pairs only, need not be the shape that orders everything the engine retrieves, and chose its shape in the engine (`chapters/ch06/README.md`, *The shape, chosen in the engine*); this section applies that rule to the two models above.

### Inside the trained model: its shape

*Why the offline grid and the engine pick different shapes is itself a finding: the log holds a judgement for about twenty products a query, and every candidate outside that set counts as not relevant the moment a model ranks the whole retrieved set, so the shape that fits the judged distribution most closely is not the shape that orders the rest of the four hundred best.* <!-- C12 -->

**Training-side block, re-rendered from a committed report:**

```
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-second-offline.json --block grid > chapters/ch07/expected/train-second-grid.block.md
```

- `expected/train-second-grid.block.md` — the offline grid table, rendered from the training report above.

**The shape curve against the first stage, validation.** The `ltr_global*` reports this also reads are written in later sections: run in the order of the run sheet in *Notes*, below, every report exists by the time it runs; run in reading order, those rows are the reports committed under `expected/`, not yours:

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-validation-vs-first-stage.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-vs-first-stage.block.md
```

**Every profile against the first stage alone, retrieval mode, validation — quality:**

```
ltr_global           ndcg@10 +0.028 [+0.018, +0.037], real   recall@100 —
ltr_global_onnx      ndcg@10 +0.028 [+0.018, +0.037], real   recall@100 —
ltr_global_200       ndcg@10 +0.026 [+0.017, +0.036], real   recall@100 —
phased               ndcg@10 +0.021 [+0.013, +0.028], real   recall@100 +0.000 [+0.000, +0.000], inside the noise
ltr_second           ndcg@10 +0.013 [+0.005, +0.021], real   recall@100 +0.007 [+0.002, +0.013], real
ltr_second_onnx      ndcg@10 +0.013 [+0.005, +0.021], real   recall@100 +0.007 [+0.002, +0.013], real
ltr_second_tiny      ndcg@10 +0.011 [+0.002, +0.019], real   recall@100 +0.004 [-0.001, +0.010], inside the noise
ltr_second_offline   ndcg@10 +0.008 [-0.001, +0.017], inside the noise   recall@100 +0.001 [-0.005, +0.007], inside the noise
ltr_second_mid       ndcg@10 -0.013 [-0.024, -0.002], real   recall@100 -0.012 [-0.018, -0.005], real
ltr_second_large     ndcg@10 -0.089 [-0.103, -0.074], real   recall@100 -0.076 [-0.086, -0.067], real
```

(`expected/compare-validation-vs-first-stage.block.md`.) LightGBM's own offline grid over the same training log picks a different, larger shape than the one that wins here:

```
| leaves | rounds | validation ndcg@10 (offline) | chosen |
|---|---|---|---|
| 3 | 100 | 0.7458 |  |
| 3 | 200 | 0.7471 |  |
| 3 | 300 | 0.7478 | * |
| 3 | 800 | 0.7449 |  |
| 7 | 100 | 0.7472 |  |
| 7 | 200 | 0.7464 |  |
| 7 | 300 | 0.7429 |  |
| 7 | 800 | 0.7401 |  |
| 15 | 100 | 0.7435 |  |
| 15 | 200 | 0.7435 |  |
| 15 | 300 | 0.7432 |  |
| 15 | 800 | 0.7343 |  |
| 31 | 100 | 0.7441 |  |
| 31 | 200 | 0.7412 |  |
| 31 | 300 | 0.7403 |  |
| 31 | 800 | 0.7299 |  |
```

(`expected/train-second-grid.block.md` — quality, offline; your own retrained grid reproduces this table, not the engine rows above.) The offline grid's own best cell, `ltr_second_offline` (3 × 300, marked `*`), does not clear the plain first stage by a real margin in the engine; the engine's own pick, `ltr_second` (3 × 100), does <!-- C12 -->. Bigger is not better here, and the two bigger shapes lose outright: the mid shape, 15 leaves × 200 rounds, is a real loss of −0.013 [−0.024, −0.002], and the largest shape this book considered, 31 leaves × 800 rounds, a real loss of −0.089 [−0.103, −0.074], against the first stage in the engine; the largest one's own offline reading (0.7299) is the lowest cell in the grid above <!-- C12 -->. The reason: the log holds a judgement for about twenty products a query, and the moment a shape ranks the four hundred candidates retrieval mode actually returns, every unjudged one counts as not relevant — the tighter a shape fits the judged rows the offline grid scores, the worse it orders everything else, and that is invisible to a grid that only ever sees judged rows <!-- C12 -->. `ltr_second`, the chosen shape — 3 leaves × 100 rounds, fixed before this curve was measured — is the curve's best row, kept as the engine's own pick <!-- C12 -->.

The rule the global phase is chosen by (*The second global shape, and the tie-break*, below) — when two shapes are indistinguishable, keep the smaller — raises the same question here: `ltr_second_tiny` (3 × 50) is smaller than the chosen shape and also clears the first stage, so the two are compared directly:

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-validation-second-vs-tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_tiny.json > chapters/ch07/expected/compare-validation-second-vs-tiny.block.md
```

- `expected/compare-validation-second-vs-tiny.json` / `.block.md` — `ltr_second_tiny` bracketed against the chosen shape on validation.

**The chosen shape against the smaller one — quality:**

```
ltr_second_tiny   ndcg@10 -0.002 [-0.006, +0.002], inside the noise   recall@100 -0.003 [-0.006, -0.000], real
```

(`expected/compare-validation-second-vs-tiny.block.md`, baseline `ltr_second`.)

On ndcg@10 the two shapes cannot be told apart — −0.002 [−0.006, +0.002] for the smaller one — but on recall@100 the smaller shape is really worse, −0.003 [−0.006, −0.000], a bracket whose upper end stays just below zero, so the chosen 3 × 100 stands: a tie on the top ten does not favour the smaller shape once the hundred behind it is read. <!-- C12 -->

### The second global shape, and the tie-break

*The offline grid picks 3 × 100, and in the engine it and the runner-up, 3 × 200, cannot be told apart, so the rule for a tie — keep the smaller — lands on the same shape, `ltr_global`.* <!-- C12 -->

`ltr_global_200` (3 × 200) is the same shape family's second point, the offline grid's own runner-up, served and measured beside `ltr_global` so the chapter can check the offline pick in the engine rather than trusting the offline number alone.

**Its training-side block, re-rendered the same way:**

```
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-global.json --block grid > chapters/ch07/expected/train-global-grid.block.md
```

- `expected/train-global-grid.block.md` — the offline grid table for the global-phase model.

**The shape decision itself — bracketed against `phased`, then the two shapes against each other:**

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-global-shapes.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/compare-validation-global-shapes.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-global-tiebreak.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/compare-validation-global-tiebreak.block.md
```

**The second global shape, and the tie-break — quality:**

```
ltr_global       ndcg@10 +0.007 [-0.001, +0.016], inside the noise   recall@100 —
ltr_global_200   ndcg@10 +0.006 [-0.003, +0.014], inside the noise   recall@100 —
```

(`expected/compare-validation-global-shapes.block.md`, both against `phased`.)

```
ltr_global_200   ndcg@10 -0.001 [-0.004, +0.001], inside the noise   recall@100 —
```

(`expected/compare-validation-global-tiebreak.block.md`, baseline `ltr_global`.) The two shapes are indistinguishable from each other. Offline, the grid picks the same shape this time, 3 × 100 by 0.0002:

```
| leaves | rounds | validation ndcg@10 (offline) | chosen |
|---|---|---|---|
| 3 | 100 | 0.7579 | * |
| 3 | 200 | 0.7577 |  |
| 3 | 300 | 0.7568 |  |
| 3 | 800 | 0.7532 |  |
| 7 | 100 | 0.7560 |  |
| 7 | 200 | 0.7528 |  |
| 7 | 300 | 0.7507 |  |
| 7 | 800 | 0.7497 |  |
| 15 | 100 | 0.7497 |  |
| 15 | 200 | 0.7509 |  |
| 15 | 300 | 0.7536 |  |
| 15 | 800 | 0.7453 |  |
| 31 | 100 | 0.7458 |  |
| 31 | 200 | 0.7433 |  |
| 31 | 300 | 0.7435 |  |
| 31 | 800 | 0.7392 |  |
```

(`expected/train-global-grid.block.md`.) The offline grid picks 3 × 100, and in the engine it and the runner-up, 3 × 200, cannot be told apart, so the rule for a tie — keep the smaller — lands on the same shape, `ltr_global` <!-- C12 -->.

### What a small tree does to ties

*Where two scores print the same, the order between them is not the model's choice — it is not guaranteed, whatever order the engine returns them in.* <!-- C13 -->

A model of three-leaf trees can give exactly the same score to two different products — chapter 6 shows the effect on its own model (`chapters/ch06/README.md`, *One query under both profiles*); here it is on the retrained one.

The running query is scored under three profiles.

**Worked query, three profiles:**

```
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking ltr_second --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' --param 'timeout=10s' --hits 10 --block features > chapters/ch07/expected/features-running-shoes-ltr_second.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking ltr_second_large --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' --param 'timeout=10s' --hits 10 --block features > chapters/ch07/expected/features-running-shoes-ltr_second_large.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking ltr_global --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' --param 'timeout=10s' --hits 10 --block features > chapters/ch07/expected/features-running-shoes-ltr_global.block.md
```

The three commands pass `timeout=10s` rather than `query.py`'s 30-second default, so a stalled query fails fast while you read; the scores do not depend on it.

- `expected/features-running-shoes-ltr_{second,second_large,global}.block.md` — the worked query under three profiles.

**The worked query, and what a small tree does to ties — quality:**

```
_Query 'running shoes', rank profile `ltr_second`, deployed_embedders: embedder=BAAI/bge-small-en-v1.5@5c38ec7c, colbert=colbert-ir/colbertv2.0@c1e84128_

| rank | relevance | title | lexical | ltr_score | max_sim | vector | secondPhase |
|---|---|---|---|---|---|---|---|
| 1 | 1.721 | Nike Women's Running Shoes, Black/White, 5 us | 12.251 | 1.721 | 125.508 | 0.805 | 1.721 |
| 2 | 1.620 | Skechers mens Energy Afterburn road running shoes, Black,8 medium | 12.118 | 1.620 | 124.547 | 0.794 | 1.620 |
| 3 | 1.601 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers White | 11.632 | 1.601 | 128.961 | 0.810 | 1.601 |
| 4 | 1.601 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers Black | 11.632 | 1.601 | 127.624 | 0.812 | 1.601 |
| 5 | 1.473 | Nike Women's Competition Running Shoes, White/Black, 4.5 UK | 11.990 | 1.473 | 121.278 | 0.796 | 1.473 |
| 6 | 1.440 | Nike Women's Running Shoe, Black White Dark Grey Anthracite, 9.5 | 11.867 | 1.440 | 124.874 | 0.795 | 1.440 |
| 7 | 1.393 | Haforever Men’s Running Shoes, Lightweight Casual Sneakers Workout Spo | 11.921 | 1.393 | 128.411 | 0.819 | 1.393 |
| 8 | 1.393 | Women's Running Shoes Lightweight Athletic Breathable Sport Air Cushio | 11.309 | 1.393 | 125.591 | 0.816 | 1.393 |
| 9 | 1.352 | Nike Men's Swift Running Shoe, Black/White-Dark Grey, 8 Regular US | 11.747 | 1.352 | 126.197 | 0.797 | 1.352 |
| 10 | 1.343 | Nike Kid's Tanjun Running Shoe, Black/White-white, 6 Toddler | 11.990 | 1.343 | 118.036 | 0.795 | 1.343 |
```

(`expected/features-running-shoes-ltr_second.block.md`.) Ranks 3 and 4 share the identical score, 1.601, to three decimal places — the same shoe listed in black and in white, with identical `lexical` and near-identical `max_sim` and `vector`; ranks 7 and 8, two different shoes, tie too, at 1.393. `lexical` here is the same as in the funnel's worked query for the same products, though the two reach it differently: the learned profiles inherit `features`, which pins the four average field lengths BM25 reads to chapter 6's values, while the `phased` family and the funnel's other profiles read the engine's own, and on the container both sets of worked queries ran on, the engine's own averages give the same BM25 values to the printed digit. The same query under the 31-leaf model separates every one of its own ten hits:

```
_Query 'running shoes', rank profile `ltr_second_large`, deployed_embedders: embedder=BAAI/bge-small-en-v1.5@5c38ec7c, colbert=colbert-ir/colbertv2.0@c1e84128_

| rank | relevance | title | lexical | ltr_score | max_sim | vector | secondPhase |
|---|---|---|---|---|---|---|---|
| 1 | 4.772 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers Black | 11.632 | 4.772 | 127.624 | 0.812 | 4.772 |
| 2 | 4.712 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers White | 11.632 | 4.712 | 128.961 | 0.810 | 4.712 |
| 3 | 4.436 | adidas Men's Glide Running Shoe, Blue Oxide/Silver Metallic/Solar Yell | 11.632 | 4.436 | 121.533 | 0.796 | 4.436 |
| 4 | 4.028 | Nike Men's Running Shoes, Green (Electric Green/Black/Vapor Green/Phan | 11.632 | 4.028 | 121.257 | 0.808 | 4.028 |
| 5 | 3.948 | adidas Women's Puremotion Adapt Running Shoe, Halo Silver/Halo Silver/ | 11.747 | 3.948 | 115.600 | 0.783 | 3.948 |
| 6 | 3.357 | Nike Women's Running Shoe, Black White Dark Grey Anthracite, 9.5 | 11.867 | 3.357 | 124.874 | 0.795 | 3.357 |
| 7 | 3.281 | Soulsfeng Running Shoes Men Sneakers Fashion Lightweight Breathable Me | 12.240 | 3.281 | 129.473 | 0.797 | 3.281 |
| 8 | 3.182 | ASICS Men's Gel-Venture 7 Running Shoes, 13, Black/Sheet Rock | 11.867 | 3.182 | 112.197 | 0.797 | 3.182 |
| 9 | 3.023 | adidas unisex child Racer Tr 2.0 Running Shoe, Black/Grey/Royal Blue,  | 11.309 | 3.023 | 110.418 | 0.795 | 3.023 |
| 10 | 2.947 | ASICS Women's Roadhawk FF 2 Running Shoes, 11, Frosted Rose/Cordovan | 11.867 | 2.947 | 113.237 | 0.775 | 2.947 |
```

(`expected/features-running-shoes-ltr_second_large.block.md`.) Where two scores print the same, the order between them is not the model's choice — it is not guaranteed, whatever order the engine returns them in <!-- C13 -->.

**The same query under the learned funnel — the second-phase score and the global-phase score side by side:**

```
_Query 'running shoes', rank profile `ltr_global`, deployed_embedders: embedder=BAAI/bge-small-en-v1.5@5c38ec7c, colbert=colbert-ir/colbertv2.0@c1e84128_

| rank | relevance | title | lexical | ltr_score | ltr_score_global | max_sim | vector |
|---|---|---|---|---|---|---|---|
| 1 | 1.690 | Women's Running Shoes Lightweight Athletic Breathable Sport Air Cushio | 11.309 | 1.393 | 1.690 | 125.591 | 0.816 |
| 2 | 1.435 | Skechers mens Energy Afterburn road running shoes, Black,8 medium | 12.118 | 1.620 | 1.435 | 124.547 | 0.794 |
| 3 | 1.247 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers White | 11.632 | 1.601 | 1.247 | 128.961 | 0.810 |
| 4 | 1.247 | Mens Running Shoes Non Slip Athletic Walking Blade Type Sneakers Black | 11.632 | 1.601 | 1.247 | 127.624 | 0.812 |
| 5 | 1.228 | Nike Kid's Tanjun Running Shoe, Black/White-white, 6 Toddler | 11.990 | 1.343 | 1.228 | 118.036 | 0.795 |
| 6 | 1.184 | Nike Women's Running Shoe, Black White Dark Grey Anthracite, 9.5 | 11.867 | 1.440 | 1.184 | 124.874 | 0.795 |
| 7 | 1.126 | Nike Women's Running Shoes, Black/White, 5 us | 12.251 | 1.721 | 1.126 | 125.508 | 0.805 |
| 8 | 1.042 | Haforever Men’s Running Shoes, Lightweight Casual Sneakers Workout Spo | 11.921 | 1.393 | 1.042 | 128.411 | 0.819 |
| 9 | 1.025 | Nike Women's Competition Running Shoes, White/Black, 4.5 UK | 11.990 | 1.473 | 1.025 | 121.278 | 0.796 |
| 10 | 0.926 | Nike Men's Swift Running Shoe, Black/White-Dark Grey, 8 Regular US | 11.747 | 1.352 | 0.926 | 126.197 | 0.797 |
```

(`expected/features-running-shoes-ltr_global.block.md`.) `ltr_score` is the second-phase model's score, the column the two tables above showed; `ltr_score_global` is what the global-phase model — the one that also reads `cross_logit` — makes of the same ten, and it is the relevance the response is ordered by.

## Whether the engine scores the file you trained

*The engine scores exactly the file that was trained: the native files to the last digit, the ONNX exports within about a millionth; both files give the same ndcg@10 on every query of both splits, and the same recall@100 on the second-phase pair (the ten-hit global rows do not report it).* <!-- C14 -->

**Parity asks a narrower question than "is the model any good": does the engine's number match what the file itself would say.** Given the exact rank-feature values a served profile computed for a candidate, does loading the model file independently and asking it to score that same row return the same number the engine reported? A mismatch here is not a quality question at all — it means the file being served and the file being checked disagree with each other, or the request never reached the features the model expects, independent of whether the ranking those numbers produce is any good. This chapter checks it for the two chosen shapes, their ONNX exports and the runner-up global shape: the engine's score against the same trees scored offline — native LightGBM, from its own save file, for the `lightgbm(...)` profiles, and `onnxruntime` on the same ONNX file for the ONNX ones. The conversion itself, native against ONNX, is checked by the export step below.

**The file a rank profile reads and the file a training tool can convert are not the same file.** LightGBM can describe a trained model two ways: a JSON description of every split and every leaf (`dump_model()`), which is the only format `lightgbm(...)` in a rank profile reads, and its own save file (`save_model()`), which is the only one a converter can reload as a live model. Nothing here retrains between the two — one training run produces a `Booster` in memory, and both files are written from that one object before it is thrown away, so the JSON the engine reads and the model an exporter reads always describe the same trees.

**ONNX turns a tree ensemble into a small, portable computation graph, and Vespa scores it the same way it scores the cross-encoder.** `onnxmltools` walks a trained booster's own split and leaf structure and writes an equivalent graph — the same arithmetic, in a format `onnxruntime` can run without LightGBM installed at all, the same runtime this chapter's cross-encoder already uses to run *its* graph. A rank profile that scores with `onnx(...)` instead of `lightgbm(...)` has to hand the model a tensor built from the profile's own already-computed rank features, one number per feature — fifty-one or fifty-two of them in a single row — in the exact order the model was trained on. The profile's function that builds that tensor is generated from the model's own feature names, which are the training log's own column list (`export_onnx.py --profile-snippet` prints it) — position 0 is `title_score`, position 50 is `max_sim` — so the mapping from feature name to tensor position can never silently drift from what the model actually learned.

**ONNX export, the two chosen shapes only:**

```
.venv/bin/python chapters/ch07/export_onnx.py --model chapters/ch07/models_native/ltr_second.lgb --out chapters/ch07/app/models/onnx/ltr_second.onnx --out-report chapters/ch07/expected/export-second.json
.venv/bin/python chapters/ch07/export_onnx.py --model chapters/ch07/models_native/ltr_global.lgb --out chapters/ch07/app/models/onnx/ltr_global.onnx --out-report chapters/ch07/expected/export-global.json
```

`export_onnx.py` converts the native file to ONNX with `onnxmltools`, then scores every validation row with both the native `Booster` and `onnxruntime` on the resulting graph and reports the largest and mean absolute difference. `ltr_second_offline` and `ltr_global_200` are served comparison shapes with no ONNX sibling, so only the chosen shape of each placement is exported.

- `expected/export-{second,global}.json` — the ONNX conversion's own parity check, LightGBM against `onnxruntime` on the validation feature log.

On the committed reports the largest difference is 4.83e-07 for the second-phase file and 6.75e-07 for the global one, over all 14,926 validation rows, none beyond the 1e-4 tolerance (`expected/export-{second,global}.json`, `max_abs_diff`, `rows_beyond_tolerance`). <!-- C14 -->

### The second-phase file, native and as ONNX

*The engine and the native file give the same score on every one of the 14,926 validation pairs; the ONNX profile and `onnxruntime` differ by less than a millionth.* <!-- C14 -->

`ltr_second_onnx` is the ONNX sibling of the chosen shape, `ltr_second`, built the way described above, its fifty-one-wide input tensor fed to a schema-level `onnx-model` declaration and read back through `onnx(ltr_second_onnx).variable{d0:0,d1:0}` — `variable` because that is the name the ONNX converter gives a regressor's own output when nothing asks for another one, confirmed against the deployed file rather than assumed.

**Comparisons, native vs ONNX, M1, both splits:**

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-validation-native-vs-onnx.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_onnx.json > chapters/ch07/expected/compare-validation-native-vs-onnx.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-test-native-vs-onnx.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_second_onnx.json > chapters/ch07/expected/compare-test-native-vs-onnx.block.md
```

**Parity, the second-phase model, every one of the 14,926 validation pairs:**

```
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_second --model chapters/ch07/models_native/ltr_second.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_second.json --block parity > chapters/ch07/expected/parity-validation-ltr_second.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_second_onnx --model chapters/ch07/models_native/ltr_second.lgb --onnx chapters/ch07/app/models/onnx/ltr_second.onnx --check-shape --out chapters/ch07/expected/parity-validation-ltr_second_onnx.json --block parity > chapters/ch07/expected/parity-validation-ltr_second_onnx.block.md
```

`--check-shape` compares the model's own `feature_names` against the logged columns for its placement, in order, before a single query runs — a mismatch there is a file problem, not worth the query budget to find out about one row at a time.

- `expected/parity-validation-ltr_{second,second_onnx}.json` / `.block.md` — the parity check for the second-phase file, native and ONNX; the second-phase parity reports record the sha256 of the log they read (`features_csv.sha256`), the same log `expected/features-validation.json` describes.

**Native vs ONNX, the chosen second-phase model, both splits — quality:**

```
ltr_second_onnx   ndcg@10 +0.000 [+0.000, +0.000], inside the noise   recall@100 +0.000 [+0.000, +0.000], inside the noise
```

(`expected/compare-validation-native-vs-onnx.block.md`; `expected/compare-test-native-vs-onnx.block.md` prints the identical row.) Both files give every query the same ndcg@10 and recall@100, on both splits <!-- C14 -->.

**Parity, the chosen second-phase model — quality, a property of the files:**

```
| measurement | value |
|---|---|
| rows compared | 14926 |
| rows missing (engine) | 0 |
| rows missing (csv) | 0 |
| offline source | native |
| max abs diff vs logged features | 0 |
| mean abs diff vs logged features | 0 |
| count beyond tolerance (0.001) | 0 |
| max abs diff vs engine features | 0 |
| count beyond tolerance, engine features (0.001) | 0 |
| shape check | PASS |
```

(`expected/parity-validation-ltr_second.block.md`.)

```
| measurement | value |
|---|---|
| rows compared | 14926 |
| rows missing (engine) | 0 |
| rows missing (csv) | 0 |
| offline source | onnx |
| max abs diff vs logged features | 7.15256e-07 |
| mean abs diff vs logged features | 1.49042e-07 |
| count beyond tolerance (0.001) | 0 |
| max abs diff vs engine features | 7.15256e-07 |
| count beyond tolerance, engine features (0.001) | 0 |
| shape check | PASS |
```

(`expected/parity-validation-ltr_second_onnx.block.md`.) The engine and the native file give the same score on every one of the 14,926 validation pairs; the ONNX profile and `onnxruntime` differ by less than a millionth <!-- C14 -->.

### The global-phase file, native and as ONNX

*Every global-phase profile checked here scores what its trained file scores to within a millionth, native or ONNX.* <!-- C14 -->

`ltr_global_onnx` is the ONNX sibling of the chosen shape, built the same way `ltr_second_onnx` is, over the fifty-two-wide input this model reads.

**The global-phase ONNX sibling: validation and test in retrieval mode, test in rerank mode:**

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_onnx --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/validation-ltr_global_onnx.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global_onnx --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/test-ltr_global_onnx.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global_onnx --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/test-ltr_global_onnx-rerank.json > chapters/ch07/expected/test-ltr_global_onnx-rerank.block.md
```

- `expected/{validation,test}-ltr_global_onnx.json`, `expected/test-ltr_global_onnx-rerank.json` / `.block.md` — the global-phase ONNX sibling, retrieval mode on both splits and rerank mode on test.

**Parity, M2, all three profiles:**

```
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global --model chapters/ch07/models_native/ltr_global.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_global.json --block parity > chapters/ch07/expected/parity-validation-ltr_global.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global_200 --model chapters/ch07/models_native/ltr_global_200.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_global_200.json --block parity > chapters/ch07/expected/parity-validation-ltr_global_200.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global_onnx --model chapters/ch07/models_native/ltr_global.lgb --onnx chapters/ch07/app/models/onnx/ltr_global.onnx --check-shape --out chapters/ch07/expected/parity-validation-ltr_global_onnx.json --block parity > chapters/ch07/expected/parity-validation-ltr_global_onnx.block.md
```

- `expected/parity-validation-ltr_{global,global_200,global_onnx}.json` / `.block.md` — the parity check for the three M2 profiles, native and ONNX.

**The same comparison for the global-phase pair, both splits:**

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-global-native-vs-onnx.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-global-native-vs-onnx.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-test-global-native-vs-onnx.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-global-native-vs-onnx.block.md
```

**ONNX, the global-phase model, both splits — quality:**

```
ltr_global_onnx   ndcg@10 +0.000 [+0.000, +0.000], inside the noise   recall@100 —
```

(`expected/compare-validation-global-native-vs-onnx.block.md`; `expected/compare-test-global-native-vs-onnx.block.md` prints the identical row.) Parity:

```
| measurement | value |
|---|---|
| rows compared | 14926 |
| offline source | native |
| max abs diff vs logged features | 0 |
| count beyond tolerance (0.001) | 0 |
| shape check | PASS |
```

(Excerpt of the shared columns of `expected/parity-validation-ltr_global.block.md` and `expected/parity-validation-ltr_global_200.block.md` — both are exact, 0 of 14,926 pairs beyond tolerance, on their own files.)

```
| measurement | value |
|---|---|
| rows compared | 14926 |
| offline source | onnx |
| max abs diff vs logged features | 9.53674e-07 |
| count beyond tolerance (0.001) | 0 |
| shape check | PASS |
```

(Excerpt of `expected/parity-validation-ltr_global_onnx.block.md`.) Every global-phase profile checked here scores what its trained file scores to within a millionth, native or ONNX <!-- C14 -->.

## What each placement costs in latency and memory

*Inside the engine every second-phase model is slower than the plain first stage by up to twenty milliseconds (Vespa-reported p50 28–37 ms against 19 ms); end to end it is level with it (105.3–117.6 ms against 115.9 ms). End to end the gap disappears, and this chapter does not time the parts apart; two differences between the rows are known: the first-stage row is `phased` with its reranking switched off, so each of its 400 hits carries the cross-encoder's token field (`attribute(text_tokens)`, among the hit's match-features), which the second-phase profiles' hits do not; and the first-stage and `phased` rows were measured in an earlier session than the learned rows. Every global-phase model costs close to what `phased` already costs, because the same cross-encoder still runs for the candidates it reranks. The index, with the model files deployed beside it, settles at 1,274 MB.* <!-- C15 --> <!-- C17 -->

The placement rule in *A learned second phase against the hand-written first phase* says what each placement should cost in principle, and this section reads what each costs on one machine; the external-service cost is in *The same file behind an external service*, below.

**Latency, from the same validation reports:**

```
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/compare-validation-latency.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-latency.block.md
```

**Latency, warm, validation — cost:**

```
| run | p50 | p95 |
|---|---|---|
| first_stage | 115.9 ms | 125.8 ms |
| ltr_second_tiny | 117.6 ms | 140.0 ms |
| ltr_second | 105.3 ms | 119.9 ms |
| ltr_second_offline | 108.1 ms | 129.9 ms |
| ltr_second_mid | 111.3 ms | 128.8 ms |
| ltr_second_large | 114.6 ms | 134.5 ms |
| ltr_second_onnx | 111.1 ms | 129.4 ms |
| phased | 947.3 ms | 970.2 ms |
| ltr_global | 911.8 ms | 920.7 ms |
| ltr_global_200 | 911.7 ms | 920.3 ms |
| ltr_global_onnx | 913.1 ms | 922.3 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.
```

(`expected/compare-validation-latency.block.md` — the three `ltr_global*` rows at 10 hits, every other row at 400. Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop), each row three warm passes after a discarded one; the `first_stage` and `phased` rows were measured in an earlier session than every learned row (each report's `host.captured_at`) — your own machine will read differently.) Inside the engine every second-phase model is slower than the plain first stage by up to twenty milliseconds (Vespa-reported p50 28–37 ms against 19 ms); end to end it is level with it (105.3–117.6 ms against 115.9 ms). End to end the gap disappears, and this chapter does not time the parts apart; two differences between the rows are known: the first-stage row is `phased` with its reranking switched off, so each of its 400 hits carries the cross-encoder's token field (`attribute(text_tokens)`, among the hit's match-features), which the second-phase profiles' hits do not; and the first-stage and `phased` rows were measured in an earlier session than the learned rows. Every global-phase model costs close to what `phased` already costs — at the same response size too, in the block below — because the same cross-encoder still runs for the candidates it reranks <!-- C15 -->. (The engine-side figures are each validation report's own `latency_ms_vespa_reported`, `expected/validation-{first_stage,ltr_second*}.json`; the block prints the end-to-end ones.)

**Latency at the same response size — cost:**

```
| run | p50 | p95 |
|---|---|---|
| phased_h10 | 934.7 ms | 967.3 ms |
| ltr_global | 910.1 ms | 918.6 ms |
| ltr_global_t400 | 926.1 ms | 957.8 ms |

Warm readings. The whole query set was run once and discarded before any pass
was measured, so they describe a container whose index has already been
touched. A cold container answers its first queries more slowly; this book does
not measure by how much, or for how long.
```

(`expected/compare-validation-latency-target400.block.md` — every row at 10 hits; `phased_h10` and `ltr_global_t400` keep the union at four hundred (`--target-hits 400`), `ltr_global` being the shipped configuration run a second time. Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop), three warm passes after a discarded one — your own machine will read differently.) At ten hits and four hundred candidates each, `ltr_global_t400` reads 926.1 ms p50 and `phased_h10` 934.7 ms: the learned global phase costs close to what `phased` costs at the same response size, as it does in the block above at different ones; the shipped configuration's second run reads 910.1 ms here against 911.8 ms in the block above, the same request about seven and a half hours apart; `ltr_global_t400` was measured the day before those two, and the `phased_h10` row in an earlier session than the other two (each report's `host.captured_at`).

The global phase's chosen model, asked to rerank twenty-five candidates instead of ten, one pass: ndcg@10 **0.521** against 0.509 at the ten-hit count, p50 latency 2,160.8 ms against 911.8 ms — a higher raw score at more than twice the cost, reported on its own rather than bracketed against either row, so whether it is a real gain is not shown here (`expected/validation-ltr_global-g25.block.md`; the command is under *Reproducing the extended sweeps* in *Notes*). <!-- C15 -->

**Memory, settled, before and after the nine model files:**

```
| what | memory | how |
|---|---|---|
| the vectors, by hand | 156 MB | 101,341 x 384 x 4 bytes |
| the index, measured | 1,274 MB | settled: two readings ten minutes apart agreed |
| everything else | 1,119 MB | 7.2x the vectors |
```

(`expected/funnel/memory.block.md`, the funnel's own reading on a fresh container fed once, taken before the learned profiles and their model files were part of the package.) The index serving this chapter's nine model files and their three `onnx-model` declarations settles at 1,274 MB (*What the token storage costs: binarization and the pair of readings*), the same to the megabyte as this reading without them: the model files add nothing the memory reading shows. <!-- C17 --> Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop), one settled reading each.

## The same file behind an external service

*The same model, scored the same way, costs about six to seven extra milliseconds per query as an external round trip over scoring in place — shipping the features out and scoring them is two to three of those, the fetch's own overhead the rest.* <!-- C16 -->

**An external inference benchmark asks what a request pays for a round trip that the engine, scoring in place, never has to make.** The same trained model, scored two ways for the same candidates: once by the rank profile itself, and once by fetching the candidates' own already-computed feature values from the engine, shipping them to a small HTTP service that loads the same model file, and getting scores back. Both paths have to score the *same* model, with the *same* inputs — a benchmark that let the fetch leg also carry a feature neither path's model reads (the cross-encoder's logit, for a model that never trained on it) would be pricing a different, unrelated cost, not the round trip this comparison exists to measure.

**The logging profile the external-inference benchmark reads from (`schemas/product/features_second.profile`):** `inherits features`, replacing its match-features list with exactly the fifty-one columns `ltr_second` was trained on and never `cross_logit` — a `match-features` block in a profile that inherits another fully replaces the parent's list, so naming fewer features here means the cross-encoder genuinely never runs for a hit scored under this profile, not merely that its score goes unprinted.

**The external-inference benchmark, full validation split:**

```
.venv/bin/python chapters/ch07/benchmark_inference.py --split validation --model chapters/ch07/models_native/ltr_second.lgb --candidates 10,25,100 --passes 3 --out chapters/ch07/expected/benchmark-inference.json --block benchmark > chapters/ch07/expected/benchmark-inference.block.md
```

- `expected/benchmark-inference.json` / `.block.md` — the external-inference benchmark.

**The external-inference benchmark, full validation split — cost:**

```
| candidates (N) | fetch p50 (ms) | fetch p95 (ms) | ship+score p50 (ms) | ship+score p95 (ms) | external total p50 (ms) | in-engine p50 (ms) | in-engine p95 (ms) | bytes/request p50 |
|---|---|---|---|---|---|---|---|---|
| 10 | 73.5 ms | 79.4 ms | 2.8 ms | 3.8 ms | 76.3 ms | 69.5 ms | 73.3 ms | 6275 |
| 25 | 74.9 ms | 78.7 ms | 3.0 ms | 4.0 ms | 78.1 ms | 71.8 ms | 74.9 ms | 15603 |
| 100 | 79.5 ms | 83.5 ms | 2.0 ms | 3.7 ms | 81.8 ms | 75.1 ms | 79.4 ms | 61264 |

Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop). The mock model service runs on the host, not inside the container VM.
```

(`expected/benchmark-inference.block.md`.) The in-engine column is a request for N hits with the second phase reranking N, not the four-hundred-hit requests in the latency table of *What each placement costs in latency and memory*, so the two are not the same measurement. The same model, scored the same way, costs about six to seven extra milliseconds per query as an external round trip over scoring in place — shipping the features out and scoring them is two to three of those, the fetch's own overhead the rest <!-- C16 -->.

## What it cannot do

This chapter does not measure reranking after a distributed merge on more than one content node — the global phase's "after merging" step is explained, not demonstrated, because this book runs on a single node throughout. <!-- C18 --> Nor does its global phase do cross-document logic on content: `normalize_linear` rescales each score by the ten's minimum and maximum, and that is the only step that looks across candidates; nothing here deduplicates, diversifies or penalises one candidate for another — that use of the global phase is not attempted or measured. It does not measure late interaction reading anything beyond the title — `colbert` is built from `title` alone, and whether a bullets-length late-interaction field would behave the way the cross-encoder's did is not tried. <!-- C18 --> `text_tokens` stops at the bullets; whether the description would add anything is not measured here. <!-- C18 -->

The funnel's gain shrinks on the split nothing was chosen on: `phased` beats the first stage by +0.021 [+0.013, +0.028] on validation and by +0.010 [+0.004, +0.016] on test, real both times, half the size. <!-- C8 -->

The second-phase model, on its own, does not clear the plain first stage by a real margin on the split that was never used to choose it — test reads **+0.005 [-0.002, +0.013], inside the noise** (`expected/compare-test-vs-first-stage.block.md`) — even though the same model, on the task the training log itself describes, clears it real on both splits <!-- C10 -->. The fully learned funnel does not beat the hand-tuned one it replaces by a margin either split can call real; it is level with it, not ahead of it, within what 735 and 1,050 queries can tell apart <!-- C10 -->. And a small tree gives scores that print the same to candidates that are not identical — the order among a tie is not the model's choice and is not guaranteed <!-- C13 -->.

Every cost figure — latency, feed, memory — is one machine's, Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop); yours will differ.

## Take-aways

What a reranker is given to read matters as much as how many candidates it gets: the same cross-encoder model adds nothing over the second phase alone when it reads only the title the cheap phase already scored, and does add when it reads the title with the bullets, text no earlier stage scored. <!-- C2 --> A reranker only helps once its score is added to what came before it, not used to replace it — the same MaxSim score that never beats reranking nothing when it replaces the fused first phase wins from twenty-five candidates onward when it is added to that first phase instead, at a scale chosen by hand because the second phase has no view of the whole candidate set to normalise against. <!-- C3 --> <!-- C4 --> Once the score is carried forward, late interaction's curve has a knee — a count decided by watching quality stop climbing — while the cross-encoder's curve is still climbing at every count this chapter measured, so its count of ten is the best row of the core grid (0, 5, 10), not a point where quality stopped. <!-- C5 --> <!-- C1 --> The rerankers' inputs are not free before a query runs: the three indexing-time fields settle at about 342 MB over chapter 6's index. <!-- C6 --> Handed to a learned model, the rerankers' scores make the win come out where fifty text features alone did not — real on validation in the second phase, real on both splits once the cross-encoder's logit is in, level with the hand-tuned funnel. <!-- C10 --> Checking whether the engine is scoring the file you think it is — the same trees loaded from LightGBM's own save file, an ONNX export — is a narrow, answerable question, and both checks here came back clean; the same file behind an external service costs about six to seven extra milliseconds per query instead <!-- C14 --> <!-- C16 -->. What this chapter did not try — training against everything the engine actually retrieves, not only what a person judged — is the next place this data points, and the next chapter turns to a different question again: not which document ranks first, but which documents are allowed to be seen at all.

## Notes

### Run sheet

These commands, run in this order after either bootstrap, write every report and block under `expected/` and `expected/funnel/` that the sections above cite, except: `expected/feed.json`, written by the bootstrap's own feed; the reports under *Reproducing the extended sweeps* and *Our own measurements beyond the path*, below, written by the commands shown there; and `expected/funnel/memory-other-containers.md`, a hand-written note. `chapters/ch07/COMMANDS.md` lists the same commands, each followed by the file it wrote. Its `## Core` section holds every command below except the three `features_log.py` runs, the two `w_cross` commands (under its funnel `## Extended` section) and the four second-phase-alone commands (under its section on the second phase alone), and it adds the two bootstrap runs, a `vespa deploy` of this chapter's package and a `deployed.py` stamp, which `./bootstrap.sh ch07` already does for you. The memory reading comes first, on the idle container straight after the bootstrap's feed, before any query runs.

Every command below writes the file named on the line above it. Every report states `build`, `deployed_embedders` and `host`; the memory report additionally states `settled`.

```
# [What the token storage costs: binarization and the pair of readings] → writes expected/memory.json
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch07/expected/memory.json
# [What the token storage costs: binarization and the pair of readings] → writes expected/memory.block.md
.venv/bin/python shared/tools/memory.py --from chapters/ch07/expected/memory.json > chapters/ch07/expected/memory.block.md
# [A second phase that replaces the first-phase score, or adds to it] → writes expected/funnel/validation-weight-sim.json
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.002 0.005 0.01 0.02 0.05 --second 100 --global 0 --passes 1 --out chapters/ch07/expected/funnel/validation-weight-sim.json
# [A second phase that replaces the first-phase score, or adds to it] → writes expected/funnel/validation-weight-sim.block.md
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.002 0.005 0.01 0.02 0.05 --from chapters/ch07/expected/funnel/validation-weight-sim.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-sim.block.md
# [How many candidates the second phase reranks] → writes expected/funnel/validation-rerank-colbert.json
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --param 'input.query(w_sim)=0.002' --out chapters/ch07/expected/funnel/validation-rerank-colbert.json
# [How many candidates the second phase reranks] → writes expected/funnel/validation-rerank-colbert.block.md
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --from chapters/ch07/expected/funnel/validation-rerank-colbert.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-colbert.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/validation-hybrid_linear.json, expected/funnel/validation-hybrid_linear.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 400 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/validation-hybrid_linear.json > chapters/ch07/expected/funnel/validation-hybrid_linear.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/test-hybrid_linear.json, expected/funnel/test-hybrid_linear.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 400 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/test-hybrid_linear.json > chapters/ch07/expected/funnel/test-hybrid_linear.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/validation-hybrid_rrf.json, expected/funnel/validation-hybrid_rrf.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_rrf --hits 400 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/validation-hybrid_rrf.json > chapters/ch07/expected/funnel/validation-hybrid_rrf.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/test-hybrid_rrf.json, expected/funnel/test-hybrid_rrf.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_rrf --hits 400 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/test-hybrid_rrf.json > chapters/ch07/expected/funnel/test-hybrid_rrf.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/validation-semantic.json, expected/funnel/validation-semantic.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever semantic --ranking semantic --hits 400 --label semantic --block headline --out chapters/ch07/expected/funnel/validation-semantic.json > chapters/ch07/expected/funnel/validation-semantic.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/test-semantic.json, expected/funnel/test-semantic.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever semantic --ranking semantic --hits 400 --label semantic --block headline --out chapters/ch07/expected/funnel/test-semantic.json > chapters/ch07/expected/funnel/test-semantic.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/validation-bm25_tuned.json, expected/funnel/validation-bm25_tuned.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever lexical --ranking bm25_tuned --hits 400 --label bm25_tuned --block headline --out chapters/ch07/expected/funnel/validation-bm25_tuned.json > chapters/ch07/expected/funnel/validation-bm25_tuned.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/test-bm25_tuned.json, expected/funnel/test-bm25_tuned.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever lexical --ranking bm25_tuned --hits 400 --label bm25_tuned --block headline --out chapters/ch07/expected/funnel/test-bm25_tuned.json > chapters/ch07/expected/funnel/test-bm25_tuned.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/validation-first_stage.json, expected/funnel/validation-first_stage.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/funnel/validation-first_stage.json > chapters/ch07/expected/funnel/validation-first_stage.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/test-first_stage.json, expected/funnel/test-first_stage.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/funnel/test-first_stage.json > chapters/ch07/expected/funnel/test-first_stage.block.md
# [A second phase that replaces the first-phase score, or adds to it] → writes expected/funnel/validation-weight-sim-fine.json
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.001 0.002 0.003 0.005 --second 100 --global 0 --passes 1 --out chapters/ch07/expected/funnel/validation-weight-sim-fine.json
# [A second phase that replaces the first-phase score, or adds to it] → writes expected/funnel/validation-weight-sim-fine.block.md
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_sim --values 0 0.001 0.002 0.003 0.005 --from chapters/ch07/expected/funnel/validation-weight-sim-fine.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-sim-fine.block.md
# [Blending the cross-encoder's score with the second-phase order] → writes expected/funnel/validation-weight-cross.json
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_cross --values 0 0.3 0.5 0.7 1.0 --second 25 --global 10 --passes 1 --param 'input.query(w_sim)=0.002' --out chapters/ch07/expected/funnel/validation-weight-cross.json
# [Blending the cross-encoder's score with the second-phase order] → writes expected/funnel/validation-weight-cross.block.md
.venv/bin/python chapters/ch07/weight_sweep.py --split validation --input w_cross --values 0 0.3 0.5 0.7 1.0 --from chapters/ch07/expected/funnel/validation-weight-cross.json --block weight-sweep > chapters/ch07/expected/funnel/validation-weight-cross.block.md
# [Where the cross-encoder's cost falls, and how many candidates it gets] → writes expected/funnel/validation-rerank-cross.json
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --counts 0 5 10 --reference-count 10 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-rerank-cross.json
# [Where the cross-encoder's cost falls, and how many candidates it gets] → writes expected/funnel/validation-rerank-cross.block.md
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --from chapters/ch07/expected/funnel/validation-rerank-cross.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-cross.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/validation-phased.json, expected/funnel/validation-phased.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/validation-phased.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/test-phased.json, expected/funnel/test-phased.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/test-phased.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/validation-phased_title.json, expected/funnel/validation-phased_title.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased_title --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased_title --block headline --out chapters/ch07/expected/funnel/validation-phased_title.json > chapters/ch07/expected/funnel/validation-phased_title.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/test-phased_title.json, expected/funnel/test-phased_title.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased_title --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased_title --block headline --out chapters/ch07/expected/funnel/test-phased_title.json > chapters/ch07/expected/funnel/test-phased_title.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/validation-phased-maxsim-only.json, expected/funnel/validation-phased-maxsim-only.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --param ranking.globalPhase.rerankCount=0 --label phased_maxsim_only --block headline --out chapters/ch07/expected/funnel/validation-phased-maxsim-only.json > chapters/ch07/expected/funnel/validation-phased-maxsim-only.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/test-phased-maxsim-only.json, expected/funnel/test-phased-maxsim-only.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --param ranking.globalPhase.rerankCount=0 --label phased_maxsim_only --block headline --out chapters/ch07/expected/funnel/test-phased-maxsim-only.json > chapters/ch07/expected/funnel/test-phased-maxsim-only.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/compare-validation-evaluations.json, expected/funnel/compare-validation-evaluations.block.md
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/funnel/compare-validation-evaluations.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-evaluations.block.md
# [Where late interaction's cost falls] → writes expected/funnel/compare-validation-latency.json, expected/funnel/compare-validation-latency.block.md
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/funnel/compare-validation-latency.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-latency.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/compare-validation-vs-first-stage.json, expected/funnel/compare-validation-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/funnel/compare-validation-vs-first-stage.json chapters/ch07/expected/funnel/validation-bm25_tuned.json chapters/ch07/expected/funnel/validation-semantic.json chapters/ch07/expected/funnel/validation-hybrid_rrf.json chapters/ch07/expected/funnel/validation-hybrid_linear.json chapters/ch07/expected/funnel/validation-first_stage.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-vs-first-stage.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/compare-validation-phased-vs-title.json, expected/funnel/compare-validation-phased-vs-title.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_title --out chapters/ch07/expected/funnel/compare-validation-phased-vs-title.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-phased-vs-title.block.md
# [Every profile on both splits, test reported once] → writes expected/funnel/compare-test-evaluations.json, expected/funnel/compare-test-evaluations.block.md
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/funnel/compare-test-evaluations.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-evaluations.block.md
# [Where late interaction's cost falls] → writes expected/funnel/compare-test-latency.json, expected/funnel/compare-test-latency.block.md
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/funnel/compare-test-latency.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-latency.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/compare-test-vs-first-stage.json, expected/funnel/compare-test-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/funnel/compare-test-vs-first-stage.json chapters/ch07/expected/funnel/test-bm25_tuned.json chapters/ch07/expected/funnel/test-semantic.json chapters/ch07/expected/funnel/test-hybrid_rrf.json chapters/ch07/expected/funnel/test-hybrid_linear.json chapters/ch07/expected/funnel/test-first_stage.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-vs-first-stage.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/compare-test-phased-vs-title.json, expected/funnel/compare-test-phased-vs-title.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_title --out chapters/ch07/expected/funnel/compare-test-phased-vs-title.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-phased-vs-title.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/compare-validation-vs-maxsim-only.json, expected/funnel/compare-validation-vs-maxsim-only.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_maxsim_only --out chapters/ch07/expected/funnel/compare-validation-vs-maxsim-only.json chapters/ch07/expected/funnel/validation-phased-maxsim-only.json chapters/ch07/expected/funnel/validation-phased_title.json chapters/ch07/expected/funnel/validation-phased.json > chapters/ch07/expected/funnel/compare-validation-vs-maxsim-only.block.md
# [What the cross-encoder is given to read] → writes expected/funnel/compare-test-vs-maxsim-only.json, expected/funnel/compare-test-vs-maxsim-only.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_maxsim_only --out chapters/ch07/expected/funnel/compare-test-vs-maxsim-only.json chapters/ch07/expected/funnel/test-phased-maxsim-only.json chapters/ch07/expected/funnel/test-phased_title.json chapters/ch07/expected/funnel/test-phased.json > chapters/ch07/expected/funnel/compare-test-vs-maxsim-only.block.md
# [The funnel's budget, stage by stage] → writes expected/funnel/validation-funnel-budget.json
.venv/bin/python chapters/ch07/funnel_budget.py --split validation --second 25 --global 10 --hits 400 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-funnel-budget.json
# [The funnel's budget, stage by stage] → writes expected/funnel/validation-funnel-budget.block.md
.venv/bin/python chapters/ch07/funnel_budget.py --split validation --from chapters/ch07/expected/funnel/validation-funnel-budget.json --block funnel-budget > chapters/ch07/expected/funnel/validation-funnel-budget.block.md
# [Who moved into the top ten] → writes expected/funnel/validation-wider-net.json
.venv/bin/python chapters/ch07/wider_net.py --split validation --profiles phased hybrid_linear hybrid_rrf semantic --alpha 0.3 --out chapters/ch07/expected/funnel/validation-wider-net.json
# [Who moved into the top ten] → writes expected/funnel/validation-wider-net.block.md
.venv/bin/python chapters/ch07/wider_net.py --from chapters/ch07/expected/funnel/validation-wider-net.json --block wider-net > chapters/ch07/expected/funnel/validation-wider-net.block.md
# [Who moved into the top ten] → writes expected/funnel/test-wider-net.json
.venv/bin/python chapters/ch07/wider_net.py --split test --profiles phased hybrid_linear hybrid_rrf semantic --alpha 0.3 --out chapters/ch07/expected/funnel/test-wider-net.json
# [Who moved into the top ten] → writes expected/funnel/test-wider-net.block.md
.venv/bin/python chapters/ch07/wider_net.py --from chapters/ch07/expected/funnel/test-wider-net.json --block wider-net > chapters/ch07/expected/funnel/test-wider-net.block.md
# [Three scores on three scales, one worked query] → writes expected/funnel/features-running-shoes-phased.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking phased --hits 10 --block features --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' > chapters/ch07/expected/funnel/features-running-shoes-phased.block.md
# [Three scores on three scales, one worked query] → writes expected/funnel/features-running-shoes-phased_title.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking phased_title --hits 10 --block features --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' > chapters/ch07/expected/funnel/features-running-shoes-phased_title.block.md
# [Three scores on three scales, one worked query] → writes expected/funnel/features-running-shoes-phased_replace.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking phased_replace --hits 10 --block features --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' > chapters/ch07/expected/funnel/features-running-shoes-phased_replace.block.md
# [Three scores on three scales, one worked query] → writes expected/funnel/features-running-shoes-hybrid_linear.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking hybrid_linear --hits 10 --param 'input.query(alpha)=0.3' --block features > chapters/ch07/expected/funnel/features-running-shoes-hybrid_linear.block.md
# [A learned second phase against the hand-written first phase] → writes expected/features-train.json
.venv/bin/python chapters/ch06/features_log.py --split train --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/features-train.json
# [A learned second phase against the hand-written first phase] → writes expected/features-validation.json
.venv/bin/python chapters/ch06/features_log.py --split validation --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/features-validation.json
# [A learned second phase against the hand-written first phase] → writes expected/features-test.json
.venv/bin/python chapters/ch06/features_log.py --split test --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/features-test.json
# [A learned second phase against the hand-written first phase] → writes expected/validation-first_stage.json, expected/validation-first_stage.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/validation-first_stage.json > chapters/ch07/expected/validation-first_stage.block.md
# [A learned second phase against the hand-written first phase] → writes expected/test-first_stage.json, expected/test-first_stage.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/test-first_stage.json > chapters/ch07/expected/test-first_stage.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-first_stage-rerank.json, expected/validation-first_stage-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/validation-first_stage-rerank.json > chapters/ch07/expected/validation-first_stage-rerank.block.md
# [A learned second phase against the hand-written first phase] → writes expected/test-first_stage-rerank.json, expected/test-first_stage-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --param 'ranking.rerankCount=0' --param 'ranking.globalPhase.rerankCount=0' --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label first_stage --block headline --out chapters/ch07/expected/test-first_stage-rerank.json > chapters/ch07/expected/test-first_stage-rerank.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-phased.json, expected/validation-phased.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/validation-phased.json > chapters/ch07/expected/validation-phased.block.md
# [A learned second phase against the hand-written first phase] → writes expected/test-phased.json, expected/test-phased.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/test-phased.json > chapters/ch07/expected/test-phased.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-phased-rerank.json, expected/validation-phased-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/validation-phased-rerank.json > chapters/ch07/expected/validation-phased-rerank.block.md
# [A learned second phase against the hand-written first phase] → writes expected/test-phased-rerank.json, expected/test-phased-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased --block headline --out chapters/ch07/expected/test-phased-rerank.json > chapters/ch07/expected/test-phased-rerank.block.md
# [A learned second phase against the hand-written first phase] → writes expected/train-second.json, app/models/ltr_second.json, models_native/ltr_second.lgb
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 100 --out chapters/ch07/expected/train-second.json --model-out chapters/ch07/app/models/ltr_second.json --native-out chapters/ch07/models_native/ltr_second.lgb
# [A learned second phase against the hand-written first phase] → writes expected/train-second-offline.json, app/models/ltr_second_offline.json, models_native/ltr_second_offline.lgb
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --grid --out chapters/ch07/expected/train-second-offline.json --model-out chapters/ch07/app/models/ltr_second_offline.json --native-out chapters/ch07/models_native/ltr_second_offline.lgb
# [A learned second phase against the hand-written first phase] → writes expected/train-second-tiny.json, app/models/ltr_second_tiny.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 50 --out chapters/ch07/expected/train-second-tiny.json --model-out chapters/ch07/app/models/ltr_second_tiny.json
# [A learned second phase against the hand-written first phase] → writes expected/train-second-mid.json, app/models/ltr_second_mid.json
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 15 --rounds 200 --out chapters/ch07/expected/train-second-mid.json --model-out chapters/ch07/app/models/ltr_second_mid.json
# [A fully learned funnel against the hand-tuned one] → writes expected/train-global.json, app/models/ltr_global.json, models_native/ltr_global.lgb
.venv/bin/python chapters/ch06/train_ltr.py --split train --model global --grid --out chapters/ch07/expected/train-global.json --model-out chapters/ch07/app/models/ltr_global.json --native-out chapters/ch07/models_native/ltr_global.lgb
# [A fully learned funnel against the hand-tuned one] → writes expected/train-global-200.json, app/models/ltr_global_200.json, models_native/ltr_global_200.lgb
.venv/bin/python chapters/ch06/train_ltr.py --split train --model global --leaves 3 --rounds 200 --out chapters/ch07/expected/train-global-200.json --model-out chapters/ch07/app/models/ltr_global_200.json --native-out chapters/ch07/models_native/ltr_global_200.lgb
# [Whether the engine scores the file you trained] → writes app/models/onnx/ltr_second.onnx, expected/export-second.json
.venv/bin/python chapters/ch07/export_onnx.py --model chapters/ch07/models_native/ltr_second.lgb --out chapters/ch07/app/models/onnx/ltr_second.onnx --out-report chapters/ch07/expected/export-second.json
# [Whether the engine scores the file you trained] → writes app/models/onnx/ltr_global.onnx, expected/export-global.json
.venv/bin/python chapters/ch07/export_onnx.py --model chapters/ch07/models_native/ltr_global.lgb --out chapters/ch07/app/models/onnx/ltr_global.onnx --out-report chapters/ch07/expected/export-global.json
# [A learned second phase against the hand-written first phase] → writes expected/validation-ltr_second_tiny.json, expected/validation-ltr_second_tiny.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_tiny --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_tiny --block headline --out chapters/ch07/expected/validation-ltr_second_tiny.json > chapters/ch07/expected/validation-ltr_second_tiny.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-ltr_second.json, expected/validation-ltr_second.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/validation-ltr_second.json > chapters/ch07/expected/validation-ltr_second.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-ltr_second_offline.json, expected/validation-ltr_second_offline.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_offline --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_offline --block headline --out chapters/ch07/expected/validation-ltr_second_offline.json > chapters/ch07/expected/validation-ltr_second_offline.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-ltr_second_mid.json, expected/validation-ltr_second_mid.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_mid --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_mid --block headline --out chapters/ch07/expected/validation-ltr_second_mid.json > chapters/ch07/expected/validation-ltr_second_mid.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-ltr_second_large.json, expected/validation-ltr_second_large.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_large --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_large --block headline --out chapters/ch07/expected/validation-ltr_second_large.json > chapters/ch07/expected/validation-ltr_second_large.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-ltr_second_onnx.json, expected/validation-ltr_second_onnx.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_onnx --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/validation-ltr_second_onnx.json > chapters/ch07/expected/validation-ltr_second_onnx.block.md
# [A learned second phase against the hand-written first phase] → writes expected/test-ltr_second.json, expected/test-ltr_second.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/test-ltr_second.json > chapters/ch07/expected/test-ltr_second.block.md
# [A learned second phase against the hand-written first phase] → writes expected/test-ltr_second_onnx.json, expected/test-ltr_second_onnx.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second_onnx --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/test-ltr_second_onnx.json > chapters/ch07/expected/test-ltr_second_onnx.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-ltr_second-rerank.json, expected/validation-ltr_second-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/validation-ltr_second-rerank.json > chapters/ch07/expected/validation-ltr_second-rerank.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-ltr_second_onnx-rerank.json, expected/validation-ltr_second_onnx-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_onnx --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/validation-ltr_second_onnx-rerank.json > chapters/ch07/expected/validation-ltr_second_onnx-rerank.block.md
# [A learned second phase against the hand-written first phase] → writes expected/test-ltr_second-rerank.json, expected/test-ltr_second-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second --block headline --out chapters/ch07/expected/test-ltr_second-rerank.json > chapters/ch07/expected/test-ltr_second-rerank.block.md
# [A learned second phase against the hand-written first phase] → writes expected/test-ltr_second_onnx-rerank.json, expected/test-ltr_second_onnx-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_second_onnx --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_onnx --block headline --out chapters/ch07/expected/test-ltr_second_onnx-rerank.json > chapters/ch07/expected/test-ltr_second_onnx-rerank.block.md
# [A learned second phase against the hand-written first phase] → writes expected/validation-ltr_second_offline-rerank.json, expected/validation-ltr_second_offline-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_second_offline --mode rerank --passes 1 --hits 400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_second_offline --block headline --out chapters/ch07/expected/validation-ltr_second_offline-rerank.json > chapters/ch07/expected/validation-ltr_second_offline-rerank.block.md
# [The second-phase file, native and as ONNX] → writes expected/compare-validation-native-vs-onnx.json, expected/compare-validation-native-vs-onnx.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-validation-native-vs-onnx.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_onnx.json > chapters/ch07/expected/compare-validation-native-vs-onnx.block.md
# [The second-phase file, native and as ONNX] → writes expected/compare-test-native-vs-onnx.json, expected/compare-test-native-vs-onnx.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-test-native-vs-onnx.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_second_onnx.json > chapters/ch07/expected/compare-test-native-vs-onnx.block.md
# [The second-phase file, native and as ONNX] → writes expected/parity-validation-ltr_second.json, expected/parity-validation-ltr_second.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_second --model chapters/ch07/models_native/ltr_second.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_second.json --block parity > chapters/ch07/expected/parity-validation-ltr_second.block.md
# [The second-phase file, native and as ONNX] → writes expected/parity-validation-ltr_second_onnx.json, expected/parity-validation-ltr_second_onnx.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_second_onnx --model chapters/ch07/models_native/ltr_second.lgb --onnx chapters/ch07/app/models/onnx/ltr_second.onnx --check-shape --out chapters/ch07/expected/parity-validation-ltr_second_onnx.json --block parity > chapters/ch07/expected/parity-validation-ltr_second_onnx.block.md
# [A learned second phase against the hand-written first phase] → writes expected/train-second-importance.block.md
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-second.json --block importance > chapters/ch07/expected/train-second-importance.block.md
# [Inside the trained model: its shape] → writes expected/train-second-grid.block.md
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-second-offline.json --block grid > chapters/ch07/expected/train-second-grid.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/train-global-importance.block.md
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-global.json --block importance > chapters/ch07/expected/train-global-importance.block.md
# [The second global shape, and the tie-break] → writes expected/train-global-grid.block.md
.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch07/expected/train-global.json --block grid > chapters/ch07/expected/train-global-grid.block.md
# [What a small tree does to ties] → writes expected/features-running-shoes-ltr_second.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking ltr_second --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' --param 'timeout=10s' --hits 10 --block features > chapters/ch07/expected/features-running-shoes-ltr_second.block.md
# [What a small tree does to ties] → writes expected/features-running-shoes-ltr_second_large.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking ltr_second_large --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' --param 'timeout=10s' --hits 10 --block features > chapters/ch07/expected/features-running-shoes-ltr_second_large.block.md
# [What a small tree does to ties] → writes expected/features-running-shoes-ltr_global.block.md
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking ltr_global --param 'input.query(qt)=embed(colbert, "running shoes")' --param 'input.query(qt_cross)=embed(tokenizer, "running shoes")' --param 'timeout=10s' --hits 10 --block features > chapters/ch07/expected/features-running-shoes-ltr_global.block.md
# [The same file behind an external service] → writes expected/benchmark-inference.json, expected/benchmark-inference.block.md
.venv/bin/python chapters/ch07/benchmark_inference.py --split validation --model chapters/ch07/models_native/ltr_second.lgb --candidates 10,25,100 --passes 3 --out chapters/ch07/expected/benchmark-inference.json --block benchmark > chapters/ch07/expected/benchmark-inference.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/validation-ltr_global.json, expected/validation-ltr_global.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/validation-ltr_global.json > chapters/ch07/expected/validation-ltr_global.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/validation-ltr_global_200.json, expected/validation-ltr_global_200.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_200 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_200 --block headline --out chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/validation-ltr_global_200.block.md
# [The second global shape, and the tie-break] → writes expected/compare-validation-global-shapes.json, expected/compare-validation-global-shapes.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-global-shapes.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/compare-validation-global-shapes.block.md
# [The second global shape, and the tie-break] → writes expected/compare-validation-global-tiebreak.json, expected/compare-validation-global-tiebreak.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-global-tiebreak.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json > chapters/ch07/expected/compare-validation-global-tiebreak.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/test-ltr_global.json, expected/test-ltr_global.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/test-ltr_global.json > chapters/ch07/expected/test-ltr_global.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/test-ltr_global-rerank.json, expected/test-ltr_global-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/test-ltr_global-rerank.json > chapters/ch07/expected/test-ltr_global-rerank.block.md
# [The global-phase file, native and as ONNX] → writes expected/validation-ltr_global_onnx.json, expected/validation-ltr_global_onnx.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_onnx --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/validation-ltr_global_onnx.block.md
# [The global-phase file, native and as ONNX] → writes expected/test-ltr_global_onnx.json, expected/test-ltr_global_onnx.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global_onnx --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/test-ltr_global_onnx.block.md
# [The global-phase file, native and as ONNX] → writes expected/test-ltr_global_onnx-rerank.json, expected/test-ltr_global_onnx-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global_onnx --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/test-ltr_global_onnx-rerank.json > chapters/ch07/expected/test-ltr_global_onnx-rerank.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/validation-ltr_global-rerank.json, expected/validation-ltr_global-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global --block headline --out chapters/ch07/expected/validation-ltr_global-rerank.json > chapters/ch07/expected/validation-ltr_global-rerank.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/validation-ltr_global_200-rerank.json, expected/validation-ltr_global_200-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_200 --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_200 --block headline --out chapters/ch07/expected/validation-ltr_global_200-rerank.json > chapters/ch07/expected/validation-ltr_global_200-rerank.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/validation-ltr_global_onnx-rerank.json, expected/validation-ltr_global_onnx-rerank.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global_onnx --mode rerank --passes 1 --hits 10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_onnx --block headline --out chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/validation-ltr_global_onnx-rerank.block.md
# [The global-phase file, native and as ONNX] → writes expected/parity-validation-ltr_global.json, expected/parity-validation-ltr_global.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global --model chapters/ch07/models_native/ltr_global.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_global.json --block parity > chapters/ch07/expected/parity-validation-ltr_global.block.md
# [The global-phase file, native and as ONNX] → writes expected/parity-validation-ltr_global_200.json, expected/parity-validation-ltr_global_200.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global_200 --model chapters/ch07/models_native/ltr_global_200.lgb --check-shape --out chapters/ch07/expected/parity-validation-ltr_global_200.json --block parity > chapters/ch07/expected/parity-validation-ltr_global_200.block.md
# [The global-phase file, native and as ONNX] → writes expected/parity-validation-ltr_global_onnx.json, expected/parity-validation-ltr_global_onnx.block.md
.venv/bin/python chapters/ch07/test_model_parity.py --split validation --profile ltr_global_onnx --model chapters/ch07/models_native/ltr_global.lgb --onnx chapters/ch07/app/models/onnx/ltr_global.onnx --check-shape --out chapters/ch07/expected/parity-validation-ltr_global_onnx.json --block parity > chapters/ch07/expected/parity-validation-ltr_global_onnx.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-validation-vs-phased.json, expected/compare-validation-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-vs-phased.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-vs-phased.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-test-vs-phased.json, expected/compare-test-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-test-vs-phased.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-vs-phased.block.md
# [Inside the trained model: its shape] → writes expected/compare-validation-vs-first-stage.json, expected/compare-validation-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-validation-vs-first-stage.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-vs-first-stage.block.md
# [Inside the trained model: its shape] → writes expected/compare-validation-second-vs-tiny.json, expected/compare-validation-second-vs-tiny.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-validation-second-vs-tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_tiny.json > chapters/ch07/expected/compare-validation-second-vs-tiny.block.md
# [A learned second phase against the hand-written first phase] → writes expected/compare-test-vs-first-stage.json, expected/compare-test-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-test-vs-first-stage.json chapters/ch07/expected/test-first_stage.json chapters/ch07/expected/test-ltr_second.json chapters/ch07/expected/test-ltr_second_onnx.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-vs-first-stage.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-validation-global-vs-second.json, expected/compare-validation-global-vs-second.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_second --out chapters/ch07/expected/compare-validation-global-vs-second.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_global.json > chapters/ch07/expected/compare-validation-global-vs-second.block.md
# [The global-phase file, native and as ONNX] → writes expected/compare-validation-global-native-vs-onnx.json, expected/compare-validation-global-native-vs-onnx.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-global-native-vs-onnx.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-global-native-vs-onnx.block.md
# [The global-phase file, native and as ONNX] → writes expected/compare-test-global-native-vs-onnx.json, expected/compare-test-global-native-vs-onnx.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-test-global-native-vs-onnx.json chapters/ch07/expected/test-ltr_global.json chapters/ch07/expected/test-ltr_global_onnx.json > chapters/ch07/expected/compare-test-global-native-vs-onnx.block.md
# [A learned second phase against the hand-written first phase] → writes expected/compare-validation-rerank-vs-first-stage.json, expected/compare-validation-rerank-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-validation-rerank-vs-first-stage.json chapters/ch07/expected/validation-first_stage-rerank.json chapters/ch07/expected/validation-ltr_second-rerank.json chapters/ch07/expected/validation-ltr_second_onnx-rerank.json chapters/ch07/expected/validation-ltr_second_offline-rerank.json chapters/ch07/expected/validation-ltr_global-rerank.json chapters/ch07/expected/validation-ltr_global_200-rerank.json chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-validation-rerank-vs-first-stage.block.md
# [A learned second phase against the hand-written first phase] → writes expected/compare-test-rerank-vs-first-stage.json, expected/compare-test-rerank-vs-first-stage.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage --out chapters/ch07/expected/compare-test-rerank-vs-first-stage.json chapters/ch07/expected/test-first_stage-rerank.json chapters/ch07/expected/test-ltr_second-rerank.json chapters/ch07/expected/test-ltr_second_onnx-rerank.json chapters/ch07/expected/test-ltr_global-rerank.json chapters/ch07/expected/test-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-test-rerank-vs-first-stage.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-validation-rerank-vs-phased.json, expected/compare-validation-rerank-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-rerank-vs-phased.json chapters/ch07/expected/validation-phased-rerank.json chapters/ch07/expected/validation-ltr_global-rerank.json chapters/ch07/expected/validation-ltr_global_200-rerank.json chapters/ch07/expected/validation-ltr_global_onnx-rerank.json > chapters/ch07/expected/compare-validation-rerank-vs-phased.block.md
# [A learned second phase against the hand-written first phase] → writes expected/compare-validation-evaluations.json, expected/compare-validation-evaluations.block.md
.venv/bin/python shared/tools/compare.py --block evaluations --out chapters/ch07/expected/compare-validation-evaluations.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-evaluations.block.md
# [What each placement costs in latency and memory] → writes expected/compare-validation-latency.json, expected/compare-validation-latency.block.md
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/compare-validation-latency.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json > chapters/ch07/expected/compare-validation-latency.block.md
```

### What goes wrong, and how you would know

- **A bare `curl` against `phased` at Vespa's default timeout runs out of budget.** `query.py` and `evaluate.py` both send a 30-second request timeout on every call, which is enough for even the slowest `phased` request measured in this chapter; a hand-typed `curl` with no `timeout` parameter uses Vespa's own default instead, and a `phased` request over even a handful of candidates can return `"code":12,"summary":"Timed out","message":"No time left to get summaries"` — the ranking itself completes, only the summary fetch runs out of budget. Add `&timeout=10s` (or more) to any raw request against `phased` or `phased_title`.
- **Two knobs, one silent failure mode.** `ranking.rerankCount` and `ranking.globalPhase.rerankCount` each override a different phase; sending the wrong one for the phase you mean to sweep is accepted without error: the phase you meant stays at its own default while the sweep moves whatever the wrong knob reaches — on `phased`, the other phase's count, a plausible curve about the wrong reranker. Nothing in the response says which knob, if either, was read.
- **`w_sim` and `w_cross` are accepted by every profile that declares them and silently ignored by ones that do not.** Sending `input.query(w_sim)=...` to `hybrid_rrf` or `hybrid_linear`, which never declare that input, has no effect and no error — the same silent-no-op class chapter 5's own `alpha` already has for `hybrid_rrf`.
- **The weight-sweep blocks print no p95/p99.** `weight_sweep.py` runs a single pass by design — quality, not latency, decides a weight — so its blocks print a p50 for reference and no multi-pass latency reading; the count-sweep (`rerank_sweep.py`), funnel-budget and latency blocks print p95, and only the count-sweep blocks print p99 (the funnel-budget and profile reports carry it in their JSON).
- **A bare `curl` against an `ltr_global*` profile at Vespa's default timeout runs out of budget**, the same way `phased` does — add `&timeout=10s` or more to any hand-typed request against a profile whose global phase reads `cross_logit`.
- **A profile whose global phase exposes a model's score as a match-feature has to be asked for the number of hits that phase actually reranks, not more** — asking for more hits than the phase reranks multiplies the cross-encoder's cost without changing which candidates are reranked.
- **A request that leaves `input.query(qt_cross)` or `input.query(qt)` out still answers**: without `qt_cross`, a `cross_logit` computed against an empty query; without `qt`, `max_sim` 0 on every hit and a different top of the list — a number, not an error, either way (`features_log.py` refuses such a request; a hand-typed one is not refused).
- **The offline grid's own best shape is not the engine's** — reading the offline table alone, without the engine rows beside it, would have picked a shape this chapter's own measurements show inside the noise against the first stage, where the engine's own pick is a real gain.
- **One slow query ends a long evaluation, and the run does not resume.** `evaluate.py` waits for each answer for 35 seconds, the client's own limit (`shared/tools/query.py`: the 30-second request timeout plus five); if one query of a pass gets no answer in that time — a stall on the host, not a ranking error — the run stops with a `ReadTimeout` and exit status 1 and writes no report: the previous report at its `--out` path stays in place, and the `.block.md` the command redirects into is left empty. The tool has no resume, so run the same command again, from the start, before any `compare.py` command that reads its file — otherwise the comparison reads the old report.

### Reproducing the extended sweeps

These are this chapter's own measurements, one machine, marked with how long they took here — not part of the path above, and not needed to reach any weight or count this chapter chose; three sections above quote a row from these and say so.

```
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --profile phased_replace --out chapters/ch07/expected/funnel/validation-rerank-colbert-replace.json
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase second --profile phased_replace --from chapters/ch07/expected/funnel/validation-rerank-colbert-replace.json --block rerank-sweep > chapters/ch07/expected/funnel/validation-rerank-colbert-replace.block.md
```

The full `phased_replace` curve behind *A second phase that replaces the first-phase score, or adds to it* above — wall time not recorded separately for this sweep. Its timings came from their own run: its count-0 row reads 97.0 ms where the same count in *How many candidates the second phase reranks* reads 115.0 ms. At count 0 the two profiles compute the same features; what differs is what each returns with every hit — `phased_replace` and `phased_title` carry `title_tokens` (96 values per hit) where `phased` carries `text_tokens` (256) — the likely cause, which this chapter does not time apart. Read this table's timings only against each other:

```
_Profile `phased_replace`, phase `second` (`ranking.rerankCount`), candidate depth 400, other phase (`ranking.globalPhase.rerankCount`) pinned at 0, reference count 100_

| rerank count | ndcg@10 | ndcg@10 vs floor (0) | ndcg@10 vs reference (100) | recall@10 | recall@100 | mrr | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.482 | — | +0.014 [+0.002, +0.026], real | 0.332 | 0.691 | 0.778 | 97.0 ms | 106.2 ms | 111.2 ms |
| 5 | 0.481 | -0.000 [-0.005, +0.005], inside the noise | +0.014 [+0.004, +0.024], real | 0.332 | 0.691 | 0.786 | 98.1 ms | 107.8 ms | 113.3 ms |
| 25 | 0.474 | -0.008 [-0.018, +0.003], inside the noise | +0.007 [+0.002, +0.011], real | 0.323 | 0.691 | 0.773 | 97.2 ms | 106.8 ms | 115.3 ms |
| 50 | 0.471 | -0.011 [-0.022, +0.001], inside the noise | +0.003 [+0.000, +0.006], real | 0.321 | 0.691 | 0.769 | 96.6 ms | 105.2 ms | 111.7 ms |
| 100 | 0.468 | -0.014 [-0.026, -0.002], real | — | 0.318 | 0.691 | 0.767 | 96.8 ms | 105.0 ms | 110.6 ms |
| 200 | 0.468 | -0.014 [-0.026, -0.002], real | +0.000 [-0.002, +0.002], inside the noise | 0.317 | 0.675 | 0.769 | 98.9 ms | 108.5 ms | 115.5 ms |
| 400 | 0.468 | -0.014 [-0.027, -0.002], real | -0.000 [-0.002, +0.002], inside the noise | 0.317 | 0.667 | 0.768 | 101.0 ms | 113.2 ms | 122.1 ms |
```

(`expected/funnel/validation-rerank-colbert-replace.block.md`.) Writes `expected/funnel/validation-rerank-colbert-replace.json`, `.block.md`.

```
.venv/bin/python chapters/ch07/rerank_sweep.py --split validation --phase global --counts 0 5 10 25 --reference-count 10 --param 'input.query(w_sim)=0.002' --param 'input.query(w_cross)=0.7' --out chapters/ch07/expected/funnel/validation-rerank-cross-extended.json
```

The cross-encoder's global-phase count sweep extended to 25 — 3h 11m 47s, Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop). Unlike the late-interaction curve, this one is still climbing:

```
_Profile `phased`, phase `global` (`ranking.globalPhase.rerankCount`), candidate depth 400, other phase (`ranking.rerankCount`) pinned at 0, reference count 10_

| rerank count | ndcg@10 | ndcg@10 vs floor (0) | ndcg@10 vs reference (10) | recall@10 | recall@100 | mrr | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.482 | — | -0.014 [-0.019, -0.007], real | 0.332 | 0.691 | 0.778 | 112.9 ms | 123.1 ms | 131.1 ms |
| 5 | 0.489 | +0.007 [+0.002, +0.012], real | -0.007 [-0.009, -0.004], real | 0.332 | 0.691 | 0.798 | 515.6 ms | 526.5 ms | 535.9 ms |
| 10 | 0.495 | +0.014 [+0.007, +0.019], real | — | 0.332 | 0.691 | 0.804 | 943.3 ms | 957.5 ms | 972.7 ms |
| 25 | 0.511 | +0.030 [+0.020, +0.039], real | +0.016 [+0.009, +0.023], real | 0.343 | 0.691 | 0.806 | 2224.7 ms | 2245.3 ms | 2267.3 ms |
```

(`expected/funnel/validation-rerank-cross-extended.block.md` — the 0/5/10 rows agree with the core grid above.) Twenty-five candidates buy a further real gain over ten, at over two seconds of p50 — the same roughly 81–85 ms per document the core grid already showed, just paid over more candidates. Writes `expected/funnel/validation-rerank-cross-extended.json`; the block above is rendered from that file by the `--from … --block rerank-sweep` command listed under `## Extended` in `COMMANDS.md`.

One served file is ours in the same way: `app/models/ltr_second_large.json` (31 × 800), the overfitting example the shape curve reads, is trained on this log by the command below and served as it is; it is not on the run sheet, which trains the shapes the chapter argues from. `expected/train-second-large.json` records its shape and sha256.

```
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 31 --rounds 800 --out chapters/ch07/expected/train-second-large.json --model-out chapters/ch07/app/models/ltr_second_large.json
```

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --param 'ranking.globalPhase.rerankCount=25' --hits 25 --passes 1 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label ltr_global_g25 --block headline --out chapters/ch07/expected/validation-ltr_global-g25.json > chapters/ch07/expected/validation-ltr_global-g25.block.md
```

(`expected/validation-ltr_global-g25.block.md`; the row is read under *What each placement costs in latency and memory*.)

```
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/compare-validation-latency-extended.json chapters/ch07/expected/validation-first_stage.json chapters/ch07/expected/validation-ltr_second_tiny.json chapters/ch07/expected/validation-ltr_second.json chapters/ch07/expected/validation-ltr_second_offline.json chapters/ch07/expected/validation-ltr_second_mid.json chapters/ch07/expected/validation-ltr_second_large.json chapters/ch07/expected/validation-ltr_second_onnx.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global.json chapters/ch07/expected/validation-ltr_global_200.json chapters/ch07/expected/validation-ltr_global_onnx.json chapters/ch07/expected/validation-ltr_global-g25.json > chapters/ch07/expected/compare-validation-latency-extended.block.md
```

The same latency table as *What each placement costs in latency and memory* above, with the twenty-five-hit row added (`expected/compare-validation-latency-extended.block.md`). Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop), three warm passes per row, the twenty-five-hit row a single pass.

### Our own measurements beyond the path

These are this chapter's own measurements as well — not part of the path above; two sections paste blocks from them beside the shipped rows, and say so.

These are the commands behind the ten-hit blocks pasted beside the shipped rows in *A fully learned funnel against the hand-tuned one* and *What each placement costs in latency and memory*: the rerun of `ltr_global` as shipped, the `--target-hits 400` rows, `phased` at ten hits, and the comparisons between them. The `--target-hits 400` rows, `phased` at ten hits and the rerun ran after the chapter's own path; no other number in this chapter needs them. `COMMANDS.md` keeps them, with their wall times, in its dated sections. `<scratch>` is any directory outside the repository: the rerun carries the shipped row's label, and `compare.py` keys runs by label, so the two drift comparisons read a copy with only the label changed.

```
# [A fully learned funnel against the hand-tuned one] → writes expected/validation-ltr_global-rerun.json, expected/validation-ltr_global-rerun.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --hits 10 --passes 3 --label ltr_global --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --block headline --out chapters/ch07/expected/validation-ltr_global-rerun.json > chapters/ch07/expected/validation-ltr_global-rerun.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/validation-ltr_global-t400.json, expected/validation-ltr_global-t400.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_global --hits 10 --target-hits 400 --passes 3 --label ltr_global_t400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --block headline --out chapters/ch07/expected/validation-ltr_global-t400.json > chapters/ch07/expected/validation-ltr_global-t400.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/validation-phased-h10-t400.json, expected/validation-phased-h10-t400.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking phased --hits 10 --target-hits 400 --passes 3 --label phased_h10 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --block headline --out chapters/ch07/expected/validation-phased-h10-t400.json > chapters/ch07/expected/validation-phased-h10-t400.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/test-ltr_global-rerun.json, expected/test-ltr_global-rerun.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --hits 10 --passes 1 --label ltr_global --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --block headline --out chapters/ch07/expected/test-ltr_global-rerun.json > chapters/ch07/expected/test-ltr_global-rerun.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/test-ltr_global-t400.json, expected/test-ltr_global-t400.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_global --hits 10 --target-hits 400 --passes 1 --label ltr_global_t400 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --block headline --out chapters/ch07/expected/test-ltr_global-t400.json > chapters/ch07/expected/test-ltr_global-t400.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-validation-target400.json, expected/compare-validation-target400.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-target400.json chapters/ch07/expected/validation-ltr_global-rerun.json chapters/ch07/expected/validation-ltr_global-t400.json > chapters/ch07/expected/compare-validation-target400.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-test-target400.json, expected/compare-test-target400.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-test-target400.json chapters/ch07/expected/test-ltr_global-rerun.json chapters/ch07/expected/test-ltr_global-t400.json > chapters/ch07/expected/compare-test-target400.block.md
# [A fully learned funnel against the hand-tuned one] → writes <scratch>/validation-ltr_global-rerun-relabelled.json, a relabelled copy outside the repository
.venv/bin/python -c "import json; d=json.load(open('chapters/ch07/expected/validation-ltr_global-rerun.json')); d['label']='ltr_global_rerun'; json.dump(d, open('<scratch>/validation-ltr_global-rerun-relabelled.json', 'w'), indent=2)"
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-validation-rerun-drift.json, expected/compare-validation-rerun-drift.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-validation-rerun-drift.json chapters/ch07/expected/validation-ltr_global.json <scratch>/validation-ltr_global-rerun-relabelled.json > chapters/ch07/expected/compare-validation-rerun-drift.block.md
# [A fully learned funnel against the hand-tuned one] → writes <scratch>/test-ltr_global-rerun-relabelled.json, a relabelled copy outside the repository
.venv/bin/python -c "import json; d=json.load(open('chapters/ch07/expected/test-ltr_global-rerun.json')); d['label']='ltr_global_rerun'; json.dump(d, open('<scratch>/test-ltr_global-rerun-relabelled.json', 'w'), indent=2)"
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-test-rerun-drift.json, expected/compare-test-rerun-drift.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_global --out chapters/ch07/expected/compare-test-rerun-drift.json chapters/ch07/expected/test-ltr_global.json <scratch>/test-ltr_global-rerun-relabelled.json > chapters/ch07/expected/compare-test-rerun-drift.block.md
# [What each placement costs in latency and memory] → writes expected/compare-validation-latency-target400.json, expected/compare-validation-latency-target400.block.md
.venv/bin/python shared/tools/compare.py --block evaluations-latency --out chapters/ch07/expected/compare-validation-latency-target400.json chapters/ch07/expected/validation-phased-h10-t400.json chapters/ch07/expected/validation-ltr_global-rerun.json chapters/ch07/expected/validation-ltr_global-t400.json > chapters/ch07/expected/compare-validation-latency-target400.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-validation-t400-vs-phased.json, expected/compare-validation-t400-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-t400-vs-phased.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-ltr_global-t400.json > chapters/ch07/expected/compare-validation-t400-vs-phased.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-test-t400-vs-phased.json, expected/compare-test-t400-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-test-t400-vs-phased.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-ltr_global-t400.json > chapters/ch07/expected/compare-test-t400-vs-phased.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-validation-phased-h10-vs-phased.json, expected/compare-validation-phased-h10-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-validation-phased-h10-vs-phased.json chapters/ch07/expected/validation-phased.json chapters/ch07/expected/validation-phased-h10-t400.json > chapters/ch07/expected/compare-validation-phased-h10-vs-phased.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-validation-t400-vs-phased-h10.json, expected/compare-validation-t400-vs-phased-h10.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_h10 --out chapters/ch07/expected/compare-validation-t400-vs-phased-h10.json chapters/ch07/expected/validation-phased-h10-t400.json chapters/ch07/expected/validation-ltr_global-t400.json > chapters/ch07/expected/compare-validation-t400-vs-phased-h10.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/test-phased-h10-t400.json, expected/test-phased-h10-t400.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking phased --hits 10 --target-hits 400 --passes 1 --reranker-input qt=colbert --reranker-input qt_cross=tokenizer --label phased_h10 --block headline --out chapters/ch07/expected/test-phased-h10-t400.json > chapters/ch07/expected/test-phased-h10-t400.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-test-t400-vs-phased-h10.json, expected/compare-test-t400-vs-phased-h10.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased_h10 --out chapters/ch07/expected/compare-test-t400-vs-phased-h10.json chapters/ch07/expected/test-phased-h10-t400.json chapters/ch07/expected/test-ltr_global-t400.json > chapters/ch07/expected/compare-test-t400-vs-phased-h10.block.md
# [A fully learned funnel against the hand-tuned one] → writes expected/compare-test-phased-h10-vs-phased.json, expected/compare-test-phased-h10-vs-phased.block.md
.venv/bin/python shared/tools/compare.py --block comparison --baseline phased --out chapters/ch07/expected/compare-test-phased-h10-vs-phased.json chapters/ch07/expected/test-phased.json chapters/ch07/expected/test-phased-h10-t400.json > chapters/ch07/expected/compare-test-phased-h10-vs-phased.block.md
```

**The funnel's own feed.** The reports under `expected/funnel/` were taken on a container of their own, fed once with all three indexing-time components by this command:

```
.venv/bin/python shared/tools/feed.py --out chapters/ch07/expected/funnel/feed.json
```

- `expected/funnel/feed.json` — the feed behind the funnel's quality and latency reports.

**Depth-100 reference rows.** The reference rows' `evaluate.py` commands with `--hits 100`, chapter 5's own depth, cited by the latency caption under *Where late interaction's cost falls* and by the paragraphs below:

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 100 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/validation-hybrid_linear-depth100.json > chapters/ch07/expected/funnel/validation-hybrid_linear-depth100.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_linear --param 'input.query(alpha)=0.3' --hits 100 --label hybrid_linear --block headline --out chapters/ch07/expected/funnel/test-hybrid_linear-depth100.json > chapters/ch07/expected/funnel/test-hybrid_linear-depth100.block.md
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking hybrid_rrf --hits 100 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/validation-hybrid_rrf-depth100.json > chapters/ch07/expected/funnel/validation-hybrid_rrf-depth100.block.md
.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking hybrid_rrf --hits 100 --label hybrid_rrf --block headline --out chapters/ch07/expected/funnel/test-hybrid_rrf-depth100.json > chapters/ch07/expected/funnel/test-hybrid_rrf-depth100.block.md
```

- `expected/funnel/{validation,test}-{hybrid_linear,hybrid_rrf}-depth100.json`, `.block.md` — `hybrid_linear` and `hybrid_rrf` at depth 100, both splits.

Chapter 5 took its test reports at `hits_requested` 100 and this chapter at 400, so the figures can differ (at the same depth 100 this container's `hybrid_linear` and `hybrid_rrf` test ndcg@10 sit 0.0006 and 0.0009 above chapter 5's, `expected/funnel/test-{hybrid_linear,hybrid_rrf}-depth100.json`): every earlier profile's ndcg@10 lands within 0.003 of its own chapter-5 test figure — `hybrid_linear` 0.488 here against chapter 5's 0.486, `semantic` 0.456 against 0.454, the other two closer — while recall@100 moves more for the two hybrid profiles, 0.683 in chapter 5 to 0.705 here, because a deeper union widens the hundred (`chapters/ch05/expected/test-*.json`). Deepening the union from chapter 5's 100 to this chapter's 400 widened the hundred (recall@100 0.669 → 0.691 validation, 0.683 → 0.705 test; `expected/funnel/{validation,test}-hybrid_linear-depth100.json` against the depth-400 reports); the top ten barely moved with it (`hybrid_linear` ndcg@10 0.481 → 0.483 validation, 0.486 → 0.488 test, values side by side, no bracket taken). <!-- C19 -->

**A reading for chapter 5's own author half, changing nothing chapter 5 concluded.** At candidate depth 400, this chapter's bounded first phase alone — no fusion, no reranking — scores within noise of chapter 5's shipped `hybrid_linear` (alpha 0.3) on both splits, and beats `hybrid_rrf` by the same real margin chapter 5 credited to the normalised blend. Read together with this chapter's own findings, the bounded first phase is doing most of the work chapter 5 attributed to the weighted-blend fusion; chapter 5's own numbers and conclusions are unchanged, and this is offered only as a reading of them, not a correction. <!-- C20 -->

**Memory on the funnel's own containers.** The funnel's settled reading on a fresh container, which *What each placement costs in latency and memory* sets beside this chapter's, and the same command on a container whose index was fed twice:

```
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch07/expected/funnel/memory.json
.venv/bin/python shared/tools/memory.py --from chapters/ch07/expected/funnel/memory.json > chapters/ch07/expected/funnel/memory.block.md
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch07/expected/funnel/memory-fed-twice.json
.venv/bin/python shared/tools/memory.py --from chapters/ch07/expected/funnel/memory-fed-twice.json > chapters/ch07/expected/funnel/memory-fed-twice.block.md
```

```
| what | memory | how |
|---|---|---|
| the vectors, by hand | 156 MB | 101,341 x 384 x 4 bytes |
| the index, measured | 1,788 MB | settled: two readings ten minutes apart agreed |
| everything else | 1,633 MB | 10.5x the vectors |
```

(`expected/funnel/memory-fed-twice.block.md`, taken on a container whose index was fed once with chapter 5's package and once more with the three reranker fields, nothing else run; `expected/funnel/memory-other-containers.md` lists it beside the fresh reading.) It reads higher than the fresh reading; what accounts for the difference is not separated here. <!-- C21 -->

**The funnel's own rank-feature log**, written with the same fifty-two-feature `features` profile on the funnel's container:

```
.venv/bin/python chapters/ch06/features_log.py --split train --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/funnel/features-train.json
.venv/bin/python chapters/ch06/features_log.py --split validation --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/funnel/features-validation.json
.venv/bin/python chapters/ch06/features_log.py --split test --profile chapters/ch07/app/schemas/product/features.profile --out chapters/ch07/expected/funnel/features-test.json
.venv/bin/python chapters/ch06/features_log.py --from chapters/ch07/expected/funnel/features-train.json chapters/ch07/expected/funnel/features-validation.json chapters/ch07/expected/funnel/features-test.json --block features-log > chapters/ch07/expected/funnel/features-log.block.md
```

Retrieves each split's own judged pairs through the union request, restricted to just the judged ids (Vespa's `recall` parameter, which limits the candidates to the named documents without affecting their scores), and writes one CSV row per (query, product) pair under `builds/<build>/features/` (a build artefact, gitignored, not committed) plus a JSON report per split that is committed; the last command renders the summary block from all three JSON reports at once.

- `expected/funnel/features-{train,validation,test}.json`, `expected/funnel/features-log.block.md` — the rank-feature log for every judged (query, product) pair, one report per split plus a summary block; the CSVs themselves are build artefacts, not committed. The sha256 in the block is this container's; yours will differ while every count matches. The `cross_logit` column carries the cross-encoder's score for every pair.

```
| split | queries | pairs | retrieved-by-union | E | S | C | I | columns | sha256 |
|---|---|---|---|---|---|---|---|---|---|
| train | 1,715 | 35,019 | 35,019 | 15,300 | 12,174 | 1,762 | 5,783 | 56 | 6d24c0ac3874 |
| validation | 735 | 14,926 | 14,926 | 6,874 | 5,131 | 746 | 2,175 | 56 | fe3e027edc46 |
| test | 1,050 | 21,503 | 21,503 | 9,145 | 7,459 | 1,055 | 3,844 | 56 | cec44125d6e2 |
```

(`expected/funnel/features-log.block.md`.) The four label columns are ESCI's grades — E for Exact, S for Substitute, C for Complement, I for Irrelevant — counted per split. Every judged pair in every split was retrieved by the union request itself — `retrieved-by-union` equals `pairs` on every row, so no pair needed the tool's fallback request for a judged product the union did not select. <!-- C18 --> Fifty-six columns per row: four identifying columns (query, product, label, and whether the union retrieved the pair) and fifty-two match-features the logging profile asks Vespa for — the last of them the cross-encoder's own logit, and among the rest the `lexical`, `vector` and `max_sim` this chapter's rerankers score with. <!-- C18 -->

---

> **Who this section is for.** Everything above the line is for the person
> running this chapter — addressed as "you": the commands, the
> schema and profiles, the results the chapter reports. Everything below it is
> for whoever writes the chapter text — how our questions map to the outline,
> what the code supports and what it does not, and what to be careful about. The
> book's own reader is spoken *about* below the line, in the third person.
> Above it, "you" — and "a reader", where a sentence says one — is whoever
> runs this chapter, who may or may not be that reader.
> (A reader-half sentence may point below the line as further reading; it may
> not depend on it — the reader half reads complete on its own.)
>
> **On the numbers below.** A difference is always written with a bracket
> after it — `+0.04 [+0.01, +0.08]` — and the bracket is the important half.
> It says where the true difference plausibly sits, given how few queries
> were used to measure it. When the bracket stays on one side of zero the
> difference is called **real**; when it spans zero the sample cannot tell
> the two things apart and it is called **inside the noise**. That is not
> hedging. It is the difference between a finding and a coincidence, and
> quoting the number without the bracket turns one into the other. The
> first chapter that reports a bracket explains, above its own divider, how
> it is worked out; nothing here needs more than knowing what it is for.

## For the chapter text

| our header | # | outline heading | what supports it here | honest state |
|---|---|---|---|---|
| *A learned second phase against the hand-written first phase*; *A fully learned funnel against the hand-tuned one*; *The second global shape, and the tie-break* | — | (the outline's implied conclusion that a learned model beats the hand-tuned profile) | the second-phase model alone beats the first phase in the task the log describes on both splits, and in the harder retrieval task on validation only; the funnel beats the first phase real on both splits and ties, rather than beats, the hand-tuned funnel it replaces, at either of its two shapes | true, but not the shape the heading implies — see *What the chapter must disclose* |
| *A second phase that replaces the first-phase score, or adds to it*; *Blending the cross-encoder's score with the second-phase order*; *The retrain: the scores handed to the model* | 6.3, 6.5 | Second-phase reranking on each content node; Tensor expressions, rank features, feature normalization, and feature logging | MaxSim as the content-node second phase; the `max_sim()` tensor expression; `normalize_linear` in the global phase; the fifty-two-feature log the retrain trains on | chapter 6 teaches both headings; this chapter adds a second instance of each |
| *Where the cross-encoder's cost falls, and how many candidates it gets*; *Blending the cross-encoder's score with the second-phase order* | 6.4 | Global-phase reranking after distributed result merging | `phased`'s `global-phase`, the cross-encoder, and the normalised blend of its logit with the second-phase score | supported on one node; the "after merging" step is explained, not demonstrated, and no cross-document logic (deduplication, diversity) is attempted — the global phase here runs an expensive model only |
| *A second phase that replaces the first-phase score, or adds to it*; *Where late interaction's cost falls*; *Where the cross-encoder's cost falls, and how many candidates it gets*; *What the cross-encoder is given to read* | 6.6 | Cross-encoders and late-interaction models as selective rerankers | the two curves side by side; why one sits in the second phase and the other in the global phase (per-query vs per-document cost); what the cross-encoder is given to read | supported |
| *How many candidates the second phase reranks*; *Where the cross-encoder's cost falls, and how many candidates it gets*; *Every profile on both splits, test reported once* | 6.7 | Choosing rerank counts with NDCG and p95/p99 latency | late interaction's count is a quality decision (a knee); the cross-encoder's count is bounded by cost, not read off a curve that stopped, since its curve is still rising everywhere this chapter measured — two families, not one rule; test read once, at the counts validation chose | supported, in a different form: two branches; the latency side is read from p50, with p95/p99 printed beside every count and deciding nothing; the cross-encoder's count is the best row of the core grid (0, 5, 10), not a latency target |
| *The funnel's budget, stage by stage*; *Who moved into the top ten* | 6.8 | Figure: the ranking funnel from millions of matches to the final results | the funnel-budget table's own counts (candidate depth 400 → second-phase 25 → global-phase 10 → 10 results) and the wider-net table's top-100/top-10 split are the material a figure would draw from; the catalogue is 101,341 products, and the first stage scores whatever the union request matched in it, not millions | not ours to supply; the numbers are |
| *A learned second phase against the hand-written first phase*; *A fully learned funnel against the hand-tuned one*; *What each placement costs in latency and memory*; *The same file behind an external service* | 7.1 | Why model placement affects latency, cost, and feature availability | the placement rule — `cross_logit` exists only where the cross-encoder ran (*A learned second phase against the hand-written first phase*), and a match-feature is priced by whichever is larger, the hits returned or the hits the global phase reranks (*A fully learned funnel against the hand-tuned one*); the two placements measured against each other and against an external service | supported, stronger than written — the cost rule is not just a latency point, it decides that a profile whose global phase reads `cross_logit` is asked for as many hits as that phase reranks |
| — | 7.2 | Training a compact learning-to-rank model from exported features | chapter 6's heading: it teaches the method on text features alone; *The retrain: the scores handed to the model* applies it again with the two rerankers' scores in the log | applied here, taught in chapter 6 |
| *Whether the engine scores the file you trained* | 7.3 | Exporting PyTorch or scikit-learn models to ONNX | the trained trees exported to ONNX with `onnxmltools`, parity against the native scorer | different pipeline: a gradient-boosted tree converted with `onnxmltools`, not a PyTorch or scikit-learn model — the ONNX format and the way a rank profile serves it are the same, the converter is not |
| *Whether the engine scores the file you trained* | 7.4 | Importing and invoking ONNX models in ranking expressions | both placements' ONNX siblings, declared at schema level and invoked from a rank profile, the input tensor generated from the model's own feature order | supported, with one thing to say plainly: the chapter's headline profiles are the native `lightgbm(...)` files; the ONNX file is served and measured as a sibling that scores within about a millionth of the native file and gives every query the same ndcg@10, not the chapter's main path — the heading, and the outline's first listed skill ("train, export, validate, and serve an ONNX ranking model"), read as though ONNX is what ends up serving |
| — | 7.5 | Distributed model evaluation across content nodes | none measured | not attempted — this book runs one content node throughout; narrative only |
| *Whether the engine scores the file you trained*; *What a small tree does to ties* | 7.6 | Model signatures, shape validation, versioning, monitoring, and rollback | the parity check (shape assertion plus score agreement, both formats); named, committed model files a redeploy can swap; the worked query under three profiles, where two scores that print the same keep an order the model did not choose | shape validation and parity supported, as a report rather than a gate — the parity check prints how many pairs fall beyond tolerance but exits successfully either way, and only a shape mismatch stops it; versioning is the file name and a committed sha256, not a registry; monitoring and rollback are narrative, not measured; *What a small tree does to ties* answers no part of the heading, and sits here because a file that passes the parity check still ties |
| *The same file behind an external service* | 7.7 | In-engine inference versus an external model service | the benchmark against a mock HTTP service, same model, same candidates | supported, with no crossover in the range measured — the external path is about six to seven milliseconds slower at every candidate count tried (10, 25, 100); where, if anywhere, it would cross is not measured |
| *The same file behind an external service* | 7.8 | Figure: data movement and latency for co-located versus external inference | heading 7's own latency and payload-size numbers | not ours to supply; the numbers behind it are here |
| *Who moved into the top ten* | — | the wider net moving into the top ten (chapter 5's own open question — not an outline heading; an addendum row) | measured **no** — reranking promotes keyword-only relevant products into the top ten more than vector-only ones, and at the chosen counts the top-100 set does not change at any stage; the counts are in *What the chapter must disclose* | the chapter's own answer to chapter 5's open question |
| *What the token storage costs: binarization and the pair of readings* | — | this chapter's own cost (no outline heading asks for it — an addendum row) | the settled memory reading on a fresh container (1,274 MB) beside chapter 6's on the same terms (932 MB), and the two feed times under *Before you start* | the chapter's own cost figures, one machine |
| — | — | the outline's code list names `trace_ranking.py`, and its second skill is to write and debug ranking expressions (not an outline heading — an addendum row) | none measured: nothing here traces a ranking expression; the worked query under *Three scores on three scales, one worked query* shows the scores side by side, the nearest thing to it; the outline's other code names map to `features_log.py`, `rerank_sweep.py` / `weight_sweep.py`, `funnel_budget.py` and `app/schemas/product/phased.profile` | not attempted |
| *Inside the trained model: its shape*; *The second global shape, and the tie-break* | — | the shape chosen in the engine, not offline (chapter 6's rule, applied again — not an outline heading; an addendum row) | the five-shape curve in the engine beside LightGBM's offline grid; the two global shapes compared in the engine | applied here, taught in chapter 6 |
| *Blending the cross-encoder's score with the second-phase order*; *A fully learned funnel against the hand-tuned one* | — | the outline's second chapter-7 skill, using model outputs together with native rank features (not an outline heading — an addendum row) | `phased`'s global phase blends the cross-encoder's logit with the second phase's score; `ltr_global` reads `cross_logit` beside fifty-one native features | supported, twice |
| — | — | optional hard-negative queries added by the reader (the outline's dataset line — not an outline heading; an addendum row) | none: every query here is from the judgement set | not attempted |

The chapter's order is the authors' own: the two rerankers first, each alone, then the hand-tuned funnel that combines them, then the retrain on their scores. It follows chapter 6, which teaches the learned ranker on the engine's text features and finds it level with the first stage, so the retrain here reads as what the rerankers make possible rather than as a new method. <!-- C10 --> One way to put it: chapter 6 built the ruler and this chapter gives it something new to measure — the same method, the same corpus and the same shape, with `max_sim` and `cross_logit` in the log, is what turns a result inside the noise into a real one. <!-- C10 --> Everything here runs on one content node, so the global phase's "after merging" step and any reranking after a distributed merge are explained, not demonstrated. <!-- C18 -->

## Reading these measurements

**A knee and a still-rising curve look similar in a table until you ask what happens past the last row measured.** The late-interaction count sweep genuinely plateaus — every count from twenty-five to four hundred is indistinguishable from the best row, so a hundred and four hundred are not "not yet measured high enough", they are measured and flat. The cross-encoder's core grid stops at ten because a full three-pass validation sweep has to stay affordable in wall time, and the extended grid (*Notes*) shows twenty-five is a further real gain, not a plateau — reading the core grid's chosen count of ten as an optimum, rather than as the best row of the grid that could be afforded, is the trap.

**The settled-memory reading depends on the container's history, so both halves of the pair come from fresh containers.** This chapter's reading and chapter 6's were each taken on a fresh container fed once, with the same command and the same settle rule (*What the token storage costs: binarization and the pair of readings*). One way to carry it: the shipped figure with its condition (fresh container, one feed, settled).

**What moves when someone else runs this, and what does not.** What moves between this chapter's own runs on different containers: the wider-net counts (the top-100 sets stayed identical across the three fused profiles), which also move by up to a dozen against chapter 5's own run of its tool, as the caption under *Who moved into the top ten* says <!-- C22 -->; the feature-log CSVs' sha256 values (every count column identical — the `vector` and `max_sim` columns differ; the BM25-based columns do not, because the `features` profile pins the four average field lengths), and the funnel's worked query's BM25 values, which `phased` reads with the engine's own averages, from one feed to another, while `max_sim` and `vector` do not; the rank order holds in the three `phased` worked queries; in `hybrid_linear`'s, two rows with near-equal scores can swap. Read those as the expected noise of approximate retrieval and of a re-fed index, not as a different result. The second phase alone's two rows under *What the cross-encoder is given to read* (`expected/funnel/{validation,test}-phased-maxsim-only.*`, and the two comparisons against them) were taken in 2026-11, later than that section's other rows, on a separately fed container of this chapter's package, so their brackets against `phased` and `phased_title` cross containers; the first half of this paragraph is what moves between containers, and the validation row reads 0.494, the figure the second-phase count sweep reads at twenty-five.

**Both conditions this chapter states carry a scope, on purpose.** "A reranker has to carry the earlier stage's score forward, not replace it" and "a reranker has to read something the cheap phase could not" are both true of this corpus, with rerankers that read a short product title and a validation set of 735 queries. Neither is offered as a law of reranking in general: a corpus of long passages, or a reranker strong enough to out-rank the earlier stage entirely on its own, is a different situation.

**Noise and real are about how many queries can tell two numbers apart, not about how large the gap looks.** A 0.028 ndcg@10 gap and a 0.008 recall@100 gap can both be real, and how many queries a split holds sets how wide its bracket is — test has more, 1,050 against 735 here, so the same gap is easier to call real on test than on validation. Reading a table without its bracket and calling the bigger raw number the winner is exactly the mistake the bracket exists to prevent.

**Validation decided every shape and placement in this chapter; test decided nothing.** Every shape-curve row, every offline-vs-engine comparison, and the tie-break between the two global-phase shapes are validation numbers. Of the learned models, test was run only for the chosen ones and their ONNX siblings — once in each mode, after validation had already picked them, beside the two baselines (`first_stage`, `phased`) run the same way — and no test number chose between two options.

**A dash where `recall@100` would be is not a gap in the data.** The dash on every `ltr_global*` row stands for its own second phase's number, not a missing one (*A fully learned funnel against the hand-tuned one*).

**A ten-hit row did not rerank exactly `ltr_second`'s candidates.** A ten-hit request also asks the vector arm for ten nearest neighbours rather than four hundred (`evaluate.py` asks for as many as `--hits` by default, sent as `totalTargetHits`, and below a hundred it also sends `minTargetHits` at the same number, so the engine looks for ten rather than the hundred each content node otherwise looks for at least), so the candidates an `ltr_global*` profile's second phase reranks are not exactly `ltr_second`'s; keeping the union at four hundred reads −0.001 [−0.004, +0.002] on validation and −0.001 [−0.004, +0.002] on test against the shipped rows, inside the noise on both (`expected/compare-validation-target400.block.md`, `expected/compare-test-target400.block.md`). Those brackets carry the depth alone; the shipped configuration run a second time returns the same ndcg@10 for every query, +0.000 [+0.000, +0.000] on both splits (`expected/compare-{validation,test}-rerun-drift.block.md`).

**The training log and every learned row (`ltr_second*`, `ltr_global*`) come from one container; the two baselines' rows (`first_stage`, `phased`) from another, separately fed one; the `phased_h10` rows from a third, in an earlier session.** What moves between containers is what *What moves when someone else runs this, and what does not*, above, describes — `vector` and `max_sim`, and the BM25-based columns of a profile that does not pin its averages move with the feed. A reader who trains on a log from one container and serves from a different one should expect a parity check to show it.

**A value that sits near a rounding boundary can print one thousandth apart on another container.** Read the brackets, not the third digit.

**The reports record the vector arm's depth under its earlier name, or under the form the tools send now.** The tools send the depth as `totalTargetHits` — the number of nearest neighbours asked for in total across the content nodes — and, below a hundred, `minTargetHits` at the same number, because each content node otherwise looks for at least a hundred; at a hundred and above nothing is added. Every report under `expected/` and `expected/funnel/` whose request asked the vector arm for 100 nearest neighbours or more, other than the reports taken in November under the new name — the four `--target-hits 400` reports (`validation-ltr_global-t400.json`, `test-ltr_global-t400.json`, `validation-phased-h10-t400.json`, `test-phased-h10-t400.json`), the second phase alone's two rows (`expected/funnel/{validation,test}-phased-maxsim-only.json`, 2026-11-09, `target_hits` 400), and every learned row (`ltr_second*`, `ltr_global*`, with their parity, compare and worked-query reports) taken after the retrain — was taken when the tools sent that number as `targetHits`; on one content node `targetHits` and `totalTargetHits` return the same hits at every such depth, so those reports stand as they are. Every report whose request asked the vector arm for fewer than a hundred neighbours as its depth, other than the rank-feature logs below, was taken again under the current form, on the container the learned rows were taken on: the four funnel worked queries (`expected/funnel/features-running-shoes-{phased,phased_title,phased_replace,hybrid_linear}.block.md`), the three learned ones (`expected/features-running-shoes-ltr_{second,second_large,global}.block.md`), `benchmark-inference.json` (its hundred-candidate row re-taken with the other two), every ten-hit global-phase row and its rerank-mode twin (`expected/{validation,test}-ltr_global{,_onnx}{,-rerank}.json`, `expected/validation-ltr_global_200{,-rerank}.json`), the twenty-five-hit row (`validation-ltr_global-g25.json`) and the rerun pair (`expected/{validation,test}-ltr_global-rerun.json`); every comparison and latency table that reads them was rendered again from the new files. The funnel's rank-feature logs (`expected/funnel/features-{train,validation,test}.json`, `features-log.block.md`) were taken under the earlier name too, at each query's judged count, often below 100; but their request restricts retrieval to the query's judged products and asked for as many neighbours as there are of them, so a larger depth could not change what was logged — every judged pair was retrieved by the union on all three splits (`retrieved-by-union` equals `pairs`: 35,019, 14,926 and 21,503) — and those logs stand as they are.

## What the chapter must disclose

This chapter carries the outline's chapter-6 headings on global-phase reranking, cross-encoders and late interaction, rerank counts and the funnel figure, beside the outline's chapter-7 headings; the outline's heading on training a learning-to-rank model (its chapter 7's) is delivered by this book's chapter 6, and this chapter applies it again.

**Heading 6.7 needed two branches, not one, and this chapter states why rather than picking one.** "Choose the rerank count from NDCG and p95/p99 latency" holds for late interaction, whose curve has a knee latency does not move. It needed restating for the cross-encoder, whose curve was still rising at every count this chapter measured — its count is bounded by what each further document costs, not a point where NDCG says "stop" — on this data, the best row of the core grid (0, 5, 10). The outline's own principle that expensive models are worth their cost only when applied to small enough candidate sets gets a second condition alongside the first: **and only when they are given something to read that the cheap phase could not already score** — a cross-encoder reading only the title, exactly what the first phase already reads via BM25, adds nothing over the second phase alone on either split; the same model reading the title with the bullets adds a real gain over it on validation, one inside the noise on test, and beats the title-only reading on both.

**The gain the chapter finds is a redistribution of which relevant products reach the top ten, not new candidates.** recall@100 does not move at any stage of the funnel at the chosen counts — the hundred candidates behind the top ten are the first stage's own hundred, unchanged by either reranker. What moves is the top ten's composition: fewer of the vector-only relevant products reach it under this chapter's funnel than under chapter 5's weighted blend re-run on this container (76/75 against 105/112), and far more of the keyword-only ones do (74/138 against 46/80; chapter 5's own report prints 55 / 74). On chapter 5's own open question (whether reranking is the step that turns a wider net into a better top ten), the answer here is that it is not — the products only a vector search reached mostly still do not reach the top ten after this chapter's full funnel, and what improves is judgement on text every candidate already carried; the depth question itself — whether anything carries the vector-only products into the top ten — is left open here. <!-- C9 -->

**Some unmeasured reasoning about what would change the answer, marked as such.** No number below is measured; this is reasoning about what kind of data would move this chapter's two conditions, offered because the conditions themselves are stated with a scope. A reranker that replaces the earlier stage's score would plausibly win, rather than lose, on a corpus where the first stage is weak relative to the reranker — a corpus with little exploitable lexical or vector signal at the first phase (very short or very noisy titles, a first-stage embedder trained on a mismatched domain), or a reranker so much stronger than the first stage that carrying the earlier score forward mostly adds noise to a better signal rather than useful information to a weaker one. Late interaction would plausibly add more, at a higher rerank count, on a corpus where a single whole-document vector loses more by collapsing token-level detail than this one does — longer documents with several distinct topics in one title-equivalent field, or a query style where token-level alignment (word order, exact sub-phrase matches) carries more of the relevance judgement than this corpus's short, mostly-noun-phrase queries do.

**Every headline number in this chapter is measured inside the engine, against two baselines: the plain first phase and the hand-tuned funnel `phased`.** Against the plain first phase, the second-phase model alone is real on validation and inside the noise on test <!-- C10 -->; the fully learned funnel is real on both splits <!-- C10 -->.

**The chosen second-phase shape stands against the smaller one.** 3 × 100 was chosen from an earlier in-engine reading of three shapes and fixed before the five-shape curve above was measured; the smaller 3 × 50 turned out indistinguishable on ndcg@10 (−0.002 [−0.006, +0.002]) and really worse on recall@100 (−0.003 [−0.006, −0.000], an upper end that stays just below zero), so the rule the global phase is chosen by — a tie goes to the smaller shape — does not reach this pair once recall@100 is read. <!-- C12 -->

**A small shape wins and the largest shape this book considered overfits — more sharply in the engine than offline.** The offline grid's own gap between its best and worst shape is about two hundredths; in the engine, the largest shape is a real loss of −0.089 [−0.103, −0.074] against the first stage, and the mid shape (15 × 200) a real loss too, −0.013 [−0.024, −0.002], while the engine's own pick, 3 × 100, is a real gain of +0.013 [+0.005, +0.021] <!-- C12 -->.

**The learned funnel ties the hand-tuned one rather than beating it.** The fully learned funnel is +0.007 [-0.001, +0.016] validation and +0.003 [-0.004, +0.009] test against `phased`, inside the noise on both splits, though real in the rerank-mode task on validation (+0.014 [+0.007, +0.021]), the only split that comparison was run on <!-- C10 -->.

**What this chapter's win is bounded by.** Every model here is trained on a log that holds a judgement for about twenty products a query, not for the few hundred a retrieval request actually returns — every candidate outside that judged set is invisible to training, never scored as irrelevant, simply never shown <!-- C12 -->. That is why the same model's gain is real in the task the log describes and only sometimes real in the harder task of ranking everything retrieved, and it is the likeliest limit on what a model trained this way can learn about the candidates nobody judged; whether showing it more lifts that limit is the question the box below leaves open <!-- C10 --> <!-- C12 -->.

**A global-phase request asks for as many hits as that phase reranks.** A profile whose global phase reads `cross_logit` is asked for as many hits as the global phase reranks — ten by default; the parity runs and the twenty-five-hit row widen both counts together — because that score is priced per hit returned or reranked, whichever is more; a request may keep a four-hundred-candidate union while returning ten (`--target-hits`), as the `ltr_global_t400` rows do <!-- C15 -->.

**Memory: the pair of readings is this chapter's one new measurement, and both halves are fresh containers.** This chapter's index, with the three indexing-time fields, settles at 1,274 MB; chapter 6's, without them, at 932 MB, each on a fresh container fed once, with the same command and settle rule on the same machine: about 342 MB for the three fields, 2.2 times the retrieval vectors. <!-- C6 --> The nine model files add nothing that reading shows: the funnel's own fresh reading, taken before they were in the package, is the same to the megabyte. <!-- C17 --> A container continued from chapter 6 has had its index fed twice, the condition under which the funnel's own fed-twice container read higher; the chapter quotes the fresh figures.

**Some premises this chapter's numbers sit inside, restated for this data.** The catalogue is Amazon's own ESCI product data, not the outline's Wikipedia passages nor a general web-text collection — the feature values and gains quoted here are specific to it. The corpus this book measures against caps the catalogue at 101,341 products, not the many millions a large production catalogue would hold, and nothing here has been checked at that scale. The judgement set is ESCI's, and no hard-negative queries were added. The outline's "metadata features" are here only the brand matched as text, with columns of its own; `color` enters only through the default fieldset's `native*` scores, and the feature log reads no other product attribute. The retrieval embedder is `BAAI/bge-small-en-v1.5`, the one this book has used since chapter 4; everything after retrieval — the late-interaction and cross-encoder scores and the trained trees — scores candidates and never retrieves anything itself. The split is the build's own train / validation / test, not the outline's author-provided train / validation pair, and the files carry this repository's names (`app/models/onnx/ltr_second.onnx`, `app/models/onnx/ltr_global.onnx`, `app/schemas/product/*.profile`, chapter 6's `features_log.py`, the shared `evaluate.py`, and `weight_sweep.py`, `rerank_sweep.py`, `funnel_budget.py`, `wider_net.py` and the other tools beside this README) rather than the outline's.

**Conditions on every cost number in this chapter.** One machine throughout — Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop) — every latency figure is a median of 3 warm passes after a discarded warm-up pass except the weight sweeps, which report a single pass because they decide a weight from quality, not from timing; every bootstrap and feed figure is one run. Each stage's cost in the funnel-budget table is the difference between two whole-request timings measured at the client, not a per-phase timing read from the engine. Quality figures (ndcg@10, recall, mrr) reproduce to a few thousandths; the wider-net counts move between this chapter's runs, and by up to a dozen against chapter 5's; the feature-log counts are exact; cost figures (latency, feed and bootstrap timings, memory) are ours, on this one machine, and a reader's own numbers will differ.

> **The standard remedy.** Log the candidates the engine actually retrieves in the ordinary retrieval task, not only the judged ones, and treat the unjudged ones as soft negatives — an assumption ESCI's own sampling makes false for some of them, since only some of a query's results were ever sent for a human judgement in the first place.
>
> **What building it would cost.** A second logging pass over the training queries in retrieval mode rather than restricted to judged ids, at the same per-candidate cost this chapter's own placement rule already describes (small for a model that never reads `cross_logit`; far larger for one that does, since the cross-encoder would then run for every retrieved candidate). Training rows tagged judged versus unjudged, with a weight on the unjudged ones chosen the same way every other knob in this chapter was — on validation, in the engine. One more served profile per placement, trained and evaluated exactly the way this chapter's own were.
>
> **What it would answer.** None of this is measured here. Whether it closes the gap between what the training log's own task shows and what the harder retrieval task shows is untested, and is left as the question this chapter's own numbers raise but do not answer.
