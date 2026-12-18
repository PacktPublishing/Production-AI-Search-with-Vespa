# Chapter 10 — Agentic Search: Retrieval for a Non-Human Consumer

Every number below names the file it came from: a report or a block in `expected/`. If you cannot find a number's source there, it should not be here — say so instead of trusting it. The total time of the entrance on our machine is in *Before you start*.

This chapter puts a different caller in front of the retrieval service the earlier chapters built: an agent, a language model that is given a task, searches, reads everything it is handed, and searches again until it answers. The question it puts is what changes about the service when its caller is a model, and above all how much of such a system's failure comes from retrieval rather than from what consumes the results. Nine sections take it up; *What this chapter shows* lists them with their answers.

*Reader-facing from here to the line; author-facing after it.*

## The scenario

The marketplace search service of the earlier chapters knows its callers. Every listing belongs to a seller and carries that seller in `tenant_id`, so a staff request can be held to its own sellers by a clause derived from who is asking (chapter 8, `chapters/ch08/README.md`). Every one of those requests was still read by a person. A shopper typed `#10 standard no tint no window not self seal`, looked at ten titles, skipped the ones that were obviously wrong, and if nothing fitted typed something else. The person did the last part of the work: judging, discarding, trying again.

This chapter hands the same service to a program. Picture an assistant asked, on that shopper's behalf, to *find an acceptable alternative to "#10 Security Tinted Self-Seal Envelopes - No Window - EnveGuard, Size 4-1/8 X 9-1/2 Inches - White - 24 LB - 100 Count (34100)" that is not made by the same brand*. Nobody tells it the brand. It has to search, read who makes the product (the catalogue says Aimoh, although the title says EnveGuard), search again for something by another maker, and pick one product out of what comes back. That program is an **agent**: a language model that decides each next action itself, given a task and whatever it has seen so far. (The shopper's words ask for no tint and no self-seal, and ESCI's labels still mark this tinted, self-sealing product an exact match for them; the chapter takes the labels as they are, and *What it cannot do* comes back to what that means.)

The usual account of what changes when an agent, rather than a person, reads the results has three parts; the chapter puts the first two to the data and, for the third, removes the thing the agent would repeat:

- It reads every result it is handed and takes each one as a candidate fact, so a result that is only slightly off costs space in what the model can take in at once and may be mistaken for the answer. *How many results to hand over* finds that more results cost context and change the answer by nothing the set can see (a difference these questions (872, *The task set*) cannot tell from chance; *What this chapter shows*, next, and *The answer set handed over* say how that is decided). <!-- C9 --> <!-- C10 -->
- One task is several searches, so a miss early on can shape what follows. *Where the failure sits* finds that handing over what the first search would have found does not help: the model then tries more often to leave the anchor's brand out in a form the engine refuses, and its success reads lower. <!-- C2 -->
- It passes on what it was given, so whatever the shopper may not see has to be removed before the agent ever reads it. *What the user may not see* removes it at retrieval; whether an agent would repeat it is not measured.

Nothing about the catalogue changes. The `product` schema's fields and every **rank profile** — a named recipe, chosen per request, that decides how the matches are ordered — are unchanged from the earlier chapters (the package gains only an element that has the engine describe the schema, and sentences it copies into that description, *Before you start*), and the agent calls the language model's API itself (explained in *Before you start*). The question this chapter puts to the data: run the same tasks twice, once with the agent finding its own evidence and once with the right evidence handed to it, and see how much of the failure goes away.

## What this chapter shows

A difference below is **real** when it is larger than chance could produce on these questions, and **inside the noise** — "by nothing the set can see" — when it is not; *The answer set handed over* says how that is decided.

- *The task set: two-step questions with a human answer key* — The task set is 872 two-step questions derived from human labels, each with several right answers and a small judged pool (every product people labelled for its query). <!-- C1 -->
- *Where the failure sits: retrieved evidence against supplied evidence* — With the right answers handed to it the model fails on about one task in a hundred; retrieving the evidence itself, on about one in eight — the difference is retrieval's. Handing over only the first hop's facts (the brand and category words of the product the question names) does not close the gap: this pass reads success lower with them; the engine refuses more statements with them, and most of the questions they lose carry a refused statement — the two come together (*Refused statements, and one more sentence on `brand`*). For the rules planner (the fixed-recipe baseline, *Running the tasks*) the failure is the second search's ranking, by construction. <!-- C26 --> <!-- C2 --> <!-- C27 -->
- *The engine's own description: what the model is told about the application* — The model writes the engine's query language itself, told about the catalogue by the page the engine serves for its schema. Set against no description at all, that page lifts success on the single-answer questions by about three points; the same page with its owner's sentences removed does as well there, and on the brand-table questions it falls far below both, while the page with them is level with no description. Each description sends more tokens a task than the one before. On the engine's page the engine refuses about one statement for every five or six tasks — in a 100-question sample nearly all of them an attempt to leave a brand out with `!=`, which the page never says how to write; one more sentence on the `brand` field removes those refusals in that sample, a demonstration. <!-- C5 --> <!-- C6 --> <!-- C7 --> <!-- C8 --> <!-- C29 --> <!-- C30 --> <!-- C31 -->
- *How many results to hand over* — Twenty results instead of three change the answer by nothing the set can see; what they change is mostly how much context the planner is handed. <!-- C9 --> <!-- C10 -->
- *Counting instead of reading: grouping* — One grouping request covers the oracle's brands (the brands among the right answers); the model hands back a curated list, so the question's recall measures its curation. <!-- C13 -->
- *What the user may not see: a seller boundary in the loop* — A boundary of the anchor's (the product the question names) own seller leaves nothing to find; a two-seller boundary keeps every question answerable, does part of the oracle's work for the rules planner, and costs the model success and more statements per task; `lookup`, the tool that fetches one product by id, is not bound by it. <!-- C15 --> <!-- C16 --> <!-- C17 --> <!-- C18 -->
- *The agent's queries are not the shoppers' queries* — The model's queries are longer, wordier and made of the catalogue's own words; sent as the book's own request inside the pool, their wording retrieves the human-labelled set a few hundredths better than the shopper's query under every profile, and `bm25_tuned` stays last of the four. <!-- C19 --> <!-- C20 --> <!-- C21 -->
- *What a task costs the engine* — One agent task costs the engine a few tens of milliseconds of retrieval, and more loops at once raise the throughput; whether a stream of attribute updates (changes to one field of a stored product) slows the reads, one pass cannot tell. <!-- C22 --> <!-- C23 -->
- *One trajectory, turn by turn* — The logged trajectory shows evidence carried forward from one search to the next. <!-- C24 -->

## Before you start

**The entrance** arrives at this state: 101,341 products with `title_embedding`, `colbert` and `tenant_id` populated (the title's vector, the per-word vectors the first of chapter 7's two rerankers reads, and the seller), the cross-encoder model file (the model of the second of the two rerankers in chapter 7's `phased` profile) fetched and sha256-verified, and both embedders — the models that turn text into those vectors — deployed; they are there because the rank profiles this chapter's package carries were built on them in earlier chapters.

This chapter runs on a newer Vespa image than chapters 2 to 9: the engine's own description of a schema, which the agent reads in every model run of this chapter, is first served by it, and the earlier chapters' image refuses this chapter's package. Every number in this chapter was taken on that image, and it is the one the command below starts by default; the state block it ends in prints the image it ran on, `docs/pins.md` lists it, and a newer image runs the same commands and may give other numbers.

It needs a container runtime that speaks the Docker Engine API — Docker Engine, Docker Desktop, Rancher Desktop or Podman — with **4 CPUs and 10 GB** given to its VM (`docs/pins.md`), the reference condition every cost figure below was measured under, on Rancher Desktop.

**What this chapter's package adds.** `app/` is chapter 8's package plus a `user` document type (`schemas/user.sd`, and the one `services.xml` line that deploys it) and two rank profiles, `personalized` and `personalized_lexical`; this chapter reads no `user` document and ranks with neither profile. What it adds itself is one thing an agent can read, the engine's description of the application, and nothing the agent's searches need. Two things make it: `<skills><schemas/></skills>` in `services.xml`, which has the engine serve it, and one `explanation:` line — a sentence in the owner's words that the engine copies into that description — on the `product` schema, on each of its fields and on the three rank profiles the owner points an agent to (`schemas/product/{hybrid_rrf,bm25_tuned,semantic}.profile`). Both are used by the engine's description alone, which *The engine's own description* reads; neither changes a field, how it matches or how anything ranks. Apart from that, the agent needs no change to the engine: it sends the same kind of search request every earlier chapter's tools send. One more thing the agent relies on was already in the package: when a request names no rank profile, the application's default query profile (`app/search/query-profiles/default.xml`) ranks it with `bm25_tuned`.

The agent loop is Python and calls the model's API directly: one request per model turn, with the reply asked for, through the API's structured output, as one JSON action of a fixed shape. The model accepts only its default sampling temperature (how random its choices are), and the loop sends none; *Three kinds of table*, next, says what that means: a rerun of a model command does not give the same log.

**Three kinds of table.** Every block below says which kind it is. **Quality** — your run on this build reproduces it; the rules planner and the question set are this kind. A run against the same container gives the same answers; a new feed builds the vector index (an HNSW graph, chapter 4's approximate nearest-neighbour index) slightly differently, and how far that moves these figures was not measured here — the rules planner's success and hit rates are rates over 872 questions, so one question whose top result changes, through that index or through the BM25 field-length averages (chapter 6) the engine also takes from the feed, moves a rate by about a thousandth, the whole of the +0.001 differences some comparisons below read. **Record** — one run of the language model, which you read and do not reproduce: anyone with a key who reruns the same command, starting from an empty `--out`, gets a different log and other numbers, so every table computed from a model log is this kind. **Cost** — ours, taken once on one machine, Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop), with the conditions beside it; yours gives other numbers.

**The model key, and what runs without one.** Every command without `--planner llm` — every rules-planner command, every scoring command, the shift and latency commands — runs with no key and sends nothing to a model. A model command (`agent_loop.py --planner llm`, the only reader of the key) reads `OPENAI_API_KEY` from the environment, or, when the environment has none, from the repository's `.env` file (one line, `OPENAI_API_KEY=<your key>`; git ignores the file); it sends the key to the model's API, in each request's `Authorization` header, and nowhere else — not to Vespa, not into the application package — and never prints it or writes it to a log. A model command run with no key stops before its first question and says how to supply one. You do not need a key to reach any number in this chapter: the model's logs ship under `expected/trajectories/`, and every scoring command reads them. A model command you do run writes a full log under the build; the lean copy you make from it replaces ours of the same name (*Running the tasks* explains the two copies), and every table scored from it afterwards is yours, not ours.

**Two things to expect.** The deploy prints one warning, inherited unchanged from chapter 8's package: the `context` document summary reads a field that is not an attribute, so using that summary touches disk; this chapter never uses that summary. And the entrance feeds the catalogue and fills `tenant_id` itself, writing this chapter's own `expected/feed.json`, `expected/tenants.json`, `expected/staff-users.json` and `expected/feed-tenants.json`; it leaves the earlier chapters' reports alone.

Feeding this chapter's state on its image, ours: 101,341 products fed in 1,936.4 s (52 documents/s, 0 failed, 0 retried, both embedders deployed), and the `tenant_id` partial update over the same 101,341 in 233.3 s (434 documents/s); the whole entrance, from an empty container to the state below, took 38 min 30 s — one run each, Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop); a reader's machine will give other numbers (`expected/feed.json`, `expected/feed-tenants.json`, and the transcript `review/bootstrap-entrance.txt`, run under another container name). <!-- C25 -->

The entrance ends in this state:

```
== at the start of ch10
   build      builds/esci-us-hard-book-s42-kdd-v4
   image      vespaengine/vespa:8.788.13
   documents  101341
   embedders  embedder=BAAI/bge-small-en-v1.5@5c38ec7c colbert=colbert-ir/colbertv2.0@c1e84128
```

The repository's integration suite (for whoever maintains the repository, not part of your path: `./bootstrap.sh ch10 --tests`, then `.venv/bin/python -m pytest tests -q -m integration`) was run on this chapter's image after the entrance: four tests pass, and the skip and deselect counts it prints depend on which requirement groups the venv holds.

The entrance does not build the question file every later command reads; the first command of *The task set*, below, writes it, with no container needed.

### Coming from an earlier chapter

The container chapters 2 to 9 leave runs their image, not this chapter's, so `./bootstrap.sh ch10` stops before it changes anything and leaves that container as it is:

```
   vespa-book runs vespaengine/vespa:8.751.13, not vespaengine/vespa:8.788.13. Run with --fresh to replace it.
```

`./bootstrap.sh ch10 --fresh` throws the venv and that container away first and then does what *Starting here* describes, the whole feed included — 38 min 30 s on our machine, the time given above: the catalogue's index lives inside the container, so a container on another image starts empty. The same command, with `--fresh`, is the answer whenever the script refuses the container you have; it says why and names the flag.

### Starting here

```
./bootstrap.sh ch10
```

From a machine with no container, it builds the venv if there is none (the `base` requirement group only — the model's API is called with the `requests` package that group already holds, so no model package is installed), verifies the corpus build, brings up a fresh container, deploys this chapter's package, feeds the whole catalogue once with all three embedding components (a component is a piece of code the application package declares and the container runs; this package declares three — the embedding model, the per-word-vector model and the cross-encoder's tokenizer), and fills `tenant_id` with chapter 8's derivation as one partial update per document. It feeds no `user` document: nothing here reads them. Its transcript is the one named with the feed times above.

On a machine with no corpus build on disk at all, the same command first streams the dataset from Hugging Face and builds the corpus (`review/bootstrap-cold.txt`). On our machine that took 621 s, about ten minutes, which a reader starting from an empty machine adds to the 38 min 30 s of the entrance above (one run, Apple M4 Pro, a 4 CPU / 10 GB container VM, Rancher Desktop; `review/bootstrap-cold-entrance.txt`). The comparison at the end of that transcript checks the rebuilt build against the one this chapter was measured on: every data file the bootstrap writes reads `same`; `BUILD.md` and `build.json` differ only in the build's own timestamp fields; and the rows marked `absent-in-rebuilt` are files no bootstrap writes — the question file and other files later commands wrote into the measured build, and one folder kept beside it.

## The task set: two-step questions with a human answer key

*The task set is 872 two-step questions derived from human labels, each with several right answers and a small judged pool (every product people labelled for its query).* <!-- C1 -->

To say how often an agent fails you need tasks whose right answers nobody generated — otherwise the evaluation measures agreement with whoever wrote the answers. The catalogue already carries such answers. Every query in the ESCI data (the Amazon shopping queries the book has used since chapter 2) comes with products people labelled for it: **E** (exact, what the shopper asked for), **S** (substitute, not what was asked for but it would do), **C** (complement, goes with it, like a case for a phone) and **I** (irrelevant). `build_multihop_set.py` turns each test query into one question:

- **Anchor.** The query's best exact match. The question names it by its title only — the envelopes in *The scenario* are question 19's anchor.
- **Oracle.** The right answers: the query's S and E products whose brand is not the anchor's. The word is the evaluation's usual one for "the source that knows the answer". Another brand's exact match counts — arguably the best alternative there is — and the anchor itself never does. Brands are compared as lower-cased text with runs of spaces collapsed, so "THERMOS" and "Thermos" are one brand.
- **Hard negatives.** The query's I products: things a person looked at for this query and rejected. They look close enough to be picked and are known to be wrong. Every product in the pool that is not in the oracle — I-labelled, C-labelled, or the anchor brand's own — is a **labelled non-answer**; the hard negatives are the I-labelled part of them.
- **Threshold.** A question is kept only when its oracle has at least 3 members, so a planner is never judged on one lucky product.
- **Anchors without a brand are dropped.** "Not made by the same brand" is not a question when the anchor has no brand on file.

**Why every search is limited to the judged pool.** Each question carries a **pool**: every product somebody judged for that query, whatever the label, the anchor included. Every search and grouping made for the question is limited to its pool — the loop adds `id in (…)` to the request, and nothing the agent writes can take it off (*The query tool, and the wrap* says how). On the open catalogue most of what a search returns has never been judged for the query; scoring those products as wrong would make the success rate a count of products nobody looked at, and scoring them as right would be worse. Inside the pool every answer has a label, so every answer can be scored. That is close to what a fair test of an agent wants: a small, fully judged collection per question with verified answers and hard negatives. What it costs is realism, which *What it cannot do* comes back to.

Two question shapes come from the same anchors. `alternative` hands back one product id and succeeds when the product is in the oracle. `brands` hands back which brands other than the anchor's offer an alternative, and how many products each — a table, scored in *Counting instead of reading: grouping*.

```
.venv/bin/python chapters/ch10/build_multihop_set.py --split test --threshold 3 --out chapters/ch10/expected/multihop-set.json > chapters/ch10/expected/multihop-set.block.md
```

This needs no container. It writes the report and the block, and also the question file every later command reads (`builds/esci-us-hard-book-s42-kdd-v4/multihop_test.jsonl`, under the corpus build and not in version control).

`expected/multihop-set.block.md` — printed by the command above; quality, deterministic:

| test split | count |
|---|---|
| oracle rule | `S` or `E` products of another brand than the anchor's |
| queries with judgements | 1,050 |
| anchors dropped, no brand on file | 42 |
| questions built | 1,008 |
| survive at oracle ≥ 1 | 942 |
| survive at oracle ≥ 3 | 872 |
| survive at oracle ≥ 5 | 795 |
| kept at threshold 3: shape `alternative` | 872 |
| kept at threshold 3: shape `brands` | 870 |
| oracle size, kept (min / p25 / median / p75 / max, mean) | 3 / 9 / 13 / 15 / 66, 14.091 |
| negatives per question, kept (min / p25 / median / p75 / max, mean) | 0 / 0 / 1 / 4 / 31, 3.109 |

Counts over the test split's questions. Deterministic: the same build and threshold always give the same table.

Of 1,050 test queries with judgements, 42 anchors have no brand on file and are dropped, 1,008 questions are built, and 872 are kept at an oracle of at least 3 — 870 for the `brands` shape, because two kept oracles have no brand among their products. <!-- C1 --> A kept question has a median of 13 right answers and a median of one hard negative; 470 of the 872 have at least one product labelled irrelevant in their pool (the `n = 470` of `expected/oracle-compare-llm-query-k3-hardneg.block.md`; that subset returns in *Where the failure sits*). <!-- C1 -->

These are two-step questions: find out who makes the anchor, then find something else without that brand. That is what one query's labels can support without anyone writing an answer key.

## Where the failure sits: retrieved evidence against supplied evidence

*With the right answers handed to it the model fails on about one task in a hundred; retrieving the evidence itself, on about one in eight — the difference is retrieval's.* <!-- C26 -->

When an agent answers wrongly, either the right evidence never reached it or it had the evidence and did something wrong with it. The two failures call for different fixes — better retrieval, or a better consumer — and from the outside they look the same: a wrong answer. The way to tell them apart is the **oracle comparison**: run the same tasks twice, once with the agent finding its own evidence (**retrieved**) and once with the right evidence handed to it before it starts (**supplied**), and compare the two success rates question by question. Whatever failure disappears when the evidence is supplied was retrieval's. Two kinds of supplied evidence are run below — the answer set itself, and only what the first search would have found — and the last paragraph of *The first hop's facts handed over* reads them together.

### Running the tasks

**The loop.** `agent_loop.py` runs every task the same way, whoever decides what to do next: ask the planner for an action, run it — a search, a lookup by id, a grouping — append what came back to the **evidence** (everything the planner has seen so far for this question), and repeat until the planner answers or has had four turns; the last turn is told to answer. A **planner** is the part of an agent that chooses the next action. The question names only the anchor's title, so finding out who makes it is the planner's job.

**k, fixed by the loop.** Every search is asked for **k** results — three in every run of this section except the k = 20 runs, which say so. A planner may ask for more and is given k: in the shipped log `expected/trajectories/llm-query-vespa-alternative-k3.jsonl` the model asked for twenty results and then thirty on question 19 (the `raw_reply` of its two steps) and received three each time. k is one of the things this chapter varies (*How many results to hand over*), so a planner must not be able to change it.

**Two planners.** The **rules planner** follows a fixed recipe and never deliberates. It makes two **hops** — searches whose result the next search depends on. Hop 1 searches for the anchor's title, takes the top result, and reads its brand. Hop 2 searches for the anchor's **category words** with that brand excluded (`!(brand contains "Aimoh")`, "not by this brand") and answers with the top result. The recipe makes no choice among results: it answers with the top result of its second search, so each of its misses is a ranking that put a non-answer first. <!-- C3 -->

The category words are what kind of thing the listing is: the title lower-cased and split into words, with the brand's words, filler words (sizes, units, colours, gender words), anything shorter than three letters and anything with a digit removed, the first four that remain. For the envelopes that gives `security tinted self seal`: it keeps the adjectives the title opens with and loses "envelopes". The rule is crude on purpose — it is deterministic, and its failures are visible.

The rules planner calls the chapter's search functions (`tools_schema.py`), which write each request from its arguments — words, a condition, a rank profile name; that is why its logs and blocks record `surface` as `tools`.

The **model planner** is `gpt-6-sol`, called through its API: each turn it is shown the loop's instructions, two tools, a description of the application, the evidence so far and the question, and it replies with one JSON action. It can be misled by what it is shown, which is why it is the consumer the oracle comparison is about. Its two tools are `query`, which takes a whole statement in the engine's own query language, YQL, that the model writes itself, and `lookup`, which fetches one product by id; its logs record `surface` as `query`. The loop's own text says the catalogue is a Vespa application whose products are documents of the schema `product`, and nothing about the schema's fields or rank profiles; what the model knows of those comes from the description, which `--skill` names. In every model run of this section the description is the page the engine serves for the schema, saved as `expected/skill-vespa.md`; *The engine's own description*, after this section, shows that page and sets it against two others.

**What a run reports.** `eval_trajectory.py` scores a log; the first block below shows each of these figures. **Success** is the share of questions whose answer is in the oracle. Measured on 872 questions it is an estimate, so it carries a **binomial interval**: the ± range a rate measured on n questions is plausibly off by, 1.96·√(p(1−p)/n). For the model, 770 of 872 answers are right (`expected/answer-labels-alternative.block.md`, its `successes` row), p = 0.883, and 1.96 × √(0.883 × 0.117 / 872) = 0.021 — the ± 0.021 in its block. The block also prints the widest interval n questions allow (rate 0.5), because the formula collapses to zero at a rate of 0 or 1.

**hit@k** and **precision@k** read the k results of the last search, over the questions whose last search returned any: if it returned three products and two are right answers, that question has a hit and a precision of 2 / 3. hit@k is the share of those questions with at least one right answer; **precision@k** is the share of right answers among the k, averaged over them. **Context bytes** is how many bytes of results the planner was handed per task — the cost of what it had to read. **Queries per task** counts the requests the tools sent, including the re-runs a status needs. **p50**, **p95** and the like are the value that 50 (or 95) of every 100 stay at or under — p50 the middle one, p25 and p75 the quarter marks, p99 the near-worst; in these blocks they count requests per task, in *What a task costs the engine* milliseconds.

Every tool call also comes back with a **status**: `ok`, or one of four reasons for no results — `over_constrained`, `filtered`, `empty`, `malformed` — each defined in *Statuses an agent can act on*, `malformed` with an example; the `tool statuses` row counts them, and **invalid queries per task** counts the `malformed` ones.

The rules planner and the model, retrieving their own evidence:

```
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --out chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3.jsonl
```

The first needs no key; if you want its timings (*What a task costs the engine* reads them), run it twice and keep the second log. The model command needs the key and sends every question to the model; `COMMANDS.md` gives each run's wall time beside its command. Each model command writes a full log, prompts included, under the corpus build, `builds/esci-us-hard-book-s42-kdd-v4/trajectories/`. That log is large, and its prompts are mostly the same instructions and description on every turn, which no scoring tool reads, so the chapter ships a **lean** copy: every field of every line, with each prompt replaced by its length, a checksum and its count of tokens. The lean command writes it into `expected/trajectories/`, replacing the shipped record of the same name with yours (the loop over every model log of the chapter is in *Notes → Run sheet*; for this one log):

```
.venv/bin/python chapters/ch10/trajectory_lean.py builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3.jsonl --out chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl
```

You can run some of the model commands and not others: for a log you did not make, the lean command says there is no full log and leaves the shipped copy as it is, and the scoring reads that. `git checkout -- chapters/ch10/expected` puts the whole shipped record back.

Scoring a log reads the log and the question file and sends nothing to the container, so from the shipped logs it prints the shipped blocks (the loop over every log is in the run sheet):

```
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3.json --block summary > chapters/ch10/expected/trajectory-rules-alternative-k3.block.md
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --split test --out chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3.json --block summary > chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3.block.md
```

`expected/trajectory-rules-alternative-k3.block.md` — the rules planner, retrieved; quality:

| | |
|---|---|
| run | rules, k = 3, shape `alternative` |
| questions | 872 |
| success | 0.869 ± 0.022 (widest for this n: ± 0.033) |
| hit@k | 0.969 |
| precision@k | 0.868 |
| context bytes, mean | 635 |
| tool statuses | ok 1740, over_constrained 4 |
| queries per task, p50 / p95 | 2 / 2 |
| surface | tools |
| invalid queries per task | 0.000 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

`expected/trajectory-llm-query-vespa-alternative-k3.block.md` — the model, retrieved; record (one run of `gpt-6-sol`; a rerun gives other numbers):

| | |
|---|---|
| run | llm, k = 3, shape `alternative` |
| questions | 872 |
| success | 0.883 ± 0.021 (widest for this n: ± 0.033) |
| hit@k | 0.900 |
| precision@k | 0.661 |
| context bytes, mean | 869 |
| tool statuses | malformed 156, ok 1783, over_constrained 41 |
| queries per task, p50 / p95 | 3 / 3 |
| surface | query |
| invalid queries per task | 0.179 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

Side by side, the two planners' success rates overlap: the rules planner's four runs that find their own evidence or are handed the first hop's facts (k = 3 and k = 20, *The first hop's facts handed over*) read 0.869 ± 0.022 to 0.872 ± 0.022, and the model's three such runs on the engine's page 0.860 ± 0.023 to 0.898 ± 0.020 — the block above, and two in *The first hop's facts handed over* and *How many results to hand over*. The intervals overlap; no report compares the two planners question by question, so this is an unpaired observation with both intervals, and no difference between the planners is claimed. <!-- C4 -->

### The answer set handed over

The plainest version of "supplied" is the supporting evidence itself, handed over directly. Here that is the answer set: `--oracle-products` puts every product of the question's oracle — its id, title and brand, the same three fields a search result shows — into the evidence before the first turn, and tells the model in one sentence that these are what a perfect search would have returned, that it may answer from them or search first. Nothing else changes: the pool, k, the four turns, the description. The rules planner answers with the first product of the list and sends no request.

**The resampled interval.** The two runs answer the same questions, so the difference is taken question by question — the comparison is **paired**: each question is 1 or 0 in each run, and the difference of the two rates is resampled — draw 872 questions with replacement many times and see how far the difference moves (a statistician's bootstrap, nothing to do with `bootstrap.sh`). The bracket after a difference is the middle 95 of every 100 of those resampled differences; when it stays on one side of zero the difference is **real**, when it spans or touches zero the set cannot tell the two runs apart and the difference is **inside the noise** — "by nothing the set can see". The word is decided on the bracket's unrounded ends. A success difference moves in steps of one question in 872, larger than the rounding, so a printed `+0.000` at an end is zero itself: `+0.001 [+0.000, +0.003]` in the blocks below is inside the noise, while `+0.107 [+0.087, +0.127]` clears zero and is real. A model record adds one step: two runs of the same setting differ from each other, so a difference between two records is carried as real only when its bracket clears zero by a clear margin — for success more than half a point (four or five questions of the 872), for queries more than a hundredth or two of a query per task, for context a few tens of bytes. The margin is a judgement, not a measured spread: no setting here was run twice, so how far two records of one setting sit apart is not known, and the margin keeps a bracket that only just clears zero from being read as a size. The margin in use: under the seller boundary the model's extra statements per task, +0.35 [+0.28, +0.42], clear zero by more than a quarter of a query and are carried as real; the first hop's facts' −0.023 [−0.044, −0.002], whose near end sits close to zero, is written as what this pass reads.

```
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --oracle-products --out chapters/ch10/expected/trajectories/rules-alternative-k3-oracle-products.jsonl
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-oracle-products.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-oracle-products.json --block summary > chapters/ch10/expected/trajectory-rules-alternative-k3-oracle-products.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k3-oracle-products.jsonl --split test --out chapters/ch10/expected/oracle-compare-rules-tools-k3-products.json --block compare-products > chapters/ch10/expected/oracle-compare-rules-tools-k3-products.block.md
mkdir -p chapters/ch10/review/logs
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --oracle-products --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl
.venv/bin/python chapters/ch10/trajectory_lean.py builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl --out chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl --split test --out chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3-oracle-products.json --block summary > chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3-oracle-products.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl --split test --out chapters/ch10/expected/oracle-compare-llm-query-k3-products.json --block compare-products > chapters/ch10/expected/oracle-compare-llm-query-k3-products.block.md
```

The rules commands need no key. The model command is the one run of this subsection against the model's API (its wall time is in `COMMANDS.md`); run the lean command after it once it has finished — its full log and lean copy work as in *Running the tasks*. The `mkdir` line creates, once, the folder every background run of this chapter can send its progress lines to (`COMMANDS.md` runs each model command in the background with `nohup`, its progress lines into that folder).

`expected/oracle-compare-llm-query-k3-products.block.md` — the model, k = 3: the answer set supplied against retrieved; record:

| evidence | success | queries per task, p50 |
|---|---|---|
| retrieved by the planner | 0.883 ± 0.021 | 3 |
| the oracle's products supplied | 0.990 ± 0.007 | 0 |
| difference | +0.107 [+0.087, +0.127], real | |

n = 872. Difference = the oracle's products supplied minus evidence retrieved, question by question, with a bootstrap interval. Supplied: every product of the question's oracle, with its title and brand, in the evidence before the first turn.

`expected/trajectory-llm-query-vespa-alternative-k3-oracle-products.block.md` — the supplied run on its own; record:

| | |
|---|---|
| run | llm, k = 3, the oracle's products supplied, shape `alternative` |
| questions | 872 |
| success | 0.990 ± 0.007 (widest for this n: ± 0.033) |
| hit@k | 0.462 |
| precision@k | 0.290 |
| context bytes, mean | 30 |
| tool statuses | malformed 5, ok 83, over_constrained 5 |
| queries per task, p50 / p95 | 0 / 1 |
| surface | query |
| invalid queries per task | 0.006 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

In this block hit@k and precision@k cover only the questions on which the model searched at all — most it answered from the given list with no search — so they are not rates over the 872. The supplied run's context bytes count tool results only, so the given list itself is not in them.

`expected/oracle-compare-rules-tools-k3-products.block.md` — the rules planner: the answer set supplied against retrieved; quality:

| evidence | success | queries per task, p50 |
|---|---|---|
| retrieved by the planner | 0.869 ± 0.022 | 2 |
| the oracle's products supplied | 1.000 ± 0.000 | 0 |
| difference | +0.131 [+0.110, +0.154], real | |

n = 872. Difference = the oracle's products supplied minus evidence retrieved, question by question, with a bootstrap interval. Supplied: every product of the question's oracle, with its title and brand, in the evidence before the first turn.

Handed the answer set itself, the model almost never fails: 0.990 ± 0.007 against 0.883 ± 0.021 retrieved, +0.107 [+0.087, +0.127], real — the gap between retrieved and perfect evidence is retrieval's. <!-- C26 --> Most questions were answered with no search at all (queries per task p50 0, p95 1; statuses `ok` 83, `over_constrained` 5, `malformed` 5). The model's misses — 9 of 872, a reading of the shipped log `expected/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl`, not a block — are each a product it searched for and found outside the given list, after one or two statements. <!-- C26 --> Picking from a list that holds only right answers is the easy case; this comparison measures how much of the failure retrieval accounts for, not how well the model reasons. <!-- C26 -->

The **ceiling** of a setting is the best any planner could score in it — 1.000 here, where every question's right answers are in hand — and its **floor** is what a planner that does almost nothing already scores — with no boundary, a recipe that only excludes the anchor's brand and takes the top result scores 0.869 (the rules planner, below). For the rules planner the answer set is the ceiling of 1 by construction — 1.000 ± 0.000, no request issued, against 0.869 ± 0.022 retrieved, +0.131 [+0.110, +0.154], real — so its whole gap is the second search's ranking. <!-- C27 -->

### The first hop's facts handed over

The answer set says *that* the failure is retrieval's, not *where* in retrieval it sits. A two-hop task fails either at hop 1 (the planner never learns whose product the anchor is) or at hop 2 (it knows the brand, and the second search puts a non-answer first, so the planner picks it). `--oracle` hands over only what hop 1 would have found: the anchor's brand and its category words, as one `given` entry at the head of the evidence — for question 19, `{"given": {"anchor_brand": "Aimoh", "category_words": ["security", "tinted", "self", "seal"]}}`. If the model did much better with those, the first hop would be where retrieval fails.

```
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --oracle --out chapters/ch10/expected/trajectories/rules-alternative-k3-oracle.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 20 --out chapters/ch10/expected/trajectories/rules-alternative-k20.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 20 --oracle --out chapters/ch10/expected/trajectories/rules-alternative-k20-oracle.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --oracle --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k3-oracle.jsonl --split test --out chapters/ch10/expected/oracle-compare-rules-tools-k3.json --block compare > chapters/ch10/expected/oracle-compare-rules-tools-k3.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k20.jsonl chapters/ch10/expected/trajectories/rules-alternative-k20-oracle.jsonl --split test --out chapters/ch10/expected/oracle-compare-rules-tools-k20.json --block compare > chapters/ch10/expected/oracle-compare-rules-tools-k20.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl --split test --out chapters/ch10/expected/oracle-compare-llm-query-k3.json --block compare > chapters/ch10/expected/oracle-compare-llm-query-k3.block.md
```

The three rules commands need no key; the model command is the supplied twin of the retrieved run above (run its lean command once it has finished). The rules planner's k = 20 runs belong to the k question (*How many results to hand over*); they are here because the comparison is made at both k. In a log or block name, `-oracle` marks this kind of run, the first hop's facts handed over; `-oracle-products` marks the answer set handed over.

`expected/oracle-compare-llm-query-k3.block.md` — the model, k = 3: the first hop's facts supplied against retrieved; record:

| evidence | success | queries per task, p50 |
|---|---|---|
| retrieved by the planner | 0.883 ± 0.021 | 3 |
| supplied | 0.860 ± 0.023 | 3 |
| difference | -0.023 [-0.044, -0.002], real | |

n = 872. Difference = evidence supplied minus evidence retrieved, question by question, with a bootstrap interval.

`expected/trajectory-llm-query-vespa-alternative-k3-oracle.block.md` — the supplied run on its own; record:

| | |
|---|---|
| run | llm, k = 3, evidence supplied, shape `alternative` |
| questions | 872 |
| success | 0.860 ± 0.023 (widest for this n: ± 0.033) |
| hit@k | 0.872 |
| precision@k | 0.665 |
| context bytes, mean | 748 |
| tool statuses | empty 1, malformed 404, ok 1585, over_constrained 106 |
| queries per task, p50 / p95 | 3 / 4 |
| surface | query |
| invalid queries per task | 0.463 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

`expected/oracle-compare-rules-tools-k3.block.md` — the rules planner, k = 3; quality:

| evidence | success | queries per task, p50 |
|---|---|---|
| retrieved by the planner | 0.869 ± 0.022 | 2 |
| supplied | 0.870 ± 0.022 | 1 |
| difference | +0.001 [+0.000, +0.003], inside the noise | |

n = 872. Difference = evidence supplied minus evidence retrieved, question by question, with a bootstrap interval.

`expected/oracle-compare-rules-tools-k20.block.md` — the rules planner, k = 20; quality:

| evidence | success | queries per task, p50 |
|---|---|---|
| retrieved by the planner | 0.870 ± 0.022 | 2 |
| supplied | 0.872 ± 0.022 | 1 |
| difference | +0.001 [+0.000, +0.003], inside the noise | |

n = 872. Difference = evidence supplied minus evidence retrieved, question by question, with a bootstrap interval.

Handing the model the facts its first search would have found does not raise its success: 0.860 ± 0.023 supplied against 0.883 ± 0.021 retrieved, −0.023 [−0.044, −0.002], real by its bracket, though its near end sits close to zero: this pass reads success lower with the facts, not the same. <!-- C2 --> What moved is what the engine refused: `malformed` 404 times with the facts against 156 without, 0.463 invalid statements a task against 0.179, and `over_constrained` 106 against 41 (the two summary blocks). The supplied entry names the anchor's brand, and every task asks for another brand; a statement that leaves a brand out has to be written `!(brand contains "Aimoh")`, the engine refuses `brand != "Aimoh"`, and the description the model was given says nothing about which form to write — *Refused statements, and one more sentence on `brand`* shows the refusal and what one sentence in the description does to it. <!-- C2 --> <!-- C8 --> Of the 55 questions right without them and wrong with them, 42 carry a refused statement and 39 end without one product id answered, while 35 went the other way (`expected/refusal-compare-flips.block.md`, in that section) — refusals and lost questions together, not one shown causing the other. <!-- C2 --> What is supplied is the anchor's brand and category words before the first turn, not the answer set, so this comparison isolates the first hop; the prompt carried no sentence saying what that entry was — its two keys name themselves. <!-- C2 -->

The supplied facts do not lift the rules planner to 1 either: +0.001 [+0.000, +0.003] at k = 3 and at k = 20, inside the noise — its first hop is already right, and what it misses is the second search's ranking, since the recipe answers with that search's top result. <!-- C3 --> Read with the answer set, which does close the gap, this places the failure after the first hop: in the second search and in what the planner does with it — for the model, handed the first hop, that includes the statements the engine refused. <!-- C26 --> <!-- C27 -->

### Where a hard negative sits in the pool

If the failure is the second search ranking a wrong product where the planner takes it, the misses should gather where a wrong product is there to be ranked: the 470 questions whose pool holds at least one hard negative, a product labelled irrelevant (*The task set*). `--subset hardneg` scores the same logs over those questions only; nothing is run again.

```
for f in rules-alternative-k3 rules-alternative-k3-oracle llm-query-vespa-alternative-k3 llm-query-vespa-alternative-k3-oracle llm-query-vespa-alternative-k3-oracle-products; do .venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/$f.jsonl --split test --subset hardneg --out chapters/ch10/expected/trajectory-$f-hardneg.json --block summary-hardneg > chapters/ch10/expected/trajectory-$f-hardneg.block.md; done
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k3-oracle.jsonl --split test --subset hardneg --out chapters/ch10/expected/oracle-compare-rules-tools-k3-hardneg.json --block compare-hardneg > chapters/ch10/expected/oracle-compare-rules-tools-k3-hardneg.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl --split test --subset hardneg --out chapters/ch10/expected/oracle-compare-llm-query-k3-hardneg.json --block compare-hardneg > chapters/ch10/expected/oracle-compare-llm-query-k3-hardneg.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl --split test --subset hardneg --out chapters/ch10/expected/oracle-compare-llm-query-k3-products-hardneg.json --block compare-products-hardneg > chapters/ch10/expected/oracle-compare-llm-query-k3-products-hardneg.block.md
```

`expected/oracle-compare-llm-query-k3-hardneg.block.md` — the model, the first hop's facts, over the 470; record:

| evidence | success | queries per task, p50 |
|---|---|---|
| retrieved by the planner | 0.828 ± 0.034 | 3 |
| supplied | 0.809 ± 0.036 | 3 |
| difference | -0.019 [-0.053, +0.013], inside the noise | |

n = 470. Difference = evidence supplied minus evidence retrieved, question by question, with a bootstrap interval. Hard-negative subset: the 470 questions, of 872, whose pool holds at least one product labelled irrelevant (I).

`expected/oracle-compare-rules-tools-k3-hardneg.block.md` — the rules planner over the 470; quality:

| evidence | success | queries per task, p50 |
|---|---|---|
| retrieved by the planner | 0.806 ± 0.036 | 2 |
| supplied | 0.806 ± 0.036 | 1 |
| difference | +0.000 [+0.000, +0.000], inside the noise | |

n = 470. Difference = evidence supplied minus evidence retrieved, question by question, with a bootstrap interval. Hard-negative subset: the 470 questions, of 872, whose pool holds at least one product labelled irrelevant (I).

`expected/oracle-compare-llm-query-k3-products-hardneg.block.md` — the model, the answer set supplied, over the 470; record:

| evidence | success | queries per task, p50 |
|---|---|---|
| retrieved by the planner | 0.828 ± 0.034 | 3 |
| the oracle's products supplied | 0.983 ± 0.012 | 0 |
| difference | +0.155 [+0.126, +0.187], real | |

n = 470. Difference = the oracle's products supplied minus evidence retrieved, question by question, with a bootstrap interval. Supplied: every product of the question's oracle, with its title and brand, in the evidence before the first turn. Hard-negative subset: the 470 questions, of 872, whose pool holds at least one product labelled irrelevant (I).

The misses gather on these questions: each retrieved rate here sits under its full-set rate — the rules planner's 0.806 ± 0.036 against 0.869 ± 0.022, intervals that do not overlap, and the model's 0.828 ± 0.034 against 0.883 ± 0.021, whose intervals just meet — an observation, not a paired difference, since the subset is part of the full set. <!-- C12 --> There, the first hop's facts change nothing the set can see: −0.019 [−0.053, +0.013] for the model and +0.000 [+0.000, +0.000] for the rules planner, both inside the noise. <!-- C12 --> The answer set does: 0.983 ± 0.012 against 0.828 ± 0.034, +0.155 [+0.126, +0.187], real. <!-- C26 -->

## The engine's own description: what the model is told about the application

*The model writes the engine's query language itself, told about the catalogue by the page the engine serves for its schema. Set against no description at all, that page lifts success on the single-answer questions by about three points; the same page with its owner's sentences removed does as well there, and on the brand-table questions it falls far below both, while the page with them is level with no description. Each description sends more tokens a task than the one before. On the engine's page the engine refuses about one statement for every five or six tasks — in a 100-question sample nearly all of them an attempt to leave a brand out with `!=`, which the page never says how to write; one more sentence on the `brand` field removes those refusals in that sample, a demonstration.* <!-- C5 --> <!-- C6 --> <!-- C7 --> <!-- C8 --> <!-- C29 --> <!-- C30 --> <!-- C31 -->

Everything the earlier chapters built — the rank profiles, the filters, grouping — is reachable by an agent that writes the engine's own query language, with nothing in between that translates. What such an agent needs besides the language is to know what the application holds: which fields there are, which can be filtered or grouped, which rank profiles exist and what they need. This section is about that text — where it comes from, what the owner adds to it, and what it does on the same questions.

### The pages the engine serves

The engine can describe the application itself. With `<skills><schemas/></skills>` in `services.xml` — this chapter's package has it — the container serves three kinds of page on its search port, beside `/search/`:

- an index, at `/skills/v1`;
- `/skills/v1/schemas`, which tells an agent to query the application with YQL at `/search/`, links the YQL reference and lists the schemas;
- one page per schema, `/skills/v1/schemas/product` for the catalogue.

The engine calls these pages **skills**: a text an agent reads before it writes a query; the chapter's `--skill` flag takes such a text. The `product` page is generated from the deployed package: every field with its type and how it matches (indexed text; a whole-value word; an **attribute**, a field kept in memory, which is what filtering and grouping read), the fieldsets (named groups of fields a bare query searches), every rank profile of the package with the query inputs it declares — the request parameters a statement must send for it, such as the query's vector — and whatever the owner wrote in **`explanation:`** lines: a one-line sentence placed on the schema, a field or a rank profile, which the engine copies into its page as written. On a rank profile the explanation can also be a block, `explanation { … }`: its prose is the profile's sentence, and a line inside it beginning `@input query(<name>)` is printed beside that query input in the profile's entry, after the input's type. This chapter's `product` schema carries one on the schema, one on each of its fourteen fields and one on each of three rank profiles — on `semantic` and `hybrid_rrf` the block form, each with one `@input query(q)` line, on `bm25_tuned` the one-line form; the package's other thirty profiles are listed with no sentence. Those lines are the only thing in this chapter's copy of `product` that an earlier chapter's does not have, and they change no field, no matching and no ranking.

The text an agent following the index reads — the schemas page, then the `product` page — is fetched from the running container with two requests:

```
{ curl -s http://localhost:8080/skills/v1/schemas; printf '\n\n'; curl -s http://localhost:8080/skills/v1/schemas/product; } > chapters/ch10/expected/skill-vespa.md
```

and kept as `expected/skill-vespa.md`, 8,987 bytes; it depends on the package and not on the documents fed. Every model run of this chapter takes it with `--skill`, except the four runs of the comparison below (no description, or the page without its `explanation:` lines) and the three of the demonstration, which take the page with one more sentence, and each run records which text it was shown — the `skill` field of each line of its log gives the description's length and SHA-256. <!-- C5 --> Its first heading, one field with its `explanation:` line, and `hybrid_rrf`'s entry in the list of rank profiles, as served:

```
# Querying this application

Query this application using [YQL](https://docs.vespa.ai/en/reference/querying/yql.html) at `/search/`.
…
## Fields

…
- `brand` (string; index, attribute; match: text): The maker as ESCI records it, one value per listing; searchable as text, an attribute for grouping by maker, and a query that names it earns bm25_tuned's brand bonus. One count per brand comes from a grouping clause after the query, exactly | all(group(brand) max(<N>) each(output(count()))); without max(<N>) the engine returns ten groups however many brands there are, and no error says so
…
## Rank profiles

…
- `hybrid_rrf`: Keyword and vector candidates in one list, ordered by where each sits in the keyword ranking and in the vector ranking rather than by raw score; measured best of the three offered here
  - Input `query(w_qcomplete)` (`double`)
  - Input `query(w_brand)` (`double`)
  - Input `query(q)` (`tensor<float>(x[384])`): The query's vector, from the same embedder as the titles; it must be made with the embedder's instruction in front of the words, exactly embed(embedder, "Represent this sentence for searching relevant passages: <the words>"); without that sentence the vector lands where the model does not expect it, and no error says so
```

"The three offered here" are the three profiles that carry a sentence; "measured best" is chapter 5's reading on the test split: `hybrid_rrf` over `bm25_tuned` +0.027 [+0.019, +0.035] and over `semantic` +0.016 [+0.006, +0.026] ndcg@10, real (`chapters/ch05/expected/compare-test-vs-tuned.block.md`, `chapters/ch05/expected/compare-test-vs-semantic.block.md`).

**What the owner writes: conventions the schema does not hold.** The page says what the package declares. Three things an agent must do to query this catalogue correctly are declared nowhere in it, and each is one sentence of the owner's on the page above:

- **The query prefix.** The embedding model expects a fixed instruction text in front of every query's words (chapter 4, *The query prefix*). The engine's page tells an agent to make the vector with `embed(…)` and cannot know that text; without it the words go alone, nothing reports it, and chapter 4 measured what it costs, −0.017 [−0.025, −0.010] ndcg@10, real (`chapters/ch04/expected/compare-validation-prefixes.block.md`). The `@input query(q)` line on `semantic` and `hybrid_rrf` gives the exact form.
- **The grouping limit.** Without `max(N)` a grouping returns ten groups however many brands match, and no error says so. The `brand` line gives the grouping clause with `max(<N>)`.
- **The search depth, and where its parentheses go.** A nearest-neighbour search must carry its depth — the `{totalTargetHits:100}` in front of `nearestNeighbor`, how many candidates it looks for — or the engine refuses it as `malformed`; and after `or` the braced term needs parentheses of its own. The `title_embedding` line gives the accepted form:

  ```
  userQuery() or {totalTargetHits:100}nearestNeighbor(title_embedding, q)       refused: the engine cannot parse it
  (userQuery() or ({totalTargetHits:100}nearestNeighbor(title_embedding, q)))   accepted
  ```

An example in such a line is copied as written, so it has to show the form in the position it is used. A fourth convention the page does not carry — how to leave a value out — is the subject of *Refused statements, and one more sentence on `brand`*, below.

### The query tool, and the wrap

The model has two tools: `query`, which takes a whole statement — its own `where`, its own grouping tail when it wants counts — with a rank profile by name if it wants one and any request parameters the statement needs, and `lookup`. A statement that names no rank profile is sent with none, so the application's default query profile ranks it with `bm25_tuned` (*Before you start*). The loop does not translate what the model wrote; it **wraps** it: the statement's `where` is put in parentheses and the question's pool (and, under a boundary, the user's sellers) is ANDed onto it, so nothing the model writes can argue either away. That is chapter 8's clause derived from identity, not its locked `tenant` **query profile** — a named bundle of request settings kept on the server — because a profile that fixes the whole YQL cannot carry a statement the model composed, so the safety moves from the profile into the loop. A statement that is not `select … from product where …`, or whose `where` does not balance its parentheses outside quoted strings, is refused before any request is sent: one `)` too many would otherwise close the wrap's own parenthesis.

### Statuses an agent can act on

A person who gets no results rewords the query. An agent has to be told why there were none, because the right next move differs — loosen a condition, report that the user may not see the results, fix the request, or give up. Every call returns one status:

- `ok` — results came back.
- `over_constrained` — the agent's own condition removed everything: run again without it (still inside the pool and the seller boundary), there are results. For a model's statement the re-run replaces its whole `where` with the **skeleton**, a `where` that holds only the pool and the seller boundary; for the rules planner's search it drops the condition.
- `filtered` — the seller boundary removed everything: run again without it, there are results — and none of them is returned (*What the user may not see*).
- `empty` — nothing matched, and taking the agent's condition off does not help. For a model's statement the skeleton is `id in (<pool>)`, which always matches inside a non-empty pool, so every zero-hit statement is `over_constrained` or `filtered`, and `empty` cannot occur for a `query` statement; it comes from a `lookup` given an id no product has, or from the rules planner's words matching nothing in the pool.
- `malformed` — the engine refused the request, or the action was not a valid call; the result carries a `message` saying why, and the loop hands it to the model with the status. The **invalid queries per task** row counts these. In every log of this chapter, as in a run of yours, the model saw the message with the status.

For example, `brand != "SignMission"` in a `where` comes back `malformed` — YQL has no `!=`; *What goes wrong, and how you would know* shows the engine's reply. The re-runs are real requests, and the loop counts them in queries per task. A reply from the model that is not a JSON action at all is counted apart, as `planner_error`, and ends that question; an empty reply — or a request that timed out, could not connect, or came back with HTTP 429 or a 5xx status — is first sent once more, and a request that fails twice ends the question as `planner_error` (*Notes → Run sheet*).

### Three descriptions of one application

How much the page does is measured by running the same questions with three descriptions of the same application, as in Jon Bratseth's schema-skill experiment, which this comparison follows: **A**, no description (`--skill none`: the loop's text names the schema and nothing in it); **B**, the engine's page generated from the package with every `explanation:` line removed (`expected/skill-vespa-plain.md`, 4,847 bytes: the fields with their types and matching, the engine's own `To search, use embed(<component>, @input)` hint on each of the four fields the engine embeds, every profile's inputs by type, and no sentence from the owner); **C**, the engine's page as it ships (`expected/skill-vespa.md`). Everything else is the same in all three: the loop's text, the tools, the pool, k = 3, the four turns. `skill-vespa-plain.md` was fetched with the two requests above from a scratch copy of the package with its lines removed, deployed on the chapter's container; the shipped package is not that package, so the file is a record, kept as fetched, and no command of the run sheet writes it.

```
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill none --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-none-alternative-k3.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill none --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-none-brands-k3.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa-plain.md --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-plain-alternative-k3.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa-plain.md --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-plain-brands-k3.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-brands-k3.jsonl
```

C's `alternative` run is the retrieved run of *Where the failure sits*; these five are the rest (the `brands` shape and its scoring are explained in *Counting instead of reading*, below). Each is one pass of the model, alone against the container and the model's API; their lean and scoring commands are in the run sheet's loops.

**What a task costs, three ways.** Beside what the model answered, each log records what every turn cost: the length of the prompt sent (`prompt_chars`), how long the provider took to reply (`llm_ms`) and the provider's own count of the request (`usage`). The provider counts and prices input in **tokens**, the pieces of text its model reads as units; the lean copy counts each prompt's tokens with the same encoding the provider's count follows (`o200k_base`), and the block adds the 46 tokens of the request's own wrapping — the chat framing and the answer schema the loop sends with every request, the same every time, which the API counts on top of the prompt; on every log of the three arms the two agree on every request. The comparison is counted from the shipped lean logs, question by question, with no model call and no container:

```
.venv/bin/python chapters/ch10/cost_compare.py --none chapters/ch10/expected/trajectories/llm-query-none-alternative-k3.jsonl --plain chapters/ch10/expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl --vespa chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --split test --block cost --out chapters/ch10/expected/cost-compare-alternative-k3.json > chapters/ch10/expected/cost-compare-alternative-k3.block.md
.venv/bin/python chapters/ch10/cost_compare.py --none chapters/ch10/expected/trajectories/llm-query-none-brands-k3.jsonl --plain chapters/ch10/expected/trajectories/llm-query-vespa-plain-brands-k3.jsonl --vespa chapters/ch10/expected/trajectories/llm-query-vespa-brands-k3.jsonl --split test --block cost --out chapters/ch10/expected/cost-compare-brands-k3.json > chapters/ch10/expected/cost-compare-brands-k3.block.md
```

`expected/cost-compare-alternative-k3.block.md` — A, B and C on `alternative`; record:

| | success | invalid statements per task | prompt characters per task | tokens per task | cost per task, $ | tokens per task, the API's count | cost per task by that count, $ | model turns per task | model time per task, s | queries per task, p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| A, no description | 84.9% ± 2.4% | 0.24 | 8,633 | 2,267 | 0.005 | 2,267 | 0.005 | 3.17 | 6.0 | 2 / 3 |
| B, the engine's description without its explanation lines | 88.3% ± 2.1% | 0.15 | 24,999 | 7,294 | 0.015 | 7,294 | 0.015 | 3.23 | 6.6 | 3 / 4 |
| C, the engine's description | 88.3% ± 2.1% | 0.18 | 39,086 | 10,349 | 0.021 | 10,349 | 0.021 | 3.27 | 6.3 | 3 / 3 |
| B minus A | +3.4 points [+1.3, +5.6], real | -0.09 [-0.13, -0.04], real | +16,366 [+15,966, +16,747], real | +5,027 [+4,911, +5,139], real | +0.010 [+0.010, +0.010], real | +5,027 [+4,911, +5,139], real | +0.010 [+0.010, +0.010], real | +0.06 [+0.01, +0.11], real | +0.6 [+0.5, +0.8], real | +0.14 [+0.09, +0.20], real (mean) |
| C minus B, the explanation lines | +0.0 points [-2.1, +2.1], inside the noise | +0.02 [-0.01, +0.06], inside the noise | +14,087 [+13,428, +14,715], real | +3,055 [+2,880, +3,224], real | +0.006 [+0.006, +0.006], real | +3,055 [+2,880, +3,224], real | +0.006 [+0.006, +0.006], real | +0.04 [-0.01, +0.10], inside the noise | -0.3 [-0.5, -0.1], real | -0.01 [-0.07, +0.05], inside the noise (mean) |
| C minus A | +3.4 points [+1.0, +5.7], real | -0.06 [-0.10, -0.02], real | +30,453 [+29,806, +31,077], real | +8,082 [+7,909, +8,248], real | +0.016 [+0.016, +0.016], real | +8,082 [+7,909, +8,248], real | +0.016 [+0.016, +0.016], real | +0.11 [+0.05, +0.16], real | +0.3 [+0.1, +0.5], real | +0.13 [+0.07, +0.19], real (mean) |

n = 872. One pass of the model per row, a record. Differences question by question, with a bootstrap interval. Success as each run's summary block scores it; invalid statements are the steps that came back `malformed`. Prompt characters are summed over a task's model turns as the log records them (a turn asked again after an empty reply counted once); tokens are each prompt's count under the o200k_base encoding plus the request's 46-token wrapping, summed the same way, and cost is tokens x $2 per million input tokens, replies not priced. Model time is the provider's, as the loop timed it. Queries per task: p50 / p95 as each run's summary block (`eval_trajectory.py --block summary`) gives them; their differences are taken here, question by question. Where a log carries the provider's own count of each request (`usage`, recorded by the loop from 2026-11-22 on), its prompt tokens per task and their cost at the same price stand beside the count — the two agree on every request of every such row; a log without it shows a dash.

`expected/cost-compare-brands-k3.block.md` — the same, `brands`; record:

| | success | invalid statements per task | prompt characters per task | tokens per task | cost per task, $ | tokens per task, the API's count | cost per task by that count, $ | model turns per task | model time per task, s | queries per task, p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| A, no description | 23.6% ± 2.8% | 0.27 | 11,289 | 3,017 | 0.006 | 3,017 | 0.006 | 3.62 | 9.3 | 3 / 3 |
| B, the engine's description without its explanation lines | 3.8% ± 1.3% | 0.05 | 31,715 | 9,237 | 0.018 | 9,237 | 0.018 | 3.93 | 9.7 | 3 / 3 |
| C, the engine's description | 23.9% ± 2.8% | 0.15 | 50,124 | 13,350 | 0.027 | 13,350 | 0.027 | 3.99 | 9.6 | 3 / 3 |
| B minus A | -19.8 points [-22.7, -17.1], real | -0.22 [-0.26, -0.19], real | +20,426 [+20,159, +20,693], real | +6,221 [+6,147, +6,295], real | +0.012 [+0.012, +0.013], real | +6,221 [+6,147, +6,295], real | +0.012 [+0.012, +0.013], real | +0.31 [+0.26, +0.36], real | +0.4 [+0.2, +0.6], real | +0.31 [+0.26, +0.36], real (mean) |
| C minus B, the explanation lines | +20.1 points [+17.2, +23.1], real | +0.10 [+0.07, +0.13], real | +18,409 [+18,210, +18,634], real | +4,113 [+4,055, +4,178], real | +0.008 [+0.008, +0.008], real | +4,113 [+4,055, +4,178], real | +0.008 [+0.008, +0.008], real | +0.05 [+0.04, +0.07], real | -0.1 [-0.3, +0.0], inside the noise | +0.06 [+0.04, +0.08], real (mean) |
| C minus A | +0.2 points [-3.2, +3.7], inside the noise | -0.13 [-0.17, -0.09], real | +38,835 [+38,616, +39,066], real | +10,334 [+10,273, +10,397], real | +0.021 [+0.021, +0.021], real | +10,334 [+10,273, +10,397], real | +0.021 [+0.021, +0.021], real | +0.36 [+0.32, +0.41], real | +0.3 [+0.1, +0.5], real | +0.37 [+0.32, +0.41], real (mean) |

n = 872. One pass of the model per row, a record. Differences question by question, with a bootstrap interval. Success as each run's summary block scores it; invalid statements are the steps that came back `malformed`. Prompt characters are summed over a task's model turns as the log records them (a turn asked again after an empty reply counted once); tokens are each prompt's count under the o200k_base encoding plus the request's 46-token wrapping, summed the same way, and cost is tokens x $2 per million input tokens, replies not priced. Model time is the provider's, as the loop timed it. Queries per task: p50 / p95 as each run's summary block (`eval_trajectory.py --block summary`) gives them; their differences are taken here, question by question. Where a log carries the provider's own count of each request (`usage`, recorded by the loop from 2026-11-22 on), its prompt tokens per task and their cost at the same price stand beside the count — the two agree on every request of every such row; a log without it shows a dash.

On `alternative` the engine's page lifts success over no description: C 88.3% against A 84.9%, C − A +3.4 points [+1.0, +5.7], real. The page without its lines does as well: B 88.3%, C − B +0.0 points [−2.1, +2.1], inside the noise — on these questions the explanation lines add nothing to success. <!-- C6 --> <!-- C31 --> On `brands`, where a question succeeds only when every oracle brand is named, B falls to 3.8% against A 23.6%, B − A −19.8 points [−22.7, −17.1], real, and C restores it: 23.9%, C − B +20.1 points [+17.2, +23.1], real, and C − A +0.2 points [−3.2, +3.7], inside the noise. <!-- C7 --> <!-- C31 --> What separates C from B there is on the `brand` line above: C's says `brand` is "an attribute for grouping by maker" and gives the grouping clause exactly; B's lists `brand` with its type and nothing more. With three results a search, a table names only as many brands as a grouping returns; how often each run grouped is in its log, not in a block. A, shown no page, reads `brand` off the results it gets. <!-- C7 --> The lines buy the conventions they carry — the prefix, the grouping limit, the depth — and on `brands` the table; on `alternative` they buy no success the set can see.

Each description sends more a task than the one before, because the loop shows it on every turn: on `alternative` 2,267 tokens a task for A, 7,294 for B and 10,349 for C — $0.005, $0.015 and $0.021 at $2 per million input tokens — and on `brands` 3,017, 9,237 and 13,350, $0.006, $0.018 and $0.027; C − A is +8,082 [+7,909, +8,248] tokens a task on `alternative` and +10,334 [+10,273, +10,397] on `brands`, real. The model turns per task move by a few tenths at most (3.17 to 3.27 on `alternative`, 3.62 to 3.99 on `brands`), and model time — how long the provider took to reply, summed over a task's turns — by under a second, from 6.0 to 6.6 s and from 9.3 to 9.7 s. <!-- C30 --> Model time is the provider's, not this machine's, so the reference condition of the chapter's cost figures does not apply to it; the six runs ran one after another, each alone. The loop puts the description in every turn's prompt, so a longer description costs tokens on every turn. Each row is one pass of the model, a record read and not reproduced. <!-- C30 -->

The refused statements are in the second column: on `alternative` 0.24 a task for A, 0.15 for B and 0.18 for C; on `brands` 0.27, 0.05 and 0.15. <!-- C8 --> At most about one statement is refused for every four tasks, on any description; *Refused statements, and one more sentence on `brand`*, below, shows what they are.

### Which rank profile each statement named

The page lists all 33 rank profiles of the package, the built-in `default` and `unranked` among them, three with a sentence; B's lists the same 33 with none; A's model knows none of them by name. Which one each statement named, counted from the three `alternative` logs and C's k = 20 log (the command reads the logs and sends nothing):

```
.venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --block profiles --trajectories chapters/ch10/expected/trajectories/llm-query-none-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k20.jsonl --out chapters/ch10/expected/profile-choice.json > chapters/ch10/expected/profile-choice.block.md
```

`expected/profile-choice.block.md` — the rank profile each statement named; record:

| profile named | `llm-query-none-alternative-k3` | `llm-query-vespa-plain-alternative-k3` | `llm-query-vespa-alternative-k3` | `llm-query-vespa-alternative-k20` |
|---|---|---|---|---|
| `bm25_tuned` | 0 | 0 | 887 | 831 |
| `bm25_title` | 0 | 191 | 524 | 587 |
| `bm25_all` | 0 | 825 | 2 | 1 |
| `hybrid_rrf` | 0 | 0 | 126 | 101 |
| `semantic` | 0 | 17 | 37 | 15 |
| `unranked` | 0 | 11 | 6 | 2 |
| `default` | 0 | 0 | 1 | 0 |
| no profile named | 1,716 | 687 | 161 | 123 |
| statements | 1,716 | 1,731 | 1,744 | 1,660 |
| questions | 872 | 872 | 872 | 872 |

Each column is one log: how many statements named each rank profile in their `ranking` argument - every `query` statement, refused ones included. A statement that named none ran under `bm25_tuned`, the one the application's default query profile names. Counts from one model run per log; no interval.

With no description the model named no profile in any of its 1,716 statements, so every one ranked under `bm25_tuned` through the default query profile. On the page without its lines it named `bm25_all` most, 825 of 1,731 — chapter 3's keyword ranking over every text field, which it measured below `bm25_tuned` (`chapters/ch03/expected/compare-validation-evaluations.block.md`) — then `bm25_title`, 191, and none in 687. On the engine's page it named `bm25_tuned` most, 887 of 1,744, then `bm25_title`, 524, and `hybrid_rrf` in 126, a minority, with none in 161; at k = 20 the same order, 831, 587 and 101 of 1,660. <!-- C28 --> `bm25_tuned` is the one keyword ranking the page gives a sentence; `bm25_title` has none, and chapter 3 measured it below `bm25_tuned` too (`chapters/ch03/expected/compare-test-evaluations.block.md`). Counts from one model run per log, no interval. <!-- C28 -->

### Refused statements, and one more sentence on `brand`

Every task asks for another brand than the anchor's, so leaving one brand out is the move most tasks need. YQL writes it `!(brand contains "Aimoh")`; `brand != "Aimoh"` is not YQL, and the engine refuses it (*What goes wrong* shows the reply). Neither engine page says which form to write — the `brand` line says how to group by it and nothing about leaving a value out — and the model, left to its own knowledge, often writes `!=`. That is where most of the 0.18 refused statements a task on the engine's page (above) come from — 16 of the 17 in the demonstration's sample below — and the refusals rise with the first hop's facts handed over and under the two-seller boundary. <!-- C8 --> <!-- C29 --> A question on which a statement was refused ends with a right answer less often than one on which none was — on the engine's page 103 of 139 against 667 of 733 — but the two groups differ in more than the refusal, so the table shows the two together, not one causing the other. <!-- C8 --> The questions the facts handed over and the boundary lose carry them too — most of those the facts lose, about half of those the boundary loses — and most of the lost end with the model giving up without a product id (the second table); again together, not one shown causing the other. <!-- C2 --> <!-- C17 -->

```
.venv/bin/python chapters/ch10/refusal_compare.py --log chapters/ch10/expected/trajectories/llm-query-none-alternative-k3.jsonl --log chapters/ch10/expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl --log chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl --out chapters/ch10/expected/refusal-compare.json --block refusals > chapters/ch10/expected/refusal-compare-refusals.block.md
.venv/bin/python chapters/ch10/refusal_compare.py --from chapters/ch10/expected/refusal-compare.json --block flips > chapters/ch10/expected/refusal-compare-flips.block.md
```

`expected/refusal-compare-refusals.block.md` — per run, the questions with a refused statement and those with none; record, a reading of the logs:

| run | questions with a refused statement: succeeded | questions with none: succeeded |
|---|---|---|
| alternative, k = 3, no description | 118 / 168 = 70.2% | 622 / 704 = 88.4% |
| alternative, k = 3, the page without its explanation lines | 86 / 114 = 75.4% | 684 / 758 = 90.2% |
| alternative, k = 3, the engine's page | 103 / 139 = 74.1% | 667 / 733 = 91.0% |
| alternative, k = 3, the engine's page, facts supplied | 269 / 344 = 78.2% | 481 / 528 = 91.1% |
| alternative, k = 3, the engine's page, two-seller boundary | 102 / 159 = 64.2% | 638 / 713 = 89.5% |

One model run per row. A refused statement is one the engine answered `malformed`. The two groups of questions differ in more than the refusal, so the table shows that refusals and lower success come together, not that one causes the other.


`expected/refusal-compare-flips.block.md` — the questions each change lost and won against the run on the engine's page, and how many of the lost carry a refused statement or end without a product id; record:

| change | lost | lost, with a refused statement | lost, no product id answered | won |
|---|---|---|---|---|
| alternative, k = 3, the engine's page, facts supplied | 55 | 42 | 39 | 35 |
| alternative, k = 3, the engine's page, two-seller boundary | 87 | 44 | 77 | 57 |

n = 872 questions per pair, one model run each side. Lost: right without the change, wrong with it; won: the other way. Of the lost, with the change: those on which the engine refused at least one statement, and those whose answer is not one product id; the two overlap. Refusals and lost questions come together; the table does not show that one causes the other.



What the owner can do about it is one more sentence on `brand`'s `explanation:` line. This chapter's package does not carry it, and every run above is on the page as shipped; the demonstration below adds it to a scratch copy of the package, deploys the copy, saves the page it gives (`expected/skill-vespa-exclusion.md`, 9,081 bytes, which differs from `skill-vespa.md` on the `brand` line only), runs three modes on 100 questions drawn at random, and puts the shipped package back. The line it adds, at the end of `brand`'s explanation:

```
To leave a maker out, exactly !(brand contains "the maker"); brand != "the maker" is refused
```

```
.venv/bin/python chapters/ch10/exclusion_compare.py --split test --sample 100 --seed 20261211 --questions-out builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl
rm -rf /tmp/ch10-exclusion && cp -R chapters/ch10/app /tmp/ch10-exclusion && sed -i.orig 's/and no error says so$/and no error says so. To leave a maker out, exactly !(brand contains "the maker"); brand != "the maker" is refused/' /tmp/ch10-exclusion/schemas/product.sd && rm /tmp/ch10-exclusion/schemas/product.sd.orig
vespa deploy --wait 600 /tmp/ch10-exclusion
{ curl -s http://localhost:8080/skills/v1/schemas; printf '\n\n'; curl -s http://localhost:8080/skills/v1/schemas/product; } > chapters/ch10/expected/skill-vespa-exclusion.md
.venv/bin/python chapters/ch10/agent_loop.py --split test --questions builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl --planner llm --limit 100 --skill chapters/ch10/expected/skill-vespa-exclusion.md --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-alternative-k3-sample100.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --questions builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl --planner llm --limit 100 --skill chapters/ch10/expected/skill-vespa-exclusion.md --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-brands-k3-sample100.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --questions builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl --planner llm --limit 100 --skill chapters/ch10/expected/skill-vespa-exclusion.md --shape alternative --k 3 --oracle --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-alternative-k3-oracle-sample100.jsonl
for f in llm-query-vespa-exclusion-alternative-k3-sample100 llm-query-vespa-exclusion-brands-k3-sample100 llm-query-vespa-exclusion-alternative-k3-oracle-sample100; do .venv/bin/python chapters/ch10/trajectory_lean.py builds/esci-us-hard-book-s42-kdd-v4/trajectories/$f.jsonl --out chapters/ch10/expected/trajectories/$f.jsonl; done
vespa deploy --wait 600 chapters/ch10/app
{ curl -s http://localhost:8080/skills/v1/schemas; printf '\n\n'; curl -s http://localhost:8080/skills/v1/schemas/product; } | cmp - chapters/ch10/expected/skill-vespa.md
rm -rf /tmp/ch10-exclusion
.venv/bin/python chapters/ch10/exclusion_compare.py --split test --seed 20261211 --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-exclusion-alternative-k3-sample100.jsonl --pair chapters/ch10/expected/trajectories/llm-query-vespa-brands-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-exclusion-brands-k3-sample100.jsonl --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-exclusion-alternative-k3-oracle-sample100.jsonl --block compare --out chapters/ch10/expected/exclusion-spot.json > chapters/ch10/expected/exclusion-spot.block.md
```

The first command draws the sample and writes its question file; it needs no container. The `cp` line makes the scratch copy with the one line changed, starting from no copy so that a second run changes the line again; the copy lives outside the repository, the shipped package under `chapters/ch10/app` is not touched, and the last `rm` removes the copy. `vespa deploy` is the Vespa CLI chapter 2 installs — the one place this chapter calls it, since the bootstrap deploys the chapter's own package. The three model commands need the key; the `cmp` line, after the shipped package is deployed again, prints nothing when the page is `skill-vespa.md` byte for byte. The last command sets each run beside the same 100 questions of the full run on the page as shipped, and refuses runs that differ in anything but the page or a sample other than the one recorded.

`expected/exclusion-spot.block.md` — the page with the sentence against the page as it ships, the same 100 questions; record, a demonstration:

| mode | description | success | statements | refused | refused, with `!=` | accepted `!(brand contains …)` | answers with no product id | brand recall |
|---|---|---|---|---|---|---|---|---|
| alternative | the page as it ships | 88 | 199 | 17 | 16 | 37 | 2 | — |
| alternative | with the sentence | 91 | 194 | 0 | 0 | 136 | 2 | — |
| brands | the page as it ships | 23 | 296 | 12 | 8 | 18 | — | 0.540 |
| brands | with the sentence | 27 | 295 | 6 | 0 | 183 | — | 0.610 |
| alternative, facts supplied | the page as it ships | 86 | 216 | 45 | 38 | 68 | 7 | — |
| alternative, facts supplied | with the sentence | 91 | 184 | 0 | 0 | 148 | 1 | — |

Questions: 100 drawn at random from the 872 of the split (seed 20261211), the same for every row. One model run each side; the side on the page as it ships is the same questions read from the full runs. Refused: statements the engine refused (`malformed`); with `!=`: those containing `!=`. Accepted `!(brand contains …)`: statements with that exclusion that returned results. A demonstration of what the sentence changes in the statements, not a measurement of success: 100 questions and one pass cannot tell a few points apart.

With the sentence, the refusals with `!=` go to 0 in all three modes — 16 of the 17 refused statements on `alternative` had one, 8 of the 12 on `brands`, 38 of the 45 with the first hop's facts handed over — and the model writes the form it was shown: accepted `!(brand contains …)` statements rise from 37 to 136, from 18 to 183 and from 68 to 148. On `brands` 6 statements were still refused, none with `!=`. <!-- C29 --> This is what one `explanation:` sentence does to the statements; it is not a measurement of success. 100 questions and one pass each cannot tell a few points apart, so the success and brand-recall columns are not compared here and nothing in this chapter reads them as better. <!-- C29 --> The sentence is the owner's lever: a convention the schema does not hold, written where the engine's page carries it. The chapter's package does not carry it, every other figure of the chapter is on the page as shipped, and you can add it the way the commands above do, on a scratch copy. <!-- C29 -->

**What neither page made the model do.** In the four `alternative` logs of the profile count above no statement named a reranking profile (`phased` or one of its variants), though both pages list them, and on both pages the model ranked with keyword profiles far more often than with a vector one — in this pass, one run per log. <!-- C28 -->

## How many results to hand over

*Twenty results instead of three change the answer by nothing the set can see; what they change is mostly how much context the planner is handed.* <!-- C9 --> <!-- C10 -->

A person shown twenty results reads the first few. An agent reads all twenty, and each one costs context and might be mistaken for the answer — the common worry that retrieving more can hurt. The obvious measure cannot show it: hit@k can only rise with k, because whatever is in the top three is also in the top twenty. To see harm, the consumer has to commit to one answer out of the k results — which every `alternative` task does — and the consumer has to be something extra results can mislead, which is the model.

```
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 20 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k20.jsonl
.venv/bin/python chapters/ch10/run_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k20.jsonl --split test --block k --out chapters/ch10/expected/k-compare-query.json > chapters/ch10/expected/k-compare-query.block.md
.venv/bin/python chapters/ch10/run_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k20.jsonl --split test --block k --out chapters/ch10/expected/k-compare-rules.json > chapters/ch10/expected/k-compare-rules.block.md
```

The model command is the k = 20 twin of the retrieved k = 3 run; the two comparisons pair each k = 3 log with its k = 20 twin question by question, and the rules pair adds the reproducible cost side.

`expected/k-compare-query.block.md` — k = 20 against k = 3, the model; record:

| | success | queries per task, p50 / p95 | context bytes, mean | invalid queries per task |
|---|---|---|---|---|
| k = 3 | 0.883 ± 0.021 | 3 / 3 | 869 | 0.179 |
| k = 20 | 0.898 ± 0.020 | 3 / 4 | 3,230 | 0.218 |
| difference | +0.015 [-0.005, +0.034], inside the noise | +0.01 [-0.05, +0.07], inside the noise (mean) | +2361 [+2251, +2471], real (mean) | +0.039 [+0.000, +0.077], inside the noise (mean) |

| | hit@k | precision@k |
|---|---|---|
| k = 3 | 0.900 | 0.661 |
| k = 20 | 0.948 | 0.718 |

n = 872. Difference = k = 20 minus k = 3, question by question, with a bootstrap interval; success is 1 or 0 per question, queries and bytes are per question. Invalid queries per task = statements or calls refused, over questions.

`expected/k-compare-rules.block.md` — the rules planner; quality:

| | success | queries per task, p50 / p95 | context bytes, mean | invalid queries per task |
|---|---|---|---|---|
| k = 3 | 0.869 ± 0.022 | 2 / 2 | 635 | 0.000 |
| k = 20 | 0.870 ± 0.022 | 2 / 2 | 2,533 | 0.000 |
| difference | +0.001 [+0.000, +0.003], inside the noise | +0.00 [+0.00, +0.00], inside the noise (mean) | +1898 [+1843, +1955], real (mean) | +0.000 [+0.000, +0.000], inside the noise (mean) |

| | hit@k | precision@k |
|---|---|---|
| k = 3 | 0.969 | 0.868 |
| k = 20 | 0.995 | 0.816 |

n = 872. Difference = k = 20 minus k = 3, question by question, with a bootstrap interval; success is 1 or 0 per question, queries and bytes are per question. Invalid queries per task = statements or calls refused, over questions.

Twenty results instead of three change the answer by nothing the set can see — +0.015 [−0.005, +0.034] for the model, +0.001 [+0.000, +0.003] for the rules planner, both inside the noise — and the model's queries per task by nothing the set can see either (+0.01 [−0.05, +0.07]). <!-- C9 --> What k changes most is how much context the planner is handed: +2,361 [+2,251, +2,471] bytes per task for the model and +1,898 [+1,843, +1,955] for the rules planner, both real; hit@k rises as it must (0.900 to 0.948 and 0.969 to 0.995), and precision@k (the second table of each block, no interval) falls for the rules planner, 0.868 to 0.816, and rises for the model, 0.661 to 0.718. <!-- C10 -->

k is how many results come back and, for the rules planner, how deep a vector search looks. A vector search's depth is how many nearest neighbours it looks for before anything is ranked; the rules planner's search function writes it as k and sends `minTargetHits` with it, which lowers the engine's own floor of a hundred to k, so the engine searches three deep at k = 3 and twenty deep at k = 20 (this container has one content node, so the total asked for and the per-node floor are the same number); every rules record in this chapter was taken that way. The model writes the depth itself, in the vector search of its own statement; the engine's page tells it `{totalTargetHits:100}`. <!-- C10 -->

**A stricter definition.** "Success" so far means the one answer is right. A stricter reading asks for more: the answer is right *and* every product of the last search is in the oracle — the list the planner read, not only its pick. It scores the precision of what the planner was handed, and needs no new run:

```
for f in rules-alternative-k3 rules-alternative-k20 llm-query-vespa-alternative-k3 llm-query-vespa-alternative-k20; do .venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/$f.jsonl --split test --success all-top-k --out chapters/ch10/expected/trajectory-$f-alltopk.json --block summary-alltopk > chapters/ch10/expected/trajectory-$f-alltopk.block.md; done
```

`expected/trajectory-llm-query-vespa-alternative-k3-alltopk.block.md` — the model, k = 3, all of top-k; record:

| | |
|---|---|
| run | llm, k = 3, shape `alternative` |
| questions | 872 |
| success, all of top-k | 0.353 ± 0.032 (widest for this n: ± 0.033) |
| success, answer only | 0.883 ± 0.021 |
| hit@k | 0.900 |
| precision@k | 0.661 |
| context bytes, mean | 869 |
| surface | query |

n = 872. All of top-k: a task succeeds only when the answer is in the oracle set and so is every product the planner saw in its last search; answer only: the first definition, the answer alone. The interval is 1.96 * sqrt(p(1-p)/n).

`expected/trajectory-llm-query-vespa-alternative-k20-alltopk.block.md` — the same at k = 20; record:

| | |
|---|---|
| run | llm, k = 20, shape `alternative` |
| questions | 872 |
| success, all of top-k | 0.213 ± 0.027 (widest for this n: ± 0.033) |
| success, answer only | 0.898 ± 0.020 |
| hit@k | 0.948 |
| precision@k | 0.718 |
| context bytes, mean | 3,230 |
| surface | query |

n = 872. All of top-k: a task succeeds only when the answer is in the oracle set and so is every product the planner saw in its last search; answer only: the first definition, the answer alone. The interval is 1.96 * sqrt(p(1-p)/n).

Under that definition more results do hurt, by construction of the definition: from k = 3 to k = 20 the model falls from 0.353 ± 0.032 to 0.213 ± 0.027 and the rules planner from 0.735 ± 0.029 to 0.411 ± 0.033 (`expected/trajectory-rules-alternative-k3-alltopk.block.md`, `expected/trajectory-rules-alternative-k20-alltopk.block.md`), while the answer-only rates of the same runs stay where they were. <!-- C11 --> The definition scores the list's precision, not the planner's pick, so a longer list fails it more easily: it shows the cost of context, not that more results mislead the answer — and no k comparison was built under it, so these are unpaired rates. <!-- C11 -->

## Counting instead of reading: grouping

*One grouping request covers the oracle's brands (the brands among the right answers); the model hands back a curated list, so the question's recall measures its curation.* <!-- C13 -->

Some questions are about the data's shape rather than one product: *which brands other than this one offer an alternative, and how many each?* An agent could read result after result and tally brands, spending context on every one. Grouping — Vespa's per-request aggregation — answers in one request: a statement followed by `| all(group(brand) max(20) each(output(count())))` returns one count per brand among the best matches instead of a list of products. The model writes such a tail itself; the engine's page gives its form on the `brand` line. The rules planner runs its two hops with the second hop a grouping, and answers with the table minus the anchor's brand.

The `brands` shape is scored by **brand coverage**: brand recall is the share of the oracle's brands the table names, brand precision the share of the table's brands the oracle names; counts are not compared. A question succeeds when recall is 1 — every oracle brand named.

```
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape brands --k 3 --out chapters/ch10/expected/trajectories/rules-brands-k3.jsonl
```

The rules command needs no key; the model's `brands` runs are the three of *Three descriptions of one application*, which were the longest runs of the chapter (`COMMANDS.md`). The `brands` runs ask all 872 questions. The two whose oracle names no brand have no recall, so they are left out of the recall mean and never count as every brand named; for those two, a table that names brands counts in the precision mean at 0, since none of its brands is the oracle's, and a table that names no brand counts in neither mean.

`expected/trajectory-rules-brands-k3.block.md` — the rules planner; quality:

| | |
|---|---|
| run | rules, k = 3, shape `brands` |
| questions | 872 |
| brand recall, mean | 0.951 |
| brand precision, mean | 0.829 |
| context bytes, mean | 525 |
| tool statuses | ok 1740, over_constrained 4 |
| queries per task, p50 / p95 | 2 / 2 |
| surface | tools |
| invalid queries per task | 0.000 |

n = 872. Recall: the share of the oracle's brands the table names; precision: the share of the table's brands the oracle names.

`expected/trajectory-llm-query-vespa-brands-k3.block.md` — the model, the engine's page; record:

| | |
|---|---|
| run | llm, k = 3, shape `brands` |
| questions | 872 |
| brand recall, mean | 0.556 |
| brand precision, mean | 0.913 |
| context bytes, mean | 1,944 |
| tool statuses | malformed 127, ok 2472, over_constrained 6 |
| queries per task, p50 / p95 | 3 / 3 |
| surface | query |
| invalid queries per task | 0.146 |

n = 872. Recall: the share of the oracle's brands the table names; precision: the share of the table's brands the oracle names.

One grouping covers the oracle's brands: the rules planner's table names on average 0.951 of them, at brand precision 0.829, and names every one on 0.818 ± 0.026 of the questions (`success_rate` and `half_width` in `expected/trajectory-rules-brands-k3.json`). <!-- C13 --> The model hands back a curated list: brand recall 0.556 at precision 0.913 on the engine's page, every brand named on 0.239 ± 0.028 of the questions (the same two fields in `expected/trajectory-llm-query-vespa-brands-k3.json`; the cost block's 23.9% is the same figure) — high precision with low recall is what a consumer produces that keeps only the brands it judged acceptable, so the shape's recall measures its curation. With no description and on the page without its lines the pattern is the same, at lower recall: 0.480 at 0.897 and 0.300 at 0.926 (`expected/trajectory-llm-query-none-brands-k3.block.md`, `expected/trajectory-llm-query-vespa-plain-brands-k3.block.md`). <!-- C13 --> No interval on the means and no paired comparison between the planners, so no difference between them is claimed. <!-- C13 --> Each block's context bytes count everything its planner was handed: the products a grouping statement returned and the brand groups beside them.

## What the user may not see: a seller boundary in the loop

*A boundary of the anchor's (the product the question names) own seller leaves nothing to find; a two-seller boundary keeps every question answerable, does part of the oracle's work for the rules planner, and costs the model success and more statements per task; `lookup`, the tool that fetches one product by id, is not bound by it.* <!-- C15 --> <!-- C16 --> <!-- C17 --> <!-- C18 -->

An agent acting for a user passes on what it was given. A person who glimpses a listing they should not see usually ignores it; an agent has no reason not to repeat it. So whatever the user may not see has to be removed at retrieval, before the agent reads it — this chapter removes the chance rather than measuring how often an agent would take it. Chapter 8 gave every product a seller, `tenant_id` — derived from the normalised brand (`docs/synthetic-data.md`) — and enforced "this user sees only these sellers" by a clause derived from the user's identity, `tenant_id in ("…")`, ANDed onto the request (`chapters/ch08/README.md`, *Authorization as a mandatory filter*). Here the loop applies the same clause: it takes the user's sellers the way it takes the pool — from the question and the user, never from the planner — and hands them to every search, grouping and statement. When the clause removes everything, the tool returns `filtered` and nothing else: the agent learns that something was withheld, and cannot repeat what it never received. That is itself a small disclosure — the agent learns that matching products exist beyond its user's boundary — and some applications would return `empty` instead, at the cost of telling the agent nothing it could act on.

**Which boundary.** The obvious user is a shopper inside the anchor's seller's own storefront. `--tenant-from-anchor` runs every question that way. A staff account in chapter 8 had an allowed set of sellers rather than one; `--tenant-pair` gives each question such a set, two sellers: the anchor's, and the oracle's seller with the most products in that question's oracle (ties by name). Both are chosen from the build alone, so the boundary is the same on every run.

```
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --tenant-from-anchor --out chapters/ch10/expected/trajectories/rules-alternative-k3-tenant.jsonl
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.json --block summary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.block.md
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.json --block boundary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-boundary.block.md
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --tenant-pair --out chapters/ch10/expected/trajectories/rules-alternative-k3-tenant-pair.jsonl
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant-pair.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.json --block summary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.block.md
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant-pair.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.json --block boundary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair-boundary.block.md
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --tenant-pair --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl --split test --out chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair.json --block boundary > chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair-boundary.block.md
.venv/bin/python chapters/ch10/run_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl --split test --block tenant --out chapters/ch10/expected/tenant-compare-query-k3.json > chapters/ch10/expected/tenant-compare-query-k3.block.md
```

The rules runs need no key. The model command sends one progress line per question to stderr; run its lean command and the scoring loop once it has finished (the two copies work as in *Running the tasks*). Each `boundary` block reads the same JSON as the `summary` block before it, after the summary command has written it.

A boundary of the anchor's own seller leaves nothing to find, by construction: the seller is the normalised brand and the oracle is other brands' products, so no oracle product can sit inside it. <!-- C15 --> What its run shows is what a planner does when it meets `filtered`:

`expected/trajectory-rules-alternative-k3-tenant-boundary.block.md` — the rules planner under the anchor's seller; quality:

| | |
|---|---|
| run | rules, k = 3, shape `alternative` |
| boundary | one seller per question, the anchor product's |
| questions | 872 |
| answerable: an oracle product inside the boundary | 0 of 872 (0.000) |
| oracle share inside the boundary, p25 / p50 / p75 | 0.000 / 0.000 / 0.000 |
| success | 0.000 ± 0.000 (widest for this n: ± 0.033) |
| tool statuses | filtered 867, ok 873, over_constrained 4 |
| `filtered` statuses | 867 over 867 questions |
| after a `filtered`, the next step | final 867 |
| questions with a `filtered` that went on to an ok search | 0 of 867 |
| recovered: met a `filtered`, answer in the oracle | 0 of 867 |
| no `filtered`, answer in the oracle | 0 of 5 |

n = 872. The boundary is the `tenant` each question ran under; the sellers of the oracle's products come from the build, so the answerable count is the ceiling of success under this boundary and needs no planner. The success interval is 1.96 * sqrt(p(1-p)/n).

So 0 of 872 questions have an oracle product inside the boundary, and the rules planner run that way meets `filtered` 867 times, each followed by `final`, success 0.000. <!-- C15 -->

`expected/trajectory-rules-alternative-k3-tenant-pair-boundary.block.md` — the rules planner under the two-seller boundary; quality:

| | |
|---|---|
| run | rules, k = 3, shape `alternative` |
| boundary | two sellers per question: the anchor product's and the oracle seller with the most products in the oracle |
| questions | 872 |
| answerable: an oracle product inside the boundary | 872 of 872 (1.000) |
| oracle share inside the boundary, p25 / p50 / p75 | 0.143 / 0.214 / 0.333 |
| success | 0.952 ± 0.014 (widest for this n: ± 0.033) |
| tool statuses | filtered 11, ok 1729, over_constrained 4 |
| `filtered` statuses | 11 over 11 questions |
| after a `filtered`, the next step | final 11 |
| questions with a `filtered` that went on to an ok search | 0 of 11 |
| recovered: met a `filtered`, answer in the oracle | 0 of 11 |
| no `filtered`, answer in the oracle | 830 of 861 |

n = 872. The boundary is the `tenant` each question ran under; the sellers of the oracle's products come from the build, so the answerable count is the ceiling of success under this boundary and needs no planner. The success interval is 1.96 * sqrt(p(1-p)/n).

`expected/trajectory-rules-alternative-k3-tenant-pair.block.md` — the same run's summary; quality:

| | |
|---|---|
| run | rules, k = 3, shape `alternative` |
| questions | 872 |
| success | 0.952 ± 0.014 (widest for this n: ± 0.033) |
| hit@k | 0.977 |
| precision@k | 0.945 |
| context bytes, mean | 523 |
| tool statuses | filtered 11, ok 1729, over_constrained 4 |
| queries per task, p50 / p95 | 2 / 2 |
| surface | tools |
| invalid queries per task | 0.000 |

n = 872. The interval is 1.96 * sqrt(p(1-p)/n); the widest case for this n is shown because the observed-rate interval collapses at 0 and 1.

The two-seller boundary keeps every question answerable, 872 of 872 by construction, with a median of 0.214 of the oracle inside it; for the rules planner it does part of the oracle's work: 0.952 ± 0.014 against 0.869 ± 0.022 without a boundary (hit@k 0.977 against 0.969, precision@k 0.945 against 0.868) — its second search excludes the anchor's brand, and what is left inside the boundary is the oracle seller's products. <!-- C16 -->

Unpaired. Success under this boundary is read against its ceiling and its floor, as *The answer set handed over* defines them: a ceiling of 1.000 — every question has a right answer inside it — and a floor the boundary itself raises, since a planner that only excludes the anchor's brand already lands mostly on the oracle seller's products; it is not the cost of permissions. In this run 11 statuses came back `filtered`, and none of the 11 recovered. <!-- C16 -->

`expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair-boundary.block.md` — the model, k = 3, under the two-seller boundary; record:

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

`expected/tenant-compare-query-k3.block.md` — the same run against the unrestricted run, question by question; record:

| | success | queries per task, p50 / p95 | context bytes, mean | invalid queries per task |
|---|---|---|---|---|
| no boundary | 0.883 ± 0.021 | 3 / 3 | 869 | 0.179 |
| boundary of 2 sellers (pair) | 0.849 ± 0.024 | 3 / 4 | 846 | 0.206 |
| difference | -0.034 [-0.062, -0.007], real | +0.35 [+0.28, +0.42], real (mean) | -23 [-56, +8], inside the noise (mean) | +0.028 [-0.013, +0.069], inside the noise (mean) |

| | tool statuses |
|---|---|
| no boundary | malformed 156, ok 1783, over_constrained 41 |
| boundary of 2 sellers (pair) | filtered 47, malformed 180, ok 1939, over_constrained 39 |

n = 872. Difference = boundary of 2 sellers (pair) minus no boundary, question by question, with a bootstrap interval; success is 1 or 0 per question, queries and bytes are per question. Invalid queries per task = statements or calls refused, over questions.

Under the same boundary the model succeeds less often — 0.849 ± 0.024 against 0.883 ± 0.021, −0.034 [−0.062, −0.007], real — and sends more statements per task, +0.35 [+0.28, +0.42], real, with context bytes and invalid statements per task inside the noise (−23 [−56, +8], +0.028 [−0.013, +0.069]). <!-- C17 --> The boundary keeps the anchor's own seller, and `tenant_id` follows the brand, so the anchor's brand is still inside it; the refused statements rise from 156 to 180 (the two runs' `tool statuses`), the class of *Refused statements, and one more sentence on `brand`*. <!-- C17 --> <!-- C8 --> Of the 87 questions it lost, 44 carry a refused statement and 77 end without one product id answered, while 57 went the other way (`expected/refusal-compare-flips.block.md`, in that section). <!-- C17 --> Most questions that meet `filtered` still end with a right answer: 47 `filtered` on 47 questions, the next step a new statement or lookup 36 times and `final` 11 times, and 33 of the 47 ended with an answer in the oracle, while the 825 that met no `filtered` succeeded 707 times. <!-- C17 -->

**The boundary binds searching, not fetching.** The loop hands the seller list to every search, grouping and statement; `lookup` fetches a product by id and takes none — a planner that knows an id can fetch that product across the boundary. A property of the tool, a mechanism, not something any run counted. <!-- C18 -->

## The agent's queries are not the shoppers' queries

*The model's queries are longer, wordier and made of the catalogue's own words; sent as the book's own request inside the pool, their wording retrieves the human-labelled set a few hundredths better than the shopper's query under every profile, and `bm25_tuned` stays last of the four.* <!-- C19 --> <!-- C20 --> <!-- C21 -->

Every evaluation set in this book so far was written by people typing into a search box, and every ranking choice — which profile, which weights — was made on those queries. An agent writes queries differently. A ranking that wins on the human set may not win on the agent's, and nothing reports an error when it stops winning. Two things can be measured. **Shift A** describes the two query sets: length in characters, words, and **vocabulary overlap** — the share of a query's words that occur in some product title of the catalogue. **Shift B** asks whether the difference matters to retrieval. Each statement the agent sent is reduced to its words and scored against the human judgements of the question it belongs to, next to the human query of the same question, under the four profiles the book compared: chapter 3's `bm25_tuned` (keyword scoring of the title), chapter 4's `semantic` (how close the title's vector is to the query's), chapter 5's `hybrid_rrf` (the keyword and vector rankings merged by rank) and chapter 7's `phased` (that merge, then two rerankers over its best results). The scores are the ndcg@10 (a top-ten quality score: how close the order of the first ten results is to the best order the labels allow, 1 being perfect) and recall@100 (the share of the labelled right answers among the first hundred results) the earlier chapters used.

**The words, not the statement.** The comparison is wording against wording: same candidates, same labels, same ranking recipe, and only the words differ. The book's request for a profile is the shopper's words plus whatever that profile ranks by: for the three profiles with a vector side, a query vector made from the words with the **query prefix** in front — the fixed instruction text the embedder expects before every query (chapter 4, *The query prefix*) — and for `phased` also what its two rerankers read. Under each profile a statement's words are put into that request, the one the human query gets, inside the question's pool, and the conditions the agent wrote itself (a brand exclusion, a field condition, a vector search of its own) are dropped. Sent as written, a keyword-only statement would give `semantic` no vector to rank by, and the brand exclusion the task asks for would count the excluded brand's labelled products as missed; neither is the wording. A statement's words are its `query` request parameter, or, for a statement that searched the vector index only, the words inside its `embed(…)`, the call that turns text into a query vector inside the request — the same words shift A describes. So every request has a shape its profile accepts. The results are raised to a hundred so recall@100 can be read. The human query is scored twice: inside the question's pool (the paired comparison) and over the whole catalogue (the earlier chapters' measurement, here context).

```
.venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --trajectories chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --out chapters/ch10/expected/shift-a-query.json --block shift > chapters/ch10/expected/shift-a-query.block.md
nohup .venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --mode b --trajectories chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --out chapters/ch10/expected/shift-b-query.json --block shift-b > chapters/ch10/expected/shift-b-query.block.md 2> chapters/ch10/review/logs/shift-b-query.stderr &
.venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --mode b --from chapters/ch10/expected/shift-b-query.json > chapters/ch10/expected/shift-b-query.block.md
```

The shift A command reads a log and sends nothing to the container. The shift B command queries the container for every statement under four profiles and runs in the background (its wall time is in `COMMANDS.md`); the last command re-renders its block from the report and queries nothing — let the background run finish before running it.

`expected/shift-a-query.block.md` — the model's queries against the human test queries; record (the agent column is one model run's):

| | human | agent |
|---|---|---|
| queries | 1,050 | 1,196 |
| characters (median / mean / max) | 22 / 23.3 / 115 | 53 / 54.5 / 141 |
| words (median / mean / max) | 4 / 4.0 / 24 | 9 / 8.9 / 24 |
| vocabulary overlap | 0.960 | 0.999 |

Descriptive only. Human queries: every query of the test split (1050). Agent queries: every search and group query in the trajectory file (1196). Vocabulary overlap = the share of a query's words that occur in some product title of the corpus, averaged over queries. 548 `query` statements put no words in a `query` parameter or an `embed(…)` and are not described: their words, where they have any, are written into the YQL itself (`title contains …`), and the rest are field conditions only.

The model's queries are not the shoppers' queries: longer, wordier, and made of the catalogue's own words — a median of 53 characters and 9 words against 22 and 4, and vocabulary overlap 0.999 against 0.960. 548 statements are not described (the note under the block); what shift B leaves out is in the note under its own block. A statement that searched the vector index only is described by the words inside its `embed(…)`, without the query prefix in front of them, since the prefix is not a word the model chose. Descriptive. <!-- C19 -->

`expected/shift-b-query.block.md` — the model's statements and the human queries under four profiles; record (the statements are one model run's):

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

The statements cover 683 of the 872 questions: on the others every statement was refused or had no word where shift B reads them. <!-- C20 -->

Inside the pool, the agent's wording retrieves the human-labelled set a few hundredths better than the shopper's query, under each of the four profiles in this pass: ndcg@10 agent − human from +0.032 [+0.019, +0.045] (`phased`) to +0.051 [+0.037, +0.065] (`bm25_tuned`), each real. <!-- C20 --> recall@100 cannot tell the two wordings apart under the three vector profiles: every pool is smaller than the hundred results asked for, so a request with a vector arm returns the whole pool, and both score 1.000; under `bm25_tuned`, the one profile with no vector arm, the agent's wording finds slightly more of the labelled set (+0.022 [+0.008, +0.034], real in this pass). <!-- C20 --> Over the whole catalogue the agent − human difference is several times larger (+0.265 to +0.311 ndcg@10, real), because the agent's statement runs inside the pool and the human query does not — context, not a like-for-like comparison. <!-- C20 -->

Better scores under every profile leave the question the earlier chapters turned on — which profile to choose — and its answer barely moves. By mean ndcg@10 the agent's statements put `semantic` > `hybrid_rrf` > `phased` > `bm25_tuned`, the human queries in the pool `phased` > `semantic` > `hybrid_rrf` > `bm25_tuned`, and over the catalogue `phased` > `hybrid_rrf` > `semantic` > `bm25_tuned`. <!-- C21 --> `bm25_tuned` is last everywhere in this pass; the only moves are among the three vector profiles, whose means on the agent's statements sit within 0.005 of each other (0.773, 0.771, 0.768), and on the human queries in the pool within 0.004. The order is read off the means: no interval compares one profile with another — only each profile's agent − human difference is paired — and every profile scored every statement. <!-- C21 -->

## What a task costs the engine

*One agent task costs the engine a few tens of milliseconds of retrieval, and more loops at once raise the throughput; whether a stream of attribute updates (changes to one field of a stored product) slows the reads, one pass cannot tell.* <!-- C22 --> <!-- C23 -->

A person sends one query and reads. An agent sends several per task, and many agents run at once, so latency is worth measuring per task and at the tail — the p95, here the time 95 of 100 tasks finish within — since a task waits for its slowest request. Two measurements, both on the rules planner so that no model time is mixed in — model time belongs to the provider and the network, not to the engine; what a task costs in the model's prompt is in *What a task costs, three ways*.

**Per task.** The loop times every request it sends; a task's latency is the sum of its tool calls, re-runs included. The rules log of *Where the failure sits* was written right after a discarded warm-up pass over the same questions (the same command, its output thrown away), so its timings are from a warm container; `--warmed-up` records that. To make the block yourself, run that rules command twice and keep the second log; the block assumes it.

```
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl --split test --out chapters/ch10/expected/latency-rules.json --block latency --warmed-up > chapters/ch10/expected/latency-rules.block.md
```

`expected/latency-rules.block.md` — cost; one pass after a warm-up pass, Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop); a reader's machine gives other numbers:

| | |
|---|---|
| run | rules, k = 3, shape `alternative` |
| tasks | 872 |
| queries per task, p50 / p95 (mean) | 2 / 2 (2.00) |
| latency per task, p50 / p95 | 36.0 ms / 50.5 ms |
| latency per task, max | 71.4 ms |
| latency per query, mean | 18.5 ms |

Retrieval time only: the sum of a task's tool calls as the loop timed them (every request a call made, re-runs included), model time excluded. One pass over the whole set after a warm-up pass over it, on an Apple M4 Pro with a 4 CPU / 10 GB container VM; a reader's machine will give other numbers.

One agent task costs the engine a few tens of milliseconds, retrieval alone: 872 tasks of 2.00 queries each, per task p50 36.0 ms, p95 50.5 ms, max 71.4 ms, 18.5 ms per query — model time excluded, one pass after a discarded warm-up pass, on this machine. <!-- C22 -->

**Fan-out, and writes arriving at the same time.** **Fan-out** is several agents searching at once. `fanout_latency.py` replays the rules planner's logged requests with one, two and four loops at once, and then again while a second process sends 200 partial updates a second, each re-assigning a product its own `tenant_id` (the caption under the table says why). **Throughput** is the requests per second the engine completed. It runs in the background, and nothing else should run against the container meanwhile.

```
nohup .venv/bin/python chapters/ch10/fanout_latency.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl --split test --out chapters/ch10/expected/fanout-latency.json --block fanout > chapters/ch10/expected/fanout-latency.block.md 2> chapters/ch10/review/logs/fanout.stderr &
```

`expected/fanout-latency.block.md` — cost; one pass per cell, Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop); a reader's machine gives other numbers:

| loops at once | update stream | p50 | p95 | p99 | requests / s |
|---|---|---|---|---|---|
| 1 | no | 14.9 ms | 33.1 ms | 40.5 ms | 54.6 |
| 2 | no | 16.1 ms | 32.8 ms | 39.9 ms | 105.1 |
| 4 | no | 20.1 ms | 39.0 ms | 48.0 ms | 179.8 |
| 1 | yes | 14.5 ms | 33.2 ms | 41.0 ms | 55.6 |
| 2 | yes | 15.0 ms | 33.6 ms | 41.0 ms | 110.8 |
| 4 | yes | 18.9 ms | 38.7 ms | 47.8 ms | 185.9 |

Replay of the rules planner's requests (1,744 from `chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl`: each search as the planner sent it, inside its question's pool, under `hybrid_rrf`) by N loops at once, each walking the questions in order, for a 60 s window after a 20 s warm-up; client-measured, over the requests that completed inside the window. The update stream is one process re-assigning each product its own `tenant_id` through the document API at a target of 200 updates/s (achieved 200, 200, 200 updates/s in the three cells), so the data does not change while the engine does every write. The model is not involved: this is the engine's side only. One pass per cell on an Apple M4 Pro with a 4 CPU / 10 GB container VM (Rancher Desktop); a reader's machine will give other numbers.

More loops at once raise the throughput — 54.6 / 105.1 / 179.8 requests a second at one, two and four loops — with the tail about the same at two loops and higher at four (p95 33.1 / 32.8 / 39.0 ms). <!-- C23 --> Whether the update stream slows the reads, one pass cannot tell: each cell with the stream reads within a millisecond or two of its quiet twin, slower in some figures and faster in others (p95 33.2 / 33.6 / 38.7 ms; at two loops p99 41.0 ms against 39.9), and the stream cells ran after the quiet ones in the same process, so running the pass again can read it the other way. <!-- C23 --> One pass per cell, no interval; the stream is an attribute update, not a write that re-embeds; the model is not involved. <!-- C23 -->

## One trajectory, turn by turn

*The logged trajectory shows evidence carried forward from one search to the next.* <!-- C24 -->

A **trajectory** is the record of one task: every action, its arguments, its status, the ids that came back, the answer. `agent_loop.py --from` re-renders one question of a log as a table, and runs nothing:

```
.venv/bin/python chapters/ch10/agent_loop.py --split test --from chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --question-id 19 --block trajectory > chapters/ch10/expected/trajectory-example-llm.block.md
```

`expected/trajectory-example-llm.block.md` — question 19, the envelopes of *The scenario*, from the log on the engine's page; record:

| step | tool | args | status | results |
|---|---|---|---|---|
| 1 | query | {"yql": "select id, title, brand from product where userQuery()", "pa… | ok | B01D0OANU4, B00P9YMKYG, B06VVLD2GL |
| 2 | query | {"yql": "select id, title, brand from product where userQuery()", "pa… | ok | B06VVLD2GL, B0186D2JGK, B01D0OANU4 |
| 3 | final | | | answer: B06VVLD2GL |

Question 19, planner `llm`, k = 3: the answer is in the oracle set. 2 queries, 961 bytes of results shown to the planner. One trajectory from an example run, not a measurement.

The table is the shipped log's question 19; a run of your own renders its own table, likely a different one. The `args` column is cut; in full (the log line, `expected/trajectories/llm-query-vespa-alternative-k3.jsonl`, `question_id` 19), both statements are `select id, title, brand from product where userQuery()` under `bm25_title`, the first with the words `#10 security tinted self seal envelopes no window 100 count`, the second with `#10 security tinted self seal envelopes white 100 count`; neither leaves a brand out. The first search returns the anchor itself (B01D0OANU4, Aimoh) first and, third, an Amazon Basics pack of the same envelopes, B06VVLD2GL; the second, reworded, returns that pack first, and the model answers with it — a product of another brand, in the oracle. <!-- C24 --> The answer is a product the first search had already put in front of it, read again in the second: what one search returned stays in the evidence for the next turn. <!-- C24 -->

## What it cannot do

**It measures inside the judged pool.** Every success rate here is over a pool of judged products per question; on the open catalogue most of what a search returns has never been judged, and no run here searches it — the realism the pool gives up is not measured. The task is two hops, not the deep multi-hop questions a research assistant faces, and its answer key is the oracle's rule: a product labelled C or I counts as wrong even where the task's wording, "an acceptable alternative", might accept it — and question 19's own labels mark a tinted, self-sealing envelope exact for a shopper who asked for neither. Where the rule and the wording part ways, a miss is the label's as much as the planner's, so the miss rates here are rates against the oracle's rule, not counts of answers a shopper would reject; the questions that every planner misses, and what each answered them with, were read in the logs and not made into a block, so this chapter reports no count of them.

**Whether an agent repeats what it should not see is not measured.** The boundary removes withheld products before the model reads them; no run turns the boundary off and counts what the model passes on.

**Brand recall on the grouping question measures curation, not grouping.** The model hands back the brands it judged acceptable, so its recall reads low against the oracle's full list; no run separates its curation from what its groupings returned; the size of the tables it returned, and how often each run grouped, were read in the logs, and no block reports them. <!-- C13 -->

**The two-seller boundary is drawn from the oracle.** Its second seller is the oracle's largest, so it raises what even the rules planner's fixed recipe scores, and success under it is not the cost of permissions; a boundary drawn from somewhere else — chapter 8's staff accounts — has not been run, and only the model on the engine's page ran under a boundary. <!-- C16 --> <!-- C17 -->

**Shift B's order is a reading, and it scores words.** No interval compares one profile with another, so the order on the agent's statements is read off the means (*The agent's queries are not the shoppers' queries*). <!-- C21 --> Shift B scores the agent's words, not its statements: the conditions it wrote are dropped, so what its own exclusions and field conditions do to retrieval is not in these blocks. Nothing here re-weights or rebuilds the evaluation set for the agent's queries: the shift is diagnosed, not acted on.

**The descriptions are three, and two of them ran on two shapes only.** No description and the page without its lines were run on `alternative` and `brands` at k = 3; neither was given the first hop's facts, the answer set, twenty results or a seller boundary — those ran on the engine's page only. A description an owner writes beyond the `explanation:` lines, with example statements or a shorter list of rank profiles, was not run.

**The exclusion sentence is a demonstration.** It ran on 100 questions, one pass per mode, and only its effect on the statements is read; what it does to success on the full set was not measured, and the package does not carry it.

**Every model number is one record.** No temperature control, one run per setting: a rerun with a key, starting from an empty `--out`, gives other numbers. The paired brackets of the comparison blocks above are a few hundredths wide, so a difference smaller than that is one this set of questions cannot see. <!-- C2 --> <!-- C6 --> <!-- C9 --> <!-- C17 -->

## Take-aways

Handed the answer set, the model fails on about one task in a hundred; finding its own evidence, on about one in eight — the gap is retrieval's, and real, though every model figure here is the record of one run — and handing over only the first hop's facts does not close it: this pass reads success lower with them, so the failure sits after the first hop, in the second search and in what the planner does with it; for the rules planner that is the ranking by construction. <!-- C26 --> <!-- C2 --> <!-- C27 --> What the model is told about the application is the engine's own page: against no description it lifts single-answer success by about three points, its owner's sentences add nothing to that but carry the brand-table questions, where the page without them falls far below, and each richer description costs more tokens a task. <!-- C6 --> <!-- C7 --> <!-- C30 --> <!-- C31 --> The page says nothing about leaving a value out, and that silence is behind most of the refused statements, which come with lower success; the questions the facts handed over and the seller boundary lose often carry one; one sentence on `brand`'s line removes the `!=` refusals in a 100-question demonstration — the kind of convention an owner writes, and one run of an agent on the page shows which. <!-- C8 --> <!-- C29 --> <!-- C2 --> <!-- C17 --> Twenty results instead of three change success by nothing the set can see and cost context; the two-seller boundary, drawn from the oracle, costs the model success and statements (`lookup`, which takes no seller, is not bound by it). <!-- C9 --> <!-- C10 --> <!-- C17 --> <!-- C18 --> Shown the page, the model named `bm25_tuned`, the one keyword ranking with a sentence, most, and `hybrid_rrf`, which the page calls the best, in a minority. <!-- C28 --> One grouping request covers the oracle's brands for the rules planner, while the model hands back a curated list, <!-- C13 --> and the model's longer, catalogue-worded queries, sent as the book's own request inside the pool, retrieve the labelled set a few hundredths better than the shopper's under every profile; and a task costs the engine a few tens of milliseconds of retrieval, with more loops at once raising the throughput. <!-- C19 --> <!-- C20 --> <!-- C21 --> <!-- C22 --> <!-- C23 --> The outline gives its comparison chapter, Vespa against the field, the question of how much of the retrieval path an agent can reach through the query itself.

## Notes

### Run sheet

In running order, which differs from the reading order, and the order of `COMMANDS.md`, which gives each command's wall time and output: the question set first, then the engine's description, then the rules planner's runs (the first of them right after a discarded warm-up pass — run it once, throw the output away, run it again; the block marks it with a comment line before the command, as `COMMANDS.md` does), then the model's runs, then the lean copies of the model logs, then the scoring and comparison commands; the boundary, answer-set and exclusion commands near the end carry their own runs and scoring in that order. A `nohup … &` line runs in the background: let it finish before the next command that reads what it writes.

The model commands need the key (*Before you start*) and cost model calls: each sends at most four prompts per question, and every prompt carries the instructions, the tool list, the description and all the evidence so far. `COMMANDS.md` gives each run's wall time, model turns, prompt characters and the API's count of prompt tokens with its price beside its command, and runs each one in the background (`nohup … > chapters/ch10/review/logs/<name>.stderr 2>&1 &`), one at a time. If you have no key, skip the model commands; the lean commands then leave the shipped logs as they are, and every other command reads them. If you made a model run of your own, its lean command must run before the scoring commands, since those read the copies under `expected/trajectories/`.

A model command asks the model once more when a reply comes back empty — a completion with no content in it — or when a request times out, cannot connect or is answered with HTTP 429 or a 5xx, and the turn records it. It writes each question's line to the log as the question completes, and the same command run again over a log that exists skips the questions already in it and appends the rest — so a full log already at the `--out` path makes the command finish at once having run nothing: to run a model command again, move or rename the earlier full log first. In this chapter's ten full model runs some turns were asked a second time — 12 after an empty reply and one after an HTTP 503 (the `retries` and `retry_reason` fields of the logs' steps, not a block) — none failed twice, and no question needed a second run of its own.

`expected/skill-vespa-plain.md` is kept as fetched from a scratch copy of the package with every `explanation:` line removed, and no command below writes it: against the shipped package the same two requests write the page with the lines over it (`COMMANDS.md` has the fetch as a record).

```
# [The task set: two-step questions with a human answer key] → writes expected/multihop-set.json, expected/multihop-set.block.md
.venv/bin/python chapters/ch10/build_multihop_set.py --split test --threshold 3 --out chapters/ch10/expected/multihop-set.json > chapters/ch10/expected/multihop-set.block.md
# [The engine's own description] → writes expected/skill-vespa.md, from the running container (the package deployed, the documents not needed)
{ curl -s http://localhost:8080/skills/v1/schemas; printf '\n\n'; curl -s http://localhost:8080/skills/v1/schemas/product; } > chapters/ch10/expected/skill-vespa.md
# A warm-up pass first — the same command as the first run below, its output discarded — so the timings in the kept logs are from a warm container.
# [Where the failure sits: retrieved evidence against supplied evidence] → writes expected/trajectories/rules-alternative-k3.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --out chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl
# [Where the failure sits: retrieved evidence against supplied evidence] → writes expected/trajectories/rules-alternative-k3-oracle.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --oracle --out chapters/ch10/expected/trajectories/rules-alternative-k3-oracle.jsonl
# [Where the failure sits: retrieved evidence against supplied evidence] → writes expected/trajectories/rules-alternative-k20.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 20 --out chapters/ch10/expected/trajectories/rules-alternative-k20.jsonl
# [Where the failure sits: retrieved evidence against supplied evidence] → writes expected/trajectories/rules-alternative-k20-oracle.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 20 --oracle --out chapters/ch10/expected/trajectories/rules-alternative-k20-oracle.jsonl
# [Counting instead of reading: grouping] → writes expected/trajectories/rules-brands-k3.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape brands --k 3 --out chapters/ch10/expected/trajectories/rules-brands-k3.jsonl
# [Notes → Run sheet] → creates the folder the background runs log to; no report file
mkdir -p chapters/ch10/review/logs
# [The answer set handed over] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --oracle-products --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl
# [The first hop's facts handed over] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --oracle --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl
# [Three descriptions of one application] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-none-alternative-k3.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill none --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-none-alternative-k3.jsonl
# [Three descriptions of one application] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-none-brands-k3.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill none --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-none-brands-k3.jsonl
# [Three descriptions of one application] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-plain-alternative-k3.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa-plain.md --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-plain-alternative-k3.jsonl
# [Three descriptions of one application] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-plain-brands-k3.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa-plain.md --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-plain-brands-k3.jsonl
# [How many results to hand over] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k20.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 20 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k20.jsonl
# [What the user may not see: a seller boundary in the loop] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --tenant-pair --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl
# [Where the failure sits: retrieved evidence against supplied evidence] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3.jsonl
# [Three descriptions of one application] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-brands-k3.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-brands-k3.jsonl
# [Running the tasks] → writes expected/trajectories/llm-query-*.jsonl, the lean copies of the ten model logs (the token count needs the tokenizer's encoding file, which the first run downloads once; reads them from builds/esci-us-hard-book-s42-kdd-v4/trajectories/)
for f in llm-query-vespa-alternative-k3-oracle-products llm-query-vespa-alternative-k3-oracle llm-query-none-alternative-k3 llm-query-none-brands-k3 llm-query-vespa-plain-alternative-k3 llm-query-vespa-plain-brands-k3 llm-query-vespa-alternative-k20 llm-query-vespa-alternative-k3-tenant-pair llm-query-vespa-alternative-k3 llm-query-vespa-brands-k3; do .venv/bin/python chapters/ch10/trajectory_lean.py builds/esci-us-hard-book-s42-kdd-v4/trajectories/$f.jsonl --out chapters/ch10/expected/trajectories/$f.jsonl; done
# [Running the tasks] → writes expected/trajectory-<name>.json, expected/trajectory-<name>.block.md for the fifteen logs above
for f in rules-alternative-k3 rules-alternative-k3-oracle rules-alternative-k20 rules-alternative-k20-oracle rules-brands-k3 llm-query-vespa-alternative-k3-oracle-products llm-query-vespa-alternative-k3-oracle llm-query-none-alternative-k3 llm-query-none-brands-k3 llm-query-vespa-plain-alternative-k3 llm-query-vespa-plain-brands-k3 llm-query-vespa-alternative-k20 llm-query-vespa-alternative-k3-tenant-pair llm-query-vespa-alternative-k3 llm-query-vespa-brands-k3; do .venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/$f.jsonl --split test --out chapters/ch10/expected/trajectory-$f.json --block summary > chapters/ch10/expected/trajectory-$f.block.md; done
# [The first hop's facts handed over] → writes expected/oracle-compare-rules-tools-k3.json, expected/oracle-compare-rules-tools-k3.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k3-oracle.jsonl --split test --out chapters/ch10/expected/oracle-compare-rules-tools-k3.json --block compare > chapters/ch10/expected/oracle-compare-rules-tools-k3.block.md
# [The first hop's facts handed over] → writes expected/oracle-compare-rules-tools-k20.json, expected/oracle-compare-rules-tools-k20.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k20.jsonl chapters/ch10/expected/trajectories/rules-alternative-k20-oracle.jsonl --split test --out chapters/ch10/expected/oracle-compare-rules-tools-k20.json --block compare > chapters/ch10/expected/oracle-compare-rules-tools-k20.block.md
# [The first hop's facts handed over] → writes expected/oracle-compare-llm-query-k3.json, expected/oracle-compare-llm-query-k3.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl --split test --out chapters/ch10/expected/oracle-compare-llm-query-k3.json --block compare > chapters/ch10/expected/oracle-compare-llm-query-k3.block.md
# [Three descriptions of one application] → writes expected/cost-compare-alternative-k3.json, expected/cost-compare-alternative-k3.block.md (reads the three lean logs; no model call)
.venv/bin/python chapters/ch10/cost_compare.py --none chapters/ch10/expected/trajectories/llm-query-none-alternative-k3.jsonl --plain chapters/ch10/expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl --vespa chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --split test --block cost --out chapters/ch10/expected/cost-compare-alternative-k3.json > chapters/ch10/expected/cost-compare-alternative-k3.block.md
# [Three descriptions of one application] → writes expected/cost-compare-brands-k3.json, expected/cost-compare-brands-k3.block.md
.venv/bin/python chapters/ch10/cost_compare.py --none chapters/ch10/expected/trajectories/llm-query-none-brands-k3.jsonl --plain chapters/ch10/expected/trajectories/llm-query-vespa-plain-brands-k3.jsonl --vespa chapters/ch10/expected/trajectories/llm-query-vespa-brands-k3.jsonl --split test --block cost --out chapters/ch10/expected/cost-compare-brands-k3.json > chapters/ch10/expected/cost-compare-brands-k3.block.md
# [How many results to hand over] → writes expected/k-compare-query.json, expected/k-compare-query.block.md
.venv/bin/python chapters/ch10/run_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k20.jsonl --split test --block k --out chapters/ch10/expected/k-compare-query.json > chapters/ch10/expected/k-compare-query.block.md
# [How many results to hand over] → writes expected/k-compare-rules.json, expected/k-compare-rules.block.md
.venv/bin/python chapters/ch10/run_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k20.jsonl --split test --block k --out chapters/ch10/expected/k-compare-rules.json > chapters/ch10/expected/k-compare-rules.block.md
# [For the chapter text] → writes expected/answer-labels-alternative.json, expected/answer-labels-alternative.block.md (reads five logs; no model call)
.venv/bin/python chapters/ch10/answer_labels.py --split test --trajectories chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-none-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k20.jsonl --block labels --out chapters/ch10/expected/answer-labels-alternative.json > chapters/ch10/expected/answer-labels-alternative.block.md
# [The agent's queries are not the shoppers' queries] → writes expected/shift-a-query.json, expected/shift-a-query.block.md
.venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --trajectories chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --out chapters/ch10/expected/shift-a-query.json --block shift > chapters/ch10/expected/shift-a-query.block.md
# [What a task costs the engine] → writes expected/latency-rules.json, expected/latency-rules.block.md
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl --split test --out chapters/ch10/expected/latency-rules.json --block latency --warmed-up > chapters/ch10/expected/latency-rules.block.md
# [One trajectory, turn by turn] → writes expected/trajectory-example-llm.block.md
.venv/bin/python chapters/ch10/agent_loop.py --split test --from chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --question-id 19 --block trajectory > chapters/ch10/expected/trajectory-example-llm.block.md
# [Where a hard negative sits in the pool] → writes expected/trajectory-<name>-hardneg.json, expected/trajectory-<name>-hardneg.block.md for five logs
for f in rules-alternative-k3 rules-alternative-k3-oracle llm-query-vespa-alternative-k3 llm-query-vespa-alternative-k3-oracle llm-query-vespa-alternative-k3-oracle-products; do .venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/$f.jsonl --split test --subset hardneg --out chapters/ch10/expected/trajectory-$f-hardneg.json --block summary-hardneg > chapters/ch10/expected/trajectory-$f-hardneg.block.md; done
# [Where a hard negative sits in the pool] → writes expected/oracle-compare-rules-tools-k3-hardneg.json, expected/oracle-compare-rules-tools-k3-hardneg.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k3-oracle.jsonl --split test --subset hardneg --out chapters/ch10/expected/oracle-compare-rules-tools-k3-hardneg.json --block compare-hardneg > chapters/ch10/expected/oracle-compare-rules-tools-k3-hardneg.block.md
# [Where a hard negative sits in the pool] → writes expected/oracle-compare-llm-query-k3-hardneg.json, expected/oracle-compare-llm-query-k3-hardneg.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl --split test --subset hardneg --out chapters/ch10/expected/oracle-compare-llm-query-k3-hardneg.json --block compare-hardneg > chapters/ch10/expected/oracle-compare-llm-query-k3-hardneg.block.md
# [How many results to hand over] → writes expected/trajectory-<name>-alltopk.json, expected/trajectory-<name>-alltopk.block.md for four logs
for f in rules-alternative-k3 rules-alternative-k20 llm-query-vespa-alternative-k3 llm-query-vespa-alternative-k20; do .venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/$f.jsonl --split test --success all-top-k --out chapters/ch10/expected/trajectory-$f-alltopk.json --block summary-alltopk > chapters/ch10/expected/trajectory-$f-alltopk.block.md; done
# [What the user may not see: a seller boundary in the loop] → writes expected/trajectories/rules-alternative-k3-tenant.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --tenant-from-anchor --out chapters/ch10/expected/trajectories/rules-alternative-k3-tenant.jsonl
# [What the user may not see: a seller boundary in the loop] → writes expected/trajectory-rules-alternative-k3-tenant.json, expected/trajectory-rules-alternative-k3-tenant.block.md
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.json --block summary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.block.md
# [What the user may not see: a seller boundary in the loop] → writes expected/trajectory-rules-alternative-k3-tenant.json, expected/trajectory-rules-alternative-k3-tenant-boundary.block.md
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.json --block boundary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-boundary.block.md
# [What the user may not see: a seller boundary in the loop] → writes expected/trajectories/rules-alternative-k3-tenant-pair.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --tenant-pair --out chapters/ch10/expected/trajectories/rules-alternative-k3-tenant-pair.jsonl
# [What the user may not see: a seller boundary in the loop] → writes expected/trajectory-rules-alternative-k3-tenant-pair.json, expected/trajectory-rules-alternative-k3-tenant-pair.block.md
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant-pair.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.json --block summary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.block.md
# [What the user may not see: a seller boundary in the loop] → writes expected/trajectory-rules-alternative-k3-tenant-pair.json, expected/trajectory-rules-alternative-k3-tenant-pair-boundary.block.md
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant-pair.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.json --block boundary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair-boundary.block.md
# [What the user may not see: a seller boundary in the loop] → writes expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair.json, expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair-boundary.block.md (the summary block is the scoring loop's)
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl --split test --out chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair.json --block boundary > chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair-boundary.block.md
# [What the user may not see: a seller boundary in the loop] → writes expected/tenant-compare-query-k3.json, expected/tenant-compare-query-k3.block.md
.venv/bin/python chapters/ch10/run_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl --split test --block tenant --out chapters/ch10/expected/tenant-compare-query-k3.json > chapters/ch10/expected/tenant-compare-query-k3.block.md
# [What a task costs the engine] → writes expected/fanout-latency.json, expected/fanout-latency.block.md; run alone, start shift B only after it finishes
nohup .venv/bin/python chapters/ch10/fanout_latency.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl --split test --out chapters/ch10/expected/fanout-latency.json --block fanout > chapters/ch10/expected/fanout-latency.block.md 2> chapters/ch10/review/logs/fanout.stderr &
# [The agent's queries are not the shoppers' queries] → writes expected/shift-b-query.json, expected/shift-b-query.block.md; run alone
nohup .venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --mode b --trajectories chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --out chapters/ch10/expected/shift-b-query.json --block shift-b > chapters/ch10/expected/shift-b-query.block.md 2> chapters/ch10/review/logs/shift-b-query.stderr &
# [The agent's queries are not the shoppers' queries] → writes expected/shift-b-query.block.md from the report; queries nothing
.venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --mode b --from chapters/ch10/expected/shift-b-query.json > chapters/ch10/expected/shift-b-query.block.md
# [Which rank profile each statement named] → writes expected/profile-choice.json, expected/profile-choice.block.md
.venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --block profiles --trajectories chapters/ch10/expected/trajectories/llm-query-none-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k20.jsonl --out chapters/ch10/expected/profile-choice.json > chapters/ch10/expected/profile-choice.block.md
# [The answer set handed over] → writes expected/trajectories/rules-alternative-k3-oracle-products.jsonl
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --oracle-products --out chapters/ch10/expected/trajectories/rules-alternative-k3-oracle-products.jsonl
# [The answer set handed over] → writes expected/trajectory-rules-alternative-k3-oracle-products.json, expected/trajectory-rules-alternative-k3-oracle-products.block.md
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-oracle-products.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-oracle-products.json --block summary > chapters/ch10/expected/trajectory-rules-alternative-k3-oracle-products.block.md
# [The answer set handed over] → writes expected/oracle-compare-rules-tools-k3-products.json, expected/oracle-compare-rules-tools-k3-products.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k3-oracle-products.jsonl --split test --out chapters/ch10/expected/oracle-compare-rules-tools-k3-products.json --block compare-products > chapters/ch10/expected/oracle-compare-rules-tools-k3-products.block.md
# [The answer set handed over] → writes expected/oracle-compare-llm-query-k3-products.json, expected/oracle-compare-llm-query-k3-products.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl --split test --out chapters/ch10/expected/oracle-compare-llm-query-k3-products.json --block compare-products > chapters/ch10/expected/oracle-compare-llm-query-k3-products.block.md
# [Where a hard negative sits in the pool] → writes expected/oracle-compare-llm-query-k3-products-hardneg.json, expected/oracle-compare-llm-query-k3-products-hardneg.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl --split test --subset hardneg --out chapters/ch10/expected/oracle-compare-llm-query-k3-products-hardneg.json --block compare-products-hardneg > chapters/ch10/expected/oracle-compare-llm-query-k3-products-hardneg.block.md
# [Refused statements, and one more sentence on `brand`] → writes builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl, the 100 questions (not in version control); run this section alone, after everything above
.venv/bin/python chapters/ch10/exclusion_compare.py --split test --sample 100 --seed 20261211 --questions-out builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl
# [Refused statements, and one more sentence on `brand`] → writes /tmp/ch10-exclusion, the package with `brand`'s explanation line changed
rm -rf /tmp/ch10-exclusion && cp -R chapters/ch10/app /tmp/ch10-exclusion && sed -i.orig 's/and no error says so$/and no error says so. To leave a maker out, exactly !(brand contains "the maker"); brand != "the maker" is refused/' /tmp/ch10-exclusion/schemas/product.sd && rm /tmp/ch10-exclusion/schemas/product.sd.orig
# [Refused statements, and one more sentence on `brand`] → deploys the scratch copy; no report file
vespa deploy --wait 600 /tmp/ch10-exclusion
# [Refused statements, and one more sentence on `brand`] → writes expected/skill-vespa-exclusion.md
{ curl -s http://localhost:8080/skills/v1/schemas; printf '\n\n'; curl -s http://localhost:8080/skills/v1/schemas/product; } > chapters/ch10/expected/skill-vespa-exclusion.md
# [Refused statements, and one more sentence on `brand`] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-alternative-k3-sample100.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --questions builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl --planner llm --limit 100 --skill chapters/ch10/expected/skill-vespa-exclusion.md --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-alternative-k3-sample100.jsonl
# [Refused statements, and one more sentence on `brand`] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-brands-k3-sample100.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --questions builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl --planner llm --limit 100 --skill chapters/ch10/expected/skill-vespa-exclusion.md --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-brands-k3-sample100.jsonl
# [Refused statements, and one more sentence on `brand`] → writes builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-alternative-k3-oracle-sample100.jsonl (the full log, not in version control)
.venv/bin/python chapters/ch10/agent_loop.py --split test --questions builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl --planner llm --limit 100 --skill chapters/ch10/expected/skill-vespa-exclusion.md --shape alternative --k 3 --oracle --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-alternative-k3-oracle-sample100.jsonl
# [Refused statements, and one more sentence on `brand`] → writes expected/trajectories/llm-query-vespa-exclusion-*-sample100.jsonl, the lean copies of the three runs
for f in llm-query-vespa-exclusion-alternative-k3-sample100 llm-query-vespa-exclusion-brands-k3-sample100 llm-query-vespa-exclusion-alternative-k3-oracle-sample100; do .venv/bin/python chapters/ch10/trajectory_lean.py builds/esci-us-hard-book-s42-kdd-v4/trajectories/$f.jsonl --out chapters/ch10/expected/trajectories/$f.jsonl; done
# [Refused statements, and one more sentence on `brand`] → deploys the shipped package back; no report file
vespa deploy --wait 600 chapters/ch10/app
# [Refused statements, and one more sentence on `brand`] → checks the page is skill-vespa.md byte for byte; prints nothing when it is
{ curl -s http://localhost:8080/skills/v1/schemas; printf '\n\n'; curl -s http://localhost:8080/skills/v1/schemas/product; } | cmp - chapters/ch10/expected/skill-vespa.md
# [Refused statements, and one more sentence on `brand`] → removes the scratch copy; no report file
rm -rf /tmp/ch10-exclusion
# [Refused statements, and one more sentence on `brand`] → writes expected/exclusion-spot.json, expected/exclusion-spot.block.md
.venv/bin/python chapters/ch10/exclusion_compare.py --split test --seed 20261211 --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-exclusion-alternative-k3-sample100.jsonl --pair chapters/ch10/expected/trajectories/llm-query-vespa-brands-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-exclusion-brands-k3-sample100.jsonl --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-exclusion-alternative-k3-oracle-sample100.jsonl --block compare --out chapters/ch10/expected/exclusion-spot.json > chapters/ch10/expected/exclusion-spot.block.md
```

### Our own runs

One file the chapter reads is a record that no command of the run sheet reproduces: `expected/skill-vespa-plain.md`, the description of arm B. It was fetched with the same two requests as `skill-vespa.md`, from a copy of the package with every `explanation:` line removed — the schema's, the fourteen fields' and the three profiles' — and `<skills>` kept, deployed on the chapter's container for that fetch; the shipped package went back on after it. Its two runs, `expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl` and `expected/trajectories/llm-query-vespa-plain-brands-k3.jsonl`, record its length, 4,847, and its SHA-256 in the `skill` field of every line. The demonstration of *Refused statements, and one more sentence on `brand`* is the other run on a scratch copy of the package; unlike this one, its commands are in the run sheet, and the page it gives is reproducible from them.

### What goes wrong, and how you would know

- **A model command with no key** stops before its first question with a message naming `OPENAI_API_KEY` and the `.env` file: the key is in neither place.
- **Every model call fails with the same error.** Each question's line on stderr reads `ERROR` and is followed by the error: the HTTP status as `code` and the API's own message, which names the cause. Two causes to know: a `temperature` in the request (this model accepts only its default), and the API's strict structured-output mode, which refuses the action shape because its `args` is left open for each tool's own arguments (`'additionalProperties' is required to be supplied and to be false`). The loop as shipped sends neither.
- **A question file that does not exist.** The loop and the scoring tools read `builds/esci-us-hard-book-s42-kdd-v4/multihop_test.jsonl`; without it they stop and name `build_multihop_set.py`, the first command of the run sheet, which the bootstrap does not run.
- **A value left out with `!=`.** The model writes `brand != "SignMission"` to leave a maker out; the engine refuses it — `Could not create query from YQL: Expected AND, OR, EQ, LT, GT, LTEQ, GTEQ, CONTAINS, MATCHES, CALL, LITERAL, NOT or IN, got NEQ.` (a step of the shipped log `expected/trajectories/llm-query-vespa-alternative-k3.jsonl`) — and the status is `malformed`. YQL writes it `!(brand contains "SignMission")`; *Refused statements, and one more sentence on `brand`* shows what one sentence on the page does about it.
- **A `where` whose parentheses do not balance.** The tool refuses it before any request is sent, status `malformed`, with a message that begins "the `where`'s parentheses do not balance": one `)` too many would otherwise close the parenthesis the tool puts around the statement.
- **A vector statement under a keyword profile, or without its query vector.** A vector search is written `nearestNeighbor(title_embedding, q)` and needs the query's vector sent as the request parameter `input.query(q)`; a keyword profile declares no such input, so a statement that sends it but names a keyword profile is refused (`Expected 'query(q)' to be a tensor, but it is a string`); one that sends no `input.query(q)` at all is refused under each of the four profiles the book compared (`… requires a tensor rank feature named 'query(q)' but this is not present`). Naming a vector profile for a keyword-only statement is accepted.
- **`group(title)` is refused.** `title` is an indexed text field, not an attribute, and grouping reads attributes; the engine's page says which fields are attributes.
- **An empty reply.** The completion comes back with no content in it; the loop asks again and, if the second reply is empty too, counts `planner_error` for that question and goes on to the next one. In this chapter's ten full model runs 12 turns were asked a second time after an empty reply and none came back empty twice (the `retries` and `retry_reason` fields of the logs' steps, not a block).
- **The engine's refusal echoes the statement as sent.** That statement carries the question's pool clause, every judged id; the tool replaces the clause with `id in (…)` in the message it returns, so the model, which is handed that message, never sees the ids. A tool that passes refusals through unchanged would leak them.

---

> **Who this section is for.** Everything above the line is for the person
> running this chapter — addressed as "you": the commands, the
> tools, the planners and the loop, the results the chapter reports. Everything below it is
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
| *Where the failure sits* (*Running the tasks*) | 1 | Retrieval inside a reasoning loop: many queries per task, small-k result consumption, and no human to catch or correct mistakes | `agent_loop.py`: one loop for two planners, four turns, k fixed by the loop, two hops; 872 questions on both planners, queries per task in every summary block | supported, on two-hop questions rather than deep multi-hop ones |
| *The engine's own description* | 2 | Designing a query surface an agent can program: structured queries, selectable rank profiles, and query-time parameters | the model writes YQL itself through `query` (and fetches by id through `lookup`, `tools_schema.py`), told about the application by the engine's own page for the schema (`expected/skill-vespa.md`), whose conventions are the owner's `explanation:` lines; three descriptions of the same application — none, the page without its lines, the page — on both shapes at k = 3, paired question by question | supported; the design work is the `explanation:` lines, not a tool list. The page lifts `alternative` success over none (+3.4 points, real) and the lines add nothing there; on `brands` the lines carry the table. Selectable rank profiles: the page lists all 33 and gives three a sentence, the model names `bm25_tuned` most (`expected/profile-choice.block.md`); no run varies the profile for the same question — shift B scores four profiles on the same statements instead. Query-time parameters: the model sets them (`params`: the query words, the query vector); the loop fixes k |
| *How many results to hand over* | 3 | Precision over recall: context cost, evidence selection, and why retrieving more can hurt | k = 3 against k = 20 for the model and the rules planner, paired; all of top-k as a second definition | partial — the single answer is not hurt by more results (inside the noise); context grows, real; "more hurts" shows only under the all-of-top-k definition, which scores the list and is unpaired |
| *What the user may not see* | 4 | Permissions and eligibility at retrieval time when the caller is acting on a user's behalf | chapter 8's identity-derived clause applied by the loop to every search, grouping and statement; `filtered`; two boundaries, one seller and two | supported as a mechanism; what the numbers under the boundary can be read as: see *The seller boundary* below |
| *Counting instead of reading: grouping* | 5 | Grouping and aggregation as agent tools: answering questions about data patterns and structure rather than returning individual documents | the `brands` shape: which brands, how many each, one grouping request; brand coverage scoring | supported for the rules planner; for the model see *The grouping question measures curation* below |
| *Statuses an agent can act on* | 6 | Failure responses an agent can recover from: distinguishing between empty, filtered, over-constrained, and malformed queries | five statuses told apart by re-running without a clause; counts over every run; what the model did after `filtered` | supported; `malformed` is the common failure status of the model's runs, nearly all of it `!=` in the demonstration's sample; `empty` comes only from `lookup` (for a statement it cannot occur inside a pool) |
| *The agent's queries are not the shoppers' queries* | 7 | Query-distribution shift: why human-authored evaluation sets can become misleading once the caller is a model | shift A over the model's log; shift B: the words of every agent statement, rebuilt into the book's request for each of four profiles, scored against its question's human labels and paired with the human query | supported, A and B; the order is read off means: see *Query shift* below |
| *Where the failure sits* | 8 | Trajectory-level evaluation: measuring task success rather than individual queries, and bounding error through an oracle comparison | `eval_trajectory.py`, `oracle_compare.py`; two kinds of supplied evidence (the answer set, the first hop's facts), both planners, the hard-negative subset | supported; the gap is retrieval's and real under the outline's definition (the answer set); the first-hop comparison is this chapter's own addition and reads lower success with the facts |
| *What a task costs the engine* | 9 | Tail latency and throughput under fan-out and continuous indexing | per-task p50 / p95 of the rules loop; fan-out at one, two and four loops with and without an attribute-update stream | supported on one machine; the write stream does not re-embed; model time is not the engine's and is reported only as the provider's, beside the tokens |
| *One trajectory, turn by turn* | 10 | Figure: an agent retrieval trajectory across turns, showing evidence carried forward and the impact of a single missed result | question 19 from the model's log on the engine's page, rendered as a table | partial — evidence carried forward is there; no rendered trajectory shows a missed result; the figure itself is the author's |
| *The task set* | — | (dataset) a multi-hop question set with verified supporting passages and hard negatives | 872 two-step questions from ESCI's human labels, judged pool per question, hard negatives from the I label | different corpus and depth: ESCI shopping queries instead of a Wikipedia subset, two hops instead of deep multi-hop, the answer key derived from labels rather than written |
| *The engine's own description*; *What the user may not see* | S1 | Design a retrieval surface that an agent can compose against rather than a fixed search endpoint | the model composes YQL against the engine's own page; the owner's design work is the `explanation:` lines; the demonstration shows one more line at work | supported |
| *What the user may not see* | S2 | Enforce permissions, eligibility, and constraints within an agent-driven query path | the pool and the seller boundary wrapped on by the loop; the brand condition | supported; `lookup` open |
| *Where the failure sits* | S3 | Evaluate retrieval at the trajectory level and quantify the gap between perfect evidence and retrieved evidence | both kinds of perfect evidence, both planners | supported |
| *The agent's queries are not the shoppers' queries* | S4 | Diagnose query-distribution shifts between human and agent workloads and adjust evaluation accordingly | A and B measured | partial — diagnosed; nothing adjusts the evaluation set |

`#` is the outline's heading number; S1 to S4 are its four skills, and the dash row is its dataset line. The rows run in the outline's order; the first column names the section of this chapter that serves each, and the last opens with a status word — supported, partial or different — before its caveat.

**What the chapter measures.** The measure is task success on a two-hop question — one product, or one brand table, judged against the oracle — not the quality of a ranked list; the experiment the three descriptions follow ranks a list of twenty, so its scores and these do not compare directly. One consequence: on `alternative` every description lands near the same ceiling and the three part mainly on `brands` and on what the statements were. What the successes are made of, counted from the logs with no model call (`expected/answer-labels-alternative.block.md`): `E` among the successes 56.2% with no description, 57.5% on the page without its lines, 58.6% on the engine's page and 57.7% at k = 20, against 55.5% for the rules planner — the descriptions do not differ in how exact the successful answers are; the rest are `S`. The same block counts the tasks that handed back no product id: 53 with no description, 32 on either page, 15 at k = 20 and 4 for the rules planner. One way to carry it: state that the chapter scores whether the agent's one answer is right, with the share of exact and substitute answers beside it.

## Reading these measurements

**"Inside the noise" here is a precise statement.** The paired success comparisons over the 872 questions have brackets a few points wide, so a difference of a few points would have shown there; a difference written inside the noise is one this set cannot see, not one it barely missed. Over the 470-question subset the brackets are wider, over the 100 questions of the demonstration wider still, and the cost figures carry none.

**Several comparisons are unpaired, and say so.** A paired comparison runs the same questions both ways and compares them one by one, with a bracket; an unpaired one sets two rates side by side, each with its own interval, and claims no difference. The unpaired ones: the rules planner against the model (*Running the tasks*: rules 0.869 to 0.872, retrieved or with the first hop's facts handed over, against 0.860 to 0.898 for the model's three such runs — no question-by-question report exists); the hard-negative subset against the full set (*Where a hard negative sits in the pool*; the subset is part of the set); all of top-k at k = 3 against k = 20 (*How many results to hand over*); the brand tables of the planners (*Counting instead of reading*); and the rules planner with and without the two-seller boundary (*What the user may not see*). Each is an observation with both intervals; none is a difference. The three descriptions are paired: the cost blocks compare them question by question. <!-- C4 --> <!-- C11 --> <!-- C12 --> <!-- C13 --> <!-- C16 -->

**The model's numbers are a record.** `gpt-6-sol` called through its API with no temperature control, one run per setting, the ten full runs made 2026-12-10 and 2026-12-11 and the three demonstration runs 2026-12-11 (the `model` and `date` fields of every log line). A rerun with the same command, starting from an empty `--out`, gives another record; nothing here says how far two records of the same setting sit apart, which is why a model difference whose bracket only just clears zero is written as what this pass reads (*The answer set handed over*). Every record was made with the loop as it ships, as a reader's rerun is: the engine's refusal message reached the model with the status, and an empty reply was asked a second time.

**Ceiling and floor.** The chapter uses the two words one way only, as *The answer set handed over* defines them above the line. Here the ceiling is 1.000 for the answer set handed over and for the two-seller boundary, and 0 under the one-seller boundary, where no question has a right answer inside it; the two-seller boundary raises the floor, because once the anchor's brand is excluded what is left inside it is mostly the oracle seller's products.

**Context bytes count tool results only.** In the run with the answer set supplied, the given list is in the prompt, not in context bytes; that run's small context figure is the searches the model chose to make, not what it was handed. A statement with a grouping tail returns products and brand groups; both are counted, so the `brands` blocks' context figures count what each planner was handed. The description is in the prompt on every turn and in no context figure; the tokens of *What a task costs, three ways* count it.

**Shift B has two scopes.** Inside the pool the agent − human differences are a few hundredths; over the whole catalogue they are several times larger. The second is not like for like — the agent's statement runs inside the pool and the human query does not — so the in-pool reading is the comparison and the catalogue-wide one is context. <!-- C20 -->

**The cost figures are one machine, one pass.** Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop); per-task latency after a discarded warm-up pass; fan-out one pass per cell with no interval. Model time is the provider's and is not a cost of this machine; the model runs' wall times are in `COMMANDS.md`.

## What the chapter must disclose

In short: the data and the task are not the outline's (ESCI, derived two-hop questions, a judged pool); this chapter runs on a newer engine image than the earlier chapters; the model is `gpt-6-sol`, and every model number is one record of runs made on 2026-12-10 and 2026-12-11; the three arms are three descriptions of the same application, and every other model figure is on the engine's page as shipped; the exclusion sentence is a 100-question demonstration, not a success measurement, and it is not in the package; there are two kinds of supplied evidence; misses are counted against the oracle's rule; the two-seller boundary is drawn from the oracle; shift B's profile order is a reading; the tail-latency premise is stated, not shown; the figure has no missed result. The paragraphs below take them in turn.

**The premises, restated for this data.** The corpus is Amazon's ESCI product data at 101,341 products, not the outline's Wikipedia subset; the question set is derived from ESCI's human labels and searched inside each question's judged pool, not written by an author following public deep-research benchmarks; the questions are two hops, not deep multi-hop. The outline's loop "decomposes a question, retrieves iteratively, and synthesizes an answer"; here the answer is a product id (or a table of brands), the rules planner follows a fixed two-step recipe, and only the model chooses its own steps.

The consumer the outline means is a model; the model's numbers here are full-set records of `gpt-6-sol`, called through its API from the agent loop on 2026-12-10 and 2026-12-11 (see *The model's numbers are a record*), and the reproducible line is the rules planner.

**A newer engine image.** Every number in this chapter was taken on a newer Vespa image than chapters 2 to 9 use, the first that serves the engine's own description of a schema; the earlier image refuses this chapter's package, so a reader who comes from chapter 9's container starts a new container and feeds the catalogue again (*Before you start*, with its cost). What the chapter text can carry: that the chapter needs a newer release than the rest of the book, without a version number in the prose (`docs/pins.md` holds it).

**Three descriptions of one application.** The cost comparison's arms differ in one thing, the text the model is shown about the same deployed application: nothing (A), the engine's page generated with no `explanation:` lines (B), the engine's page as it ships (C). The loop's own text, the tools, the questions and the model are the same. B's page was fetched from a scratch copy of the package, not the shipped one, so its file is a record (*Notes → Our own runs*). The three are compared question by question, one pass each. Every other model figure in the chapter — the oracle comparisons, k, the boundary, shift, the profile count's k = 20 column, the trajectory — is on C. Where this loop differs from the experiment it follows, the chapter text can say so in a clause: the description sits in every turn's prompt rather than being fetched by the agent, a task has four turns, the answer is one product or one brand table, and the model and question set are this chapter's. One way to carry the arms: present the engine's page as what an agent is given, the page without its lines as what an owner who writes none gets, and no description as the floor.

**The demonstration, and the line that is not in the package.** The sentence on leaving a value out ran on 100 questions drawn at random, three modes, one pass each, on a scratch copy of the package; its block sets each run beside the same 100 questions of the full runs. Only its effect on the statements is read — the `!=` refusals gone, the accepted exclusions several times more — and its success figures are not compared: 100 questions and one pass cannot tell a few points apart. The chapter's package, `expected/skill-vespa.md` and every other figure stay on the page without the sentence; the run sheet shows how to add it on a scratch copy. One way to carry it: as what one `explanation:` line does, the owner's lever, with the conclusions it bears on — the refusals, the facts handed over, the boundary — left as measured on the page as shipped.

The outline lists `chapter11/app/rank-profiles-agentic.sd`; there is none: the package adds no profile for the agent; what it adds for the agent is the engine's own description of the schema (`<skills>` and the `explanation:` lines), which changes no field, matching or ranking. The selectable profiles are every profile of the package, which the engine's page lists, all 33, with a sentence on the three the owner points to; a statement that names none is ranked by `bm25_tuned` through the application's default query profile. The outline's "agent-facing retrieval tool schema" (`tools_schema.py`) is the two tools, `query` and `lookup`, with the engine's page beside them; the same file holds the search functions the rules planner calls. Eight files the outline does not list exist (`run_compare.py`, `cost_compare.py`, `answer_labels.py`, `exclusion_compare.py`, `refusal_compare.py`, `fanout_latency.py`, `trajectory_lean.py`, `COMMANDS.md`); the reader half explains each where it is used, so the chapter text need not describe them again.

Every cost figure is one machine, one run — Apple M4 Pro, a 4 CPU / 10 GB container VM (Rancher Desktop) — stated beside the number.

**Two kinds of supplied evidence.** The chapter carries two. The answer set is the outline's "supporting passages supplied directly": handed it, the model's success rises from 0.883 to 0.990, +0.107 [+0.087, +0.127], real, and the rules planner's to 1.000 by construction. The first hop's facts — the anchor's brand and category words — are this chapter's own addition: handed them, the model's success reads lower, −0.023 [−0.044, −0.002], real by its bracket and close to zero at its near end, with many more refused statements; this pass reads the facts as prompting exclusions the engine refuses (*The first hop's facts handed over*); their prompt carried no sentence explaining what the given entry was. The outline's principle that this comparison is "often the first measurement worth making" is how the chapter is ordered — it is the first measurement after the task set — rather than a sentence the reader half states. One way to carry the chapter's central sentence: with the right evidence handed to it the model fails on about one task in a hundred; retrieving it itself, on about one in eight; the difference is retrieval's. Handing over only the first hop's facts does not close the gap — the failure sits after the first hop: in the second search and in what the planner does with it; for the rules planner that is the ranking by construction. <!-- C26 --> <!-- C27 --> <!-- C2 -->

**Counting misses.** Whether a miss is the planner's or the label's is not something these reports separate. The oracle's rule counts a C- or I-labelled product as wrong, while the task asks for "an acceptable alternative"; a product a shopper might accept can be scored a miss. The misses with the answer set supplied, 9 of 872, are counted and described in *The answer set handed over*. One way to carry it: present the miss rates as rates against the oracle's rule, not as a count of wrong answers in a shopper's sense. <!-- C26 -->

**The rules planner and the model.** The reproducible line is not the best a planner can do here, nor clearly below the model: rules 0.869 to 0.872, retrieved or with the first hop's facts handed over, against 0.860 to 0.898 for the model's three such runs, unpaired, no difference claimed. The rules planner's role is the baseline a reader reproduces; with the answer set supplied it reaches the ceiling of 1 by construction. <!-- C4 --> <!-- C3 --> <!-- C27 -->

**"Retrieving more can hurt" holds only for the list.** On the single answer, twenty results do not hurt (inside the noise for both planners); under the stricter all-of-top-k definition they do, because that definition scores the list's precision, and a longer list fails it by construction. It shows the cost of context, not that more results mislead the pick; k sets the number of results shown and, for the rules planner, the depth the vector search is asked for, since its search function sends `minTargetHits` with it. <!-- C9 --> <!-- C10 --> <!-- C11 -->

**The grouping question measures curation.** The facts are in *What it cannot do*, under **Brand recall on the grouping question measures curation, not grouping**. One way to carry it: present the model's brand recall as a measure of what it chose to keep, not as a grouping that missed brands. <!-- C13 -->

**The seller boundary.** One seller (the anchor's) leaves a ceiling of 0, so it shows only how a planner reacts to `filtered`. Under the two-seller boundary the model's success reads 3.4 points lower, real, at more statements per task; the anchor's own seller stays inside the boundary, and the refused statements rise with it. What was not run under it is in *What it cannot do*, under **The two-seller boundary is drawn from the oracle**. One way to carry it: read the rules planner's 0.952 ± 0.014 under it against the floor the boundary raises, not as the cost of permissions, and the model's drop as questions that mostly end without a product id, about half of them with a refused statement (`expected/refusal-compare-flips.block.md`). `lookup` takes no seller list, so a planner that knows an id can fetch across the boundary; in the bounded run nothing counted such a fetch. <!-- C15 --> <!-- C16 --> <!-- C17 --> <!-- C18 -->

**Statuses.** The expectation going in was `over_constrained` most often, because the brand clause filters a small answer set away. On the model's runs `malformed` is the most common failure status instead — 156 against 41 `over_constrained` at k = 3, 404 against 106 with the first hop's facts — and in the demonstration's 100 questions nearly every refusal is an exclusion written with `!=` (16 of 17, and 38 of 45 with the facts); `filtered` appears only under a seller boundary, and `empty` only from a `lookup` given an id no product has. <!-- C8 --> <!-- C14 --> One way to carry the refusals: they come with lower success and with the questions the facts and the boundary lose (`expected/refusal-compare-refusals.block.md`, `expected/refusal-compare-flips.block.md`), which says they travel together, not that they cause the loss; whether the sentence on `brand` raises success over the whole set would be a measurement of its own, one this chapter did not make. <!-- C8 -->

**Questions asked a second time.** An empty reply is a completion with no content in it; the loop as shipped asks once more, and the turn records it. Every record was made that way; in the ten full model runs none came back empty twice, so no question ended without an answer for that reason and none needed a second run of its own. One way to carry it: say that a model's reply can come back empty and that the loop asks again.

**The rank profile the model chose.** On the engine's page, which lists all 33 profiles and gives three a sentence, the model named `bm25_tuned` most, then `bm25_title`, and `hybrid_rrf` — the one the page calls "measured best of the three offered here" — in a minority; on the page without its lines it named `bm25_all` most; with no description it named none, and every statement ranked under `bm25_tuned` through the default query profile (`expected/profile-choice.block.md`). The success rates of every arm were taken with these choices. One way to carry it: present the profile as one more thing the model chooses from the description, and the default query profile as what decides when it chooses nothing; whether a page that lists fewer profiles changes the choice was not run. <!-- C28 -->

**Query shift.** Shift B scores the agent's words rebuilt into the book's own request for each profile, not its statements as sent: the conditions the agent wrote are dropped, so the comparison is wording against wording, and what its own exclusions and field conditions do to retrieval is not measured. Inside the pool its wording scores a few hundredths above the shopper's under every profile; `bm25_tuned` is last on both sets, and the order is read off means with no profile-against-profile interval. The outline's skill 4 asks to diagnose and adjust; the chapter diagnoses only. <!-- C20 --> <!-- C21 -->

**Tail latency.** The outline's premise that tail latency matters more than the median because agents fan out is the reason the chapter reports per-task tails, not something its numbers show: per task, p50 36.0 ms against p95 50.5 ms; under fan-out, p50 14.9 / 16.1 / 20.1 ms against p95 33.1 / 32.8 / 39.0 ms at one, two and four loops (Apple M4 Pro, 4 CPU / 10 GB container VM, Rancher Desktop). One way to carry it: as the reason to measure the tail, not as a finding. <!-- C22 --> <!-- C23 -->

**Heading 10's missed result.** The rendered trajectory shows evidence carried forward and no miss; a missed result for the figure would need another question rendered from a log. <!-- C24 -->
