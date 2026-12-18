# ch10 commands

Every command this chapter's reports were written by, verbatim, in the order they were run: one line the command, one line the file it writes, with the wall time where a command runs anything. The model runs need no key in the shell: `agent_loop.py` reads `OPENAI_API_KEY` from the repository's `.env` and sends it in a request header; the key is never printed or written. Every run below is over the full test set (872 questions, `--limit 872`) except the exclusion check near the end, which runs 100 of them; the question set is limited to each question's pool of judged products and the oracle is the S or E products of another brand. Every row below was run on this chapter's own Vespa image (the one `chapter.toml` names and `docs/pins.md` lists; the commands start it by default). Wall times are from one run each on the reference machine, an Apple M4 Pro with a 4 CPU / 10 GB container VM (Rancher Desktop); a reader's will differ, and a model run is one record — the same command again will not give the same answers.

## Entrance

./bootstrap.sh ch10
# the state at the start of the chapter, on this chapter's image: from an empty container 38 min 30 s (feed 1,936.4 s, `tenant_id` update 233.3 s; review/bootstrap-entrance.txt); against a container already in that state, seconds (everything skipped, the package deployed again)
./bootstrap.sh ch10 --fresh
# the same after removing the venv and the container: needed when the container runs another image, as the one chapters 2 to 9 leave does — the script refuses it before changing anything ("vespa-book runs vespaengine/vespa:8.751.13, not vespaengine/vespa:8.788.13. Run with --fresh to replace it.")

## M-set — the question set

# 872 questions at threshold 3 under the S-or-E oracle; each question line carries `pool`, the ids every search for it is limited to

.venv/bin/python chapters/ch10/build_multihop_set.py --split test --threshold 3 --out chapters/ch10/expected/multihop-set.json > chapters/ch10/expected/multihop-set.block.md
chapters/ch10/expected/multihop-set.json, chapters/ch10/expected/multihop-set.block.md   # also writes builds/esci-us-hard-book-s42-kdd-v4/multihop_test.jsonl (git-ignored); needs no Vespa

## Core

### The engine's own description, shown to the model (the container serves it; no model)

{ curl -s http://localhost:8080/skills/v1/schemas; printf '\n\n'; curl -s http://localhost:8080/skills/v1/schemas/product; } > chapters/ch10/expected/skill-vespa.md
chapters/ch10/expected/skill-vespa.md   # 8,987 bytes: the schemas page (690 bytes), two empty lines, the `product` page, as an agent following the index at /skills/v1 reads them; depends on the deployed package (the `<skills>` element and the `explanation:` lines and blocks), not on the documents fed. Every `llm-query-vespa-*` run below but the `-plain-` and `-exclusion-` ones takes it with `--skill`; which text a run was shown is in its log, the `skill` field of each line giving the description's length and SHA-256
{ curl -s http://localhost:8080/skills/v1/schemas; printf '\n\n'; curl -s http://localhost:8080/skills/v1/schemas/product; } > chapters/ch10/expected/skill-vespa-plain.md
chapters/ch10/expected/skill-vespa-plain.md   # 4,847 bytes: the same two requests against the package with every `explanation:` line removed (the schema line, the 14 field lines and the three profile lines; `<skills>` kept), deployed from a scratch copy of the package on the chapter's container (session 13; the shipped package went back on at sessions 14 / 15) — the shipped package under chapters/ch10/app is not that package, so this file is a record, kept as fetched and not reproducible from the package as it is: against the shipped package this line writes the page with the lines over it, so leave the shipped file as it is (the README's run sheet leaves the line out); the two `llm-query-vespa-plain-*` runs below take it with `--skill`

### Rules planner (no model; the container alone)

# A warm-up pass first — the same command as the first run below, its output discarded — so the timings in the kept logs are from a warm container.

.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --out chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl
chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl   # 33 s (a discarded warm-up pass ran before it)
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --oracle --out chapters/ch10/expected/trajectories/rules-alternative-k3-oracle.jsonl
chapters/ch10/expected/trajectories/rules-alternative-k3-oracle.jsonl   # 12 s
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 20 --out chapters/ch10/expected/trajectories/rules-alternative-k20.jsonl
chapters/ch10/expected/trajectories/rules-alternative-k20.jsonl   # 34 s
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 20 --oracle --out chapters/ch10/expected/trajectories/rules-alternative-k20-oracle.jsonl
chapters/ch10/expected/trajectories/rules-alternative-k20-oracle.jsonl   # 12 s
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape brands --k 3 --out chapters/ch10/expected/trajectories/rules-brands-k3.jsonl
chapters/ch10/expected/trajectories/rules-brands-k3.jsonl   # 33 s

### Model planner (gpt-6-sol through its API; one run at a time, each alone against the container and the model's API)

# The model writes the engine's query language itself (`query`, and `lookup` for one product by id); the loop's own text names the schema `product` and nothing in it, the same for every run, and `--skill` adds a description: the engine's page (`skill-vespa.md`), the same page with no explanation lines (`skill-vespa-plain.md`) or none (`--skill none`). A statement that names no rank profile is sent with none, so the application's default query profile ranks it (`bm25_tuned`, `app/search/query-profiles/default.xml`).
# Each run: nohup … > chapters/ch10/review/logs/<name>.stderr 2>&1 &  (the stderr is one progress line per question). The ten runs below went one after the other, in this order, each alone; 17.1 h of machine in all.
# Every model command writes its full log, with every prompt, to builds/esci-us-hard-book-s42-kdd-v4/trajectories/ (not in version control). What ships under chapters/ch10/expected/trajectories/ is the lean copy the `trajectory_lean.py` loop right after these commands writes from each full log - the same name, every field but the prompts, each replaced by its length, its hash and its token count — the count needs the tokenizer's encoding file, which the first run of the loop downloads once.
# A request to the model that comes back empty, times out, cannot connect or is answered with HTTP 429 or 5xx is sent once more, and the step records it (`retries`, `retry_reason`, `finish_reason`, `refusal`); each question's line is written to the log as it completes, and the same command run again over a log that exists skips the questions already in it and appends the rest. So a model command resumes an existing `--out` file: a full log already at that path makes the command finish at once having run nothing — move or rename it first. In the ten runs below no line carried an error, so no question was asked a second time.
# Beside each run: its wall time, the model turns, the prompt characters counted from its full log, and the API's own count of the prompt tokens (`usage`, recorded on every step) with its price at $2 per million input tokens; replies not priced. The lean copy's count of each prompt plus 46 tokens for each request's own wrapping equals the API's count on every request.

# The progress lines of a background run go to chapters/ch10/review/logs/, a folder that is not shipped: create it once before the first run.
mkdir -p chapters/ch10/review/logs

.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --oracle-products --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl   # the oracle's products in the evidence before the first turn; 1,655 s (28 min), alone; 965 model turns, 13,344,790 prompt characters, 3,559,387 prompt tokens by the API's count, $7.12; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --oracle --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl   # the anchor's brand and category words supplied; 5,957 s (99 min), alone; 2,968 model turns, 35,509,486 prompt characters, 9,398,333 prompt tokens by the API's count, $18.80; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill none --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-none-alternative-k3.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-none-alternative-k3.jsonl   # no description: the loop's text names the schema `product` and nothing in it; 5,255 s (88 min), alone; 2,760 model turns, 7,527,986 prompt characters, 1,976,863 prompt tokens by the API's count, $3.95; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill none --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-none-brands-k3.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-none-brands-k3.jsonl   # the same, `brands`; 8,125 s (135 min), alone; 3,161 model turns, 9,843,792 prompt characters, 2,630,389 prompt tokens by the API's count, $5.26; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa-plain.md --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-plain-alternative-k3.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-plain-alternative-k3.jsonl   # the engine's description with no explanation lines; 5,811 s (97 min), alone; 2,814 model turns, 21,799,129 prompt characters, 6,360,440 prompt tokens by the API's count, $12.72; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa-plain.md --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-plain-brands-k3.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-plain-brands-k3.jsonl   # the same, `brands`; 8,470 s (141 min), alone; 3,430 model turns, 27,655,573 prompt characters, 8,054,883 prompt tokens by the API's count, $16.11; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 20 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k20.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k20.jsonl   # twenty results a search; 5,960 s (99 min), alone; 2,831 model turns, 37,744,269 prompt characters, 10,073,888 prompt tokens by the API's count, $20.15; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --tenant-pair --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl   # under the two-seller boundary; each line records the pair as `tenant`; 6,308 s (105 min), alone; 3,077 model turns, 36,763,460 prompt characters, 9,734,047 prompt tokens by the API's count, $19.47; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-alternative-k3.jsonl   # the engine's description; 5,548 s (92 min), alone; 2,852 model turns, 34,082,628 prompt characters, 9,024,113 prompt tokens by the API's count, $18.05; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --planner llm --limit 872 --skill chapters/ch10/expected/skill-vespa.md --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-brands-k3.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-brands-k3.jsonl   # the same, `brands`; 8,369 s (139 min), alone; 3,477 model turns, 43,707,971 prompt characters, 11,641,581 prompt tokens by the API's count, $23.28; 0 lines with an error

### Lean copies of the ten model logs (the shipped form; seconds)

# Placed here because the scoring below reads its output; our lean copies were written first, and every scoring command read them. A model run you did not make has no full log: its line in the loop says so and leaves the shipped copy as it is.

for f in llm-query-vespa-alternative-k3-oracle-products llm-query-vespa-alternative-k3-oracle llm-query-none-alternative-k3 llm-query-none-brands-k3 llm-query-vespa-plain-alternative-k3 llm-query-vespa-plain-brands-k3 llm-query-vespa-alternative-k20 llm-query-vespa-alternative-k3-tenant-pair llm-query-vespa-alternative-k3 llm-query-vespa-brands-k3; do .venv/bin/python chapters/ch10/trajectory_lean.py builds/esci-us-hard-book-s42-kdd-v4/trajectories/$f.jsonl --out chapters/ch10/expected/trajectories/$f.jsonl; done
chapters/ch10/expected/trajectories/llm-query-*.jsonl   # llm-query-vespa-alternative-k3-oracle-products: 14,764,137 -> 1,120,753 bytes; llm-query-vespa-alternative-k3-oracle: 39,788,640 -> 3,669,696 bytes; llm-query-none-alternative-k3: 10,625,765 -> 3,016,648 bytes; llm-query-none-brands-k3: 13,666,747 -> 3,587,935 bytes; llm-query-vespa-plain-alternative-k3: 25,801,697 -> 3,479,198 bytes; llm-query-vespa-plain-brands-k3: 32,571,929 -> 4,191,149 bytes; llm-query-vespa-alternative-k20: 42,148,548 -> 3,553,175 bytes; llm-query-vespa-alternative-k3-tenant-pair: 41,275,865 -> 3,911,369 bytes; llm-query-vespa-alternative-k3: 38,086,625 -> 3,450,759 bytes; llm-query-vespa-brands-k3: 49,286,005 -> 4,613,949 bytes

### Scoring each log (re-scoring measures nothing; seconds each)

# The scoring commands read the lean copies under chapters/ch10/expected/trajectories/. After a model run of your own, run its lean command (the section above) first, so what is scored is your log and not the shipped one.

for f in rules-alternative-k3 rules-alternative-k3-oracle rules-alternative-k20 rules-alternative-k20-oracle rules-brands-k3 llm-query-vespa-alternative-k3-oracle-products llm-query-vespa-alternative-k3-oracle llm-query-none-alternative-k3 llm-query-none-brands-k3 llm-query-vespa-plain-alternative-k3 llm-query-vespa-plain-brands-k3 llm-query-vespa-alternative-k20 llm-query-vespa-alternative-k3-tenant-pair llm-query-vespa-alternative-k3 llm-query-vespa-brands-k3; do .venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/$f.jsonl --split test --out chapters/ch10/expected/trajectory-$f.json --block summary > chapters/ch10/expected/trajectory-$f.block.md; done
chapters/ch10/expected/trajectory-<name>.json, chapters/ch10/expected/trajectory-<name>.block.md   # <name> as in the loop; the summary block carries the status counts and, for a model log, `surface query` and the invalid statements per task (`surface tools` on a rules log: the search functions wrote its statements)

### Retrieved evidence against supplied evidence

.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k3-oracle.jsonl --split test --out chapters/ch10/expected/oracle-compare-rules-tools-k3.json --block compare > chapters/ch10/expected/oracle-compare-rules-tools-k3.block.md
chapters/ch10/expected/oracle-compare-rules-tools-k3.json, chapters/ch10/expected/oracle-compare-rules-tools-k3.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k20.jsonl chapters/ch10/expected/trajectories/rules-alternative-k20-oracle.jsonl --split test --out chapters/ch10/expected/oracle-compare-rules-tools-k20.json --block compare > chapters/ch10/expected/oracle-compare-rules-tools-k20.block.md
chapters/ch10/expected/oracle-compare-rules-tools-k20.json, chapters/ch10/expected/oracle-compare-rules-tools-k20.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl --split test --out chapters/ch10/expected/oracle-compare-llm-query-k3.json --block compare > chapters/ch10/expected/oracle-compare-llm-query-k3.block.md
chapters/ch10/expected/oracle-compare-llm-query-k3.json, chapters/ch10/expected/oracle-compare-llm-query-k3.block.md

### The cost of a task under three descriptions (A: none, B: the engine's page without its explanation lines, C: the engine's page; re-counting, seconds)

.venv/bin/python chapters/ch10/cost_compare.py --none chapters/ch10/expected/trajectories/llm-query-none-alternative-k3.jsonl --plain chapters/ch10/expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl --vespa chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --split test --block cost --out chapters/ch10/expected/cost-compare-alternative-k3.json > chapters/ch10/expected/cost-compare-alternative-k3.block.md
chapters/ch10/expected/cost-compare-alternative-k3.json, chapters/ch10/expected/cost-compare-alternative-k3.block.md   # success, prompt tokens, $, turns, model time and queries per task for A / B / C, and B − A, C − B, C − A question by question
.venv/bin/python chapters/ch10/cost_compare.py --none chapters/ch10/expected/trajectories/llm-query-none-brands-k3.jsonl --plain chapters/ch10/expected/trajectories/llm-query-vespa-plain-brands-k3.jsonl --vespa chapters/ch10/expected/trajectories/llm-query-vespa-brands-k3.jsonl --split test --block cost --out chapters/ch10/expected/cost-compare-brands-k3.json > chapters/ch10/expected/cost-compare-brands-k3.block.md
chapters/ch10/expected/cost-compare-brands-k3.json, chapters/ch10/expected/cost-compare-brands-k3.block.md   # the same, `brands`

### k = 3 against k = 20

.venv/bin/python chapters/ch10/run_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k20.jsonl --split test --block k --out chapters/ch10/expected/k-compare-query.json > chapters/ch10/expected/k-compare-query.block.md
chapters/ch10/expected/k-compare-query.json, chapters/ch10/expected/k-compare-query.block.md
.venv/bin/python chapters/ch10/run_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k20.jsonl --split test --block k --out chapters/ch10/expected/k-compare-rules.json > chapters/ch10/expected/k-compare-rules.block.md
chapters/ch10/expected/k-compare-rules.json, chapters/ch10/expected/k-compare-rules.block.md   # the rules planner's cost side of the same question

### The answers by their ESCI label (re-counting; seconds)

.venv/bin/python chapters/ch10/answer_labels.py --split test --trajectories chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-none-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k20.jsonl --block labels --out chapters/ch10/expected/answer-labels-alternative.json > chapters/ch10/expected/answer-labels-alternative.block.md
chapters/ch10/expected/answer-labels-alternative.json, chapters/ch10/expected/answer-labels-alternative.block.md   # each `alternative` answer by its label for the anchor's query (E, S, C, I), and the tasks that handed back no product

### Query shift A — human queries against the agent's queries

.venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --trajectories chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --out chapters/ch10/expected/shift-a-query.json --block shift > chapters/ch10/expected/shift-a-query.block.md
chapters/ch10/expected/shift-a-query.json, chapters/ch10/expected/shift-a-query.block.md   # shift B, which queries the container, is its own section below

### Per-task retrieval latency of the rules loop

.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl --split test --out chapters/ch10/expected/latency-rules.json --block latency --warmed-up > chapters/ch10/expected/latency-rules.block.md
chapters/ch10/expected/latency-rules.json, chapters/ch10/expected/latency-rules.block.md   # `--warmed-up` records that the log was written right after the discarded pass above; stdout redirected to the block file

### One trajectory as a table

.venv/bin/python chapters/ch10/agent_loop.py --split test --from chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --question-id 19 --block trajectory > chapters/ch10/expected/trajectory-example-llm.block.md
chapters/ch10/expected/trajectory-example-llm.block.md   # the first question of the log on the engine's description; re-renders, runs nothing

### Hard-negative subset: the 470 questions whose pool holds a product labelled irrelevant (re-scoring; seconds)

for f in rules-alternative-k3 rules-alternative-k3-oracle llm-query-vespa-alternative-k3 llm-query-vespa-alternative-k3-oracle llm-query-vespa-alternative-k3-oracle-products; do .venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/$f.jsonl --split test --subset hardneg --out chapters/ch10/expected/trajectory-$f-hardneg.json --block summary-hardneg > chapters/ch10/expected/trajectory-$f-hardneg.block.md; done
chapters/ch10/expected/trajectory-<name>-hardneg.json, chapters/ch10/expected/trajectory-<name>-hardneg.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k3-oracle.jsonl --split test --subset hardneg --out chapters/ch10/expected/oracle-compare-rules-tools-k3-hardneg.json --block compare-hardneg > chapters/ch10/expected/oracle-compare-rules-tools-k3-hardneg.block.md
chapters/ch10/expected/oracle-compare-rules-tools-k3-hardneg.json, chapters/ch10/expected/oracle-compare-rules-tools-k3-hardneg.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl --split test --subset hardneg --out chapters/ch10/expected/oracle-compare-llm-query-k3-hardneg.json --block compare-hardneg > chapters/ch10/expected/oracle-compare-llm-query-k3-hardneg.block.md
chapters/ch10/expected/oracle-compare-llm-query-k3-hardneg.json, chapters/ch10/expected/oracle-compare-llm-query-k3-hardneg.block.md

### All of top-k: success only when every product of the last search is in the oracle (re-scoring; seconds)

for f in rules-alternative-k3 rules-alternative-k20 llm-query-vespa-alternative-k3 llm-query-vespa-alternative-k20; do .venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/$f.jsonl --split test --success all-top-k --out chapters/ch10/expected/trajectory-$f-alltopk.json --block summary-alltopk > chapters/ch10/expected/trajectory-$f-alltopk.block.md; done
chapters/ch10/expected/trajectory-<name>-alltopk.json, chapters/ch10/expected/trajectory-<name>-alltopk.block.md

### The seller boundary: the rules planner run as a user of the anchor's seller (no model)

.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --tenant-from-anchor --out chapters/ch10/expected/trajectories/rules-alternative-k3-tenant.jsonl
chapters/ch10/expected/trajectories/rules-alternative-k3-tenant.jsonl   # 42 s; each question's tenant is its anchor product's `tenant_id` from builds/esci-us-hard-book-s42-kdd-v4/tenants.jsonl, recorded per line as `tenant`
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.json --block summary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.block.md
chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.json, chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.block.md

.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant.json --block boundary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-boundary.block.md
chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-boundary.block.md   # the ceiling under one seller, from the build: 0 of 872 answerable; the same JSON as the summary command above, now with its `boundary` section

### The seller boundary widened to two sellers: the anchor's and the oracle seller with the most products in the question's oracle (`--tenant-pair`)

.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --tenant-pair --out chapters/ch10/expected/trajectories/rules-alternative-k3-tenant-pair.jsonl
chapters/ch10/expected/trajectories/rules-alternative-k3-tenant-pair.jsonl   # 33 s; each line records the pair as `tenant: [anchor's seller, oracle seller]` and `tenant_rule: pair`
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant-pair.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.json --block summary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.block.md
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-tenant-pair.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.json --block boundary > chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair-boundary.block.md
chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.json, chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair.block.md, chapters/ch10/expected/trajectory-rules-alternative-k3-tenant-pair-boundary.block.md   # the boundary block carries the ceiling (872 of 872 answerable, oracle share inside p50 0.214) and what followed each `filtered`
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl --split test --out chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair.json --block boundary > chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair-boundary.block.md
chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair.json, chapters/ch10/expected/trajectory-llm-query-vespa-alternative-k3-tenant-pair-boundary.block.md   # the model's run under the pair (its command with the model runs above); the summary block is from the scoring loop
.venv/bin/python chapters/ch10/run_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl --split test --block tenant --out chapters/ch10/expected/tenant-compare-query-k3.json > chapters/ch10/expected/tenant-compare-query-k3.block.md
chapters/ch10/expected/tenant-compare-query-k3.json, chapters/ch10/expected/tenant-compare-query-k3.block.md   # the unrestricted k = 3 run against the boundary run, question by question, with the tool statuses of both

### Fan-out latency, with and without a stream of writes (the engine's side only; one pass per cell)

# Run alone; start shift B only after it finishes.
nohup .venv/bin/python chapters/ch10/fanout_latency.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl --split test --out chapters/ch10/expected/fanout-latency.json --block fanout > chapters/ch10/expected/fanout-latency.block.md 2> chapters/ch10/review/logs/fanout.stderr &
chapters/ch10/expected/fanout-latency.json, chapters/ch10/expected/fanout-latency.block.md   # 8 min 2 s: six cells of 20 s warm-up + 60 s window (1 / 2 / 4 loops, then the same with 200 tenant_id updates/s); nothing else was running against the container

### Query shift B — the agent's statements and the human queries under the four profiles (the container; no model)

nohup .venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --mode b --trajectories chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --out chapters/ch10/expected/shift-b-query.json --block shift-b > chapters/ch10/expected/shift-b-query.block.md 2> chapters/ch10/review/logs/shift-b-query.stderr &
chapters/ch10/expected/shift-b-query.json, chapters/ch10/expected/shift-b-query.block.md   # 2,409 s (40 min), alone; 1,101 statements × 4 profiles + 683 human queries × 4 profiles × 2 scopes
.venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --mode b --from chapters/ch10/expected/shift-b-query.json > chapters/ch10/expected/shift-b-query.block.md
chapters/ch10/expected/shift-b-query.block.md   # the block as shipped, rendered from the report; `--from` queries nothing

### The rank profile each statement named (re-counting; seconds)

.venv/bin/python chapters/ch10/analyze_query_distribution.py --split test --block profiles --trajectories chapters/ch10/expected/trajectories/llm-query-none-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k20.jsonl --out chapters/ch10/expected/profile-choice.json > chapters/ch10/expected/profile-choice.block.md
chapters/ch10/expected/profile-choice.json, chapters/ch10/expected/profile-choice.block.md   # reads the four lean logs and sends nothing; a statement that named no profile is counted on its own row (it ran under `bm25_tuned`)

### The oracle's products supplied: every product of the question's oracle, with its title and brand, in the evidence before the first turn (`--oracle-products`)

.venv/bin/python chapters/ch10/agent_loop.py --split test --planner rules --limit 872 --shape alternative --k 3 --oracle-products --out chapters/ch10/expected/trajectories/rules-alternative-k3-oracle-products.jsonl
chapters/ch10/expected/trajectories/rules-alternative-k3-oracle-products.jsonl   # about 1 s: the recipe answers with the first product of the list and sends no request; each line records `oracle_mode: true` and `oracle_kind: products`
.venv/bin/python chapters/ch10/eval_trajectory.py chapters/ch10/expected/trajectories/rules-alternative-k3-oracle-products.jsonl --split test --out chapters/ch10/expected/trajectory-rules-alternative-k3-oracle-products.json --block summary > chapters/ch10/expected/trajectory-rules-alternative-k3-oracle-products.block.md
chapters/ch10/expected/trajectory-rules-alternative-k3-oracle-products.json, chapters/ch10/expected/trajectory-rules-alternative-k3-oracle-products.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/rules-alternative-k3.jsonl chapters/ch10/expected/trajectories/rules-alternative-k3-oracle-products.jsonl --split test --out chapters/ch10/expected/oracle-compare-rules-tools-k3-products.json --block compare-products > chapters/ch10/expected/oracle-compare-rules-tools-k3-products.block.md
chapters/ch10/expected/oracle-compare-rules-tools-k3-products.json, chapters/ch10/expected/oracle-compare-rules-tools-k3-products.block.md   # `--block compare` refuses a log with the products supplied, and `compare-products` one with the first hop's facts supplied
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl --split test --out chapters/ch10/expected/oracle-compare-llm-query-k3-products.json --block compare-products > chapters/ch10/expected/oracle-compare-llm-query-k3-products.block.md
.venv/bin/python chapters/ch10/oracle_compare.py chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle-products.jsonl --split test --subset hardneg --out chapters/ch10/expected/oracle-compare-llm-query-k3-products-hardneg.json --block compare-products-hardneg > chapters/ch10/expected/oracle-compare-llm-query-k3-products-hardneg.block.md
chapters/ch10/expected/oracle-compare-llm-query-k3-products.json, chapters/ch10/expected/oracle-compare-llm-query-k3-products.block.md, chapters/ch10/expected/oracle-compare-llm-query-k3-products-hardneg.json, chapters/ch10/expected/oracle-compare-llm-query-k3-products-hardneg.block.md   # the model's run with the products (its command with the model runs above)

### One sentence more on `brand`: leaving a value out (a scratch copy of the package; three model runs on 100 questions)

# The engine's page says how to group by `brand` but not how to leave a value out. This section adds one sentence to `brand`'s `explanation:` line in a copy of the package, deploys the copy, saves the page it gives, runs three modes on 100 questions drawn at random, then puts the shipped package back. The shipped package and `skill-vespa.md` do not change. Run alone, after everything above.
.venv/bin/python chapters/ch10/exclusion_compare.py --split test --sample 100 --seed 20261211 --questions-out builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl
builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl   # the 100 questions' lines (git-ignored); the report below records the sample's size and seed
rm -rf /tmp/ch10-exclusion && cp -R chapters/ch10/app /tmp/ch10-exclusion && sed -i.orig 's/and no error says so$/and no error says so. To leave a maker out, exactly !(brand contains "the maker"); brand != "the maker" is refused/' /tmp/ch10-exclusion/schemas/product.sd && rm /tmp/ch10-exclusion/schemas/product.sd.orig
/tmp/ch10-exclusion   # the package with one line changed, `brand`'s explanation
vespa deploy --wait 600 /tmp/ch10-exclusion
{ curl -s http://localhost:8080/skills/v1/schemas; printf '\n\n'; curl -s http://localhost:8080/skills/v1/schemas/product; } > chapters/ch10/expected/skill-vespa-exclusion.md
chapters/ch10/expected/skill-vespa-exclusion.md   # 9,081 bytes; differs from skill-vespa.md on `brand`'s line only
.venv/bin/python chapters/ch10/agent_loop.py --split test --questions builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl --planner llm --limit 100 --skill chapters/ch10/expected/skill-vespa-exclusion.md --shape alternative --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-alternative-k3-sample100.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-alternative-k3-sample100.jsonl   # 576 s, alone; 328 model turns, 1,037,787 prompt tokens by the API's count, $2.08; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --questions builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl --planner llm --limit 100 --skill chapters/ch10/expected/skill-vespa-exclusion.md --shape brands --k 3 --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-brands-k3-sample100.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-brands-k3-sample100.jsonl   # 927 s, alone; 396 model turns, 1,312,835 prompt tokens by the API's count, $2.63; 0 lines with an error
.venv/bin/python chapters/ch10/agent_loop.py --split test --questions builds/esci-us-hard-book-s42-kdd-v4/multihop_test_sample100.jsonl --planner llm --limit 100 --skill chapters/ch10/expected/skill-vespa-exclusion.md --shape alternative --k 3 --oracle --out builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-alternative-k3-oracle-sample100.jsonl
builds/esci-us-hard-book-s42-kdd-v4/trajectories/llm-query-vespa-exclusion-alternative-k3-oracle-sample100.jsonl   # 578 s, alone; 322 model turns, 1,023,739 prompt tokens by the API's count, $2.05; 0 lines with an error
for f in llm-query-vespa-exclusion-alternative-k3-sample100 llm-query-vespa-exclusion-brands-k3-sample100 llm-query-vespa-exclusion-alternative-k3-oracle-sample100; do .venv/bin/python chapters/ch10/trajectory_lean.py builds/esci-us-hard-book-s42-kdd-v4/trajectories/$f.jsonl --out chapters/ch10/expected/trajectories/$f.jsonl; done
chapters/ch10/expected/trajectories/llm-query-vespa-exclusion-*-sample100.jsonl   # the lean copies; each line's `skill.source` records the path the page was read from when the run was made
vespa deploy --wait 600 chapters/ch10/app
{ curl -s http://localhost:8080/skills/v1/schemas; printf '\n\n'; curl -s http://localhost:8080/skills/v1/schemas/product; } | cmp - chapters/ch10/expected/skill-vespa.md
# the shipped package back: the page is skill-vespa.md byte for byte
rm -rf /tmp/ch10-exclusion
# the scratch copy removed (this line and the `rm -rf` at the head of the `cp` line were added after the runs above, from the clean room's reading; the files these commands wrote do not depend on them)
.venv/bin/python chapters/ch10/exclusion_compare.py --split test --seed 20261211 --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-exclusion-alternative-k3-sample100.jsonl --pair chapters/ch10/expected/trajectories/llm-query-vespa-brands-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-exclusion-brands-k3-sample100.jsonl --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-exclusion-alternative-k3-oracle-sample100.jsonl --block compare --out chapters/ch10/expected/exclusion-spot.json > chapters/ch10/expected/exclusion-spot.block.md
chapters/ch10/expected/exclusion-spot.json, chapters/ch10/expected/exclusion-spot.block.md   # the three runs with the sentence beside the same 100 questions of the full runs: refused statements, those with `!=`, accepted `!(brand contains …)`; a demonstration, not a success measurement

## Refused statements beside success, and the questions a change lost

No container, no key: reads the shipped lean logs. The first command writes the report and the refusals block, the second prints the flips block from it.

```
.venv/bin/python chapters/ch10/refusal_compare.py --log chapters/ch10/expected/trajectories/llm-query-none-alternative-k3.jsonl --log chapters/ch10/expected/trajectories/llm-query-vespa-plain-alternative-k3.jsonl --log chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-tenant-pair.jsonl --out chapters/ch10/expected/refusal-compare.json --block refusals > chapters/ch10/expected/refusal-compare-refusals.block.md
chapters/ch10/expected/refusal-compare.json, chapters/ch10/expected/refusal-compare-refusals.block.md   # per log: questions with a refused statement and with none, and how many of each succeeded; one run per row, a reading of association
.venv/bin/python chapters/ch10/refusal_compare.py --from chapters/ch10/expected/refusal-compare.json --block flips > chapters/ch10/expected/refusal-compare-flips.block.md
chapters/ch10/expected/refusal-compare-flips.block.md   # per change (the first hop's facts supplied; the two-seller boundary): the questions lost and won against the run on the engine's page, and how many of the lost carry a refused statement or end without a product id (the two overlap); a reading of association
```

## Tests

.venv/bin/python -m pytest tests -q
