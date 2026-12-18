# ch06 COMMANDS

One command per line, verbatim, followed by the file it wrote. Each file below
is written by exactly one command. Run in the order written, on one container
of this chapter's package: the bootstrap creates it and feeds the catalogue,
and the memory reading comes straight after that feed, before any query (the
README's *Where and when the readings were taken*). The bootstrap line is the
form that ran: `CONTAINER=` names the container the runs used (one
that did not exist yet) and `PATH=` puts the venv, already built, first on the path; the README's
reader runs `./bootstrap.sh ch06 --fresh` instead, which reaches the same
container state and builds the venv too.

## Core

# Bring the container up from a fresh start: create it, deploy the package,
# feed the catalogue once (writes `expected/feed.json`), print the state block.
# The runs behind the reports used this form; a reader starts with
# `./bootstrap.sh ch06 --fresh` (the header says how the two differ).
PATH="$PWD/.venv/bin:$PATH" CONTAINER=vespa-book-ch06k ./bootstrap.sh ch06
chapters/ch06/expected/feed.json

# Memory, straight after the feed and before any query: the content node's
# settled allocated memory for the `product` documents.
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --out chapters/ch06/expected/memory.json > chapters/ch06/expected/memory.block.md
chapters/ch06/expected/memory.json
chapters/ch06/expected/memory.block.md

# The feature log, one command per split: fifty text features for every judged
# pair, to `builds/<build>/features/features-<split>.csv` (gitignored) and a
# report under `expected/`.
.venv/bin/python chapters/ch06/features_log.py --split train --out chapters/ch06/expected/features-train.json
chapters/ch06/expected/features-train.json

.venv/bin/python chapters/ch06/features_log.py --split validation --out chapters/ch06/expected/features-validation.json
chapters/ch06/expected/features-validation.json

.venv/bin/python chapters/ch06/features_log.py --split test --out chapters/ch06/expected/features-test.json
chapters/ch06/expected/features-test.json

.venv/bin/python chapters/ch06/features_log.py --from chapters/ch06/expected/features-train.json chapters/ch06/expected/features-validation.json chapters/ch06/expected/features-test.json --block features-log > chapters/ch06/expected/features-log.block.md
chapters/ch06/expected/features-log.block.md

# Training: the second phase, text features only, seed 42. Three fixed shapes
# and the sixteen-point grid, each writing the served model file.
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 100 --out chapters/ch06/expected/train-text.json --model-out chapters/ch06/app/models/ltr_text.json
chapters/ch06/expected/train-text.json
chapters/ch06/app/models/ltr_text.json

.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 50 --out chapters/ch06/expected/train-text-3x50.json --model-out chapters/ch06/app/models/ltr_text_3x50.json
chapters/ch06/expected/train-text-3x50.json
chapters/ch06/app/models/ltr_text_3x50.json

.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --leaves 3 --rounds 200 --out chapters/ch06/expected/train-text-3x200.json --model-out chapters/ch06/app/models/ltr_text_3x200.json
chapters/ch06/expected/train-text-3x200.json
chapters/ch06/app/models/ltr_text_3x200.json

.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --grid --out chapters/ch06/expected/train-text-grid.json --model-out chapters/ch06/app/models/ltr_text_grid.json
chapters/ch06/expected/train-text-grid.json
chapters/ch06/app/models/ltr_text_grid.json

.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch06/expected/train-text-grid.json --block grid > chapters/ch06/expected/train-text-grid.block.md
chapters/ch06/expected/train-text-grid.block.md

.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch06/expected/train-text.json --block importance > chapters/ch06/expected/train-text-importance.block.md
chapters/ch06/expected/train-text-importance.block.md

# Deploy the package again, now carrying the trained model files.
vespa deploy --wait 300 chapters/ch06/app
(no file written)

# Retrieval mode, depth 400, three passes: the whole union is retrieved and
# ranked by the profile named.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking first_stage --hits 400 --label first_stage --block headline --out chapters/ch06/expected/validation-first_stage.json > chapters/ch06/expected/validation-first_stage.block.md
chapters/ch06/expected/validation-first_stage.json
chapters/ch06/expected/validation-first_stage.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text --block headline --out chapters/ch06/expected/validation-ltr_text.json > chapters/ch06/expected/validation-ltr_text.block.md
chapters/ch06/expected/validation-ltr_text.json
chapters/ch06/expected/validation-ltr_text.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_3x50 --hits 400 --label ltr_text_3x50 --block headline --out chapters/ch06/expected/validation-ltr_text_3x50.json > chapters/ch06/expected/validation-ltr_text_3x50.block.md
chapters/ch06/expected/validation-ltr_text_3x50.json
chapters/ch06/expected/validation-ltr_text_3x50.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_3x200 --hits 400 --label ltr_text_3x200 --block headline --out chapters/ch06/expected/validation-ltr_text_3x200.json > chapters/ch06/expected/validation-ltr_text_3x200.block.md
chapters/ch06/expected/validation-ltr_text_3x200.json
chapters/ch06/expected/validation-ltr_text_3x200.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_grid --hits 400 --label ltr_text_grid --block headline --out chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/validation-ltr_text_grid.block.md
chapters/ch06/expected/validation-ltr_text_grid.json
chapters/ch06/expected/validation-ltr_text_grid.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking first_stage --hits 400 --label first_stage --block headline --out chapters/ch06/expected/test-first_stage.json > chapters/ch06/expected/test-first_stage.block.md
chapters/ch06/expected/test-first_stage.json
chapters/ch06/expected/test-first_stage.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text --block headline --out chapters/ch06/expected/test-ltr_text.json > chapters/ch06/expected/test-ltr_text.block.md
chapters/ch06/expected/test-ltr_text.json
chapters/ch06/expected/test-ltr_text.block.md

# Rerank mode: judged pairs only, one pass.
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking first_stage --hits 400 --mode rerank --passes 1 --label first_stage --block headline --out chapters/ch06/expected/validation-first_stage-rerank.json > chapters/ch06/expected/validation-first_stage-rerank.block.md
chapters/ch06/expected/validation-first_stage-rerank.json
chapters/ch06/expected/validation-first_stage-rerank.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --mode rerank --passes 1 --label ltr_text --block headline --out chapters/ch06/expected/validation-ltr_text-rerank.json > chapters/ch06/expected/validation-ltr_text-rerank.block.md
chapters/ch06/expected/validation-ltr_text-rerank.json
chapters/ch06/expected/validation-ltr_text-rerank.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking first_stage --hits 400 --mode rerank --passes 1 --label first_stage --block headline --out chapters/ch06/expected/test-first_stage-rerank.json > chapters/ch06/expected/test-first_stage-rerank.block.md
chapters/ch06/expected/test-first_stage-rerank.json
chapters/ch06/expected/test-first_stage-rerank.block.md

.venv/bin/python shared/tools/evaluate.py --split test --retriever hybrid --ranking ltr_text --hits 400 --mode rerank --passes 1 --label ltr_text --block headline --out chapters/ch06/expected/test-ltr_text-rerank.json > chapters/ch06/expected/test-ltr_text-rerank.block.md
chapters/ch06/expected/test-ltr_text-rerank.json
chapters/ch06/expected/test-ltr_text-rerank.block.md

# Compare blocks, printed from the reports above without querying anything.
.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_3x50.json chapters/ch06/expected/validation-ltr_text_3x200.json chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/compare-validation-vs-first-stage.block.md
chapters/ch06/expected/compare-validation-vs-first-stage.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/test-first_stage.json chapters/ch06/expected/test-ltr_text.json > chapters/ch06/expected/compare-test-vs-first-stage.block.md
chapters/ch06/expected/compare-test-vs-first-stage.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/validation-first_stage-rerank.json chapters/ch06/expected/validation-ltr_text-rerank.json > chapters/ch06/expected/compare-validation-rerank-vs-first-stage.block.md
chapters/ch06/expected/compare-validation-rerank-vs-first-stage.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/test-first_stage-rerank.json chapters/ch06/expected/test-ltr_text-rerank.json > chapters/ch06/expected/compare-test-rerank-vs-first-stage.block.md
chapters/ch06/expected/compare-test-rerank-vs-first-stage.block.md

.venv/bin/python shared/tools/compare.py --block evaluations chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_3x50.json chapters/ch06/expected/validation-ltr_text_3x200.json chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/compare-validation-evaluations.block.md
chapters/ch06/expected/compare-validation-evaluations.block.md

.venv/bin/python shared/tools/compare.py --block evaluations chapters/ch06/expected/test-first_stage.json chapters/ch06/expected/test-ltr_text.json > chapters/ch06/expected/compare-test-evaluations.block.md
chapters/ch06/expected/compare-test-evaluations.block.md

.venv/bin/python shared/tools/compare.py --block evaluations-latency chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_3x50.json chapters/ch06/expected/validation-ltr_text_3x200.json chapters/ch06/expected/validation-ltr_text_grid.json > chapters/ch06/expected/compare-validation-latency.block.md
chapters/ch06/expected/compare-validation-latency.block.md

# One worked query under each profile, the features the model read.
.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking ltr_text --hits 10 --block features > chapters/ch06/expected/features-running-shoes-ltr_text.block.md
chapters/ch06/expected/features-running-shoes-ltr_text.block.md

.venv/bin/python shared/tools/query.py --query "running shoes" --retriever hybrid --ranking first_stage --hits 10 --block features > chapters/ch06/expected/features-running-shoes-first_stage.block.md
chapters/ch06/expected/features-running-shoes-first_stage.block.md

## 2026-12-02 the candidates, where a query's time goes, the model as the first phase, deeper trees

_The authors asked why the second phase rescores four hundred and not many
more, what the model would cost over every candidate, and why its trees have
three leaves. The two training commands ran offline (22.7 s for the depth grid,
2.7 s for the depth-6 model). Every other command ran on `vespa-book-ch06k`,
this chapter's package (deploy only, nothing fed;
`embedder=BAAI/bge-small-en-v1.5@5c38ec7c`), validation only, three warm
passes, every one exit code 0, no query degraded; the profiles with the Vespa
CLI 8.562.17 against the engine image `vespaengine/vespa:8.751.13`. The figures
are the README's._

Offline training:

```
.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --columns-from chapters/ch06/expected/train-text.json --depth-grid --out chapters/ch06/expected/train-text-depth-grid.json
chapters/ch06/expected/train-text-depth-grid.json

.venv/bin/python chapters/ch06/train_ltr.py --from chapters/ch06/expected/train-text-depth-grid.json --block depth-grid > chapters/ch06/expected/train-text-depth-grid.block.md
chapters/ch06/expected/train-text-depth-grid.block.md

.venv/bin/python chapters/ch06/train_ltr.py --split train --model second --columns-from chapters/ch06/expected/train-text.json --leaves 63 --max-depth 6 --learning-rate 0.05 --min-data-in-leaf 100 --early-stopping 100 --rounds 3000 --out chapters/ch06/expected/train-text-d6.json --model-out chapters/ch06/app/models/ltr_text_d6.json
chapters/ch06/expected/train-text-d6.json, chapters/ch06/app/models/ltr_text_d6.json
```

The evaluations, in this order (2026-12-02, 11:29 to 11:39; each 45 to 97 s):

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text-before --block headline --out chapters/ch06/expected/validation-ltr_text-before.json > chapters/ch06/expected/validation-ltr_text-before.block.md
chapters/ch06/expected/validation-ltr_text-before.json, chapters/ch06/expected/validation-ltr_text-before.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_first --hits 400 --label ltr_text_first --block headline --out chapters/ch06/expected/validation-ltr_text_first.json > chapters/ch06/expected/validation-ltr_text_first.block.md
chapters/ch06/expected/validation-ltr_text_first.json, chapters/ch06/expected/validation-ltr_text_first.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_d6 --hits 400 --label ltr_text_d6 --block headline --out chapters/ch06/expected/validation-ltr_text_d6.json > chapters/ch06/expected/validation-ltr_text_d6.block.md
chapters/ch06/expected/validation-ltr_text_d6.json, chapters/ch06/expected/validation-ltr_text_d6.block.md

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking first_stage --hits 10 --target-hits 400 --label first_stage-hits10 --block headline --out chapters/ch06/expected/validation-first_stage-hits10.json
chapters/ch06/expected/validation-first_stage-hits10.json

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 10 --target-hits 400 --label ltr_text-hits10 --block headline --out chapters/ch06/expected/validation-ltr_text-hits10.json
chapters/ch06/expected/validation-ltr_text-hits10.json

.venv/bin/python shared/tools/evaluate.py --split validation --retriever lexical --ranking first_stage --hits 400 --label lexical-first_stage --block headline --out chapters/ch06/expected/validation-lexical-first_stage.json
chapters/ch06/expected/validation-lexical-first_stage.json

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking first_stage --hits 400 --label first_stage-again --block headline --out chapters/ch06/expected/validation-first_stage-again.json
chapters/ch06/expected/validation-first_stage-again.json

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text-after --block headline --out chapters/ch06/expected/validation-ltr_text-after.json
chapters/ch06/expected/validation-ltr_text-after.json
```

The blocks, printed from the reports above without querying anything:

```
.venv/bin/python shared/tools/compare.py --block comparison --baseline ltr_text chapters/ch06/expected/validation-ltr_text.json chapters/ch06/expected/validation-ltr_text_first.json chapters/ch06/expected/validation-ltr_text_d6.json > chapters/ch06/expected/compare-validation-vs-ltr_text.block.md
chapters/ch06/expected/compare-validation-vs-ltr_text.block.md

.venv/bin/python shared/tools/compare.py --block comparison --baseline first_stage chapters/ch06/expected/validation-first_stage.json chapters/ch06/expected/validation-ltr_text_d6.json > chapters/ch06/expected/compare-validation-d6-vs-first-stage.block.md
chapters/ch06/expected/compare-validation-d6-vs-first-stage.block.md

.venv/bin/python shared/tools/compare.py --block candidates chapters/ch06/expected/validation-ltr_text-before.json chapters/ch06/expected/validation-ltr_text-hits10.json > chapters/ch06/expected/candidates-validation.block.md
chapters/ch06/expected/candidates-validation.block.md

.venv/bin/python shared/tools/compare.py --block latency-tail chapters/ch06/expected/validation-first_stage-again.json chapters/ch06/expected/validation-ltr_text-before.json chapters/ch06/expected/validation-ltr_text_first.json chapters/ch06/expected/validation-ltr_text_d6.json chapters/ch06/expected/validation-ltr_text-after.json chapters/ch06/expected/validation-first_stage-hits10.json chapters/ch06/expected/validation-ltr_text-hits10.json chapters/ch06/expected/validation-lexical-first_stage.json > chapters/ch06/expected/latency-tail-validation.block.md
chapters/ch06/expected/latency-tail-validation.block.md
```

The profiles (11:41), two queries — `running shoes` and the validation query whose candidate count is the median, `factory style steering column` — under `first_stage`, `ltr_text` and `ltr_text_first` at four hundred hits and `ltr_text` at ten; each request run once without `--profile` first, to warm it. `expected/profiles/per-document.json` is the two divisions the README works out from them (single profiled readings), written by `per_document.py` after them (below):

```
vespa query --profile --profile-file chapters/ch06/expected/profiles/running-shoes-first_stage.json 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=running shoes' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: running shoes")' ranking.profile=first_stage hits=400
chapters/ch06/expected/profiles/running-shoes-first_stage.json

vespa inspect profile --profile-file chapters/ch06/expected/profiles/running-shoes-first_stage.json --color never > chapters/ch06/expected/profiles/running-shoes-first_stage.txt
chapters/ch06/expected/profiles/running-shoes-first_stage.txt

vespa query 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=running shoes' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: running shoes")' ranking.profile=first_stage hits=400 presentation.timing=true | .venv/bin/python -c 'import json, sys; json.dump(json.load(sys.stdin)["timing"], sys.stdout, indent=1)' > chapters/ch06/expected/profiles/running-shoes-first_stage.timing.json
chapters/ch06/expected/profiles/running-shoes-first_stage.timing.json

vespa query --profile --profile-file chapters/ch06/expected/profiles/running-shoes-ltr_text.json 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=running shoes' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: running shoes")' ranking.profile=ltr_text hits=400
chapters/ch06/expected/profiles/running-shoes-ltr_text.json

vespa inspect profile --profile-file chapters/ch06/expected/profiles/running-shoes-ltr_text.json --color never > chapters/ch06/expected/profiles/running-shoes-ltr_text.txt
chapters/ch06/expected/profiles/running-shoes-ltr_text.txt

vespa inspect profile --profile-file chapters/ch06/expected/profiles/running-shoes-ltr_text.json --color never --show-dispatched-query > chapters/ch06/expected/profiles/running-shoes-ltr_text.dispatched.txt
chapters/ch06/expected/profiles/running-shoes-ltr_text.dispatched.txt

vespa query 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=running shoes' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: running shoes")' ranking.profile=ltr_text hits=400 presentation.timing=true | .venv/bin/python -c 'import json, sys; json.dump(json.load(sys.stdin)["timing"], sys.stdout, indent=1)' > chapters/ch06/expected/profiles/running-shoes-ltr_text.timing.json
chapters/ch06/expected/profiles/running-shoes-ltr_text.timing.json

vespa query --profile --profile-file chapters/ch06/expected/profiles/running-shoes-ltr_text_first.json 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=running shoes' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: running shoes")' ranking.profile=ltr_text_first hits=400
chapters/ch06/expected/profiles/running-shoes-ltr_text_first.json

vespa inspect profile --profile-file chapters/ch06/expected/profiles/running-shoes-ltr_text_first.json --color never > chapters/ch06/expected/profiles/running-shoes-ltr_text_first.txt
chapters/ch06/expected/profiles/running-shoes-ltr_text_first.txt

vespa query 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=running shoes' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: running shoes")' ranking.profile=ltr_text_first hits=400 presentation.timing=true | .venv/bin/python -c 'import json, sys; json.dump(json.load(sys.stdin)["timing"], sys.stdout, indent=1)' > chapters/ch06/expected/profiles/running-shoes-ltr_text_first.timing.json
chapters/ch06/expected/profiles/running-shoes-ltr_text_first.timing.json

vespa query --profile --profile-file chapters/ch06/expected/profiles/running-shoes-ltr_text-hits10.json 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=running shoes' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: running shoes")' ranking.profile=ltr_text hits=10
chapters/ch06/expected/profiles/running-shoes-ltr_text-hits10.json

vespa inspect profile --profile-file chapters/ch06/expected/profiles/running-shoes-ltr_text-hits10.json --color never > chapters/ch06/expected/profiles/running-shoes-ltr_text-hits10.txt
chapters/ch06/expected/profiles/running-shoes-ltr_text-hits10.txt

vespa inspect profile --profile-file chapters/ch06/expected/profiles/running-shoes-ltr_text-hits10.json --color never --show-dispatched-query > chapters/ch06/expected/profiles/running-shoes-ltr_text-hits10.dispatched.txt
chapters/ch06/expected/profiles/running-shoes-ltr_text-hits10.dispatched.txt

vespa query 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=running shoes' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: running shoes")' ranking.profile=ltr_text hits=10 presentation.timing=true | .venv/bin/python -c 'import json, sys; json.dump(json.load(sys.stdin)["timing"], sys.stdout, indent=1)' > chapters/ch06/expected/profiles/running-shoes-ltr_text-hits10.timing.json
chapters/ch06/expected/profiles/running-shoes-ltr_text-hits10.timing.json

vespa query --profile --profile-file chapters/ch06/expected/profiles/q39287-first_stage.json 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=factory style steering column' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: factory style steering column")' ranking.profile=first_stage hits=400
chapters/ch06/expected/profiles/q39287-first_stage.json

vespa inspect profile --profile-file chapters/ch06/expected/profiles/q39287-first_stage.json --color never > chapters/ch06/expected/profiles/q39287-first_stage.txt
chapters/ch06/expected/profiles/q39287-first_stage.txt

vespa query 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=factory style steering column' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: factory style steering column")' ranking.profile=first_stage hits=400 presentation.timing=true | .venv/bin/python -c 'import json, sys; json.dump(json.load(sys.stdin)["timing"], sys.stdout, indent=1)' > chapters/ch06/expected/profiles/q39287-first_stage.timing.json
chapters/ch06/expected/profiles/q39287-first_stage.timing.json

vespa query --profile --profile-file chapters/ch06/expected/profiles/q39287-ltr_text.json 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=factory style steering column' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: factory style steering column")' ranking.profile=ltr_text hits=400
chapters/ch06/expected/profiles/q39287-ltr_text.json

vespa inspect profile --profile-file chapters/ch06/expected/profiles/q39287-ltr_text.json --color never > chapters/ch06/expected/profiles/q39287-ltr_text.txt
chapters/ch06/expected/profiles/q39287-ltr_text.txt

vespa inspect profile --profile-file chapters/ch06/expected/profiles/q39287-ltr_text.json --color never --show-dispatched-query > chapters/ch06/expected/profiles/q39287-ltr_text.dispatched.txt
chapters/ch06/expected/profiles/q39287-ltr_text.dispatched.txt

vespa query 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=factory style steering column' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: factory style steering column")' ranking.profile=ltr_text hits=400 presentation.timing=true | .venv/bin/python -c 'import json, sys; json.dump(json.load(sys.stdin)["timing"], sys.stdout, indent=1)' > chapters/ch06/expected/profiles/q39287-ltr_text.timing.json
chapters/ch06/expected/profiles/q39287-ltr_text.timing.json

vespa query --profile --profile-file chapters/ch06/expected/profiles/q39287-ltr_text_first.json 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=factory style steering column' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: factory style steering column")' ranking.profile=ltr_text_first hits=400
chapters/ch06/expected/profiles/q39287-ltr_text_first.json

vespa inspect profile --profile-file chapters/ch06/expected/profiles/q39287-ltr_text_first.json --color never > chapters/ch06/expected/profiles/q39287-ltr_text_first.txt
chapters/ch06/expected/profiles/q39287-ltr_text_first.txt

vespa query 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=factory style steering column' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: factory style steering column")' ranking.profile=ltr_text_first hits=400 presentation.timing=true | .venv/bin/python -c 'import json, sys; json.dump(json.load(sys.stdin)["timing"], sys.stdout, indent=1)' > chapters/ch06/expected/profiles/q39287-ltr_text_first.timing.json
chapters/ch06/expected/profiles/q39287-ltr_text_first.timing.json

vespa query --profile --profile-file chapters/ch06/expected/profiles/q39287-ltr_text-hits10.json 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=factory style steering column' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: factory style steering column")' ranking.profile=ltr_text hits=10
chapters/ch06/expected/profiles/q39287-ltr_text-hits10.json

vespa inspect profile --profile-file chapters/ch06/expected/profiles/q39287-ltr_text-hits10.json --color never > chapters/ch06/expected/profiles/q39287-ltr_text-hits10.txt
chapters/ch06/expected/profiles/q39287-ltr_text-hits10.txt

vespa inspect profile --profile-file chapters/ch06/expected/profiles/q39287-ltr_text-hits10.json --color never --show-dispatched-query > chapters/ch06/expected/profiles/q39287-ltr_text-hits10.dispatched.txt
chapters/ch06/expected/profiles/q39287-ltr_text-hits10.dispatched.txt

vespa query 'yql=select id from product where userQuery() or ({totalTargetHits:400}nearestNeighbor(title_embedding, q))' 'query=factory style steering column' 'input.query(q)=embed(embedder, "Represent this sentence for searching relevant passages: factory style steering column")' ranking.profile=ltr_text hits=10 presentation.timing=true | .venv/bin/python -c 'import json, sys; json.dump(json.load(sys.stdin)["timing"], sys.stdout, indent=1)' > chapters/ch06/expected/profiles/q39287-ltr_text-hits10.timing.json
chapters/ch06/expected/profiles/q39287-ltr_text-hits10.timing.json
```

The per-document divisions, from the saved profiles above (no container; the script moved from the review folder into the chapter on 2026-12-03, its output unchanged byte for byte):

```
.venv/bin/python chapters/ch06/per_document.py
chapters/ch06/expected/profiles/per-document.json
```

## 2026-12-03 unjudged hits under the depth-6 model

_Why the depth-6 model loses in the engine, counted: both profiles measured
again on `vespa-book-ch06k` (deploy only, nothing fed;
`embedder=BAAI/bge-small-en-v1.5@5c38ec7c`), validation only, three warm
passes, exit code 0, no query degraded; each run's per-query ndcg@10 and
recall@100 equal the 2026-12-02 reports `validation-ltr_text.json` and
`validation-ltr_text_d6.json` on all 735 queries. Their latency is not read.
The block is printed from the two reports without querying anything. The
figures are the README's._

```
.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text --hits 400 --label ltr_text-unjudged --block headline --out chapters/ch06/expected/unjudged/validation-ltr_text.json
chapters/ch06/expected/unjudged/validation-ltr_text.json

.venv/bin/python shared/tools/evaluate.py --split validation --retriever hybrid --ranking ltr_text_d6 --hits 400 --label ltr_text_d6-unjudged --block headline --out chapters/ch06/expected/unjudged/validation-ltr_text_d6.json
chapters/ch06/expected/unjudged/validation-ltr_text_d6.json

.venv/bin/python shared/tools/compare.py --block unjudged --baseline ltr_text-unjudged --label ltr_text-unjudged=ltr_text --label ltr_text_d6-unjudged=ltr_text_d6 chapters/ch06/expected/unjudged/validation-ltr_text.json chapters/ch06/expected/unjudged/validation-ltr_text_d6.json --out chapters/ch06/expected/unjudged/compare-validation-unjudged.json > chapters/ch06/expected/unjudged/compare-validation-unjudged.block.md
chapters/ch06/expected/unjudged/compare-validation-unjudged.block.md, chapters/ch06/expected/unjudged/compare-validation-unjudged.json
```
