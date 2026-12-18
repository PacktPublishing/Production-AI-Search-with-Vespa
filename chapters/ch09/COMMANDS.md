# ch09 commands

Every command this chapter's reports were written by, verbatim: one line the command, one line the file it writes, in the order they were run; a line starting with `#` before a command says why it is there. Wall times are the first run's (2026-09-28) unless a re-run note below says otherwise. Entry point: `chapters/ch09/start.sh` (not shown here - see the README).

## Core

### M-rec — recommendation recall@K over users
.venv/bin/python chapters/ch09/recommend.py --split train --half reporting --rows own,shuffled,popular,cross_brand --passes 1 --out chapters/ch09/expected/recommend-reporting.json --block recall
chapters/ch09/expected/recommend-reporting.json                                 # 68.2 s

.venv/bin/python chapters/ch09/recommend.py --split train --from chapters/ch09/expected/recommend-reporting.json --block recall > chapters/ch09/expected/recommend-reporting-recall.block.md
chapters/ch09/expected/recommend-reporting-recall.block.md

.venv/bin/python chapters/ch09/recommend.py --split train --from chapters/ch09/expected/recommend-reporting.json --block deltas > chapters/ch09/expected/recommend-reporting-deltas.block.md
chapters/ch09/expected/recommend-reporting-deltas.block.md

.venv/bin/python chapters/ch09/recommend.py --split train --from chapters/ch09/expected/recommend-reporting.json --block latency > chapters/ch09/expected/recommend-reporting-latency.block.md
chapters/ch09/expected/recommend-reporting-latency.block.md                    # re-render, measures nothing

### M-pers — personalized search ndcg@10
# The report and tune commands below were each run once more than the
# reader needs: an earlier pass used a profile input name that also existed
# further up the inheritance chain, and its two reports were replaced by the
# ones listed here.

.venv/bin/python chapters/ch09/personalized_eval.py --split train --half reporting --phase report --w own=0.05 shuffled=0.05 upper=0.5 colour=0.1 vector=1 vector_shuffled=1 --out chapters/ch09/expected/personalized-report.json --block report
chapters/ch09/expected/personalized-report.json                                 # 4,178.8 s (~69.6 min); no --passes on this tool - one measured pass after one warm pass, per row, is its only mode

.venv/bin/python chapters/ch09/personalized_eval.py --split train --half reporting --phase report --from chapters/ch09/expected/personalized-report.json --block report > chapters/ch09/expected/personalized-report.block.md
chapters/ch09/expected/personalized-report.block.md

# an exploratory split of the tuning half's (user, query) pairs by whether the
# user's own profile brands overlap the query's Exact products' brands -
# reads the tune report below plus the build's own files, no engine call
.venv/bin/python chapters/ch09/personalized_eval.py --split train --half tuning --phase tune --from chapters/ch09/expected/personalized-tune.json --block coverage > chapters/ch09/expected/personalized-coverage.block.md
chapters/ch09/expected/personalized-coverage.block.md                           # measures nothing; reads the tune report below

### M-pers A — the same brand term on chapter 3's lexical profile alone (`--ranking personalized_lexical`), no vector retrieval, no reranker
.venv/bin/python chapters/ch09/personalized_eval.py --split train --half reporting --phase report --ranking personalized_lexical --w own=10 shuffled=10 upper=10 --out chapters/ch09/expected/personalized-lexical-report.json --block report
chapters/ch09/expected/personalized-lexical-report.json                         # 181.1 s (~3 min)

.venv/bin/python chapters/ch09/personalized_eval.py --split train --half reporting --phase report --ranking personalized_lexical --from chapters/ch09/expected/personalized-lexical-report.json --block report > chapters/ch09/expected/personalized-lexical-report.block.md
chapters/ch09/expected/personalized-lexical-report.block.md

### M-fresh — feed-to-query visibility
.venv/bin/python chapters/ch09/freshness.py --split train --users 50 --out chapters/ch09/expected/freshness.json --block freshness-search
chapters/ch09/expected/freshness.json                                           # 8.1 s (first run); 6 s (2026-10-04 re-run, below); 6 s (search column re-run, below)

.venv/bin/python chapters/ch09/freshness.py --split train --from chapters/ch09/expected/freshness.json --block freshness-search > chapters/ch09/expected/freshness-search.block.md
chapters/ch09/expected/freshness-search.block.md

### M-mem — memory, product and user documentdbs read separately
# In the reader's order this runs first, right after `chapters/ch09/start.sh` and before any measurement below — the product type on a container that has done nothing but bootstrap. The committed reading was taken that way (`./bootstrap.sh ch06 --fresh`, `./bootstrap.sh ch07`, `./bootstrap.sh ch08`, `chapters/ch09/start.sh`, then this command):
.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --doctype product --label "ch09, right after start.sh (product type)" --out chapters/ch09/expected/memory-fresh.json
chapters/ch09/expected/memory-fresh.json                                        # ≈ 20 min: two readings 600 s apart, agreed at the first gap

.venv/bin/python shared/tools/memory.py --from chapters/ch09/expected/memory-fresh.json > chapters/ch09/expected/memory-fresh.block.md
chapters/ch09/expected/memory-fresh.block.md

# The product-type reading after the measurements was taken once more than the reader needs: an
# earlier pass read the metric before the tool could name a document type
# and its block was replaced by the one listed here. The committed reading was taken on the
# container the reading above was taken on, after the M-rec, M-pers, M-pers A and M-fresh commands above had run on it.

.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --doctype product --against chapters/ch08/expected/memory.json --label "ch09, this container (product type)" --against-label "ch08 (its container)" --delta-label "difference between the two containers" --out chapters/ch09/expected/memory.json
chapters/ch09/expected/memory.json                                              # ≈ 20 min: two readings 600 s apart, agreed at the first gap

.venv/bin/python shared/tools/memory.py --from chapters/ch09/expected/memory.json --against chapters/ch08/expected/memory.json --against-label "ch08 (its container)" --label "ch09, this container (product type)" --delta-label "difference between the two containers" > chapters/ch09/expected/memory.block.md
chapters/ch09/expected/memory.block.md

.venv/bin/python shared/tools/memory.py --settle 600 --rounds 3 --tolerance 0.01 --doctype user --label "ch09 user type" --out chapters/ch09/expected/memory-user.json
chapters/ch09/expected/memory-user.json                                         # ~20 min: two readings, agreed at the first 600 s gap

.venv/bin/python shared/tools/memory.py --from chapters/ch09/expected/memory-user.json > chapters/ch09/expected/memory-user.block.md
chapters/ch09/expected/memory-user.block.md

### M-feed — the user documents and the event stream, rendered from the entry point's own reports
.venv/bin/python shared/tools/feed.py --from chapters/ch09/expected/feed-users.json > chapters/ch09/expected/feed-users.block.md
chapters/ch09/expected/feed-users.block.md

.venv/bin/python chapters/ch09/profile_updater.py --split train --from chapters/ch09/expected/profile-updates.json --block updates > chapters/ch09/expected/profile-updates.block.md
chapters/ch09/expected/profile-updates.block.md

### M-demo — one user, before and after (user: `generic`, the reporting-half user with the most events; `nike` is in the tuning half)
.venv/bin/python chapters/ch09/recommend.py --split train --user generic --block hits > chapters/ch09/expected/demo-generic-recommend.block.md
chapters/ch09/expected/demo-generic-recommend.block.md                          # 0.95 s

.venv/bin/python chapters/ch09/recommend.py --split train --user generic --where 'has_description = true' --block hits > chapters/ch09/expected/demo-generic-recommend-filtered.block.md
chapters/ch09/expected/demo-generic-recommend-filtered.block.md                 # 0.70 s

# the next day: the user's last two events re-stamped a day past the snapshot
.venv/bin/python chapters/ch09/profile_updater.py --split train --user generic --events 246-247 --after-snapshot 1
(no report file - this command's own block, printed to the terminal, is not quoted)   # 2.07 s

.venv/bin/python chapters/ch09/recommend.py --split train --user generic --half-life 7 --now 2026-11-28T00:00:00Z --block hits > chapters/ch09/expected/demo-generic-recommend-next-day.block.md
chapters/ch09/expected/demo-generic-recommend-next-day.block.md                 # 1.87 s

# the window: every event is older than 90 days at this `now`, so the popular list is shown instead
.venv/bin/python chapters/ch09/recommend.py --split train --user generic --half-life 7 --now 2028-01-01T00:00:00Z --max-age 90 --block hits > chapters/ch09/expected/demo-generic-recommend-stale.block.md
chapters/ch09/expected/demo-generic-recommend-stale.block.md                    # 1.08 s

# restore: this one command resets the document and replays its whole event history before returning, since that is what `--reset` already does when no `--events` range narrows what gets sent
.venv/bin/python chapters/ch09/profile_updater.py --split train --user generic --reset
(no report file - the printed report is not quoted)   # 2.35 s

## Ours, not for the reader

# the tuning half of M-rec: exists so both halves of the evaluation are on record, but the reporting half above is the chapter's own table
.venv/bin/python chapters/ch09/recommend.py --split train --half tuning --rows own,shuffled,popular,cross_brand --passes 1 --out chapters/ch09/expected/recommend-tuning.json --block recall
chapters/ch09/expected/recommend-tuning.json                                    # 61.6 s

.venv/bin/python chapters/ch09/recommend.py --split train --from chapters/ch09/expected/recommend-tuning.json --block recall > chapters/ch09/expected/recommend-tuning-recall.block.md
chapters/ch09/expected/recommend-tuning-recall.block.md

# the tuning half of M-pers: the sweep that picks the reporting half's weights (own, upper, colour, vector, vector_shuffled), re-run after the schema fix above
.venv/bin/python chapters/ch09/personalized_eval.py --split train --half tuning --phase tune --w 0.05,0.1,0.2,0.5 --w-vector 0.1,0.2,0.5,1 --out chapters/ch09/expected/personalized-tune.json --block tune
chapters/ch09/expected/personalized-tune.json                                   # 14,713.9 s (~4h 5m)

.venv/bin/python chapters/ch09/personalized_eval.py --split train --half tuning --phase tune --from chapters/ch09/expected/personalized-tune.json --block tune > chapters/ch09/expected/personalized-tune.block.md
chapters/ch09/expected/personalized-tune.block.md

# the tuning half of M-pers A: picks the lexical profile's own reporting-half weight
.venv/bin/python chapters/ch09/personalized_eval.py --split train --half tuning --phase tune --ranking personalized_lexical --w 1,2,5,10 --out chapters/ch09/expected/personalized-lexical-tune.json --block tune
chapters/ch09/expected/personalized-lexical-tune.json                           # 603.3 s (~10 min)

.venv/bin/python chapters/ch09/personalized_eval.py --split train --half tuning --phase tune --ranking personalized_lexical --from chapters/ch09/expected/personalized-lexical-tune.json --block tune > chapters/ch09/expected/personalized-lexical-tune.block.md
chapters/ch09/expected/personalized-lexical-tune.block.md

## 2026-10-04 re-run (vector normalised)

The recommendation tool now sends the profile vector at unit length (the field's distance metric expects one; a mean of unit-length title vectors is shorter than one, so every hit used to read the same closeness and come back in document order). Every `recommend.py` command in M-rec, M-demo and the tuning half of M-rec above was run again, verbatim and in the same order, on the container then running, not the one the first run used; the reports and blocks listed there are the new ones.
Recall figures moved by at most 0.004 (0.003 in the reporting half) and every interval still overlaps the old one; the demonstration top tens are now ordered by closeness (the unfiltered and filtered lists are different sets of ten, the next-day list swaps ranks 3 and 4 against the first run's block, the stale-profile popular list is unchanged because it sends no vector). The `personalized_eval.py`, `freshness.py` and `profile_updater.py` commands were not run again.

## 2026-10-04 re-run (freshness as a real event; re-stamp)

`freshness.py` now folds the held-out product in as one more `judged_relevant` event, exactly as `profile_updater.py` would (running mean, `seen`, event count, brand weight unless the brand defined the user, time), and counts the recommendation as visible when the top ten built from the document equals the one the new vector produces; both columns count from the acknowledgement. M-fresh was run again (6 s; the block gained a `top ten changed` column: 48 of 50, no misses). `profile_updater.py --events` re-stamps an event the document already holds instead of applying it twice, so the next-day command in M-demo sends two time-cell updates and nothing else; the next-day and stale blocks were re-run (the same ten products; ranks 3 and 4 back in the first run's order) and the final `--reset` replayed all 247 events. Nothing else above was run again.

## 2026-10-04 re-run (search visibility column)

`freshness.py` has a third check between the GET and the recommendation: the same update found through the query API (`select * from user where user_id contains "<user id>"`, `unranked`, one hit, counted when the hit's `events_applied` has gone up by one; a plain attribute match, no ranking). The checks run in that order, each starting when the one before it has passed, every column counted from the acknowledgement. M-fresh was run again on the container then running (4,210 `user`, 101,341 `product`; 6 s) with `--block freshness-search`: ack -> GET 2.7 / 3.4 ms p50 / p95 (was 2.5 / 4.1), ack -> search 5.8 / 8.2 ms (new), ack -> query 14.6 / 19.9 ms (was 11.1 / 15.1); top ten changed 48 of 50 (as before); 0 get / 0 search / 0 query misses; every document restored.
`freshness.block.md` was re-rendered from the new report (the shipped seven-column format, unchanged) and is no longer the block the README pastes; `freshness-search.block.md` is the nine-column one.
