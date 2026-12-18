"""What the `alternative` answers were, by the label ESCI gives them.

A task of the `alternative` shape succeeds when the product handed back is in
the question's oracle: a product the shopper's query labels `E` (exact) or
`S` (substitute), of another brand than the anchor's. Success counts the two
alike. This splits each log's answers by that label - `E`, `S`, and for the
answers that did not succeed `C` (complement), `I` (irrelevant), a product
the query has no label for, or no product id (an empty answer, or a
sentence where the id should be) - so the share of exact matches
among the successes can be read beside the success rate. It reads the logs
and the split's judgements; nothing is sent to the model or to the engine.

One column per log given, in the order given; every log one pass of the
model, so the counts are records, read and not reproduced.

Usage:
    python chapters/ch10/answer_labels.py --split test \\
        --trajectories llm-query-none-alternative-k3.jsonl \\
        llm-query-vespa-plain-alternative-k3.jsonl llm-query-vespa-alternative-k3.jsonl \\
        --block labels --out answer-labels-alternative-k3.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared" / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import builds            # noqa: E402
import deployed          # noqa: E402
import hostinfo          # noqa: E402

import eval_trajectory   # noqa: E402

ROWS = ("E", "S", "C", "I", "unlabelled", "no answer")
WORDS = {"E": "`E`, exact", "S": "`S`, substitute", "C": "`C`, complement",
         "I": "`I`, irrelevant", "unlabelled": "a product the query has no label for",
         "no answer": "no product id handed back (none, or a sentence)"}
# an ESCI product id: ten capitals or digits (`B01D0OANU4`, `0310824...`)
PRODUCT_ID = re.compile(r"[A-Z0-9]{10}")
CAPTION = ("Each column is one log of the `alternative` shape: the product each task "
           "handed back, by the label the shopper's query gives it in ESCI's judgements. "
           "A task succeeds when the product is `E` or `S` and of another brand than the "
           "anchor's (the question's oracle); an `E` or `S` product of the anchor's own "
           "brand is not in the oracle and is counted on its own row. Counts from one "
           "model run per log; no interval.")


def load_labels(build: Path, split: str) -> dict[tuple[str, str], str]:
    with (build / f"judgements_{split}.csv").open() as fh:
        return {(r["query_id"], r["document_id"]): r["label"] for r in csv.DictReader(fh)}


def count(lines: list[dict], questions: dict[str, dict],
          labels: dict[tuple[str, str], str]) -> dict:
    rows = {r: 0 for r in ROWS}
    same_brand = 0
    successes = 0
    for x in lines:
        if x["shape"] != "alternative":
            raise SystemExit(f"question {x['question_id']}: shape {x['shape']!r}, "
                             "not 'alternative'")
        q = questions[x["question_id"]]
        answer = x.get("answer")
        if isinstance(answer, list):
            answer = answer[0] if answer else None
        if x["success"]:
            successes += 1
        if not answer or not PRODUCT_ID.fullmatch(str(answer)):
            rows["no answer"] += 1
            continue
        label = labels.get((q["query_id"], answer))
        if label in ("E", "S") and answer not in q["oracle"]:
            same_brand += 1
            continue
        rows[label if label in ("E", "S", "C", "I") else "unlabelled"] += 1
    if rows["E"] + rows["S"] != successes:
        raise SystemExit(f"E + S = {rows['E'] + rows['S']} answers in the oracle, "
                         f"but the log scores {successes} successes")
    first = lines[0]
    return {"n": len(lines), "successes": successes, "rows": rows,
            "e_or_s_of_the_anchors_brand": same_brand,
            "e_share_of_successes": rows["E"] / successes if successes else None,
            "surface": first.get("surface"), "k": first.get("k"),
            "oracle_mode": first.get("oracle_mode"), "tenant": first.get("tenant"),
            "model": first.get("model"), "skill": first.get("skill")}


def block_labels(report: dict) -> str:
    logs = report["logs"]
    out = ["| answer | " + " | ".join(f"`{l['name']}`" for l in logs) + " |",
           "|---" * (len(logs) + 1) + "|"]
    for r in ROWS:
        out.append(f"| {WORDS[r]} | " + " | ".join(f"{l['rows'][r]:,}" for l in logs) + " |")
    out.append("| `E` or `S`, the anchor's own brand | "
               + " | ".join(f"{l['e_or_s_of_the_anchors_brand']:,}" for l in logs) + " |")
    out.append("| successes (`E` + `S`) | "
               + " | ".join(f"{l['successes']:,} of {l['n']:,}" for l in logs) + " |")
    out.append("| `E` among the successes | "
               + " | ".join(f"{l['e_share_of_successes']:.1%}"
                            if l["e_share_of_successes"] is not None else "—"
                            for l in logs) + " |")
    return "\n".join(out) + "\n\n" + CAPTION + "\n"


BLOCKS = {"labels": block_labels}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectories", type=Path, nargs="+", required=True)
    ap.add_argument("--build", type=Path, default=None)
    ap.add_argument("--split", required=True, choices=builds.SPLITS,
                    help="which split's question file and judgements; no default")
    ap.add_argument("--questions", type=Path, default=None)
    ap.add_argument("--block", choices=sorted(BLOCKS), required=True)
    ap.add_argument("--out", type=Path, default=None, help="write the report JSON here")
    args = ap.parse_args(argv)

    build = args.build or builds.latest()
    questions = eval_trajectory.load_questions(build, args.split, args.questions)
    labels = load_labels(build, args.split)
    logs = []
    for path in args.trajectories:
        lines = eval_trajectory.load_lines(path)
        if not lines:
            raise SystemExit(f"{path} has no lines")
        if any(x.get("split") not in (None, args.split) for x in lines):
            raise SystemExit(f"{path} was run on another split than {args.split}")
        data = path.read_bytes()
        logs.append({"name": path.stem, "file": path.name, "bytes": len(data),
                     "sha256": hashlib.sha256(data).hexdigest(),
                     **count(lines, questions, labels)})
    first = eval_trajectory.load_lines(args.trajectories[0])[0]
    report = {"build": builds.meta(build)["build_id"], "split": args.split,
              deployed.FIELD: first.get(deployed.FIELD, "not recorded"),
              "vespa": first.get("vespa"), "logs": logs, "host": hostinfo.collect()}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}", file=sys.stderr)
    print(BLOCKS[args.block](report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
