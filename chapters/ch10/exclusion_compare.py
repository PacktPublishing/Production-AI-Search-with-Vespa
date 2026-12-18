"""What one more sentence in the schema changes in the statements a model writes.

The engine's description of the application says how to group by `brand`, but
not how to leave a value out. Every task of this chapter needs a product or a
brand other than the anchor's, so the model writes an exclusion; written as
`brand != "..."` the engine refuses it (`malformed`), and the task loses a
turn. The owner's remedy is one sentence more in `brand`'s `explanation:`
line. This tool sets runs on the description with that sentence beside the
same questions of the runs on the description as it ships, and counts, per
side:

    success                    tasks that succeeded
    statements                 `query` statements written
    refused                    statements the engine refused (`malformed`)
    refused with !=            of those, statements containing `!=`
    accepted exclusions        statements with `!(brand contains ...)` that
                               returned results (status `ok`)
    answers with no product id tasks whose answer is not one product id
                               (shape `alternative` only)
    brand recall               mean share of the oracle's brands named
                               (shape `brands` only)

A demonstration of what the sentence does to the statements, not a
measurement of success: the runs with the sentence cover a random sample of
the question set (`--sample`), one pass each, and a hundred questions in one
pass cannot tell a few points of success apart.

Two steps:

    --sample N --seed S --questions-out PATH
        draw N question ids from the split's question set,
        random.Random(S).sample(sorted ids, N), and write those questions'
        lines, in the set's own order, to PATH, for `agent_loop.py
        --questions PATH --limit N`.
    --pair SHIPPED.jsonl WITH.jsonl (one per shape or mode, repeated)
        the shipped-page run and the run with the sentence; the first is
        restricted to the questions of the second, and the two must agree on
        shape, k, oracle mode, planner and model.

Usage:
    python chapters/ch10/exclusion_compare.py --split test --sample 100 \\
        --seed 20261211 --questions-out builds/<build>/multihop_test_sample100.jsonl
    python chapters/ch10/exclusion_compare.py --split test \\
        --pair full-alternative.jsonl with-alternative.jsonl \\
        --pair full-brands.jsonl with-brands.jsonl --block compare --out exclusion-spot.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared" / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import builds            # noqa: E402
import deployed          # noqa: E402
import hostinfo          # noqa: E402

import eval_trajectory   # noqa: E402

AGREE = ("planner", "shape", "k", "oracle_mode", "oracle_kind", "model", "split")
EXCLUSION = re.compile(r"!\s*\(\s*brand\s+contains")
PRODUCT_ID = re.compile(r"[A-Z0-9]{10}")
SIDES = ("shipped", "with")
LABELS = {"shipped": "the page as it ships", "with": "with the sentence"}


def draw(question_ids: list[str], n: int, seed: int) -> list[str]:
    """The sample: random.Random(seed).sample over the ids sorted as text."""
    if n > len(question_ids):
        raise SystemExit(f"--sample {n} is more than the {len(question_ids)} questions")
    return random.Random(seed).sample(sorted(question_ids), n)


def _yql(step: dict) -> str:
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    return str(args.get("yql") or "")


def stats(lines: list[dict]) -> dict:
    steps = [s for x in lines for s in x.get("steps") or []]
    statements = [s for s in steps if s.get("tool") == "query"]
    refused = [s for s in statements if s.get("status") == "malformed"]
    shape = lines[0]["shape"] if lines else None
    out = {
        "n": len(lines),
        "success": sum(1 for x in lines if x.get("success")),
        "statements": len(statements),
        "refused": len(refused),
        "refused_not_equal": sum(1 for s in refused if "!=" in _yql(s)),
        "accepted_exclusions": sum(1 for s in statements if s.get("status") == "ok"
                                   and EXCLUSION.search(_yql(s))),
    }
    if shape == "alternative":
        out["no_product_id"] = sum(1 for x in lines
                                   if not PRODUCT_ID.fullmatch(str(x.get("answer") or "")))
    if shape == "brands":
        out["brand_recall"] = round(sum(x.get("brand_recall") or 0 for x in lines)
                                    / len(lines), 3) if lines else None
    return out


def _skill(lines: list[dict]) -> dict | None:
    s = (lines[0].get("skill") if lines else None) or None
    return {"chars": s["chars"], "sha256": s["sha256"]} if s else None


def compare_pair(shipped: list[dict], with_line: list[dict]) -> dict:
    ids = {x["question_id"] for x in with_line}
    if len(ids) != len(with_line):
        raise SystemExit("the run with the sentence holds a question twice")
    a = [x for x in shipped if x["question_id"] in ids]
    missing = ids - {x["question_id"] for x in a}
    if missing:
        raise SystemExit(f"{len(missing)} questions of the run with the sentence are not "
                         f"in the shipped-page run, e.g. {sorted(missing)[:3]}")
    differ = [f for f in AGREE if shipped[0].get(f) != with_line[0].get(f)]
    if differ:
        raise SystemExit("the two runs differ in more than the description: " + ", ".join(
            f"{f} {shipped[0].get(f)!r} / {with_line[0].get(f)!r}" for f in differ))
    sa, sb = _skill(shipped), _skill(with_line)
    if sa and sb and sa["sha256"] == sb["sha256"]:
        raise SystemExit("the two runs were shown the same description")
    first = with_line[0]
    mode = first["shape"] + (f", {first['oracle_kind']} supplied" if first.get("oracle_kind")
                             else "")
    return {"mode": mode, "shape": first["shape"], "k": first["k"],
            "oracle_kind": first.get("oracle_kind"),
            "question_ids": sorted(ids, key=lambda q: (0, int(q)) if q.isdigit() else (1, q)),
            "skill": {"shipped": sa, "with": sb},
            "shipped": stats(a), "with": stats(with_line)}


COLUMNS = (("success", "success"), ("statements", "statements"), ("refused", "refused"),
           ("refused_not_equal", "refused, with `!=`"),
           ("accepted_exclusions", "accepted `!(brand contains …)`"),
           ("no_product_id", "answers with no product id"), ("brand_recall", "brand recall"))

CAPTION = ("Questions: {n} drawn at random from the {total} of the split (seed {seed}), the same "
           "for every row. One model run each side; the side on the page as it ships is the "
           "same questions read from the full runs. Refused: statements the engine refused "
           "(`malformed`); with `!=`: those containing `!=`. Accepted `!(brand contains …)`: "
           "statements with that exclusion that returned results. A demonstration of what the sentence "
           "changes in the statements, not a measurement of success: {n} questions and one "
           "pass cannot tell a few points apart.")


def block(report: dict) -> str:
    rows = ["| mode | description | " + " | ".join(h for _, h in COLUMNS) + " |",
            "|---|---|" + "---|" * len(COLUMNS)]
    for pair in report["pairs"]:
        for side in SIDES:
            s = pair[side]
            cells = [f"{s[key]:,}" if isinstance(s.get(key), int) else
                     (f"{s[key]:.3f}" if isinstance(s.get(key), float) else "—")
                     for key, _ in COLUMNS]
            rows.append(f"| {pair['mode']} | {LABELS[side]} | " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n\n" + CAPTION.format(
        n=report["sample"]["n"], total=report["sample"]["of"],
        seed=report["sample"]["seed"]) + "\n"


BLOCKS = {"compare": block}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, default=None)
    ap.add_argument("--split", required=True, choices=builds.SPLITS,
                    help="which split's question set; no default")
    ap.add_argument("--sample", type=int, default=None,
                    help="draw this many question ids (with --seed and --questions-out)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--questions-out", type=Path, default=None,
                    help="where --sample writes the sampled questions' lines")
    ap.add_argument("--pair", nargs=2, type=Path, action="append", default=[],
                    metavar=("SHIPPED", "WITH"),
                    help="the run on the page as it ships and the run with the sentence")
    ap.add_argument("--block", choices=sorted(BLOCKS), default=None)
    ap.add_argument("--out", type=Path, default=None, help="write the comparison JSON here")
    args = ap.parse_args(argv)

    build = args.build or builds.latest()
    question_file = build / f"multihop_{args.split}.jsonl"
    if not question_file.exists():
        raise SystemExit(f"{question_file} does not exist; make it with build_multihop_set.py")
    lines = [x for x in question_file.read_text().splitlines() if x.strip()]
    all_ids = [json.loads(x)["question_id"] for x in lines]

    if args.sample is not None:
        if args.seed is None or args.questions_out is None or args.pair:
            raise SystemExit("--sample takes --seed and --questions-out, and no --pair")
        ids = set(draw(all_ids, args.sample, args.seed))
        args.questions_out.parent.mkdir(parents=True, exist_ok=True)
        args.questions_out.write_text("".join(x + "\n" for x in lines
                                              if json.loads(x)["question_id"] in ids))
        print(f"wrote {args.questions_out}: {len(ids)} questions", file=sys.stderr)
        return 0

    if not args.pair or args.seed is None:
        raise SystemExit("give --pair SHIPPED WITH (one or more) and the --seed the sample "
                         "was drawn with")
    pairs = [compare_pair(eval_trajectory.load_lines(a), eval_trajectory.load_lines(b))
             for a, b in args.pair]
    sample = pairs[0]["question_ids"]
    if any(p["question_ids"] != sample for p in pairs):
        raise SystemExit("the runs with the sentence do not cover the same questions")
    if sorted(draw(all_ids, len(sample), args.seed)) != sorted(sample):
        raise SystemExit(f"the questions are not the sample --seed {args.seed} draws")
    first = eval_trajectory.load_lines(args.pair[0][1])[0]
    report = {"build": builds.meta(build)["build_id"], "split": args.split,
              deployed.FIELD: first.get(deployed.FIELD, "not recorded"),
              "vespa": first.get("vespa"), "model": first.get("model"),
              "sample": {"n": len(sample), "of": len(all_ids), "seed": args.seed},
              "logs": [{"shipped": a.name, "with": b.name} for a, b in args.pair],
              "pairs": pairs, "host": hostinfo.collect()}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}", file=sys.stderr)
    if args.block:
        print(BLOCKS[args.block](report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
