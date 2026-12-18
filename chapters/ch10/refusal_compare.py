"""Refused statements beside success, and the questions a change lost.

Two readings of the model's logs, offline (no model, no engine):

    --block refusals   per log: the questions on which the engine refused at
                       least one statement (`malformed`) and those on which it
                       refused none, and how many of each succeeded
    --block flips      per pair of logs (a run and the same questions under a
                       change: the first hop's facts supplied, a seller
                       boundary): the questions the change lost and won, and
                       of the lost, how many had a refused statement under the
                       change and how many ended without one product id

The two counts on the lost questions overlap: a question can be refused and
then end without a product id. Both blocks are readings of one run per log;
they show that refusals and lost questions come together, not that one causes
the other. A `--pair` log not given with `--log` is a row of the refusals
block too.

Usage (from the repository root):

    .venv/bin/python chapters/ch10/refusal_compare.py \\
        --pair chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3.jsonl \\
               chapters/ch10/expected/trajectories/llm-query-vespa-alternative-k3-oracle.jsonl \\
        --out /tmp/refusal-compare.json --block refusals
    .venv/bin/python chapters/ch10/refusal_compare.py \\
        --from /tmp/refusal-compare.json --block flips
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared" / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import deployed          # noqa: E402
import hostinfo          # noqa: E402

import eval_trajectory   # noqa: E402

PRODUCT_ID = re.compile(r"[A-Z0-9]{10}")
AGREE = ("planner", "shape", "k", "model", "split")
# The descriptions the chapter's runs were shown, by the SHA-256 their logs record.
DESCRIPTIONS = {}
for _name, _label in (("skill-vespa.md", "the engine's page"),
                      ("skill-vespa-plain.md", "the page without its explanation lines"),
                      ("skill-vespa-exclusion.md", "the page with the exclusion sentence")):
    _p = Path(__file__).resolve().parent / "expected" / _name
    if _p.exists():
        DESCRIPTIONS[hashlib.sha256(_p.read_bytes()).hexdigest()] = _label
def refused(x: dict) -> bool:
    return any(s.get("status") == "malformed" for s in x.get("steps") or [])


def no_product_id(x: dict) -> bool:
    return not PRODUCT_ID.fullmatch(str(x.get("answer") or ""))


def _skill(x: dict) -> str | None:
    s = x.get("skill") or None
    return s["sha256"] if s else None


def describe(x: dict) -> str:
    """A short name for what a run was given, from its first line."""
    sk = x.get("skill") or None
    parts = [f"{x['shape']}, k = {x['k']}",
             "no description" if not sk or not sk.get("chars") else DESCRIPTIONS.get(sk["sha256"], f"a description of {sk['chars']:,} characters")]
    if x.get("oracle_kind"):
        parts.append(f"{x['oracle_kind']} supplied")
    if x.get("tenant_rule"):
        parts.append({"pair": "two-seller boundary", "anchor": "one-seller boundary"}.get(
            x["tenant_rule"], f"seller boundary ({x['tenant_rule']})"))
    return ", ".join(parts)


def refusal_row(name: str, lines: list[dict]) -> dict:
    if not lines:
        raise SystemExit(f"{name} holds no lines")
    if lines[0].get("planner") != "llm":
        raise SystemExit(f"{name} is not a model run (planner {lines[0].get('planner')!r})")
    bad = [x for x in lines if refused(x)]
    good = [x for x in lines if not refused(x)]
    return {"log": name, "run": describe(lines[0]), "n": len(lines),
            "with_refusal": {"n": len(bad), "success": sum(1 for x in bad if x.get("success"))},
            "without": {"n": len(good), "success": sum(1 for x in good if x.get("success"))}}


def flip_row(base_name: str, base: list[dict], other_name: str, other: list[dict]) -> dict:
    differ = [f for f in AGREE if base[0].get(f) != other[0].get(f)]
    if differ:
        raise SystemExit("the two runs differ in more than the change: " + ", ".join(
            f"{f} {base[0].get(f)!r} / {other[0].get(f)!r}" for f in differ))
    if _skill(base[0]) != _skill(other[0]):
        raise SystemExit("the two runs were shown different descriptions")
    a = {x["question_id"]: x for x in base}
    b = {x["question_id"]: x for x in other}
    if set(a) != set(b):
        raise SystemExit("the two runs do not cover the same questions")
    lost = [q for q in a if a[q].get("success") and not b[q].get("success")]
    won = [q for q in a if not a[q].get("success") and b[q].get("success")]
    return {"base": base_name, "other": other_name, "run": describe(base[0]),
            "change": describe(other[0]), "n": len(a),
            "lost": len(lost), "won": len(won),
            "lost_with_refusal": sum(1 for q in lost if refused(b[q])),
            "lost_no_product_id": sum(1 for q in lost if no_product_id(b[q]))}


def _pct(k: int, n: int) -> str:
    return f"{k:,} / {n:,} = {k / n:.1%}" if n else "—"


def block_refusals(report: dict) -> str:
    rows = ["| run | questions with a refused statement: succeeded | questions with none: succeeded |",
            "|---|---|---|"]
    for r in report["refusals"]:
        w, o = r["with_refusal"], r["without"]
        rows.append(f"| {r['run']} | {_pct(w['success'], w['n'])} | {_pct(o['success'], o['n'])} |")
    return "\n".join(rows) + (
        "\n\nOne model run per row. A refused statement is one the engine answered `malformed`. "
        "The two groups of questions differ in more than the refusal, so the table shows that "
        "refusals and lower success come together, not that one causes the other.\n")


def block_flips(report: dict) -> str:
    rows = ["| change | lost | lost, with a refused statement | lost, no product id answered | won |",
            "|---|---|---|---|---|"]
    for r in report["flips"]:
        rows.append(f"| {r['change']} | {r['lost']:,} | {r['lost_with_refusal']:,} | "
                    f"{r['lost_no_product_id']:,} | {r['won']:,} |")
    return "\n".join(rows) + (
        "\n\nn = {n} questions per pair, one model run each side. Lost: right without the change, "
        "wrong with it; won: the other way. Of the lost, with the change: those on which the "
        "engine refused at least one statement, and those whose answer is not one product id; "
        "the two overlap. Refusals and lost questions come together; the table does not show "
        "that one causes the other.\n").format(
            n=report["flips"][0]["n"] if report["flips"] else 0)


def _rows(logs, pairs):
    """The --log logs, then each --pair log not already among them, in order."""
    seen, out = set(), []
    for n, lines in list(logs) + [x for pair in pairs for x in pair]:
        if n not in seen:
            seen.add(n)
            out.append((n, lines))
    return out


BLOCKS = {"refusals": block_refusals, "flips": block_flips}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, action="append", default=[],
                    help="a model run's log, for the refusals block (repeatable)")
    ap.add_argument("--pair", nargs=2, type=Path, action="append", default=[],
                    metavar=("BASE", "CHANGED"),
                    help="a run and the same questions under a change, for the flips block "
                         "(each log is a refusals row too; repeatable)")
    ap.add_argument("--from", dest="from_", type=Path, default=None,
                    help="print a block from a report this tool wrote")
    ap.add_argument("--block", choices=sorted(BLOCKS), default=None)
    ap.add_argument("--out", type=Path, default=None, help="write the report JSON here")
    args = ap.parse_args(argv)

    if args.from_:
        if args.log or args.pair or args.out:
            raise SystemExit("--from takes only --block")
        report = json.loads(args.from_.read_text())
    else:
        if not args.log and not args.pair:
            raise SystemExit("give --log (one or more) and/or --pair BASE CHANGED")
        logs = [(p.name, eval_trajectory.load_lines(p)) for p in args.log]
        pairs = [((a.name, eval_trajectory.load_lines(a)), (b.name, eval_trajectory.load_lines(b)))
                 for a, b in args.pair]
        first = (logs[0][1] if logs else pairs[0][0][1])[0]
        report = {"build": first.get("build"),
                  deployed.FIELD: first.get(deployed.FIELD, "not recorded"),
                  "vespa": first.get("vespa"), "model": first.get("model"),
                  "split": first.get("split"),
                  "refusals": [refusal_row(n, lines) for n, lines in _rows(logs, pairs)],
                  "flips": [flip_row(an, a, bn, b) for (an, a), (bn, b) in pairs],
                  "host": hostinfo.collect()}
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(f"wrote {args.out}", file=sys.stderr)
    if args.block:
        print(BLOCKS[args.block](report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
