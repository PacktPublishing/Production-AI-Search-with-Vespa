"""What one document costs, worked out from the saved profiles.

The profiles under `expected/profiles/` give each phase's time for one query;
dividing by how many documents that phase scored gives a time per document.
Two divisions, for each of the two profiled queries (`running shoes` and the
validation query whose candidate count is the median):

    second phase per document
        = the `second phase` time in the `ltr_text` profile / 400
          (the second phase rescores the first phase's best 400)

    the model as the first phase, per document
        = (`first phase` time under `ltr_text_first`
           - `first phase` time under `first_stage`) / that query's totalCount
          (the first phase scores every candidate the request lets through)

It reads the printed profiles (`<query>-<profile>.txt`, what
`vespa inspect profile` wrote) and asks no running system:

    .venv/bin/python chapters/ch06/per_document.py

writes `expected/profiles/per-document.json` (`--out` to write elsewhere) and
prints the same JSON. Each figure rests on one profiled reading of one query,
and profiling itself adds time (compare the `.timing.json` files): read them
for the order of magnitude, not to the last digit.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CHAPTER = Path(__file__).resolve().parent
PROFILES = CHAPTER / "expected" / "profiles"
QUERIES = ("running-shoes", "q39287")
RERANK_COUNT = 400


def phase(profiles: Path, name: str, label: str) -> float:
    """A phase's time in ms, from the table `vespa inspect profile` prints."""
    m = re.search(rf"│ {label}\s+│\s+([\d.]+) ms", (profiles / name).read_text())
    return float(m.group(1))


def total(profiles: Path, name: str) -> int:
    """The query's totalCount, from the profile's `returning N hits from total M`."""
    m = re.search(r"returning (\d+) hits from total (\d+)", (profiles / name).read_text())
    return int(m.group(2))


def per_document(profiles: Path = PROFILES) -> dict:
    out = {"note": "single profiled readings; one query each; times in ms as `vespa inspect profile` prints them"}
    for q in QUERIES:
        tc = total(profiles, f"{q}-ltr_text.txt")
        # The three profiles of one query must have scored the same candidates,
        # or the subtraction below compares two different first phases.
        assert tc == total(profiles, f"{q}-ltr_text_first.txt") == total(profiles, f"{q}-first_stage.txt")
        sp = phase(profiles, f"{q}-ltr_text.txt", "second phase")
        fp_first = phase(profiles, f"{q}-ltr_text_first.txt", "first phase")
        fp_base = phase(profiles, f"{q}-first_stage.txt", "first phase")
        out[q] = {
            "total_count": tc, "rerank_count": RERANK_COUNT,
            "second_phase_ms": sp, "second_phase_ms_per_document": sp / RERANK_COUNT,
            "first_phase_ms_ltr_text_first": fp_first, "first_phase_ms_first_stage": fp_base,
            "model_in_first_phase_ms_extra": fp_first - fp_base,
            "model_in_first_phase_ms_per_document": (fp_first - fp_base) / tc,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PROFILES / "per-document.json",
                    help="where to write the JSON (default expected/profiles/per-document.json)")
    args = ap.parse_args()
    out = per_document()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
