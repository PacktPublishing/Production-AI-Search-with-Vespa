"""Train a LightGBM lambdarank model over chapter 6's feature log. Not a
measurement: every number this
tool prints is offline, against the ESCI judgements, a training-side
choice - the chapter's own quality numbers all
come from the engine, later, over this model's served score.

Two models, from the same CSVs, differing only in which columns they read
(`ltr_data.feature_columns`):

    second   every logged feature except `cross_logit` - what a second
             phase can compute for every candidate at depth (the
             placement rule). On this chapter's 54-column log, which has
             no `cross_logit`, that is all fifty text features.
    global   the same set plus `cross_logit` - the extra signal only the
             global phase can afford, because the cross-encoder had to run
             to produce it (a log that has the column; this chapter's does
             not)

Shape (`num_leaves` x `num_boost_round`) is chosen on the **validation** CSV
by LightGBM's own `ndcg@10` (`--grid`, 3/7/15/31 x 100/200/300/800), or
fixed explicitly (`--leaves` / `--rounds`) for the fixed-shape rows the
engine serves. Train decides the model; validation decides the
shape; test is untouched here (never tune on test).

    .venv/bin/python chapters/ch06/train_ltr.py --split train --model second \\
        --leaves 3 --rounds 100 \\
        --out chapters/ch06/expected/train-text.json \\
        --model-out chapters/ch06/app/models/ltr_text.json

    .venv/bin/python chapters/ch06/train_ltr.py --split train --model second \\
        --grid --out chapters/ch06/expected/train-text-grid.json \\
        --model-out chapters/ch06/app/models/ltr_text_grid.json

`num_leaves` alone does not limit how deep a tree grows: LightGBM grows a
tree leaf-wise, splitting whichever leaf gains most, so a 31-leaf tree can
be far deeper than five splits. Four options train the other way, and are
added to LightGBM's parameters only when given (without them the
parameters, the model and every block are what they were):

    --max-depth N          max_depth: no path from the root longer than N splits
    --learning-rate X      learning_rate (LightGBM's default is 0.1)
    --min-data-in-leaf N   min_data_in_leaf (LightGBM's default is 20)
    --early-stopping N     stop once validation ndcg@10 has not improved for
                           N rounds; --rounds is then a ceiling and the model
                           is the best round's. That round is chosen on
                           validation, so the model's validation figures are
                           optimistic, and the report says so.

`--depth-grid` trains one model per depth in `ltr_data.GRID_DEPTHS` (4-8,
`num_leaves` 2**depth - 1) and per leaf floor in
`ltr_data.DEPTH_GRID_MIN_DATA_IN_LEAF`, at learning rate 0.05 with early
stopping, plus two reference rows at today's parameters - 3 x 100 (the
served shape) and 31 x 100 (the shallow grid's widest leaves, no depth
limit). Each row carries its deepest tree and its per-query ndcg@10
difference against 3 x 100 with a 95% bootstrap bracket. It writes the
report only, no model file:

    .venv/bin/python chapters/ch06/train_ltr.py --split train --model second \\
        --depth-grid --out chapters/ch06/expected/train-text-depth-grid.json

`--columns-from REPORT` trains on exactly the `columns` an earlier training
report lists, in its order, instead of every column the CSV header has -
for a feature log that carries more columns than the model being retrained
read (a later chapter may re-log the same pairs with extra features).
Refused, with the missing names, if the CSV lacks any of them. Without it,
a run whose `--out` or `--model-out` lies in a chapter prints a WARNING on
stderr when the CSV's feature columns are not the ones that chapter's
`features` profile logs (another chapter's log at the shared path), and
trains anyway.

**The model file Vespa reads and a converter to another format reads are
two different files, deliberately.** `--model-out` writes
LightGBM's `dump_model()` JSON - the one format `lightgbm(...)` in a rank
profile understands, with `feature_names` exactly the logged column names
`lightgbm()` maps to rank features by name. Loading that same JSON back into
a `lightgbm.Booster` to convert it to ONNX does not work: verified here,
`lgb.Booster(model_file=<dump_model json>)` raises `LightGBMError("Unknown
model format or submodel type in model file ...")` - `dump_model()`'s JSON is
a *description* of the trees, not LightGBM's own serialisation of them.
`--native-out` (optional; passed wherever a reloadable file is needed, such
as a shape to convert to ONNX) saves the same booster with `save_model()`,
LightGBM's own text format, which reloads exactly - an ONNX converter's
`--model` reads this file, not the JSON. Both are the same trees; only the
JSON is served, only the native file is convertible, and both come from the
one `Booster` this process trains, never retrained.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import textwrap
from pathlib import Path

import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared" / "tools"))

import builds                        # noqa: E402
import deployed                      # noqa: E402
import gains                         # noqa: E402
import hostinfo                      # noqa: E402
import ltr_data                      # noqa: E402
import metrics                       # noqa: E402

LAMBDARANK_TRUNCATION_LEVEL = 10
EVAL_AT = 10


def file_info(path: Path) -> dict:
    """path, sha256 and size of a file a report depends on, so the report
    says which feature log the model was trained from. The path is written
    relative to the repository root when the file lies under it, so a report
    carries no machine-specific prefix."""
    digest, size = _sha256(path)
    root = Path(__file__).resolve().parents[2]
    try:
        shown = str(Path(path).resolve().relative_to(root))
    except ValueError:
        shown = str(path)
    return {"path": shown, "sha256": digest, "bytes": size}


def _sha256(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def _base_params(seed: int) -> dict:
    return {
        "objective": "lambdarank",
        "lambdarank_truncation_level": LAMBDARANK_TRUNCATION_LEVEL,
        "eval_at": [EVAL_AT],
        "metric": "ndcg",
        "label_gain": gains.label_gain("kdd"),
        "seed": seed,
        "deterministic": True,
        "verbose": -1,
    }


def _params(seed: int, leaves: int, *, max_depth: int | None = None,
            learning_rate: float | None = None,
            min_data_in_leaf: int | None = None) -> dict:
    """LightGBM's parameters for one run. The three options are added under
    LightGBM's own names only when given, so a run without them sends
    exactly the parameters it always has."""
    params = {**_base_params(seed), "num_leaves": leaves}
    if max_depth is not None:
        params["max_depth"] = max_depth
    if learning_rate is not None:
        params["learning_rate"] = learning_rate
    if min_data_in_leaf is not None:
        params["min_data_in_leaf"] = min_data_in_leaf
    return params


def rounds_used(bst: lgb.Booster, rounds: int) -> int:
    """The rounds in the model: the best round under early stopping
    (LightGBM sets `best_iteration` only then), otherwise every round."""
    return bst.best_iteration or rounds


def _train_one(train: ltr_data.Split, validation: ltr_data.Split, *,
               leaves: int, rounds: int, seed: int,
               max_depth: int | None = None,
               learning_rate: float | None = None,
               min_data_in_leaf: int | None = None,
               early_stopping: int | None = None) -> tuple[lgb.Booster, float]:
    """One LightGBM run; returns the booster and validation's own `ndcg@10`
    at the round the model keeps - the final round, or under early stopping
    the best one - LightGBM's own metric, not `shared/tools/metrics.py`
    (module docstring: this is the training-side number)."""
    train_set = lgb.Dataset(train.X, label=train.y, group=train.groups,
                            feature_name=train.feature_names)
    val_set = lgb.Dataset(validation.X, label=validation.y,
                          group=validation.groups,
                          feature_name=validation.feature_names,
                          reference=train_set)
    params = _params(seed, leaves, max_depth=max_depth,
                     learning_rate=learning_rate,
                     min_data_in_leaf=min_data_in_leaf)
    evals_result: dict = {}
    callbacks = [lgb.record_evaluation(evals_result)]
    if early_stopping is not None:
        callbacks.append(lgb.early_stopping(early_stopping, verbose=False))
    bst = lgb.train(params, train_set, num_boost_round=rounds,
                    valid_sets=[val_set], valid_names=["validation"],
                    callbacks=callbacks)
    curve = evals_result["validation"][f"ndcg@{EVAL_AT}"]
    ndcg10 = curve[bst.best_iteration - 1] if bst.best_iteration else curve[-1]
    return bst, ndcg10


def dump(bst: lgb.Booster) -> dict:
    """`dump_model()` of the rounds the model keeps (`rounds_used`). Without
    early stopping that is LightGBM's own default call, unchanged."""
    if bst.best_iteration:
        return bst.dump_model(num_iteration=bst.best_iteration)
    return bst.dump_model()


def tree_depth(node: dict) -> int:
    """Splits on the longest root-to-leaf path of one `dump_model()` tree:
    a leaf alone is 0, a three-leaf tree is at most 2."""
    if "leaf_value" in node:
        return 0
    return 1 + max(tree_depth(node["left_child"]), tree_depth(node["right_child"]))


def max_tree_depth(dumped: dict) -> int:
    """The deepest tree in a `dump_model()` dict."""
    return max((tree_depth(t["tree_structure"]) for t in dumped["tree_info"]),
               default=0)


def per_query_ndcg10(predictions, split: ltr_data.Split,
                     label_gain: list[float]) -> dict[str, float]:
    """Per-query ndcg@10 of a model's scores over one split's judged pairs,
    by `shared/tools/metrics.py`'s definition: each query's pairs ordered by
    score (ties in file order), gains from `label_gain` indexed by the
    ordinal label; a query with nothing relevant is left out, as
    `metrics.evaluate` leaves it out. Keyed by query id, the shape
    `metrics.bootstrap_delta` takes."""
    out: dict[str, float] = {}
    start = 0
    for size in split.groups:
        qid = split.query_ids[start]
        rows = range(start, start + size)
        judged = {str(i): label_gain[int(split.y[i])] for i in rows}
        ranked = sorted(rows, key=lambda i: -float(predictions[i]))
        value = metrics.ndcg_at_k([str(i) for i in ranked], judged, EVAL_AT)
        if value == value:            # NaN: nothing relevant judged
            out[qid] = value
        start += size
    return out


def run_grid(train: ltr_data.Split, validation: ltr_data.Split, seed: int,
            out: list[str] | None = None) -> tuple[lgb.Booster, float, int, int, list[dict]]:
    """The shape grid, trained once per cell; picks the cell with the highest
    validation `ndcg@10`, first cell wins a tie (ascending leaves, then
    ascending rounds - a deterministic order, not "whichever finished last").
    """
    rows: list[dict] = []
    best: dict | None = None
    for leaves in ltr_data.GRID_LEAVES:
        for rounds in ltr_data.GRID_ROUNDS:
            print(f"  grid: leaves={leaves} rounds={rounds} ...", file=sys.stderr)
            bst, ndcg10 = _train_one(train, validation, leaves=leaves,
                                     rounds=rounds, seed=seed)
            rows.append({"leaves": leaves, "rounds": rounds,
                        "validation_ndcg10_offline": round(ndcg10, 4)})
            if best is None or ndcg10 > best["ndcg10"]:
                best = {"leaves": leaves, "rounds": rounds, "ndcg10": ndcg10,
                        "booster": bst}
    assert best is not None
    return best["booster"], best["ndcg10"], best["leaves"], best["rounds"], rows


# The two reference rows of the depth grid, trained with the parameters every
# fixed-shape and shallow-grid model has: the served shape, and the shallow
# grid's widest leaves with no depth limit.
DEPTH_GRID_REFERENCES = ((3, 100), (31, 100))
DEPTH_GRID_NOTE = (
    "The stopping point and the bracket both use the validation split, so "
    "the early-stopped rows are read optimistically against the two "
    "reference rows, which train a fixed number of rounds.")


def depth_grid_configs() -> list[dict]:
    """Every row `--depth-grid` trains, references first, in table order."""
    configs = [{"max_depth": None, "leaves": leaves, "min_data_in_leaf": None,
                "learning_rate": None, "early_stopping": None, "rounds": rounds}
               for leaves, rounds in DEPTH_GRID_REFERENCES]
    for depth in ltr_data.GRID_DEPTHS:
        for floor in ltr_data.DEPTH_GRID_MIN_DATA_IN_LEAF:
            configs.append({"max_depth": depth,
                            "leaves": ltr_data.leaves_for_depth(depth),
                            "min_data_in_leaf": floor,
                            "learning_rate": ltr_data.DEPTH_GRID_LEARNING_RATE,
                            "early_stopping": ltr_data.DEPTH_GRID_EARLY_STOPPING,
                            "rounds": ltr_data.DEPTH_GRID_MAX_ROUNDS})
    return configs


def run_depth_grid(train: ltr_data.Split, validation: ltr_data.Split, seed: int,
                   label_gain: list[float]) -> list[dict]:
    """Train every `depth_grid_configs()` row; each row's per-query ndcg@10
    difference against the first (3 x 100) with `metrics.bootstrap_delta`
    (2,000 resamples, seed 42)."""
    rows: list[dict] = []
    base: dict[str, float] | None = None
    for cfg in depth_grid_configs():
        print(f"  depth grid: max_depth={cfg['max_depth']} leaves={cfg['leaves']} "
              f"min_data_in_leaf={cfg['min_data_in_leaf']} ...", file=sys.stderr)
        bst, ndcg10 = _train_one(
            train, validation, leaves=cfg["leaves"], rounds=cfg["rounds"],
            seed=seed, max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            min_data_in_leaf=cfg["min_data_in_leaf"],
            early_stopping=cfg["early_stopping"])
        used = rounds_used(bst, cfg["rounds"])
        per_query = per_query_ndcg10(
            bst.predict(validation.X, num_iteration=used), validation, label_gain)
        if base is None:
            base = per_query
            versus = None
        else:
            versus = metrics.bootstrap_delta(base, per_query)
        rows.append({**cfg, "rounds_used": used,
                     "max_tree_depth": max_tree_depth(dump(bst)),
                     "validation_ndcg10_offline": round(ndcg10, 4),
                     "vs_3x100": versus})
    return rows


def depth_grid_block(rows: list[dict]) -> str:
    """The depth grid as the book's markdown table. LightGBM's validation
    ndcg@10 at four decimals, as the shallow grid block prints it; the
    difference against 3 x 100 as `metrics.fmt_delta` writes it."""
    def shown(value) -> str:
        return "default" if value is None else str(value)
    lines = ["| depth limit | leaves | min_data_in_leaf | learning rate | "
             "rounds used | deepest tree | validation ndcg@10 (offline) | "
             "per-query ndcg@10 vs 3 x 100 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        depth = "none" if r["max_depth"] is None else str(r["max_depth"])
        versus = ("(reference)" if r["vs_3x100"] is None
                  else metrics.fmt_delta(r["vs_3x100"]))
        lines.append(f"| {depth} | {r['leaves']} | {shown(r['min_data_in_leaf'])} | "
                     f"{shown(r['learning_rate'])} | {r['rounds_used']} | "
                     f"{r['max_tree_depth']} | "
                     f"{r['validation_ndcg10_offline']:.4f} | {versus} |")
    return "\n".join(lines) + "\n\n" + textwrap.fill(DEPTH_GRID_NOTE, 79, break_on_hyphens=False) + "\n"


def importance_block(feature_names: list[str], gains_: list[float]) -> str:
    """The book's markdown table: feature, gain, in descending gain order -
    every column the model actually used prints, none invented."""
    pairs = sorted(zip(feature_names, gains_), key=lambda p: p[1], reverse=True)
    lines = ["| feature | gain |", "|---|---|"]
    for name, g in pairs:
        lines.append(f"| `{name}` | {g:.1f} |")
    return "\n".join(lines) + "\n"


def grid_block(rows: list[dict], chosen_leaves: int, chosen_rounds: int) -> str:
    lines = ["| leaves | rounds | validation ndcg@10 (offline) | chosen |",
            "|---|---|---|---|"]
    for row in rows:
        chosen = "*" if (row["leaves"] == chosen_leaves
                         and row["rounds"] == chosen_rounds) else ""
        lines.append(f"| {row['leaves']} | {row['rounds']} | "
                     f"{row['validation_ndcg10_offline']:.4f} | {chosen} |")
    return "\n".join(lines) + "\n"


def logging_profile(*paths) -> Path | None:
    """The `features` profile of the chapter a run writes into: the first of
    `paths` under `chapters/<chapter>/` names the chapter, and its
    `app/schemas/product/features.profile` is the profile whose log that
    chapter trains on. None when no path names a chapter that has one."""
    root = Path(__file__).resolve().parents[1]
    for path in paths:
        if path is None:
            continue
        parts = Path(path).resolve().parts
        for i, part in enumerate(parts[:-1]):
            if part == "chapters":
                profile = root / parts[i + 1] / "app" / "schemas" / "product" / "features.profile"
                if profile.is_file():
                    return profile
    return None


def column_warning(header: list[str], profile: Path) -> str | None:
    """A warning, not a refusal, when the CSV's feature columns are not the
    ones `profile`'s `match-features` logs: the log at the shared path was
    written by another chapter's profile (chapter 6's three `features_log.py`
    commands write it again). None when they agree."""
    from features_log import _features_from_profile
    logged = [c for c in header if c not in ltr_data.ID_COLUMNS]
    expected = list(_features_from_profile(profile))
    if logged == expected:
        return None
    extra = [c for c in logged if c not in expected]
    missing = [c for c in expected if c not in logged]
    detail = (f"extra {extra}" if extra else "") + ("; " if extra and missing else "") + \
             (f"missing {missing}" if missing else "") or "same names, another order"
    return (f"WARNING: the feature log has {len(logged)} feature columns, "
            f"{profile.relative_to(profile.parents[5])}'s match-features lists "
            f"{len(expected)} ({detail}) - it was written by another profile; "
            f"training on it anyway (see the chapter's *What goes wrong*)")


def _load(args, ap):
    """The build, its two feature CSVs, the columns this model trains on and
    the two splits loaded over them - every training mode's common start."""
    build = args.build or builds.latest()
    build_id = builds.meta(build)["build_id"]
    train_csv = build / "features" / "features-train.csv"
    validation_csv = build / "features" / "features-validation.csv"

    with train_csv.open(newline="") as fh:
        header = next(csv.reader(fh))
    available = ltr_data.feature_columns(header, args.model)
    if args.columns_from is not None:
        feature_names = list(json.loads(args.columns_from.read_text())["columns"])
        missing = [c for c in feature_names if c not in available]
        if missing:
            ap.error(f"{args.columns_from} lists columns {train_csv} does not "
                     f"offer to --model {args.model}: {missing}")
        print(f"{build_id}: model={args.model}, {len(feature_names)} feature "
              f"columns from {args.columns_from} (the CSV has "
              f"{len(available)})", file=sys.stderr)
    else:
        feature_names = available
        profile = logging_profile(getattr(args, "out", None), getattr(args, "model_out", None))
        warning = column_warning(header, profile) if profile is not None else None
        if warning:
            print(warning, file=sys.stderr)
        print(f"{build_id}: model={args.model}, {len(feature_names)} feature "
             f"columns (cross_logit {'included' if args.model == 'global' else 'excluded'})",
             file=sys.stderr)

    train = ltr_data.load_split(train_csv, feature_names)
    validation = ltr_data.load_split(validation_csv, feature_names)
    print(f"train: {train.queries:,} queries, {train.rows:,} rows  "
         f"validation: {validation.queries:,} queries, {validation.rows:,} rows",
         file=sys.stderr)
    return build, build_id, train_csv, validation_csv, feature_names, train, validation


EARLY_STOPPING_NOTE = (
    "Early stopping chose the round on the validation split, so this model's "
    "validation figures are optimistic.")


def _options_record(args, options: dict, rounds: int) -> dict:
    """The report keys for the four training options: only those given, so
    a report trained without them has the shape it always had (plus
    `max_tree_depth`, which every report carries)."""
    record: dict = {}
    for key in ("max_depth", "learning_rate", "min_data_in_leaf"):
        if options[key] is not None:
            record[key] = options[key]
    if options["early_stopping"] is not None:
        record["early_stopping"] = options["early_stopping"]
        record["rounds_ceiling"] = args.rounds
        record["best_iteration"] = rounds
        record["note"] = EARLY_STOPPING_NOTE
    if args.columns_from is not None:
        record["columns_from"] = file_info(args.columns_from)
    return record


def _main_depth_grid(args, ap) -> int:
    """`--depth-grid`: train every row, write the report, print the block
    (or the one-line summary). No model file."""
    build, build_id, train_csv, validation_csv, feature_names, train, validation = \
        _load(args, ap)
    label_gain = gains.label_gain(builds.meta(build)["gain_mapping"])
    rows = run_depth_grid(train, validation, args.seed, label_gain)
    report = {
        "build": build_id,
        "split": args.split,
        "model": args.model,
        "columns": feature_names,
        "seed": args.seed,
        "depth_grid": rows,
        "depth_grid_constants": {
            "depths": list(ltr_data.GRID_DEPTHS),
            "min_data_in_leaf": list(ltr_data.DEPTH_GRID_MIN_DATA_IN_LEAF),
            "learning_rate": ltr_data.DEPTH_GRID_LEARNING_RATE,
            "early_stopping": ltr_data.DEPTH_GRID_EARLY_STOPPING,
            "max_rounds": ltr_data.DEPTH_GRID_MAX_ROUNDS,
            "references": [{"leaves": l, "rounds": r}
                           for l, r in DEPTH_GRID_REFERENCES],
        },
        "bootstrap": {"against": "3 x 100", "resamples": 2000, "seed": 42,
                      "confidence": 0.95,
                      "per_query_ndcg10": "metrics.ndcg_at_k over each "
                                          "validation query's judged pairs, "
                                          "gains " + builds.meta(build)["gain_mapping"]
                                          + "; queries with nothing relevant "
                                          "left out"},
        "note": DEPTH_GRID_NOTE,
        "offline_judged_only": True,
        **({"columns_from": file_info(args.columns_from)}
           if args.columns_from is not None else {}),
        "features_csv": {"train": file_info(train_csv),
                         "validation": file_info(validation_csv)},
        **deployed.stamp(),
        "host": hostinfo.collect(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}", file=sys.stderr)
    if args.block == "depth-grid":
        print(depth_grid_block(rows))
    else:
        print(f"{args.model}: depth grid, {len(rows)} rows -> {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("train",), default=None,
                    help="no default: the CSV this trains from. "
                         "Always 'train' - judgement-derived signals come "
                         "from the train split only - the flag is explicit "
                         "so a command never silently trains on anything "
                         "else. Required unless --from re-renders a block "
                         "from a report already on disk")
    ap.add_argument("--model", choices=ltr_data.MODELS, default=None,
                    help="required unless --from re-renders a block")
    ap.add_argument("--leaves", type=int, default=None,
                    help="fixed shape; mutually exclusive with --grid")
    ap.add_argument("--rounds", type=int, default=None,
                    help="fixed shape; mutually exclusive with --grid")
    ap.add_argument("--grid", action="store_true",
                    help="run the shape grid (3/7/15/31 leaves x 100/200/300/800 "
                         "rounds) and pick by validation ndcg@10")
    ap.add_argument("--max-depth", type=int, default=None,
                    help="LightGBM max_depth: no tree deeper than this many "
                         "splits; not sent unless given")
    ap.add_argument("--learning-rate", type=float, default=None,
                    help="LightGBM learning_rate; not sent unless given "
                         "(LightGBM's default 0.1 applies)")
    ap.add_argument("--min-data-in-leaf", type=int, default=None,
                    help="LightGBM min_data_in_leaf; not sent unless given "
                         "(LightGBM's default 20 applies)")
    ap.add_argument("--early-stopping", type=int, default=None, metavar="N",
                    help="stop once validation ndcg@10 has not improved for N "
                         "rounds and keep the best round; --rounds becomes the "
                         "ceiling. The round is chosen on validation, so the "
                         "model's validation figures are optimistic")
    ap.add_argument("--depth-grid", action="store_true",
                    help="train the depth grid (depths 4-8, num_leaves "
                         "2**depth-1, min_data_in_leaf 20 / 100, learning rate "
                         "0.05, early stopping) plus 3 x 100 and 31 x 100 at "
                         "today's parameters; writes the report only, no "
                         "model file")
    ap.add_argument("--columns-from", type=Path, default=None, metavar="REPORT",
                    help="train on exactly the `columns` this earlier training "
                         "report lists, in its order, instead of every column "
                         "the CSV header has; refused if the CSV lacks any")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--build", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None,
                    help="the committed report; required unless --from")
    ap.add_argument("--model-out", type=Path, default=None,
                    help="dump_model() JSON - what the deployed rank "
                         "profile's lightgbm(...) reads; required unless --from "
                         "or --depth-grid (which writes no model)")
    ap.add_argument("--native-out", type=Path, default=None,
                    help="LightGBM's own save_model() text format - the file "
                         "a converter reloads (the served JSON cannot be "
                         "reloaded); optional, omitted where nothing converts it")
    ap.add_argument("--block", choices=("importance", "grid", "depth-grid"),
                    default=None,
                    help="print one finished block to stdout instead of the "
                         "usual terminal summary; everything else stays on "
                         "stderr")
    ap.add_argument("--from", dest="from_report", type=Path, default=None,
                    help="print --block's finished block from a training "
                         "report this command already wrote, without "
                         "training again - retraining here would rewrite "
                         "the served model file, which must not change once "
                         "the engine has been measured with it (the --from "
                         "convention of features_log.py / compare.py)")
    args = ap.parse_args()

    if args.from_report is not None:
        if args.block is None:
            ap.error("--block is required with --from (importance, grid or "
                     "depth-grid)")
        report = json.loads(args.from_report.read_text())
        if args.block == "importance":
            feature_names = [row["feature"] for row in report["feature_importance_gain"]]
            gains_ = [row["gain"] for row in report["feature_importance_gain"]]
            print(importance_block(feature_names, gains_))
        elif args.block == "depth-grid":
            if report.get("depth_grid") is None:
                ap.error(f"{args.from_report} has no depth grid (not trained "
                         f"with --depth-grid)")
            print(depth_grid_block(report["depth_grid"]))
        else:
            if report.get("grid") is None:
                ap.error(f"{args.from_report} has no grid (trained with "
                         f"fixed --leaves/--rounds, not --grid)")
            chosen = report["chosen_shape"]
            print(grid_block(report["grid"], chosen["leaves"], chosen["rounds"]))
        return 0

    if args.split is None:
        ap.error("--split is required (always 'train') unless --from is used")
    if args.model is None:
        ap.error("--model is required unless --from is used")
    if args.out is None:
        ap.error("--out is required (the committed report) unless --from is used")
    shape_options = {"--leaves": args.leaves, "--rounds": args.rounds,
                     "--max-depth": args.max_depth,
                     "--learning-rate": args.learning_rate,
                     "--min-data-in-leaf": args.min_data_in_leaf,
                     "--early-stopping": args.early_stopping}
    if args.depth_grid:
        clash = [name for name, value in shape_options.items() if value is not None]
        if args.grid:
            clash.insert(0, "--grid")
        if clash:
            ap.error(f"--depth-grid sets every row's parameters itself; "
                     f"{', '.join(clash)} would be ignored")
        if args.model_out is not None or args.native_out is not None:
            ap.error("--depth-grid writes the report only; it has no single "
                     "model for --model-out / --native-out")
        if args.block not in (None, "depth-grid"):
            ap.error(f"--block {args.block} has nothing to print with "
                     f"--depth-grid (it trains no single model)")
        return _main_depth_grid(args, ap)
    if args.model_out is None:
        ap.error("--model-out is required unless --from or --depth-grid is used")
    if args.grid and (args.leaves is not None or args.rounds is not None):
        ap.error("--grid picks the shape itself; --leaves/--rounds would be ignored")
    if args.grid and any(v is not None for v in (
            args.max_depth, args.learning_rate, args.min_data_in_leaf,
            args.early_stopping)):
        ap.error("--grid trains every cell at the grid's own parameters; "
                 "--max-depth/--learning-rate/--min-data-in-leaf/"
                 "--early-stopping would be ignored")
    if not args.grid and (args.leaves is None or args.rounds is None):
        ap.error("without --grid, both --leaves and --rounds are required")
    if args.block == "grid" and not args.grid:
        ap.error("--block grid has nothing to print without --grid")
    if args.block == "depth-grid":
        ap.error("--block depth-grid has nothing to print without --depth-grid")

    build, build_id, train_csv, validation_csv, feature_names, train, validation = \
        _load(args, ap)

    grid_rows: list[dict] | None = None
    options = {"max_depth": args.max_depth, "learning_rate": args.learning_rate,
               "min_data_in_leaf": args.min_data_in_leaf,
               "early_stopping": args.early_stopping}
    if args.grid:
        bst, ndcg10, leaves, rounds, grid_rows = run_grid(
            train, validation, args.seed)
    else:
        leaves, rounds = args.leaves, args.rounds
        bst, ndcg10 = _train_one(train, validation, leaves=leaves,
                                 rounds=rounds, seed=args.seed, **options)
        rounds = rounds_used(bst, rounds)
    print(f"chosen shape: leaves={leaves} rounds={rounds}  "
         f"validation ndcg@10 (offline) {ndcg10:.4f}", file=sys.stderr)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    dumped = dump(bst)
    assert dumped.get("feature_names") == feature_names, (
        "dump_model()'s feature_names must equal the logged column names "
        "in order - this is what lightgbm(...) maps to rank features by "
        "name in the deployed profile")
    args.model_out.write_text(json.dumps(dumped))
    model_sha256, model_bytes = _sha256(args.model_out)
    print(f"wrote {args.model_out}: {model_bytes:,} bytes, sha256 {model_sha256}",
         file=sys.stderr)

    native_info = None
    if args.native_out:
        args.native_out.parent.mkdir(parents=True, exist_ok=True)
        bst.save_model(str(args.native_out))
        native_sha256, native_bytes = _sha256(args.native_out)
        native_info = {"path": str(args.native_out), "sha256": native_sha256,
                       "bytes": native_bytes}
        print(f"wrote {args.native_out}: {native_bytes:,} bytes, "
             f"sha256 {native_sha256} (onnxmltools input, not served)",
             file=sys.stderr)

    importances = [float(g) for g in bst.feature_importance(importance_type="gain")]
    importance_rows = sorted(zip(feature_names, importances), key=lambda p: p[1],
                             reverse=True)

    report = {
        "build": build_id,
        "split": args.split,
        "model": args.model,
        "columns": feature_names,
        "seed": args.seed,
        "grid": grid_rows,
        "chosen_shape": {"leaves": leaves, "rounds": rounds},
        "validation_ndcg10": round(ndcg10, 4),
        "offline_judged_only": True,
        "max_tree_depth": max_tree_depth(dumped),
        **_options_record(args, options, rounds),
        "model_file": {"path": str(args.model_out), "sha256": model_sha256,
                       "bytes": model_bytes},
        "features_csv": {"train": file_info(train_csv),
                         "validation": file_info(validation_csv)},
        "native_model_file": native_info,
        "feature_importance_gain": [{"feature": f, "gain": g}
                                    for f, g in importance_rows],
        **deployed.stamp(),
        "host": hostinfo.collect(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}", file=sys.stderr)

    if args.block == "importance":
        print(importance_block(feature_names, importances))
    elif args.block == "grid":
        print(grid_block(grid_rows, leaves, rounds))
    else:
        print(f"{args.model}: leaves={leaves} rounds={rounds} "
             f"validation_ndcg10={ndcg10:.4f} -> {args.model_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
