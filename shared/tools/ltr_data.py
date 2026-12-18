"""Reading a feature log CSV, and the two feature sets a model is trained on.

Shared by chapter 6's `train_ltr.py` and chapter 7's `export_onnx.py` and
`test_model_parity.py` (and their tests, `tests/test_ch06_tools.py`,
`tests/test_ch07_tools.py`), so it lives in `shared/tools/` rather than in
either chapter's directory.

The CSV is chapter 6's `features_log.py` output (its report's `columns`):
`query_id, product_id, label, retrieved`, then every rank feature the logging
profile's `match-features` names, in the profile's order - `cross_logit` last
where the profile logs it (chapter 7's does; chapter 6's does not). Rows for
one query are contiguous (`features_log.py` writes one query's rows as a
block, never interleaved), which is what lets group sizes be read off file
order instead of a sort.
"""
from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared" / "tools"))
import gains  # noqa: E402

ID_COLUMNS = ("query_id", "product_id", "label", "retrieved")

# The feature named last in `features.profile`'s `match-features` - the
# one signal the placement rule gates behind the global
# phase, because it exists only where the cross-encoder ran.
CROSS_LOGIT = "cross_logit"

MODELS = ("second", "global")

# The shape grid: num_leaves x
# num_boost_round, sixteen combinations.
GRID_LEAVES = (3, 7, 15, 31)
GRID_ROUNDS = (100, 200, 300, 800)

# The depth grid (`train_ltr.py --depth-grid`): a second, separate grid that
# limits tree depth instead of only the leaf count. `num_leaves` alone lets
# LightGBM grow a tree leaf-wise to any depth; these rows cap the depth and
# give each tree room to fill it (`num_leaves` = 2**depth - 1).
# Depths 5 to 8 are where tuned GBDT rankers commonly end up; 4 is one step
# shallower, so the grid also shows what lies just below that range.
GRID_DEPTHS = (4, 5, 6, 7, 8)
# Deeper trees are usually trained with a lower learning rate, a floor on how
# few training rows a leaf may hold, and early stopping instead of a fixed
# round count; the grid trains them that way rather than at the shallow
# grid's LightGBM defaults. Two leaf floors: LightGBM's own default (20) and
# a stricter one (100), the setting that most often keeps a deep tree from
# fitting a handful of rows.
DEPTH_GRID_MIN_DATA_IN_LEAF = (20, 100)
# Half LightGBM's default of 0.1: smaller steps per tree, more trees, the
# usual trade when each tree can fit more.
DEPTH_GRID_LEARNING_RATE = 0.05
# Stop when the validation ndcg@10 has not improved for this many rounds; the
# model keeps the best round. Chosen on validation, so a row's validation
# figure is optimistic - the depth-grid block says so under the table.
DEPTH_GRID_EARLY_STOPPING = 100
# A ceiling, not a shape: early stopping ends every row well before it at
# this learning rate on this log; it exists so a row that kept improving
# would still end.
DEPTH_GRID_MAX_ROUNDS = 3000


def leaves_for_depth(depth: int) -> int:
    """`num_leaves` for a depth-limited row: a full binary tree `depth`
    splits deep has 2**depth leaves, LightGBM's tuning guide asks for
    `num_leaves` smaller than that, and one fewer is the largest that is."""
    return 2 ** depth - 1


def feature_columns(columns: list[str], model: str) -> list[str]:
    """Every logged column `model` trains on, in the CSV's own order.

    `second` is every feature column except `cross_logit`: what a second
    phase can compute for every candidate at depth (the placement
    rule). `global` is the same set plus `cross_logit`: the extra signal only
    the global phase can afford, because the cross-encoder had to run to
    produce it. `query_id`, `product_id`, `label` and `retrieved` are never
    features - `retrieved` is this CSV's own union-vs-direct bookkeeping
    (ch06 `features_log.py`), not a signal about the product.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, not {model!r}")
    feats = [c for c in columns if c not in ID_COLUMNS]
    if model == "second":
        feats = [c for c in feats if c != CROSS_LOGIT]
    return feats


class Split:
    """One CSV's worth of rows, as LightGBM wants them."""

    def __init__(self, X: np.ndarray, y: np.ndarray, groups: list[int],
                query_ids: list[str], product_ids: list[str],
                feature_names: list[str]):
        self.X = X
        self.y = y
        self.groups = groups
        self.query_ids = query_ids
        self.product_ids = product_ids
        self.feature_names = feature_names

    @property
    def rows(self) -> int:
        return len(self.y)

    @property
    def queries(self) -> int:
        return len(self.groups)


def load_split(csv_path: Path, feature_names: list[str]) -> Split:
    """Read `csv_path`, keeping only `feature_names`, in that order.

    Labels come back as `gains.ordinal` (I/C/S/E -> 0/1/2/3), which is the
    scale LightGBM's `label_gain` is indexed by - not the gain itself, which
    `label_gain` supplies once, from `gains.label_gain`, rather than being
    recomputed per row here.

    Group sizes are read off contiguous runs of `query_id` in file order
    (module docstring), the "groups by query_id in file order" contract.
    A `query_id` that reappears in a second, separated run
    is not silently accepted: it would still sum to the right row count but
    split one query's pairs into two LightGBM groups, losing the comparisons
    between them - `SystemExit` names the file and the id instead.
    """
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        missing = [c for c in feature_names if c not in header]
        if missing:
            raise SystemExit(f"{csv_path}: missing columns {missing}")
        rows_x: list[list[float]] = []
        labels: list[int] = []
        query_ids: list[str] = []
        product_ids: list[str] = []
        for row in reader:
            rows_x.append([float(row[c]) for c in feature_names])
            labels.append(gains.ordinal(row["label"]))
            query_ids.append(row["query_id"])
            product_ids.append(row["product_id"])

    groups = [len(list(g)) for _, g in itertools.groupby(query_ids)]
    if len(groups) != len(set(query_ids)):
        raise SystemExit(
            f"{csv_path}: a query_id repeats in a non-contiguous block - "
            f"group sizes would not match `query_id` (found "
            f"{len(groups)} contiguous runs for {len(set(query_ids))} "
            f"distinct query ids); the 'file order' contract "
            f"does not hold for this file")
    if sum(groups) != len(query_ids):
        raise AssertionError("group sizes do not sum to the row count")

    X = np.asarray(rows_x, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    return Split(X, y, groups, query_ids, product_ids, list(feature_names))
