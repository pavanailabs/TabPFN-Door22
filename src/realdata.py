"""Real tables. A task is: two kinds are known, a third turns up later.

Development tables were used for every choice. Test tables come from the rule in TEST_PLAN.md.
"""

import itertools
from functools import lru_cache

import numpy as np
from sklearn.datasets import fetch_openml

CACHE = "data"
DEVELOPMENT = {"penguins": 42585, "iris": 61, "wine": 187, "seeds": 1499, "vehicle": 54}
NUMBERING = {375: ["utterance", "frame"]}  # columns that only number the recordings


@lru_cache(maxsize=2)
def load(openml_id):
    """Numeric columns and integer class codes. Rows with a missing number are dropped. Rows with the same
    numbers and the same kind are kept once: the same row should not be labelled and asked about."""
    table = fetch_openml(data_id=openml_id, as_frame=True, data_home=CACHE, parser="auto")
    data = table.data.select_dtypes("number").drop(columns=NUMBERING.get(openml_id, []))
    x = data.to_numpy(np.float64)
    keep = np.isfinite(x).all(1) & table.target.notna().to_numpy()
    names, y = np.unique(table.target[keep].astype(str), return_inverse=True)
    first = np.sort(np.unique(np.column_stack([x[keep], y]), axis=0, return_index=True)[1])
    return x[keep][first], y[first], list(names), list(data.columns)


def tasks(y, fewest=30, most=30, seed=0):
    """Every (known a, known b, new c) with at least `fewest` rows of each kind; a random
    `most` of them when there are more."""
    kinds = [k for k in range(y.max() + 1) if (y == k).sum() >= fewest]
    every = [(a, b, c) for a, b in itertools.combinations(kinds, 2) for c in kinds if c not in (a, b)]
    if len(every) > most:
        chosen = np.random.default_rng(seed).choice(len(every), most, replace=False)
        every = [every[i] for i in sorted(chosen)]
    return every


def draw(x, y, task, splits, seed, labelled=20, each=10):
    """Random splits of one task: `labelled` rows of each known kind, then `each` new rows of all
    three kinds. Returns x (splits, rows, columns) with the labelled rows first, the labels, and
    the kind of the new rows (2 = the kind nobody labelled)."""
    rng = np.random.default_rng(seed)
    a, b, c = (np.flatnonzero(y == k) for k in task)
    xs, ys, kinds = [], [], []
    for _ in range(splits):
        a, b, c = rng.permutation(a), rng.permutation(b), rng.permutation(c)
        first = rng.permutation(2 * labelled)
        rows = np.concatenate([a[:labelled], b[:labelled]])[first]
        new = np.concatenate([a[labelled:labelled + each], b[labelled:labelled + each], c[:each]])
        xs.append(x[np.concatenate([rows, new])])
        ys.append(np.repeat([0, 1], labelled)[first])
        kinds.append(np.repeat([0, 1, 2], each))
    return np.stack(xs), np.stack(ys), np.stack(kinds)
