"""Ask the full-size TabPFN-4 the same questions, for reference.

    python src/tabpfn4.py test --go                 as it is: two known kinds
    python src/tabpfn4.py test --strangers 40 --go  with 40 made-up rows labelled "neither" in its table
    python src/tabpfn4.py map --go                  both ways, on the patients of the README's first figure

Needs TABPFN_TOKEN in .env and costs 12,000 API tokens per question. Without --go it only prints the
number of questions and the estimate. Answers already in the results file are not asked again.
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tabpfn_client import TabPFNClassifier, estimate_cost, set_access_token

from evaluate import DRAWS
from realdata import draw, load, tasks

KEYS = ["openml_id", "a", "b", "c"]
TURN = Lock()


def questions(which, most):
    """The first draw of up to `most` evenly spaced tasks per table: the same rows the small models see."""
    tables = pd.read_csv("tables.csv").query("use == @which")
    for openml_id in tables.openml_id:
        x, y, _, _ = load(openml_id)
        every = tasks(y)
        for i in np.unique(np.linspace(0, len(every) - 1, most).round().astype(int)):
            rows, labels, kind = draw(x, y, every[i], DRAWS, seed=[openml_id, *every[i]])
            yield (openml_id, *every[i]), rows[0], labels[0], kind[0]


def with_strangers(known, labels, count, key):
    """Made-up rows: every column on its own, around the labelled rows' mean, twice as wide as they are."""
    noise = np.random.default_rng(list(key)).standard_normal((count, known.shape[1]))
    return np.concatenate([known, known.mean(0) + 2 * known.std(0) * noise]), np.append(labels, np.full(count, 2))


def probabilities(known, labels, new, strangers, key):
    x, y = with_strangers(known, labels, strangers, key) if strangers else (known, labels)
    p = TabPFNClassifier.create_default_for_version("v4").fit(x, y).predict_proba(new)
    return p if strangers else np.column_stack([p, np.zeros(len(p))])


def ask(key, rows, labels, kind, strangers):
    with TURN:  # the API takes at most 60 fits a minute
        time.sleep(1.2)
    p = probabilities(rows[: len(labels)], labels, rows[len(labels):], strangers, key)
    return pd.DataFrame({**dict(zip(KEYS, key)), "row": range(len(kind)), "kind": kind,
                         "p_a": p[:, 0], "p_b": p[:, 1], "p_neither": p[:, 2]})


def patient_map(go, key=(40682, 0, 1, 2)):
    from figures import first_example, grid

    known, labels, new, view, _ = first_example("thyroid tests")
    rows = np.concatenate([new, grid(view, 96, 72)])
    price = estimate_cost(*with_strangers(known, labels, 40, key)[:1], rows, model_version="v4", n_estimators=None).estimated_cost
    print("2 questions, about", f"{2 * price:,}", "tokens")
    if go:
        made_up = with_strangers(known, labels, 40, key)[0][len(known):]
        np.savez_compressed("results/answers/tabpfn4-patients.npz", strangers=made_up, plain=probabilities(known, labels, rows, 0, key),
                            told=probabilities(known, labels, rows, 40, key))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=["development", "test", "map"])
    parser.add_argument("--most", type=int, default=6)
    parser.add_argument("--strangers", type=int, default=0)
    parser.add_argument("--go", action="store_true")
    args = parser.parse_args()
    load_dotenv()
    set_access_token(os.environ["TABPFN_TOKEN"])
    if args.which == "map":
        raise SystemExit(patient_map(args.go))
    path = Path(f"results/answers/tabpfn4{'-strangers' if args.strangers else ''}-{args.which}.csv")
    asked = set(map(tuple, pd.read_csv(path)[KEYS].drop_duplicates().to_numpy())) if path.exists() else set()
    todo = [q for q in questions(args.which, args.most) if q[0] not in asked]
    if todo:
        _, rows, labels, _ = todo[0]
        each = estimate_cost(rows[: len(labels)], rows[len(labels):], model_version="v4", n_estimators=None).estimated_cost
        print(len(todo), "questions, about", f"{each * len(todo):,}", "tokens")
    if args.go:
        with ThreadPoolExecutor(6) as pool:
            for part in pool.map(lambda q: ask(*q, args.strangers), todo):
                part.to_csv(path, mode="a", header=not path.exists(), index=False)
