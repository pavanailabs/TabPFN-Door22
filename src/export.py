"""Write what the browser demo needs into docs/: the models, the example tables, the results."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from realdata import DEVELOPMENT, load

DOCS = Path("docs")
TABLES = DEVELOPMENT | {"thyroid tests": 40682}  # the last one is a test table, added to the demo after the test


def model(source, name):
    saved = torch.load(source, map_location="cpu", weights_only=True)
    tensors = [v.numpy().astype("<f4").ravel() for v in saved["weights"].values()]
    np.concatenate(tensors).tofile(DOCS / f"{name}.bin")
    return {"width": saved["width"], "layers": saved["layers"], "heads": 4}


def example(table, columns, axes, known, newcomer, names=None, count=20, seed=3):
    """Two columns of a real table: `count` labelled rows of each known kind and `count` newcomers."""
    x, y, kinds, found = load(TABLES[table])
    rng = np.random.default_rng(seed)
    where = [found.index(c) for c in columns]

    def rows(kind):
        return x[rng.permutation(np.flatnonzero(y == kinds.index(kind)))[:count]][:, where].round(2).tolist()

    called = names or {}
    return {"table": table, "axes": axes, "known": [called.get(k, k) for k in known], "newcomer": called.get(newcomer, newcomer),
            "rows": [rows(k) for k in known], "new": rows(newcomer)}


def examples():
    bill = ("penguins", ("culmen_length_mm", "culmen_depth_mm"), ("bill length, mm", "bill depth, mm"))
    petal = ("iris", ("petallength", "petalwidth"), ("petal length, cm", "petal width, cm"))
    blood = ("thyroid tests", ("3", "6"), ("thyroxin in the blood", "rise of TSH after an injection"))
    thyroid = {"1": "Normal", "2": "Overactive", "3": "underactive"}  # from UCI's new-thyroid.names, OpenML only has the numbers
    short = {f"Iris-{k}": k.capitalize() for k in ("setosa", "versicolor", "virginica")}
    return [
        example(*blood, ("1", "2"), "3", thyroid),
        example(*bill, ("Adelie", "Chinstrap"), "Gentoo"),
        example(*bill, ("Chinstrap", "Gentoo"), "Adelie"),
        example(*bill, ("Adelie", "Gentoo"), "Chinstrap"),
        example(*petal, ("Iris-versicolor", "Iris-virginica"), "Iris-setosa", short),
        example(*petal, ("Iris-setosa", "Iris-versicolor"), "Iris-virginica", short),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/test.json")
    args = parser.parse_args()
    model("weights/extra/neither-slices-0.pt", "neither-slices")
    data = {"baseline": model("weights/baseline-0.pt", "baseline"), "neither": model("weights/neither-0.pt", "neither"),
            "examples": examples(), "results": json.loads(Path(args.results).read_text())}
    (DOCS / "data.json").write_text(json.dumps(data))
