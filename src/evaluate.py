"""Ask every model and every rival the same questions about real tables and save the answers.

    python src/evaluate.py development|test|dropped weights/*.pt

A question is one task (kinds a and b are known, kind c turns up later) and one random draw of
rows. Everything src/report.py needs ends up in results/answers/. Answers already there from models
that are not named this time are kept.
"""

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from course import cookbook_model
from realdata import draw, load, tasks
from score import load_model, predict, rivals

DRAWS = 10
DROPPED = [1508, 1525]  # in the first test plan, taken out before the test: see tables.csv


def whereabouts(x, y, task):
    """Where the newcomers sit, from the middles of the three kinds. `along` is the position of the
    newcomers on the line from kind a (0) to kind b (1); `off` is their distance from that line,
    in lengths of a-b. Columns are first divided by their spread, each kind counting the same."""
    middles = np.stack([x[y == k].mean(0) for k in task])
    spread = np.sqrt(np.mean([x[y == k].var(0) for k in task], 0) + middles.var(0))
    a, b, c = middles / (spread + 1e-12)
    along = (c - a) @ (b - a) / ((b - a) @ (b - a))
    return along, np.linalg.norm(c - a - along * (b - a)) / np.linalg.norm(b - a)


def ask(openml_id, name, task, models, with_rivals):
    torch.set_num_threads(1)
    every, y, kinds, _ = load(openml_id)
    x, labels, kind = draw(every, y, task, DRAWS, seed=[openml_id, *task])
    along, off = whereabouts(every, y, task)
    row = {"openml_id": openml_id, "table": name, "a": task[0], "b": task[1], "c": task[2], "known_a": kinds[task[0]], "known_b": kinds[task[1]],
           "newcomer": kinds[task[2]], "along": round(along, 4), "off": round(off, 4)}
    answers = {f"model/{k}": predict(m, x, labels, logits=True).astype(np.float16) for k, m in models.items()}
    if with_rivals:
        for k, (score, answer) in rivals(x, labels).items():
            answers[f"score/{k}"], answers[f"answer/{k}"] = score.astype(np.float32), answer.astype(np.int8)
    return row, kind.astype(np.int8), zlib.crc32(x.tobytes()), answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=["development", "test", "dropped"])
    parser.add_argument("weights", nargs="*", type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--cookbook", action="store_true", help="add the cookbook's own model (run src/course.py first)")
    args = parser.parse_args()
    out = Path("results/answers")
    out.mkdir(parents=True, exist_ok=True)
    tables = pd.read_csv("tables.csv")
    tables = tables[tables.openml_id.isin(DROPPED) if args.which == "dropped" else tables.use == args.which]
    models = {path.stem: load_model(path)[0] for path in args.weights}
    if args.cookbook:
        models["cookbook"] = cookbook_model()
    questions = [(i, name, t) for i, name in zip(tables.openml_id, tables.name) for t in tasks(load(i)[1])]
    done = Parallel(args.jobs)(delayed(ask)(*q, models, True) for q in questions)
    rows, kinds, checks, answers = zip(*done)
    path, new = out / f"{args.which}.npz", {"kind": np.stack(kinds), "check": np.array(checks)} | {k: np.stack([a[k] for a in answers]) for k in answers[0]}
    kept = dict(np.load(path)) if path.exists() else {}
    if kept and not np.array_equal(kept["check"], new["check"]):
        raise SystemExit(f"{path} answers other questions than these: move it away first")
    pd.DataFrame(rows).to_csv(out / f"{args.which}-tasks.csv", index=False)
    np.savez_compressed(path, **kept | new)
    print(len(questions), "tasks from", len(tables), "tables,", len(models), "models")
