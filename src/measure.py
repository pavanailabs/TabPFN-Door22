"""Turn saved answers into numbers. Nothing here needs a model."""

import re

import numpy as np
import pandas as pd

from score import auroc

ANSWERS = "results/answers"
RIVALS = ("nearest neighbour", "Mahalanobis", "local outlier factor", "isolation forest")
UNSURE = 0.98  # "baseline-unsure" says "neither" below this certainty; best on the development tables, see best_cutoff


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def measures(score, answer, kind, p=None):
    """One number per task for each measure; every array starts with (tasks, draws, new rows)."""
    new = kind == 2
    share = lambda hit, among: (hit & among).sum((1, 2)) / among.sum((1, 2))
    tasks, draws, rows = score.shape
    out = {
        "auroc": auroc(score.reshape(-1, rows), new.reshape(-1, rows)).reshape(tasks, draws).mean(1),
        "right": (answer == kind).mean((1, 2)),
        "known_answer": share(answer == kind, ~new),  # a known row called "neither" counts as wrong
        "false_alarm": share(answer == 2, ~new),
        "caught": share(answer == 2, new),
    }
    if p is not None:
        out["certainty"] = p.max(-1).mean((1, 2))  # of its best answer; an honest model is right as often as it is sure
        out["known_right"] = share(p[..., :2].argmax(-1) == kind, ~new)  # when it must pick a known kind
        out["sure_and_wrong"] = share((answer != 2) & (p[..., :2].max(-1) > 0.9), new)
        out["sure_and_right"] = share((answer == kind) & (p[..., :2].max(-1) > 0.9), ~new)
    return pd.DataFrame(out)


def every_method(which):
    """One line per method and task."""
    tasks = pd.read_csv(f"{ANSWERS}/{which}-tasks.csv")
    saved = np.load(f"{ANSWERS}/{which}.npz")
    kind, parts = saved["kind"], []
    for key in saved.files:
        family, _, name = key.partition("/")
        if family == "model":
            z = saved[key].astype(np.float64)
            p = softmax(z)
            if re.match(r"baseline|cookbook", name):
                known = softmax(z[..., :2])  # its doubt: one minus the probability of its best guess
                sure = known.max(-1)
                parts.append((name, measures(1 - sure, known.argmax(-1), kind, known)))
                if re.fullmatch(r"baseline-\d+", name):  # the baseline again, allowed to say "neither" when in doubt
                    unsure = measures(1 - sure, np.where(sure < UNSURE, 2, known.argmax(-1)), kind, known).drop(columns="certainty")
                    parts.append((name.replace("-", "-unsure-"), unsure))
                if not name.startswith("baseline-slices"):  # it has a third output too, for a kind that hardly ever was the right answer
                    parts.append((re.sub(r"^(baseline|cookbook)", r"\1-third", name), measures(p[..., 2], p.argmax(-1), kind, p)))
            else:
                parts.append((name, measures(p[..., 2], p.argmax(-1), kind, p)))
        elif family == "score":
            parts.append((name, measures(saved[key], saved[f"answer/{name}"], kind)))
    return pd.concat([pd.concat([tasks, m], axis=1).assign(method=name) for name, m in parts], ignore_index=True)


def best_cutoff(which="development"):
    """The certainty below which the baseline should say "neither" to be right most often."""
    table = pd.read_csv(f"{ANSWERS}/{which}-tasks.csv").table
    saved = np.load(f"{ANSWERS}/{which}.npz")
    known = np.stack([softmax(saved[k][..., :2].astype(np.float64)) for k in saved.files if re.fullmatch(r"model/baseline-\d+", k)])
    sure, answer, cutoffs = known.max(-1), known.argmax(-1), np.round(np.arange(0.5, 1, 0.01), 2)
    right = [pd.Series((np.where(sure < c, 2, answer) == saved["kind"]).mean((0, 2, 3))).groupby(table).mean().mean() for c in cutoffs]
    return cutoffs[int(np.argmax(right))], max(right)


def by_table(d, value):
    """Tables in rows, methods in columns: tasks are averaged within a table first."""
    return d.pivot_table(index="table", columns="method", values=value, aggfunc="mean", sort=False)


def interval(gain, resamples=10_000, seed=0):
    """Mean and 95% interval when the tables themselves are drawn again."""
    gain = np.asarray(gain)
    pick = np.random.default_rng(seed).integers(0, len(gain), (resamples, len(gain)))
    return gain.mean(), *np.quantile(gain[pick].mean(1), [0.025, 0.975])


def arm(name):
    """baseline-3 -> baseline"""
    return re.sub(r"-\d+$", "", name)
