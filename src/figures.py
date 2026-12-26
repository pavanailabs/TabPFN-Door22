"""Draw the figures for the README into figures/.   python src/figures.py [penguins patients practice tables share bayes tabpfn4]"""

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.transforms import blended_transform_factory

INK, SOFT, LINE = "#191919", "#5f5f5f", "#dcdcdc"
BLUE, ORANGE, STAR = "#1b64be", "#cf4a0c", "#00806a"
FIELD = np.array([[0x9D, 0xC8, 0xF7], [0xFF, 0xC0, 0x9C], [0xF3, 0xF3, 0xF1]]) / 255  # blue, orange, neither
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Nunito Sans", "Helvetica Neue", "Arial", "DejaVu Sans"],
                     "font.size": 12, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.edgecolor": LINE, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})


def grid(view, w=160, h=120):
    a, b, c, d = view
    u, v = np.meshgrid(np.linspace(a, b, w), np.linspace(c, d, h))
    return np.stack([u.ravel(), v.ravel()], 1)


def paint(ax, p, view, known, labels, new=None, w=160, h=120):
    """p: probabilities on grid(view); dots in the background where "neither" is likely."""
    p = p.reshape(h, w, 3)
    ax.imshow(np.clip(p @ FIELD, 0, 1), origin="lower", extent=view, aspect="auto", interpolation="bilinear")
    a, b, c, d = view
    u, v = np.meshgrid(np.linspace(a, b, 34)[1:-1], np.linspace(c, d, 26)[1:-1])
    at = p[((v - c) / (d - c) * (h - 1)).round().astype(int), ((u - a) / (b - a) * (w - 1)).round().astype(int), 2]
    ax.scatter(u, v, s=7 * np.clip(at - 0.35, 0, None), color="#b9b9b3", linewidths=0)
    ring = dict(edgecolor="white", linewidth=1.4, zorder=3)
    ax.scatter(*known[labels == 0].T, s=62, color=BLUE, **ring)
    ax.scatter(*known[labels == 1].T, s=54, color=ORANGE, marker="s", **ring)
    if new is not None:
        ax.scatter(*new.T, s=130, color=STAR, marker="*", **ring)
    ax.set(xlim=view[:2], ylim=view[2:], xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)


def first_example(table="penguins"):
    """The demo's first example from a table. Penguins: Adelies and Chinstraps are labelled, then Gentoos arrive."""
    e = next(e for e in json.loads(Path("docs/data.json").read_text())["examples"] if e["table"] == table)
    rows, new = [np.array(r) for r in e["rows"]], np.array(e["new"])
    known, labels = np.concatenate(rows), np.repeat([0, 1], [len(r) for r in rows])
    low, high = np.vstack([known, new]).min(0), np.vstack([known, new]).max(0)
    edge = 0.12 * (high - low)
    return known, labels, new, (low[0] - edge[0], high[0] + edge[0], low[1] - edge[1], high[1] + edge[1]), e


def two_maps(name, titles, answers, marks=(), size=(160, 120), table="penguins"):
    """Side by side: what two models make of an example. An answer holds the 20 newcomers first, then the grid."""
    known, labels, new, view, e = first_example(table)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"wspace": 0.04})
    for ax, title, p, extra in zip(axes, titles, answers, marks or (None, None)):
        first = p[: len(new)]
        paint(ax, p[len(new):], view, known, labels, new, *size)
        if extra is not None:
            ax.scatter(*extra.T, s=34, color="#8f8f8a", marker="X", edgecolor="white", linewidth=0.8, zorder=2)
        sure, none = int((first[:, :2].max(1) > 0.9).sum()), int((first.argmax(1) == 2).sum())
        ax.set_title(title, fontsize=14, fontweight="bold", loc="left")
        ax.set_title(f"says neither: {none} of {len(new)}" if none else f"sure and wrong: {sure} of {len(new)}", fontsize=14, loc="right")
        ax.set_xlabel(e["axes"][0])
    axes[0].set_ylabel(e["axes"][1])
    legend = [("o", BLUE, 10, f"{e['known'][0]}, labelled"), ("s", ORANGE, 9, f"{e['known'][1]}, labelled"), ("*", STAR, 15, f"{e['newcomer'].capitalize()}, never labelled")]
    if marks:
        legend.append(("X", "#8f8f8a", 8, 'made-up row, labelled "neither"'))
    handles = [plt.Line2D([], [], marker=m, color=c, markersize=z, linestyle="", markeredgecolor="white", label=label) for m, c, z, label in legend]
    fig.legend(handles=handles, loc="lower center", ncol=len(legend), frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.1))
    save(fig, name)


def penguins(table="penguins", name="penguins"):
    from score import load_model, predict

    known, labels, new, view, _ = first_example(table)
    rows = np.vstack([known, new, grid(view)])[None]
    two_maps(name, ("Baseline nanoTabPFN", "One line changed"),
             [predict(load_model(f"weights/{arm}-0.pt")[0], rows, labels[None])[0] for arm in ("baseline", "neither")], table=table)


def patients():
    penguins("thyroid tests", "patients")


def tabpfn4():
    saved = np.load("results/answers/tabpfn4-patients.npz")
    two_maps("tabpfn4", ("TabPFN-4", "With strangers in its table"), (saved["plain"], saved["told"]), (None, saved["strangers"]), (96, 72), "thyroid tests")


def practice():
    """What strangers look like in two sorts of practice table, and what the same line makes of each."""
    from score import load_model, predict
    from tables import practice_tables

    rng = np.random.default_rng(1)
    toys = np.concatenate([rng.normal((2.6, 5.0), 0.7, (12, 2)), rng.normal((6.4, 2.8), 0.7, (12, 2))])
    kinds, view = np.repeat([0, 1], 12), (0, 10, 0, 7.5)
    fig = plt.figure(figsize=(12, 6.4))
    for part, style, weights, title in zip(fig.subfigures(2, 1, hspace=0.02), ("slices", "clouds"), ("extra/neither-slices-0", "neither-0"),
                                           ("The cookbook's kind of table: a stranger is a slice of the same cloud", "Mine: a stranger is a cloud of its own")):
        *small, _, wide = part.subplots(1, 5, gridspec_kw={"wspace": 0.05, "width_ratios": (1, 1, 1, 0.12, 1.5)})
        _.set_visible(False)
        x, y, kind = practice_tables(6, 40, 30, 2, torch.Generator().manual_seed(3), style)
        for ax, rows, labels, new in zip(small, x.numpy()[3:], y.numpy()[3:], kind.numpy()[3:]):
            for k, color, marker, size in ((0, BLUE, "o", 24), (1, ORANGE, "s", 20)):
                ax.scatter(*rows[:40][labels == k].T, s=size, color=color, marker=marker, edgecolor="white", linewidth=0.6)
            ax.scatter(*rows[40:][new == 2].T, s=62, color=STAR, marker="*", edgecolor="white", linewidth=0.6)
            ax.set(xticks=[], yticks=[], facecolor="#f3f3f1")
            ax.margins(0.1)
            ax.spines[:].set_visible(False)
        paint(wide, predict(load_model(f"weights/{weights}.pt")[0], np.concatenate([toys, grid(view)])[None], kinds[None])[0], view, toys, kinds)
        part.subplots_adjust(top=0.84, bottom=0.03, left=0.01, right=0.99)
        part.suptitle(title, x=0.01, y=0.98, ha="left", fontsize=14, fontweight="bold")
        wide.set_title('After practice: dots mean "neither"', fontsize=13, loc="left", color=SOFT)
    names = (("o", BLUE, 8, "one kind, labelled"), ("s", ORANGE, 7, "another kind, labelled"), ("*", STAR, 13, "a stranger: a third kind, without a label"))
    fig.legend(handles=[plt.Line2D([], [], marker=m, color=c, markersize=z, linestyle="", markeredgecolor="white", label=n) for m, c, z, n in names],
               loc="upper center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 0.0))
    save(fig, "practice-tables")


def tables(which="test"):
    """One line per real table: from the baseline to the changed model."""
    scores = json.loads(Path(f"results/{which}.json").read_text())["auroc"]
    order = sorted(scores, key=lambda k: scores[k]["neither"])
    fig, ax = plt.subplots(figsize=(9.6, 0.31 * len(order) + 1.3))
    ax.axvline(0.5, color="#b5b5b0", linewidth=1.5, zorder=0)
    for i, name in enumerate(order):
        r = scores[name]
        ax.plot([r["baseline"], r["neither"]], [i, i], color="#8fcfc1" if r["neither"] >= r["baseline"] else "#e3b1a0", linewidth=3, zorder=1)
        ax.plot([max(r["nearest neighbour"], r["Mahalanobis"])] * 2, [i - 0.3, i + 0.3], color=INK, linewidth=1.6, zorder=2)
        ax.scatter(r["baseline"], i, s=46, facecolor="white", edgecolor="#7d7d78", linewidth=1.8, zorder=3)
        ax.scatter(r["neither"], i, s=62, color=STAR, edgecolor="white", linewidth=1.2, zorder=4)
    ax.set_yticks(range(len(order)), [re.sub("[-_]", " ", n) for n in order], color=INK)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["0.5\ncoin flip", "0.6", "0.7", "0.8", "0.9", "1\nperfect"])
    ax.set(ylim=(-0.7, len(order) - 0.3), xlim=(min(0.48, min(r["baseline"] for r in scores.values()) - 0.02), 1.01))
    ax.xaxis.grid(True, color=LINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xlabel("AUROC: picking out rows of a kind nobody labelled")
    marks = [plt.Line2D([], [], marker="o", color="white", markeredgecolor="#7d7d78", markeredgewidth=1.8, markersize=7, linestyle="", label="baseline"),
             plt.Line2D([], [], marker="o", color=STAR, markersize=8, linestyle="", label="one line changed"),
             plt.Line2D([], [], marker="|", color=INK, markersize=11, markeredgewidth=1.6, linestyle="", label="better of nearest neighbour and Mahalanobis")]
    middle = blended_transform_factory(fig.transFigure, ax.transAxes)
    ax.legend(handles=marks, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), bbox_transform=middle)
    save(fig, "tables")


def share(which="test"):
    """How well the model picks out newcomers, and what it says, against how many practice tables held a stranger."""
    means = json.loads(Path(f"results/{which}.json").read_text())["means"]
    runs = {0: means["baseline"], 100: means["neither"]}
    runs |= {int(k.removeprefix("neither-share")): v for k, v in means.items() if k.startswith("neither-share")}
    at = sorted(runs)
    where = range(len(at))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.1), gridspec_kw={"wspace": 0.16, "width_ratios": (1, 1.12)})

    def line(ax, values, color):
        ax.plot(where, values, color=color, linewidth=2.4, marker="o", markersize=7.5, markeredgecolor="white", markeredgewidth=1.2)

    score = [runs[k]["auroc"] for k in at]
    line(left, score, STAR)
    for i in (0, 1, len(at) - 1):
        left.annotate(f"{score[i]:.2f}", (i, score[i]), xytext=(0, 11 if i else -22), textcoords="offset points", ha="center", color=INK, fontweight="bold")
    left.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["0.5 coin flip", "0.6", "0.7", "0.8", "0.9", "1 perfect"])
    left.set(ylim=(0.49, 1.01))
    left.set_title("How well it picks out newcomers (AUROC)", fontsize=12.5, loc="left", color=INK, pad=12)

    for value, color, name, i, side in (("sure_and_wrong", ORANGE, "newcomers: sure and wrong", 0, (-6, 14)), ("caught", STAR, 'newcomers: "neither"', len(at) - 1, (4, 14)),
                                        ("false_alarm", "#7d7d78", 'known kinds: "neither"', len(at) - 1, (4, -40))):
        y = [100 * runs[k][value] for k in at]
        line(right, y, color)
        right.annotate(name, (i, y[i]), xytext=side, textcoords="offset points", ha="right" if i else "left", color=INK,
                       bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=1)
    top = 25 * int(np.ceil((100 * max(r["sure_and_wrong"] for r in runs.values()) + 12) / 25))
    right.set_yticks(range(0, top + 1, 25), [f"{v}%" if v == top else str(v) for v in range(0, top + 1, 25)])
    right.set(ylim=(-0.2 * top, 1.03 * top))
    right.set_title("What it says about new rows", fontsize=12.5, loc="left", color=INK, pad=12)
    for ax in (left, right):
        ax.set_xticks(where, ["none\n(baseline)" if k == 0 else f"{k}%" for k in at])
        ax.set(xlim=(-0.35, len(at) - 0.65))
        ax.yaxis.grid(True, color=LINE, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_xlabel("practice tables with a stranger")
    save(fig, "share")


def bayes():
    from bayes import by_hand
    from model import NanoTabPFN

    generator = torch.Generator().manual_seed(4)
    middle = torch.tensor([[-2.2, 1.2], [1.9, -1.0]])
    labels = torch.arange(20) % 2
    known = middle[labels] + torch.randn(20, 2, generator=generator)
    view = (-7.5, 7.5, -5.6, 5.6)
    x = torch.cat([known, torch.tensor(grid(view), dtype=torch.float32)]).unsqueeze(0)
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.4), gridspec_kw={"wspace": 0.05, "hspace": 0.08})
    for row, arm in zip(axes, ("baseline", "neither")):
        model = NanoTabPFN(48, 2, standardize=False)
        model.load_state_dict(torch.load(f"weights/bayes-{arm}.pt", weights_only=True)["weights"])
        with torch.no_grad():
            learned = model(x, labels.float().unsqueeze(0)).softmax(-1)[0].numpy()
        exact = by_hand(x, labels.unsqueeze(0), strangers=arm == "neither")[0].numpy()
        for ax, p in zip(row, (exact, learned)):
            paint(ax, p, view, known.numpy(), labels.numpy())
    axes[0, 0].set_title("Bayes' rule, worked out by hand", fontsize=13, fontweight="bold", loc="left")
    axes[0, 1].set_title("What the network learned", fontsize=13, fontweight="bold", loc="left")
    axes[0, 0].set_ylabel("Practice without strangers", fontsize=12, color=INK)
    axes[1, 0].set_ylabel("With a stranger in every table", fontsize=12, color=INK)
    save(fig, "bayes")


def save(fig, name):
    Path("figures").mkdir(exist_ok=True)
    fig.savefig(f"figures/{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    for name in sys.argv[1:] or ("penguins", "patients", "practice", "tables", "share", "bayes", "tabpfn4"):
        globals()[name]()
