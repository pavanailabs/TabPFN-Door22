"""Write results/report.md from the saved answers and check the six expectations of TEST_PLAN.md.

    python src/report.py [test|development]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from measure import ANSWERS, RIVALS, UNSURE, arm, best_cutoff, by_table, every_method, interval, measures, softmax

COLUMNS = {"auroc": "AUROC, newcomers", "right": "right answers", "certainty": "how sure, on average",
           "known_answer": "right on known kinds", "known_right": "the same, if it must pick one", "false_alarm": "false alarms",
           "caught": "newcomers caught", "sure_and_wrong": "newcomers, sure and wrong", "sure_and_right": "known rows, sure and right"}
NAMES = {"neither": "**neither**", "baseline-unsure": 'baseline, "neither" when in doubt', "baseline-third": "baseline, its third output",
         "baseline-slices": "baseline, cookbook's kind of table", "neither-slices": "neither, cookbook's kind of table",
         "cookbook": "the cookbook's own model, its doubt", "cookbook-third": "the cookbook's own model, its third output"}
CALLED = {"thyroid-new": {"1": "normal", "2": "overactive", "3": "underactive"}}  # OpenML has the numbers, UCI's new-thyroid.names the words
BIG, TOLD = "TabPFN-4", "TabPFN-4 with 40 made-up strangers"


def percent(v):
    return "" if np.isnan(v) else f"{100 * v:.1f}%"


def table(frame):
    lines = ["| | " + " | ".join(COLUMNS.values()) + " |", "|---|" + "---:|" * len(COLUMNS)]
    for name, row in frame.iterrows():
        cells = [f"{row[c]:.3f}" if c == "auroc" else percent(row[c]) for c in COLUMNS]
        lines.append(f"| {NAMES.get(name, name)} | " + " | ".join(cells) + " |")
    return lines


def average(d, methods):
    """Tasks within a table first, then the tables."""
    m = d.groupby(["method", "table"])[list(COLUMNS)].mean().groupby("method").mean()
    return m.loc[[k for k in methods if k in m.index]]


def gain(d, value, a="neither", b="baseline"):
    t = by_table(d, value)
    return interval(t[a] - t[b])


def said(g, points=False):
    scale, digits = (100, 1) if points else (1, 3)
    return "{:+.{d}f} [{:+.{d}f}, {:+.{d}f}]".format(*(scale * v for v in g), d=digits)


def verdict(held, almost=None):
    return "**As expected.**" if held else f"**{almost}**" if almost else "**Not as expected.**"


def expectations(d, big):
    """One line per expectation, and the numbers behind them."""
    t, lines, n = by_table(d, "auroc"), [], {}

    n["gain"], n["ahead"] = gain(d, "auroc"), int((t.neither > t.baseline).sum())
    seeds = d[d.method.isin(["baseline", "neither"])].groupby(["method", "run", "table"]).auroc.mean().groupby(["method", "run"]).mean()
    lines.append(f"1. AUROC of newcomers: {said(n['gain'])}, ahead on {n['ahead']} of {len(t)} tables. "
                 + "; ".join(f"{a} {seeds[a].min():.3f} to {seeds[a].max():.3f} over its seeds" for a in ("baseline", "neither"))
                 + ". " + verdict(n["gain"][1] > 0))
    n["third"] = gain(d, "auroc", b="baseline-third")

    place = {p: by_table(d[d.place == p], "auroc") for p in ("beyond", "between")}
    split = pd.DataFrame({p: v.neither - v.baseline for p, v in place.items()})
    n["beyond"], n["between"], both = interval(split.beyond.dropna()), interval(split.between.dropna()), split.dropna()
    n["difference"] = interval(both.beyond - both.between)
    lines.append(f"2. The gain where the newcomer lies beyond the known kinds is {said(n['beyond'])}, between them "
                 f"{said(n['between'])}. Difference on the {len(both)} tables that have both: {said(n['difference'])}. "
                 + verdict(n["difference"][1] > 0, "Undecided: the expected direction, but the interval includes zero." if n["difference"][0] > 0 else None))

    n["known"], n["known_answer"] = gain(d, "known_right"), gain(d, "known_answer")
    lines.append(f"3. Right on known kinds when both must pick one: {said(n['known'], points=True)} points. With its real answer, where a "
                 f"false alarm counts as wrong: {said(n['known_answer'], points=True)} points. " + verdict(abs(n["known"][0]) <= 0.01))

    parts, keeps_up = [], True
    for r in ("nearest neighbour", "Mahalanobis"):
        a, b = gain(d, "auroc", b=r), gain(d, "right", b=r)
        keeps_up &= a[0] >= -0.03 and b[0] >= -0.03
        parts.append(f"against {r} {said(a)} AUROC and {said(b, points=True)} points of right answers")
        n[r] = {"auroc": a, "right": b}
    lines.append("4. The changed model " + "; ".join(parts) + ". " + verdict(keeps_up))

    if "neither-slices" in t:
        n["slices"] = gain(d, "auroc", "neither-slices", "baseline-slices")
        n["tables_matter"] = interval(t["neither"] - t["baseline"] - t["neither-slices"] + t["baseline-slices"])
        lines.append(f"5. The same line on the cookbook's kind of practice table: {said(n['slices'])} AUROC. My tables add "
                     f"{said(n['tables_matter'])} to that. " + verdict(n["tables_matter"][1] > 0))
    else:
        lines.append("5. Not run: the models trained on the cookbook's kind of practice table are missing.")

    if big is not None and TOLD in set(big.method):
        m = average(big, [BIG, TOLD])
        before, after = m.sure_and_wrong
        n["told"] = gain(big, "auroc", TOLD, BIG)
        lines.append(f"6. {BIG} is sure and wrong about {percent(before)} of the newcomers, with 40 made-up strangers in its table "
                     f"{percent(after)}. AUROC {said(n['told'])}. " + verdict(before > 0.5 and after <= before / 2 and n["told"][0] > 0))
    else:
        lines.append(f"6. Not run: the answers of {BIG} are missing.")
    n["verdicts"] = [line.rsplit("**", 2)[1] if line.endswith("**") else "Not run." for line in lines]
    return lines, n, place


def up_close(which, d, t, tasks, saved):
    """The table with the largest gain, task by task: what the two models call the newcomers."""
    name, rows = (t.neither - t.baseline).idxmax(), []
    each = d[(d.table == name) & d.method.isin(["baseline", "neither"])].groupby(["a", "b", "c", "method"])[list(COLUMNS)].mean()
    for j in tasks.index[tasks.table == name]:
        q, new = tasks.loc[j], saved["kind"][j] == 2
        words = [CALLED.get(name, {}).get(str(k), str(k)) for k in (q.known_a, q.known_b, q.newcomer)]
        row = {"known": words[:2], "newcomer": words[2], "place": "between" if 0 < q.along < 1 else "beyond"}
        for a in ("baseline", "neither"):
            p = np.stack([softmax(saved[k][j].astype(np.float64))[new] for k in saved.files if arm(k) == f"model/{a}"])
            row[a] = each.loc[(q.a, q.b, q.c, a)].to_dict() | {"calls": [(p.argmax(-1) == k).mean() for k in range(3)], "least_sure": p.max(-1).min()}
        for a, file in (("plain", "tabpfn4"), ("strangers", "tabpfn4-strangers")):
            if Path(f"{ANSWERS}/{file}-{which}.csv").exists():
                g = pd.read_csv(f"{ANSWERS}/{file}-{which}.csv")
                p = g[(g[["openml_id", "a", "b", "c"]] == q[["openml_id", "a", "b", "c"]]).all(axis=1) & (g.kind == 2)][["p_a", "p_b", "p_neither"]].to_numpy()
                if len(p):
                    row[a] = {"calls": [int((p.argmax(1) == k).sum()) for k in range(3)], "least_sure": p.max(1).min(), "sure_and_wrong": int((p[:, :2].max(1) > 0.9).sum()), "asked": len(p)}
        rows.append(row)
    return name, rows


def same_questions(which, tasks, saved):
    """TabPFN-4 and everyone else on the questions that TabPFN-4 was asked: the first draw of some tasks."""
    where = {key: j for j, key in enumerate(zip(tasks.openml_id, tasks.a, tasks.b, tasks.c))}
    kind, rows, asked, keys = saved["kind"], [], {}, ["openml_id", "a", "b", "c"]
    files = {name: Path(f"{ANSWERS}/{file}-{which}.csv") for name, file in ((BIG, "tabpfn4"), (TOLD, "tabpfn4-strangers"))}
    files = {name: pd.read_csv(path).groupby(keys, sort=False) for name, path in files.items() if path.exists()}
    assert len({frozenset(g.groups) for g in files.values()}) <= 1, "both versions of TabPFN-4 need the same questions: run src/tabpfn4.py again"
    for name, groups in files.items():
        for key, g in groups:
            j = where[tuple(int(v) for v in key)]
            assert (kind[j, 0] == g.kind).all()
            p = g[["p_a", "p_b", "p_neither"]].to_numpy()[None, None]
            score = p[..., 2] if name == TOLD else 1 - p.max(-1)
            rows.append(measures(score, p.argmax(-1), kind[j:j + 1, :1], p).assign(method=name, table=tasks.table[j]))
            asked[j] = True
    for j in asked:
        one = lambda key: saved[key][j:j + 1, :1]
        for key in saved.files:
            if arm(key) in ("model/baseline", "model/neither"):
                z = one(key).astype(np.float64)
                p = softmax(z) if "neither" in key else softmax(z[..., :2])
                m = measures(p[..., 2] if "neither" in key else 1 - p.max(-1), p.argmax(-1), one("kind"), p)
                rows.append(m.assign(method=arm(key)[6:], table=tasks.table[j]))
            elif key.startswith("score/"):
                m = measures(one(key), one("answer" + key[5:]), one("kind"))
                rows.append(m.assign(method=key[6:], table=tasks.table[j]))
    return (pd.concat(rows, ignore_index=True), len(asked)) if rows else (None, 0)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "test"
    d = every_method(which)
    d["run"], d["method"] = d.method, d.method.map(arm)
    d["place"] = np.where(d.along.between(0, 1), "between", "beyond")
    asked_about, saved = pd.read_csv(f"{ANSWERS}/{which}-tasks.csv"), np.load(f"{ANSWERS}/{which}.npz")
    big, asked = same_questions(which, asked_about, saved)
    lines, numbers, place = expectations(d, big)
    t, seeds = by_table(d, "auroc"), d[d.method == "neither"].run.nunique()
    one = d[d.method == "nearest neighbour"]  # one line per task

    main = ["baseline", "baseline-unsure", "baseline-third", "neither", "baseline-slices", "neither-slices", "cookbook", "cookbook-third", *RIVALS]
    trained = d[d.method.isin(main) & ~d.method.isin(RIVALS)].groupby("method").run.nunique()
    out = [f"# Results on {len(t)} {which} tables", "",
           f"{len(one)} tasks, 10 draws each. Averages over {seeds} seeds of baseline and neither"
           + (f", {trained['neither-slices']} on the cookbook's kind of table" if "neither-slices" in trained else "")
           + (" and one cookbook model, which practised on 3 columns only" if "cookbook" in trained else "")
           + ". Every table counts equally. Brackets hold 95% intervals, from resampling the tables 10,000 times. "
           "AUROC: 0.5 is a coin flip, 1 is perfect. The last column was added after the test. Made by `src/report.py` from `results/answers/`.", "", *table(average(d, main)), "",
           "\"Its third output\" is the probability a baseline gives to an answer that was never right, or hardly ever, while it "
           f"practised. It stays close to zero, but its order says something. Against it the changed model gains {said(numbers['third'])} AUROC."]
    if "cookbook-third" in t:
        numbers["cookbook_third"] = {"auroc": gain(d, "auroc", b="cookbook-third"), "ahead": int((t.neither > t["cookbook-third"]).sum())}
        out[-1] += f" Against the third output of the cookbook's own model it gains {said(numbers['cookbook_third']['auroc'])}, ahead on {numbers['cookbook_third']['ahead']} of {len(t)} tables."
    out += ["", "## What I expected, and what happened", "", *lines, ""]
    if which == "test" and Path(f"{ANSWERS}/dropped.npz").exists():
        two = every_method("dropped")
        two = by_table(two.assign(method=two.method.map(arm)), "auroc")
        both = pd.concat([t, two])[["baseline", "neither"]]
        numbers["with_dropped"] = {"auroc": interval(both.neither - both.baseline), "ahead": int((both.neither > both.baseline).sum()), "tables": len(both)}
        out += [f"The first plan had two more tables. I took them out before the test, because their kinds were computed from their own columns. "
                f"Scored afterwards, the baseline and the changed model get " + " and ".join(f"{v.baseline:.3f} and {v.neither:.3f} on {k}" for k, v in two.iterrows())
                + f". With them the first gain would be {said(numbers['with_dropped']['auroc'])}, ahead on {numbers['with_dropped']['ahead']} of {len(both)} tables.", ""]

    show = ["baseline", "neither", "nearest neighbour", "Mahalanobis"]
    out += ["| AUROC, by where the newcomer lies | tasks | " + " | ".join(show) + " | baseline, sure and wrong | neither, sure and wrong |",
            "|---|---:|" + "---:|" * (len(show) + 2)]
    for p in ("between", "beyond"):
        wrong = by_table(d[d.place == p], "sure_and_wrong").mean()
        out.append(f"| {p} the known kinds | {(one.place == p).sum()} | " + " | ".join(f"{place[p][k].mean():.3f}" for k in show)
                   + f" | {percent(wrong.baseline)} | {percent(wrong.neither)} |")
        numbers[f"{p}_scores"] = {k: {"auroc": place[p][k].mean(), "sure_and_wrong": wrong[k]} for k in ("baseline", "neither")}
    out += ["", "The two columns on the right were not planned. I added them after the test, to check the reason I gave for the second expectation."]
    if "neither-slices" in t:
        says, parts = {p: by_table(d[d.place == p], "caught")["neither-slices"].mean() for p in place}, []
        for p in ("between", "beyond"):
            change = interval((place[p]["neither-slices"] - place[p]["baseline-slices"]).dropna())
            parts.append(f"{p} the known kinds the line changes AUROC by {said(change)} and the model says \"neither\" to {percent(says[p])} of the newcomers")
        numbers["slices_says"] = says
        out += ["", f"The same split for practice on the cookbook's kind of table: {'; '.join(parts)}. Not planned either."]

    m = average(d, ["baseline", "neither"])
    lost, won = m.known_answer.baseline - m.known_answer.neither, m.caught.neither - m.caught.baseline
    numbers["break_even"] = lost / (lost + won)
    out += ["", f"A third of the new rows are newcomers here. If fewer than {percent(numbers['break_even'])} of them were, the baseline, which never "
            "says \"neither\", would give more right answers than the changed model."]

    name, rows = up_close(which, d, t, asked_about, saved)
    numbers["up_close"] = {"table": name, "tasks": rows}
    out += ["", f"## The table with the largest gain: {name}", "",
            "| labelled | newcomer | it lies | AUROC, baseline | AUROC, neither | the baseline calls them | and is at least this sure | the changed model calls them | sure and wrong | false alarms |",
            "|---|---|---|---:|---:|---|---:|---|---:|---:|"]
    for r in rows:
        calls = {a: ", ".join(f"{word} {percent(share)}" for word, share in zip((*r["known"], "neither"), r[a]["calls"]) if share > 0) for a in ("baseline", "neither")}
        out.append(f"| {' and '.join(r['known'])} | {r['newcomer']} | {r['place']} | {r['baseline']['auroc']:.3f} | {r['neither']['auroc']:.3f} | {calls['baseline']} | "
                   f"{percent(r['baseline']['least_sure'])} | {calls['neither']} | {percent(r['neither']['sure_and_wrong'])} | {percent(r['neither']['false_alarm'])} |")
    out += ["", "The last three columns are the changed model's. All ten draws and all seeds."]
    if all("strangers" in r for r in rows):
        out += ["", "TabPFN-4 was asked about the first draw of each, as it is and with 40 made-up strangers in its table:", "",
                "| newcomer | TabPFN-4 calls them | and is at least this sure | with strangers it calls them | sure and wrong |", "|---|---|---:|---|---:|"]
        for r in rows:
            calls = {a: ", ".join(f"{word} {n} of {r[a]['asked']}" for word, n in zip((*r["known"], "neither"), r[a]["calls"]) if n) for a in ("plain", "strangers")}
            out.append(f"| {r['newcomer']} | {calls['plain']} | {percent(r['plain']['least_sure'])} | {calls['strangers']} | {r['strangers']['sure_and_wrong']} of {r['strangers']['asked']} |")

    if big is not None:
        out += ["", "## The full-size TabPFN-4 on the same questions", "", f"{asked} questions, one draw each.", "",
                *table(average(big, [BIG, "baseline", "neither", TOLD, "nearest neighbour", "Mahalanobis"])), ""]
        for other in (BIG, TOLD):
            if other in set(big.method):
                out.append(f"- neither minus {other}: AUROC {said(gain(big, 'auroc', b=other))}, right on known kinds if both must pick one "
                           f"{said(gain(big, 'known_right', b=other), points=True)} points")

    shares = sorted((m for m in d.method.unique() if m.startswith("neither-share")), key=lambda m: int(m[13:]))
    if shares:
        rows = average(d, ["baseline", *shares, "neither"])
        rows.index = ["none (baseline)", *(f"{m[13:]}%" for m in shares), "all (neither)"]
        out += ["", "## How often the right answer has to be \"neither\"", "",
                f"Practice tables with a hidden kind, from none to all. {d[d.method == shares[0]].run.nunique()} seeds each for those in between.", "", *table(rows)]

    out += ["", "## Every table (AUROC, newcomers)", "", "| table | tasks | " + " | ".join(show) + " |", "|---|---:|" + "---:|" * len(show)]
    for name, row in t.sort_values("neither", ascending=False).iterrows():
        out.append(f"| {name} | {(one.table == name).sum()} | " + " | ".join(f"{row[m]:.3f}" for m in show) + " |")

    text = "\n".join(out) + "\n"
    Path("results/report.md" if which == "test" else f"results/{which}.md").write_text(text)
    short = {BIG: "plain", TOLD: "strangers", "baseline": "baseline", "neither": "neither"}
    plain = lambda frame, names={}: {names.get(k, k): row.dropna().round(6).to_dict() for k, row in frame.iterrows()}
    numbers |= {"tables": len(t), "tasks": len(one), "seeds": seeds, "means": plain(average(d, d.method.unique())),
                "auroc": t[show].round(6).to_dict("index")}
    if big is not None:
        numbers["big"] = plain(average(big, list(short)), short) | {"count": asked}
    Path(f"results/{which}.json").write_text(json.dumps(numbers, default=float, allow_nan=False))
    print(text)
    if which == "development":
        print("The baseline is right most often if it says \"neither\" below a certainty of {:.2f} ({:.1%}). Used: {}".format(*best_cutoff(), UNSURE))
