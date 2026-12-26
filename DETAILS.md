# Details

What the [README](README.md) leaves out. Every number with its interval is in the [report](results/report.md).

## All the baselines

| | Picks out newcomers (AUROC) | Right answers | Right on known kinds | The same, if it must pick one | Sure and wrong about a newcomer |
|---|---:|---:|---:|---:|---:|
| baseline | .694 | 58.6% | 87.8% | 87.8% | 49.2% |
| baseline, by its unused third output | .722 | 58.6% | 87.8% | 87.8% | 49.1% |
| baseline, "neither" when it is unsure | .694 | 58.7% | 51.7% | 87.8% | 27.3% |
| **one line changed** | .791 | 70.6% | 81.8% | 87.8% | 9.2% |
| nearest neighbour | .773 | 68.4% | 80.5% |  |  |
| Mahalanobis distance | .780 | 68.7% | 81.5% |  |  |
| the cookbook's own nanoTabPFN | .633 | 54.9% | 82.3% | 82.3% | 16.8% |
| the cookbook's own nanoTabPFN, by its third output | .733 | 54.9% | 82.3% | 82.3% | 14.7% |

- Both networks have three outputs, one for each kind and one for "neither". The baseline never learned to use the
  third (about 1 new row in 10,000 gets more than 1% there), but the order of those tiny numbers says something:
  AUROC .722. Against that the gain is still +.069 [+.045, +.093].
- The cookbook's own model, trained by its unchanged notebook, picks out newcomers better by its third output (.733)
  than by its doubt (.633). Against that output my changed model gains +.058 [+.032, +.086] and is ahead on 13 of 16
  tables. The output did get a little practice: in 3.4% of the cookbook's tables a new row happens to be of a kind
  without a labelled row. This model has only ever seen three columns, so it is no fair rival on accuracy.
- Letting the baseline say "neither" whenever it is less than 98% sure, the best cut-off on my development tables,
  raises a false alarm for 48% of the known rows. Being unsure is not the same as seeing a stranger.
- The changed model knows itself better, but it is still too sure: 77% on average and right 70.6% of the time. The
  baseline is 88% sure and right 59%.
- On wine grades, health risks, sleep states and volcano ratings, where one kind blends into the next, nothing in
  this test is much better than a coin flip.
- Five of the test tables have more than ten columns, more than either model saw in practice. The gain is +.079
  there and +.105 on the others.

## Two tables that left the plan

The first plan had 18 tables. I took two out before the test, because their kinds had been computed from their own
columns. Scored afterwards, they would have raised the gain from +.097 to +.116.

## Between and beyond

I had predicted that the gain comes from newcomers beyond the two known kinds, not from those between them, and it
does. My reason was only half right. I had written that the baseline is unsure between the two kinds and sure beyond
them. In fact it is sure and wrong in both places (48% and 55% of the newcomers). But between the kinds its doubt
still tells which rows are suspicious. Beyond them that doubt is little better than a coin flip.

## Rarer strangers

![Share of practice tables with a stranger](figures/share.png)

One practice table in a hundred with a stranger is almost enough: AUROC .694 without, .784 with 1%, .791 with 100%.
But at 1% the model hardly ever says "neither" out loud (1% of the newcomers). Whether it can tell depends on having
met strangers at all. How readily it says so depends on how common they were. `--share` in `src/train.py` sets it.

## The same line on the cookbook's kind of table

There the line makes the model careful. It is hardly ever sure and wrong any more (0.4%, from 17%), and it says
"neither" to 44% of the newcomers, but also to 14% of the known rows. Picking out newcomers it is no better: +.007
[-.023, +.038], nothing I can tell from zero. My tables add +.090 [+.055, +.123] to that.

In the cookbook's tables a stranger hardly looks strange: the plain distance to the nearest labelled row picks it
out with an AUROC of .62, in mine .93. On the toys of the [demo](https://pavanailabs.github.io/TabPFN-Door22/) the
model that practised there says "neither" in the gap between the two piles and still picks blue or orange beyond
them. On the real tables it is less tidy: it says "neither" to 44% of the newcomers between the known kinds and to
38% of those beyond.

## TabPFN-4

On 87 questions of the test it picks out newcomers with an AUROC of .789 once the made-up rows are in its table, as
well as my changed model (.789). It says "neither" to only 25% of the newcomers, my changed model to 47%. Made to
pick one of the two known kinds, TabPFN-4 is right more often than my small model: 89.8% against 87.6%, and 88.6%
with the made-up rows. My development tables were too kind to the trick: there the sure and wrong share fell from
72% to 18%.

Made-up background rows are an old idea for classifiers. Here it is the same idea as the one-line change, moved from
the practice tables to yours.

`make tabpfn4` asks TabPFN-4 again and needs a `TABPFN_TOKEN` in `.env`. The answers are saved, so there is nothing
left to ask until you move `results/answers/tabpfn4-*.csv` away. Then it prints the cost, and it spends nothing
until you add `GO=--go`.

## Penguins

![Two maps of the same penguins](figures/penguins.png)

Adelies and Chinstraps are labelled, then 20 Gentoos arrive. This is one of my development tables, drawn from two of
its four columns. With all four the baseline goes wrong less often, on about 61% of the Gentoos over ten draws and
five training runs. The changed model says "neither" to every Gentoo there.

## Training

The layers, the optimiser and its settings are the lesson's, plus the gradient clipping of the cookbook's
from-scratch notebook. With width 96 and three layers (487,000 numbers) the network sits between the lesson's small
and large models. The practice tables start from that notebook's random network. There the kinds are slices of one
random function. In mine every kind is a cloud of its own.

Training one model took 119 to 211 seconds on the MacBook, depending on what else it was doing, and 162 to 165
seconds on Colab's free T4. Another GPU gives slightly different weights: trained there, seed 0 averages .786
(baseline) and .921 (changed) on the five development tables, against .806 and .921 on the MacBook. `make course`
runs the course's two notebooks as published (10 minutes, output in [`results/course`](results/course)). `make
bayes` trains the networks of the small world (about 20 minutes). `make extra` trains the 14 models behind the rarer
strangers and the cookbook's kind of table. After that and `make course`, `make test ALL=1` scores them too.

| File | What it does |
|---|---|
| `src/tables.py` | makes the practice tables |
| `src/model.py` | the network |
| `src/train.py` | the training loop, with the one line |
| `src/bayes.py` | the small world, its formula and its networks |
| `src/find_tables.py`, `tables.csv` | which OpenML tables are in the test, and why the others are not |
| `src/realdata.py`, `src/score.py`, `src/evaluate.py` | the questions, the simple rivals, the saved answers |
| `src/tabpfn4.py` | the same questions for TabPFN-4 through the API |
| `src/measure.py`, `src/report.py`, `src/figures.py` | the numbers, the report, the figures |
| `src/course.py` | runs the course's two notebooks as published |
| `docs/`, `src/export.py` | the demo; `nano.c` is the network's forward pass, compiled to WebAssembly |

## What I tried on the way

This list was on the development tables, one seed each.

- 10,000 steps instead of 3,000, a fourth layer, up to 20 columns in practice: no clear gain.
- More hidden causes, more noise, kinds closer together: none. Giving every kind a shift of its own in each column
  helped a little, most on the table whose columns are tightly related.
- More than two known kinds, by asking about every pair and combining the answers. It spots newcomers (AUROC .88),
  but it learned a new kind from its first label no faster than the baseline, so I left it out.
- A mistake worth knowing about: my first sampler took the new rows from what was left after choosing the labelled
  ones, so strangers piled up in tables with many labelled rows. I found it before the test. Detection did not
  change after the fix, but how readily the model says "neither" did. That is the prior at work.

After the test I also tried size: both models at eight times the numbers (width 192, six layers, 3.7 million), one
seed, the same 3,000 steps, about 12 minutes each. At the usual learning rate the changed model learned nothing, so
both ran at 3e-4: `train("neither", width=192, layers=6, lr=3e-4)`. On the 16 test tables the bigger baseline has
the same blind spot: sure and wrong about 50.0% of the newcomers, against 49.3% for the small one with the same
seed, and no better at picking them out (AUROC .687 against .694). The bigger changed model gains a little, .797
against .789, where the five seeds of the small one run from .788 to .796. What the baseline lacks is in its
practice tables, not in its size.
