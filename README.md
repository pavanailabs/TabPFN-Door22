# The third bin

A nanoTabPFN that can say "neither". Entry for door 22 of the Advent of TabPFN-4, Train Your Own nanoTabPFN.

**[Drag the star yourself](https://pavanailabs.github.io/TabPFN-Door22/)**, both models run in your browser ·
[notebook that trains both](third_bin.ipynb)

Sprout's sorting machine has a bin for balls and a bin for blocks. Then a star turns up, and the machine says
"block, 99% sure". Inside is a nanoTabPFN, a tiny neural network that reads a table in which some rows have a label
and fills in the rest. In all the made-up tables it practised on, the right answer was one of the two labelled
kinds, so it can't believe in anything else.

I changed one line of its training. In every practice table a third kind hides among the new rows, and nobody
labelled it. The baseline skips those rows. The changed model has to answer "neither".

![Two maps of the same patients](figures/patients.png)

It matters outside the workshop too. These are blood tests of thyroid patients: 20 with a normal thyroid and 20 with
an overactive one are labelled. Then patients with an underactive one arrive. The baseline calls all 20 of them
normal and is more than 90% sure every time. The changed model says "neither" to all 20. The picture uses two of the
five tests, the pair that shows it best. With all five, over ten random draws and five training runs, the baseline
calls every one of these patients normal and is never less than 97% sure. The changed model says "neither" to 93% of
them and is more than 90% sure of a wrong kind for 0.4%. It also says "neither" to 9% of the patients it should
know. (It is a teaching model, not a medical tool.)

This is the table with the largest gain, picked after the test. The fair picture is the average over the 16 real
tables that I had used for nothing else. There the changed model picks out newcomers better on every one (AUROC .791
on average, against .694; 0.5 is a coin flip, 1 is perfect). The baseline is more than 90% sure of a wrong kind for
49% of them, the changed model for 9%. It still tells the two known kinds apart as well as before, but there is a
price: it also calls 8% of their rows "neither".

## The change

I started with the course's lesson and the cookbook's from-scratch notebook, run as published (their output is in
[`results/course`](results/course)). The baseline is my own copy of that nanoTabPFN with practice tables that
contain strangers. Then I changed what counts as the right answer for them:

```diff
 stranger = answer == NEITHER
-answer[stranger] = IGNORE   # skip it
+answer[stranger] = NEITHER  # say so
```

The new line looks as if it does nothing, and that is the point: the practice tables know which rows are strangers,
and the baseline is told to skip them. In [`src/train.py`](src/train.py) it is one line with a switch, so both
models run the same code on the same practice tables, from the same first weights, for the same 3,000 steps: about
three minutes each on a MacBook Pro (M5 Pro).

![Both models while they practise, from the video](figures/practice.gif)

The layers, the optimiser and its settings are the lesson's, plus the gradient clipping of the cookbook's
from-scratch notebook. With width 96 and three layers (487,000 numbers) the network sits between the lesson's small
and large models. The practice tables start from that notebook's random network too. There the kinds are slices of
one random function. In mine every kind is a cloud of its own.

So two things differ from the course, the tables and the line, and neither is enough alone. Picking out newcomers,
the cookbook's kind of table scores .695, the line alone .702, my tables alone .694, and both together .791. The
baseline everywhere below is "my tables alone", so the two models I compare differ in the line and nothing else.
More in [A word is not enough](#a-word-is-not-enough).

## How it compares

16 real tables from OpenML, none of them used for any choice. The measures and six expectations were committed
first, in [`TEST_PLAN.md`](TEST_PLAN.md). Five of the six held. (The first plan had 18 tables. I took two out before
the test, because their kinds had been computed from their own columns. Scored afterwards, they would have raised
the gain from +.097 to +.116. The [report](results/report.md) has their scores.)

Two kinds are labelled, 20 rows each. Then come 10 new rows of each, and 10 of a third kind. 309 such tasks, 10
random draws each, five seeds per model. Brackets hold 95% intervals, from resampling the 16 tables.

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

![One line per table](figures/tables.png)

| I expected | What happened |
|---|---|
| It picks out newcomers better | **Yes.** AUROC .694 to .791, +.097 [+.076, +.123], better on 16 of 16 tables |
| More so where the newcomer lies beyond the two known kinds than between them | **Yes.** +.204 [+.154, +.255] beyond, +.008 [-.027, +.039] between; difference +.196 [+.132, +.263] |
| It tells the two known kinds apart as well as before, when it must pick one | **Yes.** 0.0 [-0.1, +0.1] points. With its real answer it is right on 81.8% of the known rows instead of 87.8%, because some go to the third bin |
| It keeps up with the two distance checks | **Yes.** AUROC +.019 [-.001, +.037] against nearest neighbour, +.011 [-.003, +.028] against Mahalanobis |
| The line alone is not enough: it gains less on the cookbook's kind of practice table | **Yes.** There the line brings +.007 [-.023, +.038]; my tables add +.090 [+.055, +.123] |
| TabPFN-4 is sure and wrong about more than half of the newcomers, and 40 made-up strangers at least halve that | **No.** It is 48%, and 27% with them. The direction is right, the size is not |

The second expectation tests my explanation. The prediction held: picking out newcomers beyond the two known kinds
goes from .581 to .785, between them it stays where it was (.768 and .776). My reason for it was only half right. I
had written that the baseline is unsure between the two kinds and sure beyond them. In fact it is sure and wrong in
both places (48% and 55% of the newcomers). But between the kinds its doubt still tells which rows are suspicious.
Beyond them that doubt is little better than a coin flip.

The blood tests show both sides. Patients with an underactive thyroid lie beyond the normal ones, away from the
overactive ones. Label the two illnesses instead, let normal patients arrive, and the newcomers lie in between.
There the baseline's doubt picks them out better than my changed model does (.995 against .901).

Four more things the [report](results/report.md) shows:

- Both networks have three outputs, one for each kind and one for "neither". The baseline never learned to use the
  third (about 1 new row in 10,000 gets more than 1% there), but the order of those tiny numbers says something:
  AUROC .722. Against that the gain is still +.069 [+.045, +.093].
- The cookbook's own model, trained by its unchanged notebook, picks out newcomers better by its third output (.733)
  than by its doubt (.633). Against that output my changed model gains +.058 [+.032, +.086] and is ahead on 13 of 16
  tables. The output did get a little practice: in 3.4% of the cookbook's tables a new row happens to be of a kind
  without a labelled row. (This model has only ever seen three columns, so it is no fair rival on accuracy.)
- Letting the baseline say "neither" whenever it is less than 98% sure, the best cut-off on my development tables,
  raises a false alarm for 48% of the known rows. Being unsure is not the same as seeing a stranger.
- The changed model knows itself better, but it is still too sure: 77% on average and right 70.6% of the time. The
  baseline is 88% sure and right 59%.

## Why it works: zero is not almost zero

A TabPFN never trains on your table. It practises on made-up ones, and what it met there is what it can believe
later. The papers call that its prior. If "neither" was never the right answer, it starts at zero, and no row,
however odd, can lift a belief off zero. If it was the right answer now and then, one odd row is enough.

This can be checked. In a small world (two columns, round clouds) Bayes' rule gives the exact answer on paper. I
trained both kinds of nanoTabPFN in that world:

![Formula and network side by side](figures/bayes.png)

I compared them on 4,000 tables that neither network had seen, with strangers among the new rows. The baseline
agrees with the formula for a world without strangers on 99.1% of the new rows, the changed model with the formula
for a world with them on 98.7%. So the baseline isn't broken. It is right, about a world without strangers.

The real tables tell the same story when I make strangers rarer in practice:

![Share of practice tables with a stranger](figures/share.png)

One practice table in a hundred with a stranger is almost enough: AUROC .694 without, .784 with 1%, .791 with 100%.
But at 1% the model hardly ever says "neither" out loud (1% of the newcomers). Whether it can tell depends on having
met strangers at all. How readily it says so depends on how common they were.

## A word is not enough

The line gives the model a word for strangers. The practice tables teach it what the word means. I made the same
change on the cookbook's kind of practice table, where all kinds are slices of one cloud of points:

![Both kinds of practice table](figures/practice-tables.png)

| Picks out newcomers (AUROC) | baseline | one line changed |
|---|---:|---:|
| practised on the cookbook's kind of table | .695 | .702 |
| practised on mine | .694 | **.791** |

On the cookbook's kind of table the line makes the model careful. It is hardly ever sure and wrong any more (0.4%,
from 17%), and it says "neither" to 44% of the newcomers, but also to 14% of the known rows. Picking out newcomers
it is no better: +.007 [-.023, +.038], nothing I can tell from zero. My tables add +.090 [+.055, +.123] to that.

In the cookbook's tables a stranger hardly looks strange: the plain distance to the nearest labelled row picks it
out with an AUROC of .62, in mine .93. On the toys of the [demo](https://pavanailabs.github.io/TabPFN-Door22/) the
model that practised there says "neither" in the gap between the two piles and still picks blue or orange beyond
them. On the real tables it is less tidy: it says "neither" to 44% of the newcomers between the known kinds and to
38% of those beyond.

## The full-size TabPFN-4 has the same blind spot

TabPFN-4 is the real thing, and I asked it the same question: which of these two kinds? So it picks one. Of the
patients with an underactive thyroid it calls 10 of 10 normal and is never less than 99% sure (one draw). I can't
retrain it. But it learns from the table it is given, so the strangers can go there: 40 made-up rows scattered
around the labelled ones, labelled "neither". Then it says "neither" to 9 of those patients.

Real penguins show both. 20 Adelies and 20 Chinstraps are labelled, then 20 Gentoos arrive. First my two small
models, then TabPFN-4 without and with the made-up rows:

![Two maps of the same penguins](figures/penguins.png)

![TabPFN-4 with and without made-up strangers](figures/tabpfn4.png)

(Again two columns, so that it can be drawn. With all four the small baseline goes wrong less often, on about 61% of
the Gentoos over ten draws and five training runs.)

On 87 of the test's questions TabPFN-4 is more than 90% sure of a wrong kind for 48% of the newcomers, as often as
my small baseline (49%). With the made-up rows that falls to 27%, and it picks out newcomers as well as my changed
model (AUROC .789 and .789). So the trick helps, but less than I had predicted. The penguins are one of my
development tables, and those were too kind to it: there the share fell from 72% to 18%. On the test it says
"neither" to only 25% of the newcomers, my changed model to 47%. Made to pick one of the two known kinds, TabPFN-4
is right more often than my small model: 89.8% against 87.6%, and 88.6% with the made-up rows.

That takes a few lines and no training (`with_strangers` in [`src/tabpfn4.py`](src/tabpfn4.py)). Made-up background
rows are an old trick for classifiers. Here it is the same idea as the one-line change, moved from the practice
tables to yours.

## What it can't do

- It is no better at spotting strangers than a plain distance check. Against Mahalanobis distance the difference in
  AUROC is +.011 [-.003, +.028]. What the network adds is a probability for each of the three answers, no threshold
  to set, and slightly more right answers (70.6% against 68.7%).
- It misses half of the newcomers: it says "neither" to 48% of them. And it says so wrongly to 8% of the known rows,
  so it is right on 81.8% of those, where the baseline is right on 87.8%. On wine grades, health risks, sleep states
  and volcano ratings, where one kind blends into the next, nothing in this test is much better than a coin flip.
- It expects strangers as often as it met them: one new row in three, as in this test. In a table with few strangers
  it would raise too many alarms: if fewer than about one new row in nine is a newcomer, the baseline, which never
  says "neither", gives more right answers. `--share` in `src/train.py` changes that, but then you have to train
  again.
- Two known kinds, numbers only, and practice tables with 10 to 60 labelled rows and at most ten columns. Five of
  the test tables have more columns. The gain is +.079 there and +.105 on the others.

## Run it

Python 3.12 and [uv](https://github.com/astral-sh/uv). The weights of both models (all five seeds) and every saved
answer are in the repo.

```
make setup
make report     # 1 minute: the tables and figures from the saved answers, no training and no key
make demo       # the browser demo on http://localhost:8022
make train      # 25 minutes: both models, five seeds each
make test       # 3 minutes: score them on the 16 tables, fetched from OpenML
```

Training one model took 119 to 211 seconds on the MacBook, depending on what else it was doing, and doing it again
on the same machine gives exactly the same weights. The code uses a CUDA or Apple GPU if there is one, but I only
timed the Mac. `make course` takes 10 minutes and `make bayes` about 20. `make extra` trains the 14 models behind
the rarer strangers in [Why it works](#why-it-works-zero-is-not-almost-zero) and the table in [A word is not
enough](#a-word-is-not-enough). After that and `make course`, `make test ALL=1` scores them too.

`make tabpfn4` asks TabPFN-4 and needs a `TABPFN_TOKEN` in `.env`. Its answers are saved as well, so there is
nothing left to ask until you move `results/answers/tabpfn4-*.csv` away. Then it prints the cost, and it spends
nothing until you add `GO=--go`.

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

All of this was on the development tables, one seed each.

- 10,000 steps instead of 3,000, a fourth layer, up to 20 columns in practice: no clear gain.
- More hidden causes, more noise, kinds closer together: none. Giving every kind a shift of its own in each column
  helped a little, most on the table whose columns are tightly related.
- More than two known kinds, by asking about every pair and combining the answers. It spots newcomers (AUROC .88),
  but it learned a new kind from its first label no faster than the baseline, so I left it out.
- A mistake worth knowing about: my first sampler took the new rows from what was left after choosing the labelled
  ones, so strangers piled up in tables with many labelled rows. I found it before the test. Detection did not
  change after the fix, but how readily the model says "neither" did. That is the prior at work.

## Related work

- [TabPFN](https://arxiv.org/abs/2207.01848) (Hollmann et al.), the model this is a miniature of.
- [Realistic Evaluation of TabPFN v2 in Open Environments](https://arxiv.org/abs/2505.16226) (Cheng et al.) leaves
  out one class and measures how well TabPFN v2's confidence gives it away, on four tables. That is the test my
  baseline takes here.
- [FoMo-0D](https://arxiv.org/abs/2409.05672) (Shen, Wen, Akoglu) and its successor
  [OutFormer](https://arxiv.org/abs/2602.03018) (Ding et al.) are prior-fitted networks that spot outliers among
  rows of one normal kind, without labels.
- [Outlier Exposure](https://arxiv.org/abs/1812.04606) (Hendrycks et al.) shows image and text classifiers examples
  of other things during training. *Toward Open Set Recognition* (Scheirer et al., 2013) named the problem.

I found no earlier prior-fitted network trained to answer "neither" next to the known kinds.

## Licence

Apache-2.0. The layer design follows [automl/nanoTabPFN](https://github.com/automl/nanoTabPFN) (Apache-2.0). The two
[cookbook](https://github.com/PriorLabs/tabpfn-cookbook) notebooks are fetched when needed and not copied;
`random_network` and `slices` in `src/tables.py` follow the table maker of the from-scratch one. The real tables
come from OpenML under their own licences. The repo holds only the few rows that the demo draws, from Palmer
Penguins (CC0), Iris (CC BY 4.0) and the [thyroid table](https://archive.ics.uci.edu/dataset/102/thyroid+disease) of
Coomans and colleagues (CC BY 4.0).
