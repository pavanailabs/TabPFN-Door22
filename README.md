# The third bin

A nanoTabPFN that can say "neither". Entry for door 22 of the Advent of TabPFN-4, Train Your Own nanoTabPFN.

**[Drag the star yourself](https://pavanailabs.github.io/TabPFN-Door22/)**, both models run in your browser ·
[3-minute video](https://youtu.be/sySllv8X4UA) · [notebook that trains both](third_bin.ipynb)

Sprout's sorting machine has a bin for balls and a bin for blocks. Then a star turns up, and the machine says
"block, 99% sure". Inside is a nanoTabPFN, a tiny neural network that reads a table in which some rows have a label
and fills in the rest. In all the made-up tables it practised on, the right answer was one of the two labelled
kinds, so it can't believe in anything else.

So I made practice tables in which a third kind hides among the new rows, without a label, and trained two
nanoTabPFNs on them. They differ in one line. The baseline skips the hidden kind. The other model has to answer
"neither".

![Two maps of the same patients](figures/patients.png)

It matters outside the workshop too. These are blood tests of thyroid patients. 20 with a normal thyroid and 20 with
an overactive one are labelled. Then 20 with an underactive one arrive, an illness nobody told the model about. The
baseline calls every one of them normal and is more than 90% sure. The model with the changed line says "neither" to
all 20.

(The picture uses two of the table's five blood tests, the pair that shows it best. With all five, over ten random
draws and five training runs, the baseline still calls every one of these patients normal, never less than 97% sure.
The changed model says "neither" to 93% of them, and to 9% of the patients it should know. I picked this table after
the test because its gain is the largest. The average over all 16 is [below](#how-it-compares). And this is a
teaching model, not a medical tool.)

## How it works: zero is not almost zero

Every cell of the table becomes a small list of numbers. Then, three times over, each cell looks around: first along
its own row, then down its column at the labelled rows. This looking is called attention. In the end the empty label
cell of a new row holds the answer, a probability for each kind.

A TabPFN never trains on your table. How to look, and what to make of it, it learned from made-up tables, 96,000 of
them here. What it met there is what it can believe later. The papers call that its prior. If "neither" was never
the right answer, it starts at zero, and no row, however odd, can lift a belief off zero. If it was the right answer
now and then, one odd row is enough.

This can be checked. In a small world (two columns, round clouds) Bayes' rule gives the exact answer on paper. I
trained both kinds of nanoTabPFN in that world, and each gives the same answer as the formula for its own world on
about 99% of new rows (99.1% and 98.7%):

![Formula and network side by side](figures/bayes.png)

So the baseline isn't broken. It is right, about a world without strangers.

## The change

```diff
 stranger = answer == NEITHER
-answer[stranger] = IGNORE   # skip it
+answer[stranger] = NEITHER  # say so
```

The practice tables know which rows are strangers, and the baseline is told to skip them. In
[`src/train.py`](src/train.py) it is one line with a switch, so both models run the same code on the same practice
tables, from the same first weights, for the same 3,000 steps: about three minutes each on a MacBook Pro (M5 Pro) or
a free Colab GPU (T4). The network and its training settings are the course's, in a size between the lesson's small
and large models.

![Both models while they practise, from the video](figures/practice.gif)

**A word is not enough.** The line alone, on the cookbook's kind of practice table, does nothing for picking out
newcomers:

| Picks out newcomers (AUROC) | baseline | one line changed |
|---|---:|---:|
| practised on the cookbook's kind of table | .695 | .702 |
| practised on mine | .694 | **.791** |

In the cookbook's tables all kinds are slices of one cloud of points, so a stranger hardly looks strange. So I made
tables in which every kind is a cloud of its own:

![Both kinds of practice table](figures/practice-tables.png)

The line gives the model a word for strangers. The practice tables teach it what the word means. "Baseline" in the
rest of this page is the model that practised on my tables without the line, so the two models I compare differ in
the line and nothing else.

## How it compares

16 real tables from OpenML, none of them used for any choice. Two kinds are labelled, 20 rows each. Then come 10 new
rows of each, and 10 of a third kind. 309 such tasks, ten random draws each, five seeds per model.

| | Picks out newcomers (AUROC) | Sure and wrong about a newcomer | Right on known kinds | Right answers in all |
|---|---:|---:|---:|---:|
| the cookbook's own nanoTabPFN | .633 | 16.8% | 82.3% | 54.9% |
| baseline | .694 | 49.2% | 87.8% | 58.6% |
| **one line changed** | .791 | 9.2% | 81.8% | 70.6% |
| a plain distance check (Mahalanobis) | .780 |  | 81.5% | 68.7% |

AUROC says how well the new rows are sorted into known kinds and strangers: 0.5 is a coin flip, 1 is perfect. "Sure"
is more than 90%. Three things to keep in mind:

- The cookbook's own model is sure and wrong less often than my baseline because it is seldom sure at all. It is
  sure and right about 34% of the known rows, my baseline about 68%, the changed model about 42%.
- While the models practised, one new row in three was a stranger, the same share as in this test. I chose it to
  match, and that flatters the changed model. With strangers in only 30% of the practice tables it picks out
  newcomers just as well (.791, two seeds), but it is sure and wrong about 22% of them, not 9%.
- A model that can't say "neither" can't be right about more than two thirds of these rows.

![One line per table](figures/tables.png)

I had written down six expectations before the test, in [`TEST_PLAN.md`](TEST_PLAN.md). Five held:

| I expected | What happened |
|---|---|
| It picks out newcomers better | **Yes.** AUROC .694 to .791, +.097 [+.076, +.123], better on 16 of 16 tables |
| More so where the newcomer lies beyond the two known kinds than between them | **Yes.** +.204 [+.154, +.255] beyond, +.008 [-.027, +.039] between; difference +.196 [+.132, +.263] |
| It tells the two known kinds apart as well as before, when it must pick one | **Yes.** 0.0 [-0.1, +0.1] points. With its real answer it is right on 81.8% of the known rows instead of 87.8%, because some go to the third bin |
| It keeps up with the two distance checks | **Yes.** AUROC +.019 [-.001, +.037] against nearest neighbour, +.011 [-.003, +.028] against Mahalanobis |
| The line alone is not enough: it gains less on the cookbook's kind of practice table | **Yes.** There the line brings +.007 [-.023, +.038]; my tables add +.090 [+.055, +.123] |
| TabPFN-4 is sure and wrong about more than half of the newcomers, and 40 made-up strangers at least halve that | **No.** It is 48%, and 27% with them. The direction is right, the size is not |

The gain comes from newcomers beyond the two known kinds (.581 to .785), like the patients above. Between the known
kinds the baseline is just as sure and wrong, but its doubt still tells which rows are suspicious, and my change
adds nothing (.768 to .776). The blood tests show that side too: label the two illnesses, let the normal patients
arrive, and the baseline's doubt picks them out better than my model does (.995 against .901).

A baseline has a third output as well, which it never learned to use. The order of its tiny numbers still says
something: .722 for the baseline, .733 for the cookbook's own model. Against those the gain is smaller but clear,
+.069 [+.045, +.093] and +.058 [+.032, +.086].

## The full-size TabPFN-4 has the same blind spot

I asked TabPFN-4 the same question about the same 20 patients: which of these two kinds? It calls all 20 normal,
never less than 99% sure. I can't retrain it. But it learns from the table it is given, so the strangers can go
there: 40 made-up rows scattered around the labelled ones, labelled "neither". Now it says "neither" to all 20:

![TabPFN-4 with and without made-up strangers](figures/tabpfn4.png)

That is with the picture's two blood tests. With all five it calls 10 of 10 patients normal, never less than 99%
sure, and with the made-up rows it says "neither" to 9 of them.

It takes a few lines and no training (`with_strangers` in [`src/tabpfn4.py`](src/tabpfn4.py)), but it does not
always work this well. On 87 of the test's questions TabPFN-4 is sure and wrong about 48% of the newcomers, and
still about 27% with the made-up rows. I had predicted at least a halving.

## What it can't do

- A plain distance check spots strangers about as well (Mahalanobis: .780 against .791). What the network adds is a
  probability for each of the three answers, with no threshold to set, and slightly more right answers.
- It misses half of the newcomers (it says "neither" to 48% of them), and it wrongly says "neither" to 8% of the
  known rows. If fewer than about one new row in nine is a newcomer, the baseline gives more right answers.
- Two known kinds, numbers only, at most ten columns and 60 labelled rows in practice.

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

Training again on the same machine gives exactly the same weights. The code uses a CUDA or Apple GPU if there is
one. The times above are from the Mac. The [notebook](third_bin.ipynb) trains one pair, and all of it runs in about
six minutes on Colab's free T4.

More: [every number with its interval](results/report.md) · [the test plan](TEST_PLAN.md) · [details, other
baselines, and what I tried on the way](DETAILS.md)

## Related work

[TabPFN](https://arxiv.org/abs/2207.01848) (Hollmann et al.) is the model this is a miniature of. [Cheng et
al.](https://arxiv.org/abs/2505.16226) measure how well TabPFN v2's confidence gives away a left-out class, the test
my baseline takes here. [FoMo-0D](https://arxiv.org/abs/2409.05672) and
[OutFormer](https://arxiv.org/abs/2602.03018) are prior-fitted networks that spot outliers among rows of one normal
kind, without labels. [Outlier Exposure](https://arxiv.org/abs/1812.04606) (Hendrycks et al.) shows classifiers
examples of other things during training, and *Toward Open Set Recognition* (Scheirer et al., 2013) named the
problem. I found no earlier prior-fitted network trained to answer "neither" next to the known kinds.

## Licence

Apache-2.0. The layer design follows [automl/nanoTabPFN](https://github.com/automl/nanoTabPFN) (Apache-2.0). The two
[cookbook](https://github.com/PriorLabs/tabpfn-cookbook) notebooks are fetched when needed and not copied;
`random_network` and `slices` in `src/tables.py` follow the table maker of the from-scratch one. The real tables
come from OpenML under their own licences. The repo holds only the few rows that the demo draws, from Palmer
Penguins (CC0), Iris (CC BY 4.0) and the [thyroid table](https://archive.ics.uci.edu/dataset/102/thyroid+disease) of
Coomans and colleagues (CC BY 4.0).
