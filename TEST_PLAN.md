# Test plan

Written and committed before any model was scored on a test table.

## Question

Two kinds of thing are labelled in a table. New rows arrive, and some are of a third kind that
nobody labelled. Does nanoTabPFN notice them better after the change than before?

## Models

- **baseline**: nanoTabPFN trained on practice tables. New rows of a hidden kind are left out of the loss.
- **neither**: the same tables, first weights and steps. The right answer for those rows is "neither".
- Five seeds of each. 3 layers, width 96, 3,000 steps of 32 practice tables with 10 to 60 labelled rows,
  30 new rows and 2 to 10 columns.
- Every practice table hides a third kind, and on average one new row in three belongs to it. That is
  also the share of newcomers in this test. I chose it to match, and it helps measures 2, 4 and 5. Measure 1
  hardly depends on it: in trial runs on the development tables one in six gave the same AUROC (.917 against
  .918, one seed each).
- **both, on the cookbook's kind of practice table**, three seeds. There all kinds are slices of one cloud of
  points, cut up by a random function. In my practice tables every kind is a cloud of its own.
- Settings were chosen on five development tables: penguins, iris, wine, seeds and vehicle.

## Tables

`src/find_tables.py` lists every active OpenML table with 100 to 100,000 rows, 2 to 20 columns, all
of them numbers, nothing missing, and 3 to 26 kinds. Out go

- the development tables
- copies, and sister tables with the same measurements on other images or wines (the first one stays)
- tables whose rows were made up by a program, by the rules of a game or for an experiment
- tables whose kinds were computed from their own columns by a formula or a program
- tables without a description, or whose rows I could not trace to a source
- tables whose kinds are years or price moves
- tables that hide missing values behind a number
- tables with fewer than three kinds of at least 30 rows

That leaves 16. `tables.csv` has the reason for every one of the 163. Five of the 16 have more than the
ten columns that the models practised on.

Rows with the same numbers and the same kind are kept once, so that no row is both labelled and asked about.
Where the same numbers occur under two kinds, both stay. JapaneseVowels loses the two columns that only
number its recordings and their frames.

## Questions put to the models

For each table: every pair of known kinds with every third kind as the newcomer, each with at least
30 rows, and a random 30 of these tasks where there are more. For each task, 10 random draws of 20
labelled rows of each known kind, and 10 new rows of each of the three kinds.

## Measures

Draws are averaged within a task, tasks within a table, and the 16 tables count equally.

1. **Main: AUROC of newcomers against the other new rows.** The baseline is scored by its doubt, one minus
   the probability of its best guess. The changed model is scored by its probability of "neither".
2. Right answers among all new rows, where the right answer for a newcomer is "neither". The baseline cannot
   get more than two thirds, so this is not the headline.
3. Accuracy on rows of the known kinds when both must pick a known kind: what does the change cost?
4. False alarms, newcomers caught, and newcomers given a known kind with more than 90% certainty
   ("sure and wrong").
5. How sure the model is of its answer, on average. An honest model is right as often as it is sure, so this
   should be close to measure 2.

95% intervals come from drawing the 16 tables again 10,000 times, on the average over seeds.

## What I expect

1. The main gain is above zero and so is its whole interval.
2. The gain is larger where the newcomer lies beyond the two known kinds than where it lies between them:
   on the tables that have both, the difference is above zero and so is its whole interval. Between them the
   baseline is unsure already. Beyond them it is far from its border, and so it is sure. Between means that
   the middle of the newcomers, projected on the line through the middles of the two known kinds, falls
   between those two. Columns are first divided by their spread, each of the three kinds counting the same.
   If the difference is above zero but its interval includes zero, this stays undecided.
3. Accuracy on known kinds stays within one point of the baseline.
4. Nearest neighbour and Mahalanobis distance do one thing, spotting strangers, and are good at it. I don't
   expect to beat them, only to keep up: behind neither of them by more than 0.03 AUROC or 3 points of right
   answers.
5. The line alone is not enough. It gives the model a word for strangers, but the practice tables have to show
   it what a stranger looks like. In the cookbook's kind of table a stranger hardly looks strange: the plain
   distance to the nearest labelled row picks it out with an AUROC of .62, in my tables .93. So the same line
   should gain less there: the gain on my tables minus the gain on the cookbook's is above zero, and so is its
   whole interval.
6. TabPFN-4, asked to choose between the two known kinds, is sure and wrong about more than half of the
   newcomers. With 40 made-up rows labelled "neither" added to its table, that share at least halves and its
   AUROC rises.

If 1 fails, the change does not work on real tables. If 2 fails, my explanation of why it works is wrong.
`src/report.py` checks all six and writes down which ones held.

## For comparison

- The baseline again, allowed to say "neither" whenever its best guess is less than 98% certain. That is the
  cut-off with the most right answers on the development tables.
- Nearest neighbour, Mahalanobis distance, local outlier factor and isolation forest, from the labelled rows only.
  The first two get a threshold by leaving out each labelled row in turn, set for 5% false alarms.
- The baseline's third output, its probability of "neither". That was never the right answer while it practised,
  so it stays close to zero, but its order may still say something. On the development tables it did a little
  better than doubt (.79 against .77).
- The cookbook's own nanoTabPFN, trained by its unchanged notebook, scored by its doubt and by its third output.
  It practised on tables with three columns only.
- TabPFN-4 through the API, on the first draw of up to six tasks per table: as it is, scored by its doubt, and
  with 40 made-up rows in its table, scored by its probability of "neither". The made-up rows take every
  column on its own from a normal distribution around the labelled rows' mean, twice as wide as they are.

Also run on the test tables, to describe and not to choose: the changed arm with a hidden kind in only 1, 3,
10 and 30% of its practice tables, two seeds.
