# Results on 5 development tables

24 tasks, 10 draws each. Averages over 5 seeds of baseline and neither, 3 on the cookbook's kind of table and one cookbook model, which practised on 3 columns only. Every table counts equally. Brackets hold 95% intervals, from resampling the tables 10,000 times. AUROC: 0.5 is a coin flip, 1 is perfect. The last column was added after the test. Made by `src/report.py` from `results/answers/`.

| | AUROC, newcomers | right answers | how sure, on average | right on known kinds | the same, if it must pick one | false alarms | newcomers caught | newcomers, sure and wrong | known rows, sure and right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.769 | 63.8% | 94.3% | 95.8% | 95.8% | 0.0% | 0.0% | 75.0% | 86.4% |
| baseline, "neither" when in doubt | 0.769 | 67.0% |  | 74.1% | 95.8% | 25.9% | 53.0% | 47.0% | 74.1% |
| baseline, its third output | 0.792 | 63.8% | 94.3% | 95.8% | 95.8% | 0.0% | 0.0% | 75.0% | 86.4% |
| **neither** | 0.924 | 84.3% | 83.6% | 90.9% | 95.7% | 5.9% | 70.9% | 5.1% | 59.1% |
| baseline, cookbook's kind of table | 0.782 | 62.8% | 86.1% | 94.2% | 94.2% | 0.0% | 0.0% | 37.0% | 68.2% |
| neither, cookbook's kind of table | 0.705 | 71.0% | 63.7% | 84.3% | 94.7% | 12.6% | 44.5% | 2.2% | 5.4% |
| the cookbook's own model, its doubt | 0.706 | 60.0% | 85.0% | 90.1% | 90.1% | 0.0% | 0.0% | 30.8% | 62.6% |
| the cookbook's own model, its third output | 0.774 | 60.0% | 83.9% | 90.1% | 90.1% | 0.0% | 0.0% | 26.4% | 60.2% |
| nearest neighbour | 0.906 | 80.8% |  | 87.3% |  | 7.8% | 67.8% |  |  |
| Mahalanobis | 0.925 | 84.4% |  | 90.3% |  | 6.3% | 72.5% |  |  |
| local outlier factor | 0.868 | 75.9% |  | 91.3% |  | 3.2% | 45.1% |  |  |
| isolation forest | 0.854 | 68.3% |  | 57.3% |  | 39.3% | 90.3% |  |  |

"Its third output" is the probability a baseline gives to an answer that was never right, or hardly ever, while it practised. It stays close to zero, but its order says something. Against it the changed model gains +0.132 [+0.095, +0.165] AUROC. Against the third output of the cookbook's own model it gains +0.150 [+0.067, +0.247], ahead on 5 of 5 tables.

## What I expected, and what happened

1. AUROC of newcomers: +0.155 [+0.100, +0.209], ahead on 5 of 5 tables. baseline 0.749 to 0.806 over its seeds; neither 0.921 to 0.927 over its seeds. **As expected.**
2. The gain where the newcomer lies beyond the known kinds is +0.235 [+0.139, +0.331], between them +0.060 [+0.020, +0.112]. Difference on the 4 tables that have both: +0.177 [+0.039, +0.315]. **As expected.**
3. Right on known kinds when both must pick one: -0.1 [-0.4, +0.1] points. With its real answer, where a false alarm counts as wrong: -4.8 [-6.5, -3.5] points. **As expected.**
4. The changed model against nearest neighbour +0.018 [+0.011, +0.024] AUROC and +3.5 [+2.1, +5.0] points of right answers; against Mahalanobis -0.002 [-0.007, +0.004] AUROC and -0.2 [-2.4, +2.3] points of right answers. **As expected.**
5. The same line on the cookbook's kind of practice table: -0.077 [-0.157, +0.002] AUROC. My tables add +0.232 [+0.152, +0.324] to that. **As expected.**
6. TabPFN-4 is sure and wrong about 72.2% of the newcomers, with 40 made-up strangers in its table 18.2%. AUROC +0.093 [+0.031, +0.154]. **As expected.**

| AUROC, by where the newcomer lies | tasks | baseline | neither | nearest neighbour | Mahalanobis | baseline, sure and wrong | neither, sure and wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| between the known kinds | 10 | 0.846 | 0.906 | 0.875 | 0.902 | 73.5% | 7.7% |
| beyond the known kinds | 14 | 0.690 | 0.925 | 0.915 | 0.932 | 75.6% | 4.4% |

The two columns on the right were not planned. I added them after the test, to check the reason I gave for the second expectation.

The same split for practice on the cookbook's kind of table: between the known kinds the line changes AUROC by -0.003 [-0.098, +0.104] and the model says "neither" to 62.0% of the newcomers; beyond the known kinds the line changes AUROC by -0.102 [-0.246, +0.018] and the model says "neither" to 29.8% of the newcomers. Not planned either.

A third of the new rows are newcomers here. If fewer than 6.4% of them were, the baseline, which never says "neither", would give more right answers than the changed model.

## The table with the largest gain: iris

| labelled | newcomer | it lies | AUROC, baseline | AUROC, neither | the baseline calls them | and is at least this sure | the changed model calls them | sure and wrong | false alarms |
|---|---|---|---:|---:|---|---:|---|---:|---:|
| Iris-setosa and Iris-versicolor | Iris-virginica | beyond | 0.675 | 0.947 | Iris-versicolor 100.0% | 94.7% | Iris-versicolor 47.4%, neither 52.6% | 14.8% | 0.9% |
| Iris-setosa and Iris-virginica | Iris-versicolor | between | 0.932 | 0.961 | Iris-setosa 6.0%, Iris-virginica 94.0% | 51.7% | Iris-virginica 46.8%, neither 53.2% | 9.4% | 1.5% |
| Iris-versicolor and Iris-virginica | Iris-setosa | beyond | 0.574 | 1.000 | Iris-versicolor 100.0% | 93.7% | neither 100.0% | 0.0% | 8.6% |

The last three columns are the changed model's. All ten draws and all seeds.

TabPFN-4 was asked about the first draw of each, as it is and with 40 made-up strangers in its table:

| newcomer | TabPFN-4 calls them | and is at least this sure | with strangers it calls them | sure and wrong |
|---|---|---:|---|---:|
| Iris-virginica | Iris-versicolor 10 of 10 | 99.8% | Iris-versicolor 1 of 10, neither 9 of 10 | 0 of 10 |
| Iris-versicolor | Iris-virginica 10 of 10 | 85.7% | Iris-virginica 5 of 10, neither 5 of 10 | 3 of 10 |
| Iris-setosa | Iris-versicolor 10 of 10 | 97.8% | neither 10 of 10 | 0 of 10 |

## The full-size TabPFN-4 on the same questions

24 questions, one draw each.

| | AUROC, newcomers | right answers | how sure, on average | right on known kinds | the same, if it must pick one | false alarms | newcomers caught | newcomers, sure and wrong | known rows, sure and right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TabPFN-4 | 0.846 | 64.6% | 94.4% | 96.8% | 96.8% | 0.0% | 0.0% | 72.2% | 90.6% |
| baseline | 0.791 | 64.2% | 94.1% | 96.2% | 96.2% | 0.0% | 0.0% | 74.9% | 86.5% |
| **neither** | 0.928 | 85.7% | 83.8% | 91.3% | 96.2% | 5.9% | 74.5% | 5.1% | 59.5% |
| TabPFN-4 with 40 made-up strangers | 0.938 | 81.4% | 89.8% | 93.6% | 97.0% | 3.4% | 57.0% | 18.2% | 77.8% |
| nearest neighbour | 0.922 | 81.9% |  | 86.8% |  | 9.2% | 72.0% |  |  |
| Mahalanobis | 0.928 | 83.8% |  | 88.5% |  | 7.3% | 74.5% |  |  |

- neither minus TabPFN-4: AUROC +0.082 [+0.024, +0.152], right on known kinds if both must pick one -0.6 [-1.9, +0.5] points
- neither minus TabPFN-4 with 40 made-up strangers: AUROC -0.010 [-0.032, +0.005], right on known kinds if both must pick one -0.8 [-2.2, +0.1] points

## How often the right answer has to be "neither"

Practice tables with a hidden kind, from none to all. 2 seeds each for those in between.

| | AUROC, newcomers | right answers | how sure, on average | right on known kinds | the same, if it must pick one | false alarms | newcomers caught | newcomers, sure and wrong | known rows, sure and right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none (baseline) | 0.769 | 63.8% | 94.3% | 95.8% | 95.8% | 0.0% | 0.0% | 75.0% | 86.4% |
| 1% | 0.893 | 63.9% | 92.4% | 95.9% | 95.9% | 0.0% | 0.1% | 55.3% | 86.2% |
| 3% | 0.906 | 65.1% | 90.3% | 95.6% | 95.6% | 0.0% | 4.2% | 42.1% | 85.6% |
| 10% | 0.916 | 70.7% | 88.2% | 95.5% | 95.7% | 0.2% | 21.1% | 30.5% | 83.2% |
| 30% | 0.918 | 76.1% | 86.3% | 94.8% | 95.7% | 1.0% | 38.6% | 16.0% | 77.3% |
| all (neither) | 0.924 | 84.3% | 83.6% | 90.9% | 95.7% | 5.9% | 70.9% | 5.1% | 59.1% |

## Every table (AUROC, newcomers)

| table | tasks | baseline | neither | nearest neighbour | Mahalanobis |
|---|---:|---:|---:|---:|---:|
| penguins | 3 | 0.879 | 0.988 | 0.982 | 0.992 |
| iris | 3 | 0.727 | 0.969 | 0.948 | 0.972 |
| wine | 3 | 0.894 | 0.965 | 0.953 | 0.960 |
| seeds | 3 | 0.741 | 0.950 | 0.920 | 0.961 |
| vehicle | 12 | 0.604 | 0.748 | 0.730 | 0.743 |
