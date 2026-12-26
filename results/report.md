# Results on 16 test tables

309 tasks, 10 draws each. Averages over 5 seeds of baseline and neither, 3 on the cookbook's kind of table and one cookbook model, which practised on 3 columns only. Every table counts equally. Brackets hold 95% intervals, from resampling the tables 10,000 times. AUROC: 0.5 is a coin flip, 1 is perfect. The last column was added after the test. Made by `src/report.py` from `results/answers/`.

| | AUROC, newcomers | right answers | how sure, on average | right on known kinds | the same, if it must pick one | false alarms | newcomers caught | newcomers, sure and wrong | known rows, sure and right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.694 | 58.6% | 87.8% | 87.8% | 87.8% | 0.0% | 0.0% | 49.2% | 67.7% |
| baseline, "neither" when in doubt | 0.694 | 58.7% |  | 51.7% | 87.8% | 48.0% | 72.7% | 27.3% | 51.7% |
| baseline, its third output | 0.722 | 58.6% | 87.8% | 87.8% | 87.8% | 0.0% | 0.0% | 49.1% | 67.7% |
| **neither** | 0.791 | 70.6% | 77.5% | 81.8% | 87.8% | 8.1% | 48.3% | 9.2% | 41.9% |
| baseline, cookbook's kind of table | 0.695 | 57.8% | 77.9% | 86.8% | 86.8% | 0.0% | 0.0% | 17.4% | 41.5% |
| neither, cookbook's kind of table | 0.702 | 65.4% | 56.0% | 76.1% | 86.9% | 14.3% | 43.9% | 0.4% | 1.7% |
| the cookbook's own model, its doubt | 0.633 | 54.9% | 76.9% | 82.3% | 82.3% | 0.0% | 0.0% | 16.8% | 34.1% |
| the cookbook's own model, its third output | 0.733 | 54.9% | 75.9% | 82.3% | 82.3% | 0.0% | 0.1% | 14.7% | 32.6% |
| nearest neighbour | 0.773 | 68.4% |  | 80.5% |  | 6.9% | 44.1% |  |  |
| Mahalanobis | 0.780 | 68.7% |  | 81.5% |  | 6.4% | 43.1% |  |  |
| local outlier factor | 0.742 | 65.4% |  | 79.8% |  | 7.2% | 36.6% |  |  |
| isolation forest | 0.712 | 58.7% |  | 54.8% |  | 36.9% | 66.5% |  |  |

"Its third output" is the probability a baseline gives to an answer that was never right, or hardly ever, while it practised. It stays close to zero, but its order says something. Against it the changed model gains +0.069 [+0.045, +0.093] AUROC. Against the third output of the cookbook's own model it gains +0.058 [+0.032, +0.086], ahead on 13 of 16 tables.

## What I expected, and what happened

1. AUROC of newcomers: +0.097 [+0.076, +0.123], ahead on 16 of 16 tables. baseline 0.691 to 0.700 over its seeds; neither 0.788 to 0.796 over its seeds. **As expected.**
2. The gain where the newcomer lies beyond the known kinds is +0.204 [+0.154, +0.255], between them +0.008 [-0.027, +0.039]. Difference on the 16 tables that have both: +0.196 [+0.132, +0.263]. **As expected.**
3. Right on known kinds when both must pick one: -0.0 [-0.1, +0.1] points. With its real answer, where a false alarm counts as wrong: -6.0 [-7.4, -4.8] points. **As expected.**
4. The changed model against nearest neighbour +0.019 [-0.001, +0.037] AUROC and +2.2 [+0.4, +4.1] points of right answers; against Mahalanobis +0.011 [-0.003, +0.028] AUROC and +1.9 [+0.1, +4.1] points of right answers. **As expected.**
5. The same line on the cookbook's kind of practice table: +0.007 [-0.023, +0.038] AUROC. My tables add +0.090 [+0.055, +0.123] to that. **As expected.**
6. TabPFN-4 is sure and wrong about 47.6% of the newcomers, with 40 made-up strangers in its table 27.1%. AUROC +0.066 [+0.029, +0.109]. **Not as expected.**

The first plan had two more tables. I took them out before the test, because their kinds were computed from their own columns. Scored afterwards, the baseline and the changed model get 0.460 and 0.865 on user-knowledge and 0.806 and 0.939 on wall-robot-navigation. With them the first gain would be +0.116 [+0.083, +0.159], ahead on 18 of 18 tables.

| AUROC, by where the newcomer lies | tasks | baseline | neither | nearest neighbour | Mahalanobis | baseline, sure and wrong | neither, sure and wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| between the known kinds | 206 | 0.768 | 0.776 | 0.736 | 0.745 | 47.7% | 11.5% |
| beyond the known kinds | 103 | 0.581 | 0.785 | 0.790 | 0.799 | 54.7% | 8.0% |

The two columns on the right were not planned. I added them after the test, to check the reason I gave for the second expectation.

The same split for practice on the cookbook's kind of table: between the known kinds the line changes AUROC by -0.038 [-0.060, -0.014] and the model says "neither" to 44.4% of the newcomers; beyond the known kinds the line changes AUROC by +0.056 [+0.002, +0.103] and the model says "neither" to 37.8% of the newcomers. Not planned either.

A third of the new rows are newcomers here. If fewer than 11.1% of them were, the baseline, which never says "neither", would give more right answers than the changed model.

## The table with the largest gain: thyroid-new

| labelled | newcomer | it lies | AUROC, baseline | AUROC, neither | the baseline calls them | and is at least this sure | the changed model calls them | sure and wrong | false alarms |
|---|---|---|---:|---:|---|---:|---|---:|---:|
| normal and overactive | underactive | beyond | 0.495 | 0.983 | normal 100.0% | 97.0% | normal 6.6%, neither 93.4% | 0.4% | 8.9% |
| normal and underactive | overactive | beyond | 0.576 | 0.920 | normal 100.0% | 68.5% | normal 27.4%, neither 72.6% | 3.2% | 8.1% |
| overactive and underactive | normal | between | 0.995 | 0.901 | overactive 54.4%, underactive 45.6% | 50.1% | overactive 49.4%, underactive 30.4%, neither 20.2% | 11.8% | 0.9% |

The last three columns are the changed model's. All ten draws and all seeds.

TabPFN-4 was asked about the first draw of each, as it is and with 40 made-up strangers in its table:

| newcomer | TabPFN-4 calls them | and is at least this sure | with strangers it calls them | sure and wrong |
|---|---|---:|---|---:|
| underactive | normal 10 of 10 | 99.2% | normal 1 of 10, neither 9 of 10 | 0 of 10 |
| overactive | normal 10 of 10 | 97.7% | normal 2 of 10, neither 8 of 10 | 0 of 10 |
| normal | overactive 2 of 10, underactive 8 of 10 | 76.8% | overactive 4 of 10, underactive 6 of 10 | 3 of 10 |

## The full-size TabPFN-4 on the same questions

87 questions, one draw each.

| | AUROC, newcomers | right answers | how sure, on average | right on known kinds | the same, if it must pick one | false alarms | newcomers caught | newcomers, sure and wrong | known rows, sure and right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TabPFN-4 | 0.723 | 59.9% | 86.7% | 89.8% | 89.8% | 0.0% | 0.0% | 47.6% | 67.4% |
| baseline | 0.695 | 58.7% | 87.7% | 88.0% | 88.0% | 0.0% | 0.0% | 49.1% | 67.2% |
| **neither** | 0.789 | 70.6% | 77.6% | 82.2% | 87.6% | 7.4% | 47.3% | 11.3% | 42.2% |
| TabPFN-4 with 40 made-up strangers | 0.789 | 65.2% | 82.8% | 85.3% | 88.6% | 4.8% | 24.9% | 27.1% | 59.3% |
| nearest neighbour | 0.770 | 67.5% |  | 80.5% |  | 5.9% | 41.6% |  |  |
| Mahalanobis | 0.784 | 67.8% |  | 81.2% |  | 5.8% | 40.8% |  |  |

- neither minus TabPFN-4: AUROC +0.066 [+0.024, +0.114], right on known kinds if both must pick one -2.2 [-4.0, -0.7] points
- neither minus TabPFN-4 with 40 made-up strangers: AUROC +0.000 [-0.021, +0.021], right on known kinds if both must pick one -1.1 [-2.3, +0.0] points

## How often the right answer has to be "neither"

Practice tables with a hidden kind, from none to all. 2 seeds each for those in between.

| | AUROC, newcomers | right answers | how sure, on average | right on known kinds | the same, if it must pick one | false alarms | newcomers caught | newcomers, sure and wrong | known rows, sure and right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none (baseline) | 0.694 | 58.6% | 87.8% | 87.8% | 87.8% | 0.0% | 0.0% | 49.2% | 67.7% |
| 1% | 0.784 | 59.1% | 86.9% | 88.0% | 88.0% | 0.0% | 1.3% | 44.0% | 67.4% |
| 3% | 0.789 | 60.1% | 85.7% | 87.8% | 87.9% | 0.1% | 4.6% | 37.2% | 66.4% |
| 10% | 0.790 | 62.6% | 84.2% | 87.7% | 87.9% | 0.4% | 12.6% | 30.6% | 64.5% |
| 30% | 0.791 | 66.2% | 82.2% | 86.9% | 87.9% | 1.3% | 24.9% | 21.6% | 59.2% |
| all (neither) | 0.791 | 70.6% | 77.5% | 81.8% | 87.8% | 8.1% | 48.3% | 9.2% | 41.9% |

## Every table (AUROC, newcomers)

| table | tasks | baseline | neither | nearest neighbour | Mahalanobis |
|---|---:|---:|---:|---:|---:|
| pendigits | 30 | 0.893 | 0.945 | 0.964 | 0.962 |
| shuttle | 30 | 0.899 | 0.945 | 0.914 | 0.859 |
| thyroid-new | 3 | 0.689 | 0.935 | 0.835 | 0.870 |
| JapaneseVowels | 30 | 0.824 | 0.928 | 0.930 | 0.946 |
| mfeat-morphological | 30 | 0.837 | 0.918 | 0.901 | 0.922 |
| segment | 30 | 0.810 | 0.915 | 0.886 | 0.889 |
| page-blocks | 12 | 0.829 | 0.893 | 0.826 | 0.839 |
| ecoli | 12 | 0.758 | 0.832 | 0.827 | 0.870 |
| vowel | 30 | 0.676 | 0.832 | 0.919 | 0.848 |
| internet_firewall | 12 | 0.740 | 0.799 | 0.763 | 0.800 |
| yeast | 30 | 0.590 | 0.725 | 0.703 | 0.725 |
| vertebra-column | 3 | 0.617 | 0.683 | 0.628 | 0.666 |
| volcanoes-a1 | 12 | 0.467 | 0.604 | 0.606 | 0.591 |
| wine-quality-white | 30 | 0.512 | 0.588 | 0.582 | 0.583 |
| maternal_health_risk | 3 | 0.496 | 0.583 | 0.574 | 0.572 |
| rmftsa_sleepdata | 12 | 0.473 | 0.536 | 0.505 | 0.536 |
