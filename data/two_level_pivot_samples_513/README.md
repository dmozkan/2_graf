# Pivot samples and clusterings of the paper's two-level run (513-node instance)

The two-level run of the large-scale benchmark in the paper drew its pivot samples at
random, without a fixed seed, so no seed was selected by hand. A new run therefore draws
other pivots. This folder holds the pivots and the clusterings of every UB trial of that
run, so that they can be inspected and reused.

## Files

```
iterations/iter_XX/UB/trial_YY/diagnostics.json
```

One file per UB trial: 10 iterations with 5 UB trials each, 50 files. The numbers are the
node numbers of the `Nodes` sheet of `data/NUTS3_Nodes_DE_NL_PL.xlsx`.

| key | content |
|---|---|
| `level1.num_pivots` | number of pivots |
| `level1.pivots` | the sampled pivots |
| `level1.clusters` | pivot → the nodes aggregated at this pivot (the pivot included) |
| `level2.num_medoids` | number of medoids |
| `level2.medoids` | the medoids chosen by the p-median among the pivots |
| `level2.assignment` | pivot → its medoid |
| `level2.super_clusters` | medoid → the pivots of its super-cluster (the medoid included) |

In every file, each of the 513 nodes belongs to exactly one Level 1 cluster and each pivot
belongs to exactly one super-cluster.

## Iterations

| iteration | UB sampling rate | pivots | medoids |
|---|---|---|---|
| 1 | 10 % | 51 | 6 |
| 2 | 20 % | 102 | 13 |
| 3 | 30 % | 153 | 19 |
| 4 | 40 % | 205 | 26 |
| 5 | 50 % | 256 | 32 |
| 6 | 60 % | 307 | 38 |
| 7 | 70 % | 359 | 45 |
| 8 | 80 % | 410 | 51 |
| 9 | 90 % | 461 | 58 |
| 10 | 100 % | 513 | 64 |

At iteration 10 every node is a pivot, and the five trials have the same pivots, medoids
and super-clusters.

The edge samples of the LB phase of that run were not stored and are not part of this
folder.
