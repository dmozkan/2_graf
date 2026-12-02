# tests

## lb_region.py: LB on given siting regions

Two UB models cannot tell which of two sitings is better for the full model (P), since
both objectives are upper bounds. `lb_region.py` solves the LB phase of the framework
(`graf.framework.solve_lb_trial`) once per siting region: the high-capital technologies
may be sited only at the region's candidate nodes, all other decisions are free, and the
edges are sampled. The LB phase is a restriction of (P), so every solution is feasible
and the higher LB is the better design. All regions are solved on the same seeded edge
samples (trial 1, sub-trials 1 to n), so the regions differ only in their candidate nodes
and warm start.

Every region is passed as `--region NAME=DEFINITION`, where `NAME` is a label of your
choice. A region can be defined in two ways:

1. **From a facility-counts file**, e.g. `--region recovered=<trial>/recovered_facility_counts.json`.
   The file holds the facility counts of a solved UB model, for example the recovered
   solution of a two-level trial or the single-level reference of a trial. The candidate
   nodes of the region are the pivots at which these counts site at least one
   high-capital facility, together with all nodes of their Level 1 clusters. The clusters
   are read from the file given by `--clusters`, the `diagnostics.json` of the two-level
   trial. The LB solve starts from these facility counts (warm start).
2. **From a node list**, e.g. `--region custom=nodes:12,45,301`. The candidate nodes are
   exactly the listed nodes, and no warm start is used.

### Example 1: recovered siting vs single-level reference (SI, S3)

For the validation of the recovery region against the single-level reference (SI, S3),
two regions were compared in the three trials where the product-aware recovery misses the
reference sites (20, 30 and 40 % rates), with an LB rate of 20 % and 3 edge samples:

- `recovered`: the region of the two-level recovered solution of the trial,
- `reference`: the region of the single-level reference solution of the same trial.

The single-level reference is solved on the same pivot sample as the two-level trial, so
both solutions share the same pivots and Level 1 clusters, while their high-capital sites
may differ. Both regions are therefore built from the Level 1 clusters of the two-level
trial. Written with `--region`:

```bash
uv run python tests/lb_region.py --rate 0.2 --sub-trials 3 \
    --clusters  <two-level trial>/diagnostics.json \
    --region recovered=<two-level trial>/recovered_facility_counts.json \
    --region reference=<single-level trial>/facility_counts.json
```

where `<two-level trial>` is e.g.
`results/NUTS3_Nodes_DE_NL_PL/two_level/<run>/iterations/iter_02/UB/trial_01` and
`<single-level trial>` the same iteration and trial of the single-level run. The options
`--two-level-trial` and `--single-level-trial` are a shortcut that builds exactly these
two regions from the two trial folders:

```bash
uv run python tests/lb_region.py --rate 0.2 --sub-trials 3 \
    --two-level-trial    <two-level trial> \
    --single-level-trial <single-level trial>
```

### Example 2: a region given as a node list

A region can also be any set of nodes, e.g. to test whether a siting region chosen by
hand gives a better LB than the recovered one. A node list is used as given, without
Level 1 clusters and without a warm start:

```bash
uv run python tests/lb_region.py --rate 0.2 --sub-trials 3 \
    --clusters  <two-level trial>/diagnostics.json \
    --region recovered=<two-level trial>/recovered_facility_counts.json \
    --region custom=nodes:12,45,301
```

Any number of `--region` entries can be given; all are solved on the same edge samples.

Threads, memory and time limit default to 16, 80 GB and 8 h per solve; adapt `--threads`
and `--mem-limit` to your computer (see the main README).

Output: `results/<data file>/lb_region/run_<timestamp>/` with `parameters.json`,
`comparison.json` (best LB per region), `results.csv` (one row per solve) and
`<region>/trial_01/sub_trial_ZZ/` (solution, facility counts, summary).
