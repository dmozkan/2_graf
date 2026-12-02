# The `graf` package

## Model and method

| file | content |
|---|---|
| `model_builder.py` | the MILP (P) and its aggregated and restricted versions |
| `aggregation/pmedian.py` | p-median models: Level 1 node assignment, Level 2 medoids |
| `aggregation/single_level.py` | Level 1 aggregation and the single-level UB |
| `aggregation/two_level.py` | two-level UB and the recovery |
| `framework.py` | two-level iterative framework (UB phase, LB phase, rate control) |
| `lanes.py` | single-level variant of the iterative framework |

## Analysis

| file | content |
|---|---|
| `ciq.py` | comparison of the recovery region with the single-level reference (SI, S3), no solves |

## Helpers

| file | content |
|---|---|
| `sampling.py` | seeded pivot and edge samples |
| `solver.py` | Gurobi settings, solve, solution extraction, warm starts |
| `results.py` | result folders and file writers |
| `timing.py` | wall-clock and CPU timing |
| `affinity.py` | CPU pinning |
