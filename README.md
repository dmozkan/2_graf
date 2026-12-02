# graf: two-level graph aggregation for large-scale reverse supply chain network design

Code and data of the paper

> D. M. Özkan, S. Engell, S. Lucia. *A two-level graph aggregation framework for solving
> large-scale reverse supply chain network design problems.* Submitted to Computers and
> Chemical Engineering.

The framework computes an upper bound (UB) and a lower bound (LB) on the optimal profit of
a reverse supply chain network design MILP that is too large for a direct solve. It
alternates two phases and raises the sampling rates until the relative gap
`(UB - LB) / UB` is at most a tolerance ε:

- **UB phase.** Level 1 samples pivot nodes and aggregates every node onto its nearest
  pivot. Level 2 solves a p-median over the pivots, and selects the medoids, which are the only sites of
  the high-capital technologies in the *two-level* model. The *recovery* then re-solves
  the pivot model with the high-capital siting restricted to the active super-clusters
  and their neighbors, which tightens the UB (the paper states the conditions of its
  validity). The UB of a solve is its objective bound.
- **LB phase.** The full model with the high-capital siting restricted to the recovered
  region and a random subset of the edges. Every solution of it is feasible, so it is a 
  valid LB.

## Contents

```
graf/                      the package
  model_builder.py         the MILP (P) and its aggregated / restricted versions
  aggregation/
    pmedian.py             Level 1 node assignment, Level 2 p-median
    single_level.py        Level 1 aggregation, single-level UB
    two_level.py           two-level UB and recovery
  framework.py             two-level iterative framework (UB phase, LB phase, rate control)
  lanes.py                 single-level variant of the iterative framework (parallel lanes)
  ciq.py                   validation of the recovery region against the single-level reference (SI, S3)
  sampling.py              seeded pivot and edge samples
  solver.py                Gurobi settings, solve, solution extraction, warm starts
  results.py, timing.py, affinity.py   output files, timing, CPU pinning
experiments/               one script per experiment of the paper (see below)
tests/                     lb_region.py, a tool to compare LBs on given siting regions
data/                      input data (see below)
results/                   output of every run (empty in the repository)
```

## Installation with uv

[uv](https://docs.astral.sh/uv/) is a Python package and environment manager. It reads
`pyproject.toml` (the dependencies) and `uv.lock` (their exact versions), installs a
suitable Python version if needed, and creates a virtual environment `.venv/` inside the
project folder. Nothing is installed system-wide.

1. Install uv (once per computer):

   ```bash
   # Linux / macOS
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Create the environment, from the repository root:

   ```bash
   uv sync
   ```

   This installs Python 3.12 (`.python-version`), the dependencies of `uv.lock` and the
   `graf` package itself into `.venv/`. Run it again after pulling changes.

3. Run any script through uv, from the repository root:

   ```bash
   uv run python experiments/two_level.py --help
   ```

   `uv run` executes the command inside `.venv/` without activating it. Alternatively,
   activate the environment once (`source .venv/bin/activate` on Linux/macOS,
   `.venv\Scripts\activate` on Windows) and call `python ...` directly.

For long runs on a remote machine, start the command with `nohup ... &` or inside `tmux`
/ `screen`, so that it keeps running after you log out.

### Gurobi license

All models are solved with [Gurobi](https://www.gurobi.com) 13.0.2, the version used in
the paper, through `gurobipy`, which uv installs (pinned in `pyproject.toml`). The license
that ships with the `gurobipy` package is limited to small models and does not cover the
models of this study. A full license is needed (free academic licenses are available from
Gurobi), valid for Gurobi 13. Install the license file as described by Gurobi (e.g. `gurobi.lic` in your
home directory, or the `GRB_LICENSE_FILE` environment variable).

## Computational resources

Every solve uses by default

| setting | default | option |
|---|---|---|
| Gurobi threads | 16 | `--threads` |
| Gurobi soft memory limit | 80 GB | `--mem-limit` |
| time limit per solve | 8 h (28,800 s) | `--time-limit` |

**Adapt `--threads` and `--mem-limit` to the computer you use.** The memory limit must
stay below the free memory of the machine, and the threads should not exceed its cores.
The single-level simulation runs its lanes in parallel and each lane uses `--threads`
threads and `--mem-limit` GB, so three lanes need three times as much. The time limit is
the setting of the paper and does not need to be adapted. Run times scale with the
hardware, so they will differ from those reported in the paper.

CPU pinning (`--cpus`, `--ub-cpus`, `--lb-cpus`, `--unrestricted-cpus`, e.g. `0-15`)
keeps parallel runs on separate cores; the default `none` leaves the scheduling to the
operating system. On Windows and macOS pinning needs `psutil` (`uv sync --extra pinning`).

## Data

| file | instance |
|---|---|
| `data/NUTS3_Nodes_DE_NL_PL.xlsx` | 513 NUTS-3 regions of Germany, the Netherlands and Poland case study |
| `data/data_50.xlsx`, `data_75.xlsx`, `data_100.xlsx`, `data_150.xlsx` | validation against the optimum instances with 50 to 150 nodes |

Every file has the sheets `Nodes` (coordinates), `Sources` (waste supply), `Sinks`
(product demand), `Products`, `Technologies` (capacity menus and costs) and `Yields`
(conversion factors), read by `graf/model_builder.py`.

`data/two_level_pivot_samples_513/` holds the pivot samples and clusterings of the paper's
two-level run on the 513-node instance (see [Seeds](#seeds)).

## Seeds

The pivot and edge samples are drawn from a seed (`graf/sampling.py`). The default seed 42
is set arbitrarily:

```
pivots of UB trial t at rate a        seed + 1000 t + int(100 a)
edges of LB trial t, sub-trial s      seed + 1,000,000 + 100,000 s + 1000 t + int(100 a)
```

With the same seed, UB trial t at a given rate draws the same pivots in every experiment,
so the two-level and the single-level simulations solve the same samples.
`--seed none` (two-level script) draws the samples at random.

**Seed 42 gives other clusterings than the paper.** For the paper's results on the
513-node instance, the samples of the two-level runs were generated at random, without a
fixed seed, so no seed was selected by hand. The single-level runs are pinned to the pivots
of those two-level runs (`--pivots-from`). A run with seed 42 therefore samples other
pivots and edges, builds other clusterings, and its bounds differ trial by trial from those
reported in the paper.

The pivots and the clusterings (Level 1 clusters, medoids and super-clusters) of every UB
trial of the paper's two-level run are supplied in `data/two_level_pivot_samples_513/`
(see the README there). The edge samples of its LB phase were not stored.

## Experiments

All commands run from the repository root. `--help` lists every option of a script.

### Validation against the optimum and hyperparameter sensitivity

Direct solve of the full model (the reference optimum z*), then the framework at full
rate, where the pivot set is the node set and no edges are sampled, on the
solver-tractable instances:

```bash
uv run python experiments/full_model.py --data data/data_50.xlsx --accuracy
uv run python experiments/two_level.py  --data data/data_50.xlsx --accuracy --ratio 8
```

`--accuracy` sets the MIP gap to 0.01 % and, for the framework, one UB and one LB trial
at rate 1 with ε = 0.1 %. Without `--accuracy`, the scripts use the settings of the
large-scale benchmark (MIP gap 0.5 %, ε = 1.5 %) on any data file, so the flag is required
to reproduce the validation results. The paper uses the super-cluster ratios r = 5, 8, 10
(`--ratio`) and the four instances `data_50` to `data_150`.

### Large-scale benchmark (two-level framework)

```bash
uv run python experiments/two_level.py
```

Defaults: the 513-node instance, rates from 10 % with steps of 10 % (after a bound
improvement of at least 0.5 %) or 5 %, 5 UB trials, 3 edge samples per LB trial,
MIP gap 0.5 %, ε = 1.5 %, r = 8, at least 6 super-clusters. The clusterings of seed 42
differ from those of the paper's run (see [Seeds](#seeds)).

### Results of the single-level variant on the 513-node instance (SI, S2)

The single-level variant solves the pivot model of the same pivot samples without Level 2 (UB lane) and the full model on sampled edges without a siting restriction (LB lane):

```bash
# pivots and rates of an existing two-level run (used in the paper)
uv run python experiments/single_level.py --pivots-from results/NUTS3_Nodes_DE_NL_PL/two_level/<run>
# or seeded pivots, the same as a seeded two-level run with the same seed
uv run python experiments/single_level.py --max-rate 0.5
```

`--pivots-from` takes, for UB trial t at iteration i, the Level 1 pivots of UB trial t at
iteration i of that two-level run (from its `diagnostics.json`), and follows its UB and LB
rates. `--lanes` chooses the lanes to start (default `UB,LB`); 
a lane can be added to an existing run folder later with `--attach <lane> --run-folder <run>`.

### Validation of the recovery region against the single-level reference (SI, S3)

The two-level framework (`experiments/two_level.py`) solves the two-level UB and the
recovery with the product-aware flow model, so a two-level run already holds the
product-aware recovery. The `UB_unrestricted` lane of the single-level run solves the
two-level UB and the recovery on the same pivot samples with all flows preserved (flow-preserved
recovery). Add this lane to the single-level run, then compare the sitings of the
single-level reference with both recoveries (no solves; `ciq` in the file names stands for
this comparison):

```bash
uv run python experiments/single_level.py --pivots-from <two-level run> --lanes UB,LB,UB_unrestricted
uv run python experiments/ciq.py --single-level-run results/NUTS3_Nodes_DE_NL_PL/single_level/<run>
```

The results go to `<single-level run>/ciq/variant_restricted/` (product-aware recovery)
and `<single-level run>/ciq/variant_unrestricted/` (flow-preserved recovery).
`tests/lb_region.py` compares the LBs of two siting regions (see `tests/README.md`).

## Output

Every run writes to `results/<data file>/<experiment>/run_<timestamp>[_suffix]/`. The
folder `results/` is empty in the repository and fills when you run an experiment.

- `parameters.json` – all settings of the run
- `summary.json`, `convergence_log.txt` – bounds and gap per iteration
- `performance*.csv` – one row per solve: objectives, statuses, MIP gaps, wall and CPU times
- `iterations/iter_XX/<phase>/trial_YY/` – per trial: `trial_summary.json`, the pivots or
  edges, `facility_counts.json` (facility counts) and `solution.json` (all non-zero variables)

In all files, `objective` is the incumbent of a solve (Gurobi ObjVal) and
`objective_bound` its best bound (ObjBound). The UB of a trial is its objective bound;
the LB of a trial is its objective. A solve of any status counts once it has an
incumbent.

## License

MIT, see `LICENSE`.
