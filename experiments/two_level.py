"""Two-level iterative aggregation matheuristic (the method of the paper).

UB phase: two-level aggregation + recovery per UB trial; best UB = minimum
recovered objective bound. LB phase: restricted full model per recovered UB
trial (siting confined to the recovered region, warm start from the recovered
solution), lb_trials edge samples each; best LB = maximum objective. The rates
grow until (UB - LB) / UB <= epsilon. See graf/framework.py.

Examples (from the repository root):
  uv run python experiments/two_level.py
  uv run python experiments/two_level.py --data data/data_50.xlsx --accuracy
  uv run python experiments/two_level.py --max-rate 0.3 --ub-trials 2 --lb-trials 1

Output: results/<data file>/two_level/run_<timestamp>_r<ratio>/
"""

import argparse

from graf.aggregation import TwoLevelAggregation
from graf.affinity import parse_cpus, pin_process
from graf.framework import Settings, TwoLevelFramework
from graf.results import resolve_data_path
from graf.solver import Resources

DATA = "data/NUTS3_Nodes_DE_NL_PL.xlsx"

# Validation against the optimum and hyperparameter sensitivity (--accuracy):
# framework at full rate, compared with the
# full-model optimum (experiments/full_model.py --accuracy). At rate 1 the pivot
# set is the node set and no edges are sampled, so one UB and one LB trial
# suffice and the run stops after iteration 1.
ACCURACY = {
    "initial_rate": 1.0,
    "ub_trials": 1,
    "lb_trials": 1,
    "epsilon": 0.001,
    "mip_gap": 0.0001,
}


def parse_args():
    d, r = Settings(), Resources()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DATA, help=f"data file (default {DATA})")
    p.add_argument("--accuracy", action="store_true", help="preset of the validation against the optimum (see ACCURACY)")
    g = p.add_argument_group("rates")
    g.add_argument("--initial-rate", type=float, default=d.initial_ub_rate, help="initial UB and LB rate")
    g.add_argument("--high-step", type=float, default=d.high_step)
    g.add_argument("--low-step", type=float, default=d.low_step)
    g.add_argument("--improvement-threshold", type=float, default=d.improvement_threshold,
                   help="relative bound improvement that earns the high step")
    g.add_argument("--max-rate", type=float, default=d.max_rate)
    g = p.add_argument_group("trials and tolerances")
    g.add_argument("--ub-trials", type=int, default=d.ub_trials)
    g.add_argument("--lb-trials", type=int, default=d.lb_trials, help="edge samples per UB trial")
    g.add_argument("--epsilon", type=float, default=d.epsilon, help="convergence tolerance on the gap")
    g.add_argument("--mip-gap", type=float, default=d.ub_mip_gap, help="MIP gap of every solve")
    g.add_argument("--seed", default=str(d.seed),
                   help='seed of the pivot and edge samples; "none" = unseeded')
    g = p.add_argument_group("two-level aggregation")
    g.add_argument("--ratio", type=float, default=8, help="super-cluster ratio r")
    g.add_argument("--min-super-clusters", type=int, default=6, help="m_min")
    g.add_argument("--pmedian-time-limit", type=int, default=720, help="seconds")
    g = p.add_argument_group("resources (adapt threads and memory to your computer)")
    g.add_argument("--threads", type=int, default=r.threads, help="Gurobi threads per solve")
    g.add_argument("--mem-limit", type=float, default=r.mem_limit_gb, help="Gurobi soft memory limit (GB)")
    g.add_argument("--time-limit", type=float, default=r.time_limit, help="seconds per solve")
    g.add_argument("--cpus", default="none", help='pin the run to CPUs, e.g. "0-15"; "none" = no pinning')
    # The preset replaces the defaults; options given explicitly still win
    if p.parse_known_args()[0].accuracy:
        p.set_defaults(**ACCURACY)
    return p.parse_args()


def main():
    args = parse_args()
    data_path = resolve_data_path(args.data)
    pin_process(parse_cpus(args.cpus), "two-level")

    settings = Settings(
        initial_ub_rate=args.initial_rate,
        initial_lb_rate=args.initial_rate,
        high_step=args.high_step,
        low_step=args.low_step,
        improvement_threshold=args.improvement_threshold,
        max_rate=args.max_rate,
        ub_trials=args.ub_trials,
        lb_trials=args.lb_trials,
        epsilon=args.epsilon,
        ub_mip_gap=args.mip_gap,
        lb_mip_gap=args.mip_gap,
        seed=None if str(args.seed).lower() == "none" else int(args.seed),
    )
    aggregation = TwoLevelAggregation(args.ratio, args.min_super_clusters, args.pmedian_time_limit)
    resources = Resources(args.threads, args.mem_limit, args.time_limit)
    framework = TwoLevelFramework(
        data_path, aggregation, settings, resources, run_suffix=f"r{args.ratio:02.0f}"
    )
    summary = framework.run()

    print("\n=== Two-level run complete ===")
    print(f"Converged:            {summary['converged']} after {summary['total_iterations']} iterations")
    print(f"Best UB (bound):      {summary['best_UB']:,.2f}")
    print(f"Best UB (incumbent):  {summary['best_UB_objective']:,.2f}")
    if summary["best_LB"] is not None:
        print(f"Best LB (incumbent):  {summary['best_LB']:,.2f}")
    if summary["gap"] is not None:
        print(f"Gap:                  {summary['gap']:.4%}")


if __name__ == "__main__":
    main()
