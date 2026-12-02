"""Single-level iterative simulation with parallel lanes (UB, LB, optional UB_unrestricted).

Pivots of the UB lanes:
  seeded (default)       UB trial t at a rate uses the seeded pivots of
                         graf/sampling.py, the same pivots as UB trial t of the
                         two-level simulation (experiments/two_level.py) with
                         the same seed. The rates follow --initial-rate,
                         --rate-step and --max-rate (the same rate for UB and LB).
  --pivots-from RUN      UB trial t at iteration i uses the Level 1 pivots of
                         UB trial t at iteration i of the two-level run folder
                         RUN (its diagnostics.json), and the lanes follow that
                         run's UB and LB rates. This is for two-level runs made
                         without a seed. If RUN ends before the gap reaches
                         epsilon, the schedule continues with --rate-step and
                         seeded pivots up to --max-rate (--no-extend: stop).
The LB lane always uses the seeded edges of sub-trial 1.

Every lane is a separate process pinned to its own CPUs (--ub-cpus, --lb-cpus,
--unrestricted-cpus) and uses --threads Gurobi threads. All lanes write into
one run folder; once the gap is <= epsilon a STOP file ends every lane.

Examples (from the repository root):
  uv run python experiments/single_level.py --max-rate 0.5
  uv run python experiments/single_level.py --pivots-from results/<data>/two_level/<run>
  uv run python experiments/single_level.py --pivots-from <run> --lanes UB,UB_unrestricted
  uv run python experiments/single_level.py --attach LB --run-folder <single-level run>

Output: results/<data file>/single_level/run_<timestamp>/
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from graf.affinity import check_cpus, parse_cpus
from graf.lanes import ALL_LANES, GAP_RULE, UNRESTRICTED_LANE, evaluate_convergence, run_lane
from graf.results import PROJECT_ROOT, new_run_folder, read_json, resolve_data_path, write_json
from graf.timing import Stopwatch

DATA = "data/NUTS3_Nodes_DE_NL_PL.xlsx"
STOP_TIMEOUT_S = 300  # after STOP, lanes still running are terminated after this time


# Schedule


def seeded_schedule(initial_rate, rate_step, max_rate):
    """Iterations 1, 2, ... at initial_rate + (i - 1) * rate_step, up to max_rate."""
    schedule, rate, iteration = [], initial_rate, 1
    while True:
        schedule.append({"iteration": iteration, "ub_rate": rate, "lb_rate": rate,
                         "pivot_source": "seeded", "ub_trial_ids": None})
        if rate >= max_rate:
            return schedule
        rate, iteration = round(min(max_rate, rate + rate_step), 10), iteration + 1


def read_two_level_run(run, allow_incomplete=False):
    """(parameters, summary, iterations) of a two-level run; iterations hold rates and pivots."""
    run = Path(run)
    params = read_json(run / "parameters.json")
    if params is None:
        raise FileNotFoundError(f"No parameters.json in {run}")
    summary = read_json(run / "summary.json")
    if summary is None and not allow_incomplete:
        raise RuntimeError(f"{run} has no summary.json (unfinished). Pass --allow-incomplete "
                           "to use its completed iterations.")
    rates = {int(r["iteration"]): (r.get("ub_rate"), r.get("lb_rate"))
             for r in (summary or {}).get("iterations", [])}

    iterations = []
    for iter_dir in sorted((run / "iterations").glob("iter_*")):
        iteration = int(iter_dir.name.split("_")[1])
        pivots, ub_rates, missing = {}, set(), []
        for trial_dir in sorted((iter_dir / "UB").glob("trial_*")):
            trial = int(trial_dir.name.split("_")[1])
            diagnostics = read_json(trial_dir / "diagnostics.json")
            trial_summary = read_json(trial_dir / "trial_summary.json")
            if diagnostics is None or not diagnostics["level1"].get("pivots"):
                missing.append(trial)
                continue
            pivots[trial] = [int(p) for p in diagnostics["level1"]["pivots"]]
            if trial_summary is not None:
                ub_rates.add(round(float(trial_summary["ub_rate"]), 10))

        ub_rate, lb_rate = rates.get(iteration, (None, None))
        if ub_rate is None and len(ub_rates) == 1:
            ub_rate = ub_rates.pop()
        if lb_rate is None:
            lb_summary = read_json(iter_dir / "LB" / "summary.json")
            lb_rate = lb_summary.get("lb_rate") if lb_summary else None
        complete = (ub_rate is not None and lb_rate is not None and not missing
                    and len(pivots) == int(params.get("ub_trials") or len(pivots)))
        if not complete:
            if summary is not None:
                raise RuntimeError(f"Iteration {iteration} of {run} is incomplete "
                                   f"(trials with pivots {sorted(pivots)}, without {missing})")
            print(f"Iteration {iteration} of the two-level run is incomplete; it and later ones are not used.")
            break
        iterations.append({"iteration": iteration, "ub_rate": round(float(ub_rate), 10),
                           "lb_rate": round(float(lb_rate), 10), "pivots": pivots})
    if not iterations:
        raise RuntimeError(f"No complete iteration in {run}")
    return params, summary, iterations


def two_level_schedule(iterations, extend, rate_step, max_rate):
    """Schedule of a --pivots-from run; a rate None means that lane does not solve again."""
    schedule = []
    for it in iterations:
        if it["ub_rate"] > max_rate + 1e-9 or it["lb_rate"] > max_rate + 1e-9:
            break
        schedule.append({"iteration": it["iteration"], "ub_rate": it["ub_rate"],
                         "lb_rate": it["lb_rate"], "pivot_source": "two_level_run",
                         "ub_trial_ids": sorted(it["pivots"])})
    if not schedule:
        raise RuntimeError(f"The two-level run has no iteration with rates <= {max_rate}")
    ub_rate, lb_rate, iteration = schedule[-1]["ub_rate"], schedule[-1]["lb_rate"], schedule[-1]["iteration"]
    while extend and (ub_rate < max_rate or lb_rate < max_rate):
        iteration += 1
        next_ub = round(min(max_rate, ub_rate + rate_step), 10) if ub_rate < max_rate else None
        next_lb = round(min(max_rate, lb_rate + rate_step), 10) if lb_rate < max_rate else None
        schedule.append({"iteration": iteration, "ub_rate": next_ub, "lb_rate": next_lb,
                         "pivot_source": "seeded", "ub_trial_ids": None})
        ub_rate = next_ub if next_ub is not None else ub_rate
        lb_rate = next_lb if next_lb is not None else lb_rate
    return schedule


def print_schedule(schedule):
    def fmt(v):
        return f"{v:.2%}" if v is not None else "(no solve)"

    print("Iter | UB rate    | LB rate    | pivots")
    for row in schedule:
        print(f"{row['iteration']:4d} | {fmt(row['ub_rate']):>10} | {fmt(row['lb_rate']):>10} | "
              f"{row['pivot_source']}")


# Launcher


def launch(args):
    source_pivots, source_run_info = None, {}
    if args.pivots_from:
        run = Path(args.pivots_from).resolve()
        tl_params, tl_summary, iterations = read_two_level_run(run, args.allow_incomplete)
        schedule = two_level_schedule(iterations, not args.no_extend, args.rate_step, args.max_rate)
        data_path = resolve_data_path(args.data) if args.data else Path(tl_params["data_path"])
        source_pivots = {str(it["iteration"]): {str(t): p for t, p in it["pivots"].items()}
                         for it in iterations}
        source_run_info = {"two_level_run": str(run), "two_level_run_finished": tl_summary is not None}
        print(f"Pivots from two-level run: {run}")
    else:
        schedule = seeded_schedule(args.initial_rate, args.rate_step, args.max_rate)
        data_path = resolve_data_path(args.data or DATA)
    print(f"Data file: {data_path}")
    print_schedule(schedule)
    if not data_path.exists():
        sys.exit(f"ERROR: data file not found: {data_path} (use --data)")
    if args.dry_run:
        return

    lanes = [lane.strip() for lane in args.lanes.split(",") if lane.strip()]
    if not lanes or any(lane not in ALL_LANES for lane in lanes):
        sys.exit(f"ERROR: --lanes must list lanes of {', '.join(ALL_LANES)}; got {lanes}")
    cpus = {"UB": args.ub_cpus, "LB": args.lb_cpus, UNRESTRICTED_LANE: args.unrestricted_cpus}
    for lane in lanes:
        check_cpus(parse_cpus(cpus[lane]), f"{lane} lane")

    run_folder, timestamp = new_run_folder(data_path, "single_level")
    (run_folder / "iterations").mkdir()
    if source_pivots is not None:
        write_json(run_folder / "source_pivots.json", source_pivots)
    params = {
        "timestamp": timestamp,
        "data_path": str(data_path),
        "lanes": lanes,
        "pivots": "two-level run (source_pivots.json)" if source_pivots else "seeded",
        "two_level_run": None,
        **source_run_info,
        "schedule": schedule,
        "rate_step": args.rate_step,
        "max_rate": args.max_rate,
        "ub_trials": args.ub_trials,
        "lb_trials": args.lb_trials,
        "epsilon": args.epsilon,
        "ub_mip_gap": args.mip_gap,
        "lb_mip_gap": args.mip_gap,
        "threads": args.threads,
        "mem_limit_gb": args.mem_limit,
        "time_limit": args.time_limit,
        "cpus": cpus,
        "super_cluster_ratio": args.ratio,
        "min_super_clusters": args.min_super_clusters,
        "pmedian_time_limit": args.pmedian_time_limit,
        "recovery_warm_start": True,
        "seed": args.seed,
        "gap_rule": GAP_RULE,
    }
    write_json(run_folder / "parameters.json", params)
    print(f"Run folder: {run_folder}")
    not_started = [lane for lane in ALL_LANES if lane not in lanes]
    if not_started:
        print(f"Not started: {', '.join(not_started)}. Attach later with --attach <lane> "
              f"--run-folder {run_folder}")
    run_lanes(run_folder, params, lanes)


def attach(args):
    """Start one lane in an existing run folder, on the same pivots and settings."""
    run_folder = Path(args.run_folder).resolve()
    params = read_json(run_folder / "parameters.json")
    if params is None:
        sys.exit(f"ERROR: no parameters.json in {run_folder}")
    lane = args.attach
    if lane in params["lanes"] and not args.overwrite:
        sys.exit(f"ERROR: the {lane} lane already ran in this run folder; --overwrite runs it again.")
    if args.cpus is not None:
        params["cpus"][lane] = args.cpus
    check_cpus(parse_cpus(params["cpus"][lane]), f"{lane} lane")
    if lane not in params["lanes"]:
        params["lanes"].append(lane)
    params.setdefault("attached_lanes", []).append(
        {"lane": lane, "cpus": params["cpus"][lane], "at": datetime.now().isoformat()}
    )
    write_json(run_folder / "parameters.json", params)
    print(f"Attaching {lane} lane to {run_folder}")
    run_lanes(run_folder, params, [lane])


def run_lanes(run_folder, params, lanes):
    """Start the lanes as processes, wait for them and update summary.json."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    stop_file = run_folder / "STOP"
    stop_existed = stop_file.exists()  # a lane attached after STOP handles STOP itself
    procs, logs = {}, {}
    run_sw = Stopwatch().start()
    for lane in lanes:
        logs[lane] = open(run_folder / f"{lane}_lane.log", "w", encoding="utf-8")
        procs[lane] = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--lane", lane, "--run-folder", str(run_folder)],
            stdout=logs[lane], stderr=subprocess.STDOUT, env=env, cwd=PROJECT_ROOT,
        )
        print(f"Started {lane} lane (pid {procs[lane].pid}, CPUs {params['cpus'][lane]}), log: {lane}_lane.log")

    stop_seen_at, terminated = None, []
    try:
        while any(p.poll() is None for p in procs.values()):
            time.sleep(10)
            if stop_existed:
                continue
            if stop_file.exists() and stop_seen_at is None:
                stop_seen_at = time.monotonic()
            if stop_seen_at is not None and time.monotonic() - stop_seen_at > STOP_TIMEOUT_S:
                for lane, p in procs.items():
                    if p.poll() is None:
                        p.terminate()
                        terminated.append(lane)
                        print(f"Terminated {lane} lane ({STOP_TIMEOUT_S}s after STOP)")
                stop_seen_at = float("inf")
    except KeyboardInterrupt:
        for p in procs.values():
            p.terminate()
        raise
    finally:
        for log in logs.values():
            log.close()
    exit_codes = {lane: p.wait() for lane, p in procs.items()}
    run_sw.stop()

    # summary.json collects every launch and attach of this run folder
    convergence = evaluate_convergence(run_folder, params)
    summary = read_json(run_folder / "summary.json") or {
        "timestamp": params["timestamp"], "lane_exit_codes": {},
        "lanes_terminated_after_stop": [], "sessions": [],
    }
    summary["lane_exit_codes"].update(exit_codes)
    summary["lanes_terminated_after_stop"] = sorted(set(summary["lanes_terminated_after_stop"]) | set(terminated))
    summary["sessions"].append({"lanes": lanes, "ended": datetime.now().isoformat(), **run_sw.fields("total")})
    summary.update(convergence)
    write_json(run_folder / "summary.json", summary)

    print("\n=== Single-level run complete ===")
    print(f"Lane exit codes: {exit_codes}")
    if convergence["converged"]:
        row = convergence["converged_at"]
        print(f"Converged at iteration {row['iteration']:02d}: gap {row['gap']:.4%}")
        print(f"Best UB (bound):     {row['ub_best_objective_bound']:,.2f}")
        print(f"Best UB (incumbent): {row['ub_best_objective']:,.2f}")
        print(f"Best LB (incumbent): {row['best_lb_so_far']:,.2f}")
    else:
        print("Not converged.")
    print(f"Results saved to: {run_folder}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=None,
                   help=f"data file (default {DATA}; with --pivots-from, the two-level run's data file)")
    g = p.add_argument_group("pivots and rates")
    g.add_argument("--pivots-from", metavar="TWO_LEVEL_RUN",
                   help="take the UB pivots and rates from this two-level run folder (default: seeded pivots)")
    g.add_argument("--initial-rate", type=float, default=0.10, help="seeded pivots: rate of iteration 1")
    g.add_argument("--rate-step", type=float, default=0.10,
                   help="rate step (seeded pivots; with --pivots-from, after the two-level run's last iteration)")
    g.add_argument("--max-rate", type=float, default=1.0)
    g.add_argument("--no-extend", action="store_true",
                   help="with --pivots-from: stop after the two-level run's last iteration")
    g.add_argument("--allow-incomplete", action="store_true",
                   help="with --pivots-from: use the completed iterations of an unfinished run")
    g.add_argument("--seed", type=int, default=42, help="seed of the seeded pivots and of the LB edges")
    g.add_argument("--dry-run", action="store_true", help="print the schedule and exit")
    g = p.add_argument_group("trials and tolerances")
    g.add_argument("--ub-trials", type=int, default=5,
                   help="UB trials (with --pivots-from: of the extended iterations)")
    g.add_argument("--lb-trials", type=int, default=5)
    g.add_argument("--epsilon", type=float, default=0.015)
    g.add_argument("--mip-gap", type=float, default=0.005, help="MIP gap of every solve")
    g = p.add_argument_group("UB_unrestricted lane (two-level aggregation)")
    g.add_argument("--ratio", type=float, default=8, help="super-cluster ratio r")
    g.add_argument("--min-super-clusters", type=int, default=6)
    g.add_argument("--pmedian-time-limit", type=int, default=720)
    g = p.add_argument_group("lanes and resources (adapt threads, memory and CPUs to your computer)")
    g.add_argument("--lanes", default="UB,LB", help="lanes to start, e.g. UB,LB,UB_unrestricted")
    g.add_argument("--threads", type=int, default=16, help="Gurobi threads per lane")
    g.add_argument("--mem-limit", type=float, default=80, help="Gurobi soft memory limit per lane (GB)")
    g.add_argument("--time-limit", type=float, default=8 * 3600, help="seconds per solve")
    g.add_argument("--ub-cpus", default="none", help='CPUs of the UB lane, e.g. "0-15"; "none" = no pinning')
    g.add_argument("--lb-cpus", default="none", help="CPUs of the LB lane")
    g.add_argument("--unrestricted-cpus", default="none", help="CPUs of the UB_unrestricted lane")
    g = p.add_argument_group("attach a lane to an existing run folder")
    g.add_argument("--attach", choices=ALL_LANES, help="start this lane in --run-folder")
    g.add_argument("--run-folder", help="single-level run folder")
    g.add_argument("--cpus", default=None, help="CPUs of the attached lane")
    g.add_argument("--overwrite", action="store_true", help="run a lane that already ran again")
    p.add_argument("--lane", choices=ALL_LANES, help=argparse.SUPPRESS)  # set by the launcher
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.lane:
        run_lane(args.lane, args.run_folder)
    elif args.attach:
        if not args.run_folder:
            sys.exit("ERROR: --attach needs --run-folder")
        attach(args)
    else:
        launch(args)
