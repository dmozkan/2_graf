"""Single-level iterative simulation: lanes, trials and the convergence check.

Lanes (each a separate process, all in one run folder):
  UB               single-level UB (single_level.aggregate_single_level) on the
                   pivots of UB trial t
  LB               full model on the edge sample of LB trial t, sub-trial 1
                   (all siting free)
  UB_unrestricted  two-level UB and recovery on the same pivots without the
                   product-aware flow restriction (flow-preserved recovery);
                   not used for the gap

The pivots of UB trial t at iteration i are either seeded (sampling.py, the
same pivots as two-level UB trial t at that rate) or, for a run started with
--pivots-from, the Level 1 pivots that UB trial t at iteration i of that
two-level run used (source_pivots.json in the run folder).

Gap at iteration i: (min objective bound over the UB trials at iterations <= i -
max objective over the LB trials at iterations <= i) / that min objective bound,
i.e. both bounds are the best found so far. A trial of any
status counts once it has an incumbent (a UB trial also needs its objective
bound). Once a gap <= epsilon, a STOP file is written and all lanes stop.
"""

from pathlib import Path

from . import solver
from .aggregation.single_level import aggregate_single_level
from .aggregation.two_level import TwoLevelAggregation
from .affinity import parse_cpus, pin_process
from .model_builder import ModelBuilder
from .results import append_csv_row, json_safe, read_json, write_facility_counts, write_json, write_text
from .sampling import edge_seed, pivot_seed, sample_edges, sample_pivots
from .timing import Stopwatch, empty_fields

GAP_LANES = ("UB", "LB")
UNRESTRICTED_LANE = "UB_unrestricted"
ALL_LANES = list(GAP_LANES) + [UNRESTRICTED_LANE]

GAP_RULE = (
    "gap(i) = (min objective bound over the UB trials at iterations <= i - max "
    "objective over the LB trials at iterations <= i) / that min objective bound; "
    "any solver status, a trial counts once it has an incumbent (UB trials also need "
    "an objective bound); computed when the UB lane and the LB lane each have such a "
    "trial at i; a lane at the maximum rate contributes its last solved iteration"
)


def phase_dir(run_folder, iteration, lane):
    return Path(run_folder) / "iterations" / f"iter_{iteration:02d}" / lane


def resources_of(params):
    return solver.Resources(params["threads"], params["mem_limit_gb"], params["time_limit"])


# Rate summaries and convergence 


def summary_trial(record):
    """Rate-summary entry of a trial record."""
    entry = {"trial": record["trial"], "optimal": record["trial_optimal"],
             "status": record["trial_status"]}
    if "two_level_status" in record:
        entry["two_level_status"] = record["two_level_status"]
    entry.update({
        "objective": record["trial_objective"],
        "objective_bound": record["trial_objective_bound"],
        "solver_mip_gap": record["trial_solver_mip_gap"],
        "trial_wall_s": record["trial_wall_s"],
    })
    return entry


def rate_best(trials, lane):
    """Best trial of a rate: LB max objective, UB lanes min objective bound."""
    with_incumbent = [t for t in trials if t["objective"] is not None]
    if lane == "LB":
        eligible, pick = with_incumbent, lambda ts: max(ts, key=lambda t: t["objective"])
    else:
        eligible = [t for t in with_incumbent if t.get("objective_bound") is not None]
        pick = lambda ts: min(ts, key=lambda t: t["objective_bound"])
    if not eligible:
        return None
    best = pick(eligible)
    return {"trial": best["trial"], "optimal": best["optimal"], "status": best.get("status"),
            "objective": best["objective"], "objective_bound": best.get("objective_bound")}


def best_fields(summary_trials, lane):
    best = rate_best(summary_trials, lane) or {}
    return {
        "optimal_trials": sum(1 for t in summary_trials if t["optimal"]),
        "trials_with_incumbent": sum(1 for t in summary_trials if t["objective"] is not None),
        "best_trial": best.get("trial"),
        "best_trial_optimal": best.get("optimal"),
        "best_trial_status": best.get("status"),
        "best_objective": best.get("objective"),
        "best_objective_bound": best.get("objective_bound"),
        "best_rule": (
            "max objective over the trials with an incumbent" if lane == "LB"
            else "min objective bound over the trials with an incumbent"
        ),
    }


def _lane_fields(prefix, summary, best):
    trials = summary["trials"] if summary else []
    best = best or {}
    return {
        f"{prefix}_finished": summary is not None,
        f"{prefix}_trials_run": summary["trials_run"] if summary else None,
        f"{prefix}_optimal_trials": sum(1 for t in trials if t["optimal"]) if summary else None,
        f"{prefix}_trials_with_incumbent": (
            sum(1 for t in trials if t["objective"] is not None) if summary else None
        ),
        f"{prefix}_best_trial": best.get("trial"),
        f"{prefix}_best_trial_optimal": best.get("optimal"),
        f"{prefix}_best_trial_status": best.get("status"),
        f"{prefix}_best_objective": best.get("objective"),
        f"{prefix}_best_objective_bound": best.get("objective_bound"),
    }


def _fmt(value, spec):
    return format(value, spec) if value is not None else "N/A"


def _log_line(row):
    return (
        f"Iter {row['iteration']:02d} | UB rate={_fmt(row['ub_rate'], '.2%')} | "
        f"LB rate={_fmt(row['lb_rate'], '.2%')} | "
        f"UB bound={_fmt(row['ub_best_objective_bound'], ',.2f')} "
        f"(incumbent {_fmt(row['ub_best_objective'], ',.2f')}, "
        f"trial {row['ub_best_trial']} {row['ub_best_trial_status']}; "
        f"{row['ub_trials_with_incumbent'] or 0}/{row['ub_trials_run'] or 0} with incumbent, "
        f"{row['ub_optimal_trials'] or 0} optimal) | "
        f"LB={_fmt(row['lb_best_objective'], ',.2f')} "
        f"(trial {row['lb_best_trial']} {row['lb_best_trial_status']}; "
        f"{row['lb_trials_with_incumbent'] or 0}/{row['lb_trials_run'] or 0} with incumbent, "
        f"{row['lb_optimal_trials'] or 0} optimal) | "
        f"best UB={_fmt(row['best_ub_so_far'], ',.2f')} | "
        f"best LB={_fmt(row['best_lb_so_far'], ',.2f')} | Gap={_fmt(row['gap'], '.4%')}"
    )


def evaluate_convergence(run_folder, params):
    """Gap table from the rate summaries (convergence.json, convergence_log.txt).

    Writes the STOP file on convergence. A lane that no longer solves (already
    at the maximum rate) contributes its last solved iteration.
    """
    run_folder = Path(run_folder)
    rows, best_lb, best_lb_iteration, converged_row = [], None, None, None
    # z^(1) bar: best (smallest) UB objective bound so far, with its incumbent and iteration
    best_ub = best_ub_objective = best_ub_iteration = None
    last = {"UB": None, "LB": None}

    for entry in params["schedule"]:
        iteration = entry["iteration"]
        summaries = {}
        for lane, key in (("UB", "ub_rate"), ("LB", "lb_rate")):
            if entry[key] is None:
                summaries[lane] = last[lane]
            else:
                summaries[lane] = read_json(phase_dir(run_folder, iteration, lane) / "rate_summary.json")
                if summaries[lane] is not None:
                    last[lane] = summaries[lane]
        ub, lb = summaries["UB"], summaries["LB"]
        ub_sel = rate_best(ub["trials"], "UB") if ub else None
        lb_sel = rate_best(lb["trials"], "LB") if lb else None
        ub_bound = ub_sel["objective_bound"] if ub_sel else None
        lb_objective = lb_sel["objective"] if lb_sel else None

        ub_tightened = ub_bound is not None and (best_ub is None or ub_bound < best_ub)
        if ub_tightened:
            best_ub, best_ub_objective, best_ub_iteration = ub_bound, ub_sel["objective"], ub["iteration"]
        if lb_objective is not None and (best_lb is None or lb_objective > best_lb):
            best_lb, best_lb_iteration = lb_objective, lb["iteration"]
        # Computed once the UB lane and the LB lane each have a trial at this iteration
        gap = None
        if ub_bound is not None and lb_objective is not None and abs(best_ub) > 1e-10:
            gap = (best_ub - best_lb) / abs(best_ub)

        row = {
            "iteration": iteration,
            "pivot_source": entry["pivot_source"],
            "ub_rate": ub["rate"] if ub else entry["ub_rate"],
            "ub_iteration": ub["iteration"] if ub else None,
            "lb_rate": lb["rate"] if lb else entry["lb_rate"],
            "lb_iteration": lb["iteration"] if lb else None,
            **_lane_fields("ub", ub, ub_sel),
            **_lane_fields("lb", lb, lb_sel),
            "best_ub_so_far": best_ub if gap is not None else None,
            "best_ub_so_far_objective": best_ub_objective if gap is not None else None,
            "best_ub_iteration": best_ub_iteration if gap is not None else None,
            "ub_tightened": ub_tightened,
            "best_lb_so_far": best_lb if gap is not None else None,
            "best_lb_iteration": best_lb_iteration if gap is not None else None,
            "gap": gap,
        }
        rows.append(row)
        if converged_row is None and gap is not None and gap <= params["epsilon"]:
            converged_row = row

    result = {"epsilon": params["epsilon"], "gap_rule": GAP_RULE,
              "converged": converged_row is not None, "converged_at": converged_row,
              "iterations": rows}
    write_json(run_folder / "convergence.json", result)

    lines = ["SINGLE-LEVEL ITERATIVE CONVERGENCE LOG", "=" * 80]
    lines += [_log_line(r) for r in rows if r["ub_iteration"] is not None or r["lb_iteration"] is not None]
    if converged_row is not None:
        lines.append(f"CONVERGED at iteration {converged_row['iteration']:02d}: gap "
                     f"{converged_row['gap']:.4%} <= {params['epsilon']:.2%}")
    write_text(run_folder / "convergence_log.txt", "\n".join(lines) + "\n")

    if converged_row is not None and not (run_folder / "STOP").exists():
        write_json(run_folder / "STOP", converged_row)
    return result


# Trials


def trial_pivots(source_pivots, iteration, trial, rate, nodes, base_seed):
    """(pivots, sample_seed) of UB trial ``trial``; sample_seed None for pivots of a two-level run."""
    pivots = (source_pivots or {}).get(str(iteration), {}).get(str(trial))
    if pivots is not None:
        return list(pivots), None
    return sample_pivots(nodes, rate, trial, base_seed), pivot_seed(rate, trial, base_seed)


def _save_incumbent(model, trial_dir, prefix=""):
    counts = solver.extract_facility_counts(model)
    write_facility_counts(trial_dir / f"{prefix}facility_counts.json", counts)
    write_json(trial_dir / f"{prefix}solution.json", solver.extract_solution(model))
    return counts


def single_level_trial(lane, network, rate, trial, trial_dir, params, stop_file, pivots=None, sample_seed=None):
    """One single-level UB trial (on ``pivots``) or LB trial; returns its record."""
    trial_sw = Stopwatch().start()
    with Stopwatch() as sampling_sw:
        network.resetNetwork()
        if lane == "UB":
            aggregate_single_level(network, pivots)
            sample = [int(p) for p in pivots]
        else:
            # sub-trial 1: the edges of two-level LB trial t, sub-trial 1
            sample_seed = edge_seed(rate, trial, 1, params["seed"])
            network.active_LB_edges = sample_edges(
                network._all_directed_edges, rate, trial, 1, params["seed"]
            )
            sample = [(int(i), int(j)) for i, j in network.active_LB_edges]
    write_json(trial_dir / ("pivots.json" if lane == "UB" else "sampled_edges.json"), sample)

    mip_gap = params["ub_mip_gap"] if lane == "UB" else params["lb_mip_gap"]
    with Stopwatch() as build_sw:
        network.createModel(UBmodel=(lane == "UB"), LBmodel=(lane == "LB"))
        solver.set_params(network.model, mip_gap, resources_of(params), solver.SINGLE_LEVEL_PARAMS)
    with Stopwatch() as solve_sw:
        result = solver.solve(network.model, stop_file)
    if result["has_solution"]:
        _save_incumbent(network.model, trial_dir)
    trial_sw.stop()
    return {
        "sample_seed": sample_seed,
        "sample_size": len(sample),
        **result,
        **trial_sw.fields("trial"),
        **sampling_sw.fields("sampling"),
        **build_sw.fields("build"),
        **solve_sw.fields("solve"),
    }


def unrestricted_trial(network, aggregation, trial, trial_dir, params, stop_file, pivots, sample_seed):
    """Two-level UB and recovery without the UB flow restriction; returns its record."""
    resources = resources_of(params)
    trial_sw = Stopwatch().start()
    with Stopwatch() as aggregation_sw:
        network.resetNetwork()
        structure = aggregation.apply(network, pivots)
    write_json(trial_dir / "diagnostics.json", json_safe({
        "level1": {"sample_seed": sample_seed, "num_pivots": len(pivots), "pivots": [int(p) for p in pivots]},
        "level2": {
            "num_medoids": len(structure["medoids"]),
            "medoids": structure["medoids"],
            "assignment": structure["assignment"],
            "super_clusters": structure["super_clusters"],
            "super_cluster_neighbors": structure["super_cluster_neighbors"],
        },
    }))

    with Stopwatch() as build_sw:
        network.createModel(UBmodel=True, restrict_ub_flows_to_candidates=False)
        solver.set_params(network.model, params["ub_mip_gap"], resources, solver.TWO_LEVEL_PARAMS)
    with Stopwatch() as solve_sw:
        two_level_result = solver.solve(network.model, stop_file)

    record = {
        "sample_seed": sample_seed,
        "two_level_objective": two_level_result["objective"],
        "two_level_status": two_level_result["status_name"],
        "two_level_optimal": two_level_result["optimal"],
        "two_level_objective_bound": two_level_result["objective_bound"],
        "two_level_solver_mip_gap": two_level_result["solver_mip_gap"],
        "two_level_error": two_level_result["error"],
        "recovered_objective": None,
        "recovered_status": None,
        "recovered_objective_bound": None,
        "recovered_solver_mip_gap": None,
        **aggregation_sw.fields("aggregation"),
        **build_sw.fields("twolevel_build"),
        **solve_sw.fields("twolevel_solve"),
        **empty_fields("recovery_build"),
        **empty_fields("recovery_solve"),
    }
    if two_level_result["has_solution"]:
        two_level_counts = _save_incumbent(network.model, trial_dir, "two_level_")
        if not stop_file.exists():
            recovery_result = aggregation.recover(
                network, two_level_counts, structure, params["ub_mip_gap"], resources,
                warm_start=params["recovery_warm_start"], restrict_flows=False,
            )
            record.update(recovery_result["timing"])
            if recovery_result["objective"] is None:
                record["recovered_status"] = "NO_SOLUTION"
            elif (
                recovery_result["objective_bound"] is not None
                and two_level_result["objective_bound"] is not None
                and recovery_result["objective_bound"] > two_level_result["objective_bound"]
            ):
                print(f"  trial {trial:02d}: recovery worse than two-level UB (objective bound "
                      f"{recovery_result['objective_bound']:,.2f} > {two_level_result['objective_bound']:,.2f}); discarded")
                record["recovered_status"] = "DISCARDED_WORSE_THAN_TWO_LEVEL"
                record["discarded_recovered_objective"] = recovery_result["objective"]
                record["discarded_recovered_objective_bound"] = recovery_result["objective_bound"]
            else:
                record.update({
                    "recovered_objective": recovery_result["objective"],
                    "recovered_status": recovery_result["status_name"],
                    "recovered_objective_bound": recovery_result["objective_bound"],
                    "recovered_solver_mip_gap": recovery_result["solver_mip_gap"],
                })
                write_facility_counts(trial_dir / "recovered_facility_counts.json", recovery_result["counts"])
                write_json(trial_dir / "recovered_solution.json", recovery_result["solution"])
    trial_sw.stop()
    record.update(trial_sw.fields("trial"))
    return record


# Lane process 


def run_lane(lane, run_folder):
    """Run one lane over the schedule until STOP or the last iteration."""
    run_folder = Path(run_folder)
    params = read_json(run_folder / "parameters.json")
    source_pivots = read_json(run_folder / "source_pivots.json")
    pin_process(parse_cpus(params["cpus"][lane]), f"{lane} lane")
    stop_file = run_folder / "STOP"
    performance_csv = run_folder / f"performance_{lane}.csv"
    rate_key = "lb_rate" if lane == "LB" else "ub_rate"

    # A UB_unrestricted lane attached after STOP solves the iterations the UB
    # lane solved, so that every UB trial has its counterpart
    last_iteration = None
    if lane == UNRESTRICTED_LANE and stop_file.exists():
        solved = [e["iteration"] for e in params["schedule"]
                  if (phase_dir(run_folder, e["iteration"], "UB") / "rate_summary.json").exists()]
        last_iteration = max(solved) if solved else 0
        stop_file = run_folder / "STOP.unused"
        print(f"[{lane} lane] the run has stopped; solving iterations up to {last_iteration}.")

    print(f"[{lane} lane] loading data: {params['data_path']}")
    with Stopwatch() as setup_sw:
        network = ModelBuilder(params["data_path"])
    aggregation = TwoLevelAggregation(
        params["super_cluster_ratio"], params["min_super_clusters"], params["pmedian_time_limit"]
    )

    for entry in params["schedule"]:
        iteration, rate = entry["iteration"], entry[rate_key]
        if last_iteration is not None and iteration > last_iteration:
            break
        if stop_file.exists():
            print(f"[{lane} lane] STOP found before iteration {iteration}, ending.")
            break
        if rate is None:
            print(f"[{lane} lane] iteration {iteration:02d}: already at the maximum rate.")
            continue

        if lane == "LB":
            trial_ids, pivot_source = list(range(1, params["lb_trials"] + 1)), None
        else:
            trial_ids = entry["ub_trial_ids"] or list(range(1, params["ub_trials"] + 1))
            pivot_source = entry["pivot_source"]

        root = phase_dir(run_folder, iteration, lane)
        root.mkdir(parents=True, exist_ok=True)
        print(f"\n[{lane} lane] iteration {iteration:02d} | rate {rate:.2%}"
              + (f" | pivots: {pivot_source}" if pivot_source else ""))

        phase_sw = Stopwatch().start()
        trials = []
        for trial in trial_ids:
            if stop_file.exists():
                print(f"[{lane} lane] STOP found, skipping the remaining trials.")
                break
            trial_dir = root / f"trial_{trial:02d}"
            trial_dir.mkdir(parents=True, exist_ok=True)

            if lane == "LB":
                result = single_level_trial(lane, network, rate, trial, trial_dir, params, stop_file)
            else:
                pivots, sample_seed = trial_pivots(
                    source_pivots, iteration, trial, rate, network._full_node, params["seed"]
                )
                if lane == "UB":
                    result = single_level_trial(
                        lane, network, rate, trial, trial_dir, params, stop_file, pivots, sample_seed
                    )
                else:
                    result = unrestricted_trial(
                        network, aggregation, trial, trial_dir, params, stop_file, pivots, sample_seed
                    )

            if lane == UNRESTRICTED_LANE:
                outcome = {
                    "trial_optimal": result["two_level_status"] == "OPTIMAL"
                    and result["recovered_status"] == "OPTIMAL",
                    "trial_status": result["recovered_status"],
                    "trial_objective": result["recovered_objective"],
                    "trial_objective_bound": result["recovered_objective_bound"],
                    "trial_solver_mip_gap": result["recovered_solver_mip_gap"],
                }
            else:
                outcome = {
                    "trial_optimal": result["optimal"],
                    "trial_status": result["status_name"],
                    "trial_objective": result["objective"],
                    "trial_objective_bound": result["objective_bound"],
                    "trial_solver_mip_gap": result["solver_mip_gap"],
                }

            record = {"lane": lane, "iteration": iteration, "rate": rate, "trial": trial,
                      "pivot_source": pivot_source, **result, **outcome}
            write_json(trial_dir / "trial_summary.json", record)
            append_csv_row(performance_csv, record)
            trials.append(record)
            print(f"[{lane} lane] trial {trial:02d}: status={outcome['trial_status']} | "
                  f"objective={outcome['trial_objective']} | "
                  f"objective_bound={outcome['trial_objective_bound']} | "
                  f"wall={record['trial_wall_s']:.1f}s")

        phase_sw.stop()
        summary_trials = [summary_trial(t) for t in trials]
        write_json(root / "rate_summary.json", {
            "lane": lane,
            "iteration": iteration,
            "rate": rate,
            "pivot_source": pivot_source,
            "trials_planned": len(trial_ids),
            "trials_run": len(trials),
            **best_fields(summary_trials, lane),
            "trials": summary_trials,
            **phase_sw.fields("phase"),
            **setup_sw.fields("setup"),
        })

        if lane in GAP_LANES:
            convergence = evaluate_convergence(run_folder, params)
            if convergence["converged"]:
                print(f"[{lane} lane] converged: {convergence['converged_at']}")
                break
    print(f"[{lane} lane] done.")
