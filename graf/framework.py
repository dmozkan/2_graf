"""Two-level iterative aggregation matheuristic.

Every iteration runs
  1. the UB phase: per UB trial, sample pivots, build the two-level network,
     solve the two-level model, then the recovery; the UB of the iteration is
     the minimum objective bound (Gurobi ObjBound) over the recovered solves,
  2. the LB phase: per UB trial with a recovery solution, restrict the
     high-capital siting of the full model (P) to the Level 1 clusters of the
     recovered high-capital sites, sample edges ``lb_trials`` times and solve;
     the LB is the maximum objective (incumbent) over all these solves,
and stops once (best UB so far - best LB so far) / best UB so far <= epsilon
(Gap^(R)) or both rates reached max_rate. The best two-level UB so far gives
Gap^(2), which is reported only. A solve of any status counts once it has an
incumbent. The rates grow by high_step after an improvement of the iteration's
bound of at least improvement_threshold, else by low_step; iteration 2 always
takes high_step.

Run folder layout:
  parameters.json, summary.json, convergence_log.txt, performance.csv
  iterations/iter_XX/UB/best_trial.json
  iterations/iter_XX/UB/trial_YY/   diagnostics, trial_summary, two-level and
                                    recovered facility counts and solutions, recovery region
  iterations/iter_XX/LB/            summary, best solution and facility counts, candidate nodes
  iterations/iter_XX/LB/trial_YY/   candidate nodes, summary, sub_trial_ZZ/
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from . import solver
from .model_builder import ModelBuilder
from .aggregation.two_level import recovery_region
from .results import append_csv_row, json_safe, new_run_folder, write_facility_counts, write_json
from .sampling import sample_edges, sample_pivots
from .timing import Stopwatch, empty_fields


@dataclass
class Settings:
    """Rates, trials and tolerances of the two-level framework."""

    initial_ub_rate: float = 0.10
    initial_lb_rate: float = 0.10
    high_step: float = 0.10
    low_step: float = 0.05
    improvement_threshold: float = 0.005
    max_rate: float = 1.0
    ub_trials: int = 5
    lb_trials: int = 3  # edge samples per UB trial (candidate region fixed)
    epsilon: float = 0.015
    ub_mip_gap: float = 0.005
    lb_mip_gap: float = 0.005
    recovery_warm_start: bool = True
    lb_warm_start: bool = True
    seed: Optional[int] = 42  # None = unseeded samples


def gap(ub, lb):
    """Relative gap (UB - LB) / |UB|, or None."""
    if ub is None or lb is None or abs(ub) <= 1e-10:
        return None
    return (ub - lb) / abs(ub)


def _running_min(best, value):
    """(new best, tightened): the smaller of best and value; tightened if value is the new best."""
    if value is None:
        return best, False
    if best is None or value < best:
        return value, True
    return best, False


def next_rates(ub_rate, lb_rate, prev_ub, curr_ub, prev_lb, curr_lb, settings, second_iteration):
    """Next UB and LB rates; each grows by the high step after an improvement."""
    s = settings
    if second_iteration:
        ub_step = lb_step = s.high_step
    else:
        if prev_ub is None or curr_ub is None or abs(prev_ub) <= 1e-10:
            ub_step = s.high_step
        else:
            improvement = (prev_ub - curr_ub) / abs(prev_ub)
            ub_step = s.high_step if improvement >= s.improvement_threshold else s.low_step
        if prev_lb is None or curr_lb is None or abs(prev_lb) <= 1e-10:
            lb_step = s.high_step
        else:
            improvement = (curr_lb - prev_lb) / abs(prev_lb)
            lb_step = s.high_step if improvement >= s.improvement_threshold else s.low_step
    return (
        round(min(s.max_rate, ub_rate + ub_step), 10),
        round(min(s.max_rate, lb_rate + lb_step), 10),
    )


# LB on a candidate region (also used by tests/lb_region.py)


def lb_candidate_region(recovered_counts, level1_clusters, high_capex_techs):
    """(sited pivots, candidate nodes): Level 1 clusters of the high-capital sites."""
    sited_pivots = set()
    for key, value in recovered_counts.items():
        parsed = solver.parse_facility_key(key)
        if parsed is not None and parsed[1] in high_capex_techs and float(value) > 0.5:
            sited_pivots.add(parsed[0])
    candidate_nodes = set(sited_pivots)
    for pivot in sited_pivots:
        candidate_nodes.update(level1_clusters.get(pivot, [pivot]))
    return sorted(sited_pivots), sorted(candidate_nodes)


def solve_lb_trial(
    network,
    candidate_nodes,
    warm_start_counts,
    rate,
    trial,
    sub_trials,
    mip_gap,
    resources,
    seed,
    trial_dir,
    csv_path=None,
    csv_fields=None,
    log=print,
):
    """LB trial: ``sub_trials`` edge samples on one candidate region.

    The high-capital technologies may be sited only at ``candidate_nodes``;
    all other technologies everywhere. Sub-trial s draws the edge sample of
    (trial, s) at ``rate`` (sampling.py). Each sub-trial writes sub_trial_ZZ/
    (solution, facility counts, summary). Returns (sub-trial records, best sub-trial record);
    the best sub-trial has the largest objective, and keeps its solution and facility counts.
    """
    sub_trial_records, best_sub = [], None
    for sub_trial in range(1, sub_trials + 1):
        sub_dir = Path(trial_dir) / f"sub_trial_{sub_trial:02d}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        log(f"  LB trial {trial:02d} | sub-trial {sub_trial:02d}/{sub_trials}: "
            f"edges at rate {rate:.2%}, {len(candidate_nodes)} candidate nodes")

        sub_sw = Stopwatch().start()
        with Stopwatch() as sampling_sw:
            network.resetNetwork()
            network.active_LB_edges = sample_edges(
                network._all_directed_edges, rate, trial, sub_trial, seed
            )
            network.lb_high_capex_nodes = list(candidate_nodes)
        with Stopwatch() as build_sw:
            network.createModel(LBmodel=True, restrict_flows_to_candidates=True)
            if warm_start_counts is not None:
                n = solver.apply_warm_start(network.model, warm_start_counts)
                log(f"  LB trial {trial:02d} | sub-trial {sub_trial:02d}: warm start on {n} counts")
            solver.set_params(network.model, mip_gap, resources, solver.LB_PARAMS)
        with Stopwatch() as solve_sw:
            result = solver.solve(network.model)
        sub_sw.stop()

        solution, counts = {}, {}
        if result["has_solution"]:
            solution = solver.extract_solution(network.model)
            counts = solver.extract_facility_counts(network.model)
        else:
            log(f"  LB trial {trial:02d} | sub-trial {sub_trial:02d}: "
                f"{result['status_name']}, no incumbent")
        write_json(sub_dir / "solution.json", solution)
        write_facility_counts(sub_dir / "facility_counts.json", counts)

        timing = {
            **sub_sw.fields("trial"),
            **sampling_sw.fields("sampling"),
            **build_sw.fields("build"),
            **solve_sw.fields("solve"),
        }
        record = {
            "sub_trial": sub_trial,
            "objective": result["objective"],
            "status": result["status_name"],
            "objective_bound": result["objective_bound"],
            "solver_mip_gap": result["solver_mip_gap"],
            **timing,
            "solver_error": result["error"],
        }
        write_json(sub_dir / "summary.json", {
            **(csv_fields or {}),
            "lb_trial": trial,
            "lb_rate": rate,
            **record,
            "warm_start": warm_start_counts is not None,
            "candidate_nodes_count": len(candidate_nodes),
            "threads": resources.threads,
            "soft_mem_limit_gb": resources.mem_limit_gb,
        })
        if csv_path is not None:
            append_csv_row(csv_path, {
                **(csv_fields or {}),
                "phase": "LB",
                "trial": trial,
                "rate": rate,
                **record,
                "status": result["status"],
                "status_name": result["status_name"],
                "objective_value": result["objective"],
                "candidate_nodes": len(candidate_nodes),
                "warm_start": "true" if warm_start_counts is not None else "false",
            })
        sub_trial_records.append(record)
        if result["objective"] is not None and (best_sub is None or result["objective"] > best_sub["objective"]):
            best_sub = {**record, "solution": solution, "counts": counts}
    return sub_trial_records, best_sub


# Framework


class TwoLevelFramework:
    """Two-level iterative matheuristic on one data file."""

    def __init__(self, data_path, aggregation, settings, resources, run_suffix="", verbose=True):
        self.data_path = str(data_path)
        self.aggregation = aggregation
        self.settings = settings
        self.resources = resources
        self.run_suffix = run_suffix
        self.verbose = verbose
        # Setup (data loading, distance matrices) is reported apart from the run
        with Stopwatch() as setup_sw:
            self.network = ModelBuilder(self.data_path)
        self.setup_timing = setup_sw.fields("setup")

    def _log(self, message):
        if self.verbose:
            print(message)

    # Main loop

    def run(self, experiment="two_level"):
        """Run until convergence or max_rate; returns the summary dict."""
        s = self.settings
        self.run_folder, timestamp = new_run_folder(self.data_path, experiment, self.run_suffix)
        self.performance_csv = self.run_folder / "performance.csv"
        write_json(self.run_folder / "parameters.json", {
            "timestamp": timestamp,
            "data_path": self.data_path,
            **asdict(s),
            "super_cluster_ratio": self.aggregation.super_cluster_ratio,
            "min_super_clusters": self.aggregation.min_super_clusters,
            "pmedian_time_limit": self.aggregation.pmedian_time_limit,
            **asdict(self.resources),
        })
        log_file = self.run_folder / "convergence_log.txt"
        log_file.write_text("TWO-LEVEL ITERATIVE CONVERGENCE LOG\n" + "=" * 80 + "\n", encoding="utf-8")

        # Best bounds so far: z^(R) bar (recovered) and z^(2) bar (two-level) as running
        # minima of the objective bounds, z^LB bar as running maximum of the objectives
        best_ub = best_ub_objective = best_ub_iteration = None
        best_two_level_bound = best_two_level_iteration = None
        best_lb = None
        prev_ub = prev_lb = None  # iteration values, for the rate control
        ub_rate, lb_rate = s.initial_ub_rate, s.initial_lb_rate
        iteration, converged, iteration_records = 0, False, []
        run_sw = Stopwatch().start()

        while True:
            iteration += 1
            iteration_sw = Stopwatch().start()
            iter_dir = self.run_folder / "iterations" / f"iter_{iteration:02d}"
            with Stopwatch() as ub_sw:
                ub = self._ub_phase(iteration, ub_rate, iter_dir / "UB")
            with Stopwatch() as lb_sw:
                lb_objective = self._lb_phase(iteration, lb_rate, ub, iter_dir / "LB")

            # Recovered UB of the iteration (z^(R)_l): objective bound of the selected trial
            iteration_ub, iteration_ub_objective = ub["best_ub_objective_bound"], ub["best_ub_objective"]
            best_ub, ub_tightened = _running_min(best_ub, iteration_ub)
            if ub_tightened:
                best_ub_objective, best_ub_iteration = iteration_ub_objective, iteration
            # Two-level UB of the iteration (z^(2)_l): min two-level objective bound over the trials
            two_level_bounds = [
                r["two_level_objective_bound"] for r in ub["trial_results"]
                if r["two_level_objective_bound"] is not None
            ]
            iteration_two_level_bound = min(two_level_bounds) if two_level_bounds else None
            best_two_level_bound, two_level_tightened = _running_min(
                best_two_level_bound, iteration_two_level_bound
            )
            if two_level_tightened:
                best_two_level_iteration = iteration
            if lb_objective is not None:
                best_lb = lb_objective if best_lb is None else max(best_lb, lb_objective)
            current_gap = gap(best_ub, best_lb)  # Gap^(R), the convergence criterion
            gap_two_level = gap(best_two_level_bound, best_lb)  # Gap^(2), reported only
            iteration_sw.stop()

            with open(log_file, "a", encoding="utf-8") as f:
                f.write(
                    f"Iter {iteration:02d} | UB rate={ub_rate:.2%} | LB rate={lb_rate:.2%} | "
                    f"UB={best_ub:,.2f} | LB={_fmt(best_lb, ',.2f')} | "
                    f"Gap={_fmt(current_gap, '.4%')} | "
                    f"Wall={iteration_sw.wall_s:.1f}s | CPU={iteration_sw.cpu_s:.1f}s\n"
                )
            iteration_records.append({
                "iteration": iteration,
                "ub_rate": ub_rate,
                "lb_rate": lb_rate,
                "selected_ub_trial": ub["selected_trial"],
                "selected_ub_two_level_objective": ub["selected_two_level_objective"],
                "selected_ub_recovered_objective": ub["selected_recovered_objective"],
                "ub_selection_metric": ub["selection_metric"],
                "ub_selection_mode": ub["selection_mode"],
                "selected_ub_two_level_status": ub["selected_two_level_status"],
                "selected_ub_recovered_status": ub["selected_recovered_status"],
                # recovered UB: this iteration, best so far, and whether this iteration tightened it
                "ub_objective": iteration_ub_objective,
                "ub_objective_bound": iteration_ub,
                "best_ub_objective": best_ub_objective,
                "best_ub_objective_bound": best_ub,
                "best_ub_iteration": best_ub_iteration,
                "ub_tightened": ub_tightened,
                # two-level UB: same fields
                "two_level_objective_bound": iteration_two_level_bound,
                "best_two_level_objective_bound": best_two_level_bound,
                "best_two_level_iteration": best_two_level_iteration,
                "two_level_tightened": two_level_tightened,
                "lb_objective": lb_objective,
                "best_lb_so_far": best_lb,
                "gap": current_gap,
                "gap_two_level": gap_two_level,
                "used_fallback": ub["used_fallback"],
                **ub_sw.fields("ub_phase"),
                **lb_sw.fields("lb_phase"),
                **iteration_sw.fields("iteration"),
                **run_sw.fields("elapsed"),
            })

            if current_gap is not None and current_gap <= s.epsilon:
                converged = True
                break
            if ub_rate >= s.max_rate and lb_rate >= s.max_rate:
                break
            ub_rate, lb_rate = next_rates(
                ub_rate, lb_rate, prev_ub, iteration_ub, prev_lb, lb_objective, s, iteration == 1
            )
            prev_ub, prev_lb = iteration_ub, lb_objective

        run_sw.stop()
        timing = {**run_sw.fields("total"), **self.setup_timing}
        summary = {
            "timestamp": timestamp,
            "converged": converged,
            "total_iterations": iteration,
            **timing,
            "epsilon": s.epsilon,
            "final_ub_rate": iteration_records[-1]["ub_rate"],
            "final_lb_rate": iteration_records[-1]["lb_rate"],
            "iterations": iteration_records,
            "best_UB": best_ub,
            "best_UB_objective": best_ub_objective,
            "best_UB_iteration": best_ub_iteration,
            "best_LB": best_lb,
            "gap": gap(best_ub, best_lb),
            "best_two_level_objective_bound": best_two_level_bound,
            "best_two_level_iteration": best_two_level_iteration,
            "gap_two_level": gap(best_two_level_bound, best_lb),
        }
        write_json(self.run_folder / "summary.json", summary)
        append_csv_row(self.performance_csv, {
            "iteration": iteration,
            "phase": "SUMMARY",
            "trial": 0,
            "status": "CONVERGED" if converged else "STOPPED",
            "objective_value": best_lb,
            "gap": summary["gap"],
            **timing,
        })
        self._log(f"Results saved to: {self.run_folder}")
        return summary

    # UB phase

    def _ub_phase(self, iteration, rate, ub_dir):
        s = self.settings
        self._log(f"\n{'=' * 80}\nUB PHASE | iteration {iteration} | rate {rate:.0%} | "
                  f"{s.ub_trials} trials\n{'=' * 80}")
        trial_results = []
        for trial in range(1, s.ub_trials + 1):
            trial_dir = ub_dir / f"trial_{trial:02d}"
            trial_dir.mkdir(parents=True, exist_ok=True)
            trial_result = self._ub_trial(iteration, rate, trial, trial_dir)
            if trial_result is not None:
                trial_results.append(trial_result)
        if not trial_results:
            raise RuntimeError("No UB trial has a two-level incumbent.")

        selection = select_ub(trial_results)
        if selection["used_fallback"]:
            self._log("ERROR: no recovery solution in any trial; the UB falls back to the "
                      "minimum two-level objective bound and the LB phase is skipped.")
        best = selection["best"]
        write_json(ub_dir / "best_trial.json", {
            "trial": best["trial"],
            "selection_metric": selection["selection_metric"],
            "two_level_objective": best["two_level_objective"],
            "recovered_objective": best["recovered_objective"],
            "two_level_objective_bound": best["two_level_objective_bound"],
            "recovered_objective_bound": best["recovered_objective_bound"],
            "two_level_status": best["two_level_status"],
            "recovered_status": best["recovered_status"],
            "best_ub_objective": selection["best_ub_objective"],
            "best_ub_objective_bound": selection["best_ub_objective_bound"],
            "mode": selection["selection_mode"],
        })
        return {
            **selection,
            "trial_results": trial_results,
            "selected_trial": best["trial"],
            "selected_two_level_objective": best["two_level_objective"],
            "selected_recovered_objective": best["recovered_objective"],
            "selected_two_level_status": best["two_level_status"],
            "selected_recovered_status": best["recovered_status"],
        }

    def _ub_trial(self, iteration, rate, trial, trial_dir):
        """Two-level solve and recovery of one UB trial; None without incumbent."""
        s, network = self.settings, self.network
        self._log(f"\n{'-' * 80}\nUB trial {trial:02d}/{s.ub_trials} | iteration {iteration}\n{'-' * 80}")
        trial_sw = Stopwatch().start()

        # Aggregation: Level 1 pivot sample and Level 2 p-median
        with Stopwatch() as aggregation_sw:
            network.resetNetwork()
            pivots = sample_pivots(network._full_node, rate, trial, s.seed)
            structure = self.aggregation.apply(network, pivots)
        write_json(trial_dir / "diagnostics.json", json_safe(_diagnostics(network, structure)))

        with Stopwatch() as build_sw:
            network.createModel(UBmodel=True, restrict_ub_flows_to_candidates=True)
            solver.set_params(network.model, s.ub_mip_gap, self.resources, solver.TWO_LEVEL_PARAMS)
        with Stopwatch() as solve_sw:
            two_level_result = solver.solve(network.model)
        timing = {
            **aggregation_sw.fields("aggregation"),
            **build_sw.fields("twolevel_build"),
            **solve_sw.fields("twolevel_solve"),
            **empty_fields("recovery_build"),
            **empty_fields("recovery_solve"),
        }
        base = {"trial": trial, "iteration": iteration, "ub_rate": rate}
        row = {"iteration": iteration, "phase": "UB", "trial": trial, "rate": rate,
               "status": two_level_result["status"], "status_name": two_level_result["status_name"],
               "2level_UB_status": two_level_result["status_name"]}

        if not two_level_result["has_solution"]:
            self._log(f"  trial {trial:02d}: {two_level_result['status_name']}, no two-level incumbent; skipped")
            trial_sw.stop()
            write_json(trial_dir / "trial_summary.json", {
                **base, "two_level_objective": None, "recovered_objective": None,
                "two_level_status": two_level_result["status_name"], "recovered_status": None,
                "solver_error": two_level_result["error"], **trial_sw.fields("trial"), **timing,
            })
            mode = "infeasible" if two_level_result["status"] in (3, 4, 5) else "no_incumbent"
            append_csv_row(self.performance_csv, {**row, "solver_error": two_level_result["error"],
                                                  "mode": mode, **trial_sw.fields("trial"), **timing})
            return None

        two_level_counts = solver.extract_facility_counts(network.model)
        write_json(trial_dir / "two_level_solution.json", solver.extract_solution(network.model))
        write_facility_counts(trial_dir / "two_level_facility_counts.json", two_level_counts)
        _, _, _, candidate_pivots = recovery_region(
            two_level_counts, structure["super_clusters"], structure["super_cluster_neighbors"], network.highCAPEXTech
        )
        write_json(trial_dir / "recovery_candidate_pivots.json", sorted(candidate_pivots))

        recovery_result = self.aggregation.recover(
            network, two_level_counts, structure, s.ub_mip_gap, self.resources,
            warm_start=s.recovery_warm_start,
        )
        trial_sw.stop()
        timing.update(recovery_result["timing"])
        timing.update(trial_sw.fields("trial"))

        recovered = _recovery_fields(recovery_result, two_level_result, self._log, trial)
        if recovered["recovered_objective"] is not None:
            write_json(trial_dir / "recovered_solution.json", recovery_result["solution"])
            write_facility_counts(trial_dir / "recovered_facility_counts.json", recovery_result["counts"])
            self._log(f"  trial {trial:02d}: two-level={two_level_result['objective']:,.2f} | "
                      f"recovered={recovered['recovered_objective']:,.2f}")
        else:
            self._log(f"  trial {trial:02d}: two-level={two_level_result['objective']:,.2f} | "
                      f"recovery {recovered['recovered_status']}")

        improvement = None
        if recovered["recovered_objective"] is not None:
            improvement = recovered["recovered_objective"] - two_level_result["objective"]
        write_json(trial_dir / "trial_summary.json", {
            **base,
            "two_level_objective": two_level_result["objective"],
            "two_level_objective_bound": two_level_result["objective_bound"],
            "two_level_solver_mip_gap": two_level_result["solver_mip_gap"],
            **recovered,
            "abs_improvement": improvement,
            "pct_improvement": (
                improvement / abs(two_level_result["objective"]) * 100.0
                if improvement is not None and abs(two_level_result["objective"]) > 1e-10 else None
            ),
            "two_level_status": two_level_result["status_name"],
            **timing,
        })
        append_csv_row(self.performance_csv, {
            **row,
            "2level_UB_objective": two_level_result["objective"],
            "2level_UB_objective_bound": two_level_result["objective_bound"],
            "2level_UB_solver_mip_gap": two_level_result["solver_mip_gap"],
            "2level_UB_recovered_objective": recovered["recovered_objective"],
            "2level_UB_recovered_status": recovered["recovered_status"],
            "2level_UB_recovered_objective_bound": recovered["recovered_objective_bound"],
            "2level_UB_recovered_solver_mip_gap": recovered["recovered_solver_mip_gap"],
            "2level_UB_discarded_recovered_objective": recovered["discarded_recovered_objective"],
            "2level_UB_discarded_recovered_objective_bound": recovered["discarded_recovered_objective_bound"],
            "objective_value": (
                recovered["recovered_objective"] if recovered["recovered_objective"] is not None
                else two_level_result["objective"]
            ),
            "mode": "recovered" if recovered["recovered_objective"] is not None else "fallback_candidate",
            **timing,
        })
        return {
            "trial": trial,
            "two_level_objective": two_level_result["objective"],
            "two_level_objective_bound": two_level_result["objective_bound"],
            "two_level_status": two_level_result["status_name"],
            "recovered_objective": recovered["recovered_objective"],
            "recovered_objective_bound": recovered["recovered_objective_bound"],
            "recovered_status": recovered["recovered_status"],
            "recovered_counts": recovery_result["counts"] if recovered["recovered_objective"] is not None else None,
            "structure": structure,
            "recovery_candidate_pivots": sorted(candidate_pivots),
        }

    # LB phase

    def _lb_phase(self, iteration, rate, ub, lb_dir):
        """LB trial t restricts the siting to the region of recovered UB trial t."""
        s = self.settings
        lb_dir.mkdir(parents=True, exist_ok=True)
        if ub["used_fallback"]:
            self._log(f"  iteration {iteration:02d}: LB phase skipped (no recovery solution)")
            return None
        self._log(f"\n{'=' * 80}\nLB PHASE | iteration {iteration} | rate {rate:.0%}\n{'=' * 80}")

        by_trial = {c["trial"]: c for c in ub["trial_results"]}
        trials, best_lb_sub, best_lb_payload = [], None, None
        for trial in range(1, s.ub_trials + 1):
            trial_dir = lb_dir / f"trial_{trial:02d}"
            trial_dir.mkdir(parents=True, exist_ok=True)
            trial_result = by_trial.get(trial)
            if trial_result is None or trial_result["recovered_counts"] is None:
                reason = "ub_trial_missing" if trial_result is None else "no_recovered_solution"
                self._log(f"  LB trial {trial:02d}: skipped ({reason})")
                trials.append(self._skip_lb_trial(iteration, rate, trial, trial_dir, reason))
                continue

            trial_sw = Stopwatch().start()
            structure = trial_result["structure"]
            sited_pivots, candidate_nodes = lb_candidate_region(
                trial_result["recovered_counts"], structure["level1_clusters"], self.network.highCAPEXTech
            )
            payload = _candidate_payload(trial, sited_pivots, candidate_nodes, trial_result, ub)
            write_json(trial_dir / "candidate_nodes.json", json_safe(payload))

            sub_trial_records, trial_best_sub = solve_lb_trial(
                self.network, candidate_nodes,
                trial_result["recovered_counts"] if s.lb_warm_start else None,
                rate, trial, s.lb_trials, s.lb_mip_gap, self.resources, s.seed, trial_dir,
                csv_path=self.performance_csv,
                csv_fields={"iteration": iteration, "ub_trial_used": trial},
                log=self._log,
            )
            trial_sw.stop()
            write_json(trial_dir / "summary.json", {
                "iteration": iteration,
                "lb_trial": trial,
                "ub_trial_used": trial,
                "lb_rate": rate,
                "lb_trials": s.lb_trials,
                "objective": trial_best_sub["objective"] if trial_best_sub else None,
                "best_sub_trial": trial_best_sub["sub_trial"] if trial_best_sub else None,
                "best_sub_status": trial_best_sub["status"] if trial_best_sub else None,
                "best_sub_solver_mip_gap": trial_best_sub["solver_mip_gap"] if trial_best_sub else None,
                # whole LB trial (region + all sub-trials); not in performance.csv
                **trial_sw.fields("lb_trial"),
                "warm_start": s.lb_warm_start,
                "candidate_nodes_count": len(candidate_nodes),
                "sub_trials": sub_trial_records,
            })
            trials.append({
                "lb_trial": trial,
                "ub_trial_used": trial,
                "status": trial_best_sub["status"] if trial_best_sub else "NO_SUB_INCUMBENT",
                "objective": trial_best_sub["objective"] if trial_best_sub else None,
                "best_sub_trial": trial_best_sub["sub_trial"] if trial_best_sub else None,
                "skipped": False,
                "sub_trials": sub_trial_records,
            })
            if trial_best_sub is not None and (best_lb_sub is None or trial_best_sub["objective"] > best_lb_sub["objective"]):
                best_lb_sub, best_lb_payload = {**trial_best_sub, "trial": trial}, payload

        write_json(lb_dir / "solution.json", best_lb_sub["solution"] if best_lb_sub else {})
        write_facility_counts(lb_dir / "facility_counts.json", best_lb_sub["counts"] if best_lb_sub else {})
        write_json(lb_dir / "candidate_nodes.json", json_safe(best_lb_payload or {}))
        write_json(lb_dir / "summary.json", {
            "iteration": iteration,
            "lb_rate": rate,
            "lb_trials": s.lb_trials,
            "objective": best_lb_sub["objective"] if best_lb_sub else None,
            "best_lb_trial": best_lb_sub["trial"] if best_lb_sub else None,
            "best_lb_sub_trial": best_lb_sub["sub_trial"] if best_lb_sub else None,
            "best_lb_status": best_lb_sub["status"] if best_lb_sub else None,
            "status": "BEST_FROM_TRIALS" if best_lb_sub else "NO_LB_SOLUTION",
            "warm_start": s.lb_warm_start,
            "trials": trials,
        })
        return best_lb_sub["objective"] if best_lb_sub else None

    def _skip_lb_trial(self, iteration, rate, trial, trial_dir, reason):
        write_json(trial_dir / "candidate_nodes.json",
                   {"ub_trial_used": trial, "skipped": True, "skip_reason": reason})
        write_json(trial_dir / "summary.json", {
            "iteration": iteration, "lb_trial": trial, "ub_trial_used": trial,
            "lb_rate": rate, "objective": None, "status": "SKIPPED",
            "skipped": True, "skip_reason": reason, "sub_trials": [],
        })
        append_csv_row(self.performance_csv, {
            "iteration": iteration, "phase": "LB", "trial": trial, "ub_trial_used": trial,
            "rate": rate, "status": "SKIPPED", "objective_value": None, "mode": reason,
        })
        return {"lb_trial": trial, "ub_trial_used": trial, "status": "SKIPPED",
                "objective": None, "skipped": True, "skip_reason": reason}


# Helpers


def select_ub(trial_results):
    """Best UB trial: minimum recovered objective bound.

    Without any recovery solution, the minimum two-level objective bound is
    the fallback (the LB phase is then skipped).
    """
    recovered = [
        c for c in trial_results
        if c["recovered_objective"] is not None and c["recovered_objective_bound"] is not None
    ]
    if recovered:
        best = min(recovered, key=lambda c: c["recovered_objective_bound"])
        return {
            "best": best,
            "best_ub_objective": best["recovered_objective"],
            "best_ub_objective_bound": best["recovered_objective_bound"],
            "selection_metric": "min_recovered_objective_bound",
            "selection_mode": "min_recovered_objective_bound",
            "used_fallback": False,
        }
    with_two_level_bound = [c for c in trial_results if c["two_level_objective_bound"] is not None]
    if not with_two_level_bound:
        raise RuntimeError("No UB trial has an objective bound.")
    best = min(with_two_level_bound, key=lambda c: c["two_level_objective_bound"])
    return {
        "best": best,
        "best_ub_objective": best["two_level_objective"],
        "best_ub_objective_bound": best["two_level_objective_bound"],
        "selection_metric": "min_two_level_objective_bound",
        "selection_mode": "min_two_level_fallback",
        "used_fallback": True,
    }


def _recovery_fields(recovery_result, two_level_result, log, trial):
    """Recovered values of a trial; a recovery whose objective bound exceeds the
    two-level objective bound is discarded (status DISCARDED_WORSE_THAN_TWO_LEVEL)."""
    fields = {
        "recovered_objective": recovery_result["objective"],
        "recovered_objective_bound": recovery_result["objective_bound"],
        "recovered_solver_mip_gap": recovery_result["solver_mip_gap"],
        "recovered_status": recovery_result["status_name"] if recovery_result["objective"] is not None else "NO_SOLUTION",
        "discarded_recovered_objective": None,
        "discarded_recovered_objective_bound": None,
    }
    if (
        recovery_result["objective_bound"] is not None
        and two_level_result["objective_bound"] is not None
        and recovery_result["objective_bound"] > two_level_result["objective_bound"]
    ):
        log(f"  trial {trial:02d}: recovery worse than two-level UB (objective bound "
            f"{recovery_result['objective_bound']:,.2f} > {two_level_result['objective_bound']:,.2f}); discarded")
        fields.update({
            "recovered_objective": None,
            "recovered_objective_bound": None,
            "recovered_solver_mip_gap": None,
            "recovered_status": "DISCARDED_WORSE_THAN_TWO_LEVEL",
            "discarded_recovered_objective": recovery_result["objective"],
            "discarded_recovered_objective_bound": recovery_result["objective_bound"],
        })
    return fields


def _diagnostics(network, structure):
    """diagnostics.json of a UB trial: Level 1 and Level 2 structure."""
    return {
        "level1": {
            "num_pivots": len(structure["pivots"]),
            "pivots": structure["pivots"],
            "clusters": structure["level1_clusters"],
        },
        "level2": {
            "num_medoids": len(structure["medoids"]),
            "medoids": structure["medoids"],
            "assignment": structure["assignment"],
            "super_clusters": structure["super_clusters"],
            "super_cluster_neighbors": structure["super_cluster_neighbors"],
        },
        "products": {
            "l2_products": sorted(network.l2_products or []),
            "l3_products": sorted(network.l3_products or []),
            "l2_products_reverse": sorted(network.l2_products_reverse or []),
        },
    }


def _candidate_payload(trial, sited_pivots, candidate_nodes, trial_result, ub):
    """candidate_nodes.json of an LB trial."""
    structure = trial_result["structure"]
    return {
        "ub_trial_used": trial,
        "candidate_nodes": candidate_nodes,
        "candidate_nodes_count": len(candidate_nodes),
        "active_recovered_pivots": sited_pivots,
        "active_recovered_pivots_count": len(sited_pivots),
        "recovery_candidate_pivots": trial_result["recovery_candidate_pivots"],
        "recovery_candidate_pivots_count": len(trial_result["recovery_candidate_pivots"]),
        "pivot_to_nodes_tree": [
            {
                "pivot": p,
                "supercluster_medoid": structure["assignment"].get(p),
                "cluster_nodes": sorted(structure["level1_clusters"].get(p, [p])),
            }
            for p in sited_pivots
        ],
        "supercluster_tree": [
            {
                "supercluster_medoid": mu,
                "active_recovered_pivots": sorted(p for p in sited_pivots if p in set(members)),
                "all_pivots_in_supercluster": sorted(members),
            }
            for mu, members in structure["super_clusters"].items()
            if any(p in set(members) for p in sited_pivots)
        ],
        "selected_ub_trial": ub["selected_trial"],
        "selected_ub_two_level_objective": ub["selected_two_level_objective"],
        "selected_ub_recovered_objective": ub["selected_recovered_objective"],
        "ub_selection_metric": ub["selection_metric"],
        "ub_selection_mode": ub["selection_mode"],
    }


def _fmt(value, spec):
    return format(value, spec) if value is not None else "N/A"
