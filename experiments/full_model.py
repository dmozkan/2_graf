"""Direct Gurobi solve of the full model (P), without aggregation or sampling.

Reference solves: the optimum z* of the solver-tractable instances for the validation
against the optimum (--accuracy), and the direct solve attempts on the larger instances.

  uv run python experiments/full_model.py --data data/data_50.xlsx --accuracy

Output: results/<data file>/full_model/run_<timestamp>_gap<MIP gap>pct/
        summary.json, solution.json, facility_counts.json
"""

import argparse
from datetime import datetime

from graf import solver
from graf.model_builder import ModelBuilder
from graf.results import new_run_folder, resolve_data_path, write_facility_counts, write_json
from graf.timing import Stopwatch

DATA = "data/NUTS3_Nodes_DE_NL_PL.xlsx"
ACCURACY_MIP_GAP = 0.0001


def main():
    r = solver.Resources()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DATA)
    p.add_argument("--mip-gap", type=float, default=0.005)
    p.add_argument("--accuracy", action="store_true", help=f"MIP gap {ACCURACY_MIP_GAP * 100:.2f}%%")
    p.add_argument("--threads", type=int, default=r.threads, help="adapt to your computer")
    p.add_argument("--mem-limit", type=float, default=r.mem_limit_gb, help="GB; adapt to your computer")
    p.add_argument("--time-limit", type=float, default=r.time_limit, help="seconds")
    # The preset replaces the default MIP gap; an explicit --mip-gap still wins
    if p.parse_known_args()[0].accuracy:
        p.set_defaults(mip_gap=ACCURACY_MIP_GAP)
    args = p.parse_args()
    mip_gap = args.mip_gap
    resources = solver.Resources(args.threads, args.mem_limit, args.time_limit)

    data_path = resolve_data_path(args.data)
    run_dir, _ = new_run_folder(data_path, "full_model", f"gap{mip_gap * 100:.2f}pct")
    print(f"Full model | {data_path.name} | MIP gap {mip_gap:.2%} | output {run_dir}")

    # Setup (data loading) is reported separately; total = build + solve
    with Stopwatch() as setup_sw:
        network = ModelBuilder(str(data_path))
    total_sw = Stopwatch().start()
    with Stopwatch() as build_sw:
        network.createModel()
        model = network.model
        solver.set_params(model, mip_gap, resources, solver.FULL_MODEL_PARAMS)
    with Stopwatch() as solve_sw:
        result = solver.solve(model)
    total_sw.stop()

    summary = {
        "timestamp": datetime.now().isoformat(),
        "data_file": str(data_path),
        "mip_gap_setting": mip_gap,
        "threads": resources.threads,
        "mem_limit_gb": resources.mem_limit_gb,
        "time_limit_s": resources.time_limit,
        **total_sw.fields("total"),
        **build_sw.fields("build"),
        **solve_sw.fields("solve"),
        **setup_sw.fields("setup"),
        "status": result["status"],
        "status_name": result["status_name"],
        "objective_value": result["objective"],
        "objective_bound": result["objective_bound"],
        "mip_gap_achieved": result["solver_mip_gap"],
        "solver_error": result["error"],
        "sol_count": _attr(model, "SolCount"),
        "num_vars": _attr(model, "NumVars"),
        "num_constrs": _attr(model, "NumConstrs"),
        "num_int_vars": _attr(model, "NumIntVars"),
    }
    write_json(run_dir / "summary.json", summary)
    if result["has_solution"]:
        write_json(run_dir / "solution.json", solver.extract_solution(model))
        write_facility_counts(run_dir / "facility_counts.json", solver.extract_facility_counts(model))

    print(f"Status {result['status_name']} | objective {result['objective']} | "
          f"bound {result['objective_bound']} | gap {result['solver_mip_gap']}")
    print(f"Solve wall {solve_sw.wall_s:,.1f} s | total wall {total_sw.wall_s:,.1f} s")
    print(f"Variables {summary['num_vars']} | constraints {summary['num_constrs']} | "
          f"integer {summary['num_int_vars']}")


def _attr(model, name):
    """A Gurobi model attribute, or None if it cannot be read (e.g. after a solver error)."""
    try:
        return int(getattr(model, name))
    except Exception:
        return None


if __name__ == "__main__":
    main()
