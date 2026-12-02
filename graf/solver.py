"""Gurobi helpers: solver settings, solve with status capture, solution extraction.

Names: "objective" is a solve's incumbent (ObjVal), "objective_bound" its
Gurobi ObjBound. For the maximization, the objective bound of an UB solve is a
valid upper bound, and the objective of an LB solve is a feasible profit.
"""

import ast
import time
from dataclasses import dataclass
from typing import Optional

# Solver settings per solve type (MIPGap, OutputFlag and the resources are set
# by set_params for every solve)
TWO_LEVEL_PARAMS = {}
RECOVERY_PARAMS = {"MIPFocus": 2, "Cuts": 2, "Heuristics": 0.05, "Symmetry": 2, "Presolve": 2}
LB_PARAMS = {"MIPFocus": 2, "Cuts": 2, "Heuristics": 0.15, "Symmetry": 2, "Presolve": 2}
SINGLE_LEVEL_PARAMS = {"MIPFocus": 0, "Cuts": 2, "Heuristics": 0.15, "Symmetry": 2, "Presolve": 2}
FULL_MODEL_PARAMS = {}

STATUS_NAMES = {
    2: "OPTIMAL",
    3: "INFEASIBLE",
    4: "INF_OR_UNBD",
    5: "UNBOUNDED",
    9: "TIME_LIMIT",
    11: "INTERRUPTED",
    13: "SUBOPTIMAL",
    17: "MEM_LIMIT",
}


def status_name(status):
    return STATUS_NAMES.get(status, f"STATUS_{status}")


@dataclass
class Resources:
    """Gurobi resources of every solve; None keeps the Gurobi default."""

    threads: Optional[int] = 16
    mem_limit_gb: Optional[float] = 80
    time_limit: Optional[float] = 8 * 3600  # seconds


def set_params(model, mip_gap, resources, extra=None):
    """MIPGap, OutputFlag, the solve-type settings ``extra`` and the resources."""
    model.setParam("OutputFlag", 1)
    model.setParam("MIPGap", mip_gap)
    for name, value in (extra or {}).items():
        model.setParam(name, value)
    if resources.threads is not None:
        model.setParam("Threads", int(resources.threads))
    if resources.mem_limit_gb is not None:
        model.setParam("SoftMemLimit", float(resources.mem_limit_gb))
    if resources.time_limit is not None:
        model.setParam("TimeLimit", float(resources.time_limit))


def stop_callback(stop_file, poll_s=30):
    """Gurobi callback that terminates the solve once ``stop_file`` exists."""
    last_check = [time.monotonic()]

    def callback(model, where):
        now = time.monotonic()
        if now - last_check[0] >= poll_s:
            last_check[0] = now
            if stop_file.exists():
                model.terminate()

    return callback


def solve(model, stop_file=None):
    """Optimize and return the outcome; a solver error is caught and recorded.

    Returns a dict with status, status_name, optimal, error, has_solution,
    objective, objective_bound and solver_mip_gap (the last three None without
    an incumbent). With ``stop_file`` the solve stops once that file exists.
    """
    error = None
    try:
        if stop_file is None:
            model.optimize()
        else:
            model.optimize(stop_callback(stop_file))
    except Exception as exc:  # e.g. memory limit raised as GurobiError
        error = str(exc)

    try:
        status = int(model.Status)
    except Exception:
        status = -1
    try:
        has_solution = int(model.SolCount) > 0
    except Exception:
        has_solution = False

    out = {
        "status": status,
        "status_name": status_name(status),
        "optimal": status == 2 and error is None,
        "error": error,
        "has_solution": has_solution,
        "objective": None,
        "objective_bound": None,
        "solver_mip_gap": None,
    }
    if has_solution:
        out["objective"] = float(model.ObjVal)
        try:
            out["solver_mip_gap"] = float(model.MIPGap)
            out["objective_bound"] = float(model.ObjBound)
        except Exception:
            pass
    return out


# Solutions and warm starts


def _b_key(var_name):
    """'b[12,t1,L1]' -> (12, 't1', 'L1'); None for other variables."""
    if not var_name.startswith("b["):
        return None
    parts = var_name[2:-1].split(",")
    if len(parts) != 3:
        return None
    try:
        node = int(parts[0])
    except ValueError:
        node = parts[0].strip()
    return (node, parts[1].strip(), parts[2].strip())


def parse_facility_key(key):
    """Facility key from a tuple or its string form, e.g. "(12, 't1', 'L1')"."""
    parsed = key
    if isinstance(key, str):
        try:
            parsed = ast.literal_eval(key)
        except Exception:
            return None
    if not isinstance(parsed, tuple) or len(parsed) != 3:
        return None
    node, tech, scale = parsed
    try:
        node = int(node)
    except Exception:
        pass
    return (node, str(tech), str(scale))


def extract_facility_counts(model):
    """Facility counts b of the incumbent: {(node, tech, scale): value}."""
    counts = {}
    for v in model.getVars():
        if v.VarName.startswith("b["):
            indices = v.VarName[2:-1].split(",")
            if len(indices) == 3:
                try:
                    i = int(indices[0])
                except ValueError:
                    i = indices[0]
                counts[(i, indices[1], indices[2])] = v.X
    return counts


def extract_solution(model):
    """All non-zero variables of the incumbent: {variable name: value}."""
    return {v.VarName: v.X for v in model.getVars() if abs(v.X) > 1e-6}


def _normalized(counts):
    out = {}
    for key, value in counts.items():
        parsed = parse_facility_key(key)
        if parsed is not None:
            out[parsed] = float(value)
    return out


def apply_warm_start(model, counts):
    """Start every facility count b from ``counts`` (0 where absent)."""
    normalized = _normalized(counts)
    n_started = 0
    for var in model.getVars():
        key = _b_key(var.VarName)
        if key is None:
            continue
        var.Start = normalized.get(key, 0.0)
        n_started += 1
    return n_started


def apply_t4_fallback_start(model, counts):
    """Recovery warm start for t4 facilities sited outside the recovery model.

    If the two-level solution sites t3 at exactly one node, every active t4
    count whose node is not in the recovery model starts at that t3 node (same
    scale), unless that variable already received a direct start.
    """
    normalized = _normalized(counts)
    var_map = {}
    for var in model.getVars():
        key = _b_key(var.VarName)
        if key is not None:
            var_map[key] = var
    matched = {k for k in normalized if k in var_map}

    t3_nodes = {n for (n, t, _), v in normalized.items() if t == "t3" and v > 0.5}
    if len(t3_nodes) != 1:
        return 0
    t3_node = next(iter(t3_nodes))

    n_started = 0
    for (node, tech, scale), value in normalized.items():
        if tech != "t4" or value <= 0.5 or (node, "t4", scale) in matched:
            continue
        target = (t3_node, "t4", scale)
        if target in matched or target not in var_map:
            continue
        var_map[target].Start = value
        n_started += 1
    return n_started
