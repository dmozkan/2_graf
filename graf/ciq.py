"""Validation of the recovery region against the single-level reference (SI, S3), no solves.

Per (rate, trial), the single-level UB siting (the reference, same pivots) is
compared with the two-level siting and the recovered siting:

  reference vs two-level, per high-capital technology:
    is_match_1   reference site also sited by the two-level solution
    is_in        reference site lies in an active super-cluster
    is_neighbor  otherwise, it lies in a neighbouring super-cluster of the recovery
    is_total     is_in or is_neighbor
  reference vs recovered: is_match_2 (same site); t1_match (shared collection sites)

variant_restricted compares with the two-level run (product-aware recovery),
variant_unrestricted with the UB_unrestricted lane of the single-level run
(flow-preserved recovery). aggregate_by_rate covers the trials whose three
solves are all OPTIMAL; ciq_trials.json lists every trial with three solutions.
"""

import ast
import json
from collections import defaultdict
from pathlib import Path

from .aggregation.two_level import recovery_region
from .lanes import UNRESTRICTED_LANE
from .results import read_json, write_json

HIGH_CAPEX_TECHS = ["t2", "t3", "t4"]


def extract_tech_locations(counts, techs):
    """{tech: set(nodes)} of the nodes where ``tech`` is sited."""
    locations = defaultdict(set)
    for (node, tech, _), value in counts.items():
        if value > 0.5 and tech in techs:
            locations[tech].add(node)
    return locations


def _rate(count, total):
    return count / total if total else 1.0


def compare_all_solutions(
    reference_counts, twolevel_counts, recovery_counts, high_capex_techs,
    aggregate_techs, level2_assignment, super_clusters, super_cluster_neighbors,
    reference_obj, twolevel_obj, recovery_obj,
):
    """Comparison of one trial (see the module docstring)."""
    screening_techs, active_medoids, region_medoids, _ = recovery_region(
        twolevel_counts, super_clusters, super_cluster_neighbors, high_capex_techs
    )
    t3_2l = extract_tech_locations(twolevel_counts, ["t3"]).get("t3", set())
    t4_2l = extract_tech_locations(twolevel_counts, ["t4"]).get("t4", set())
    result = {
        "recovery_screening_scope": {
            "screening_techs": list(screening_techs),
            "active_superclusters": sorted(active_medoids),
            "active_plus_neighbor_superclusters": sorted(region_medoids),
            "t3_locations_2level_UB": sorted(t3_2l),
            "t4_locations_2level_UB": sorted(t4_2l),
        }
    }

    ref_locs = extract_tech_locations(reference_counts, high_capex_techs)
    tl_locs = extract_tech_locations(twolevel_counts, high_capex_techs)
    aggregate_techs = [t for t in aggregate_techs if t in high_capex_techs] or list(high_capex_techs)

    # reference vs two-level
    ref_vs_2l = {}
    for tech in high_capex_techs:
        r_set, c_set = ref_locs.get(tech, set()), tl_locs.get(tech, set())
        details, match1, n_in, n_nbr, not_captured = {}, 0, 0, 0, 0
        for node in r_set:
            is_match_1 = node in c_set
            match1 += is_match_1
            medoid = level2_assignment.get(node)
            if medoid is None:
                details[node] = {"is_match_1": is_match_1, "is_in": False,
                                 "is_neighbor": False, "assigned_medoid": None}
                not_captured += 1
                continue
            is_in = medoid in active_medoids
            is_neighbor = (not is_in) and medoid in region_medoids
            details[node] = {"is_match_1": is_match_1, "is_in": is_in, "is_neighbor": is_neighbor,
                             "captured_by_active_or_neighbor": is_in or is_neighbor,
                             "assigned_medoid": medoid}
            n_in += is_in
            n_nbr += is_neighbor
            not_captured += not (is_in or is_neighbor)
        n = len(r_set)
        ref_vs_2l[tech] = {
            "reference_locations": sorted(r_set),
            "2level_UB_locations": sorted(c_set),
            "reference_count": n,
            "2level_UB_count": len(c_set),
            "is_match_1_count": match1,
            "is_match_1_rate": _rate(match1, n),
            "is_in_count": n_in,
            "is_in_rate": _rate(n_in, n),
            "is_neighbor_count": n_nbr,
            "is_neighbor_rate": _rate(n_nbr, n),
            "is_total_count": n_in + n_nbr,
            "is_total_rate": _rate(n_in + n_nbr, n),
            "not_captured_count": not_captured,
            "node_details": {str(k): v for k, v in details.items()},
        }

    def aggregate_pre(techs):
        total = {k: sum(ref_vs_2l[t][k] for t in techs) for k in (
            "reference_count", "is_match_1_count", "is_in_count", "is_neighbor_count",
            "is_total_count", "not_captured_count")}
        n = total["reference_count"]
        return {
            "reference_count": n,
            "is_match_1_count": total["is_match_1_count"],
            "is_match_1_rate": _rate(total["is_match_1_count"], n),
            "is_in_count": total["is_in_count"],
            "is_in_rate": _rate(total["is_in_count"], n),
            "is_neighbor_count": total["is_neighbor_count"],
            "is_neighbor_rate": _rate(total["is_neighbor_count"], n),
            "is_total_count": total["is_total_count"],
            "is_total_rate": _rate(total["is_total_count"], n),
            "not_captured_count": total["not_captured_count"],
        }

    ref_vs_2l["aggregate_all"] = aggregate_pre(high_capex_techs)
    ref_vs_2l["aggregate"] = aggregate_pre(aggregate_techs)
    ref_vs_2l["aggregate_scope_techs"] = list(aggregate_techs)
    result["reference_vs_2level_UB"] = ref_vs_2l

    # reference vs recovered
    if recovery_counts is not None:
        rec_locs = extract_tech_locations(recovery_counts, high_capex_techs)
        ref_vs_rec = {}
        for tech in high_capex_techs:
            r_set, rc_set = ref_locs.get(tech, set()), rec_locs.get(tech, set())
            match2 = sum(1 for node in r_set if node in rc_set)
            ref_vs_rec[tech] = {
                "reference_locations": sorted(r_set),
                "2level_UB_recovered_locations": sorted(rc_set),
                "reference_count": len(r_set),
                "2level_UB_recovered_count": len(rc_set),
                "is_match_2_count": match2,
                "is_match_2_rate": _rate(match2, len(r_set)),
                "node_details": {str(n): {"is_match_2": n in rc_set} for n in r_set},
            }

        def aggregate_rec(techs):
            n = sum(ref_vs_rec[t]["reference_count"] for t in techs)
            m = sum(ref_vs_rec[t]["is_match_2_count"] for t in techs)
            return {"reference_count": n, "is_match_2_count": m, "is_match_2_rate": _rate(m, n)}

        ref_vs_rec["aggregate_all"] = aggregate_rec(high_capex_techs)
        ref_vs_rec["aggregate"] = aggregate_rec(aggregate_techs)
        ref_vs_rec["aggregate_scope_techs"] = list(aggregate_techs)
        result["reference_vs_2level_UB_recovered"] = ref_vs_rec

        ref_t1 = extract_tech_locations(reference_counts, ["t1"]).get("t1", set())
        rec_t1 = extract_tech_locations(recovery_counts, ["t1"]).get("t1", set())
        match_t1 = ref_t1 & rec_t1
        result["t1_match"] = {
            "reference_t1_locations": sorted(ref_t1),
            "2level_UB_recovered_t1_locations": sorted(rec_t1),
            "reference_count": len(ref_t1),
            "2level_UB_recovered_count": len(rec_t1),
            "match_count": len(match_t1),
            "match_locations": sorted(match_t1),
            "match_rate": len(match_t1) / len(ref_t1) if ref_t1 else 1.0,
        }

    if reference_obj is not None and abs(reference_obj) > 1e-10:
        if twolevel_obj is not None:
            result["2level_UB_objective_gap"] = (twolevel_obj - reference_obj) / abs(reference_obj)
        if recovery_obj is not None:
            result["2level_UB_recovered_objective_gap"] = (recovery_obj - reference_obj) / abs(reference_obj)
    return result


def _mean(values):
    return sum(values) / len(values) if values else None


def build_aggregate_by_rate(records, rates, high_capex_techs):
    """Per-rate averages of the trial comparisons."""
    out = {}
    for rate in rates:
        valid = [r for r in records if r["rate"] == rate and "comparison" in r]
        if not valid:
            out[f"{rate:.0%}"] = {"valid_trials": 0}
            continue
        pre = [r["comparison"]["reference_vs_2level_UB"] for r in valid]
        valid_rec = [r for r in valid if "reference_vs_2level_UB_recovered" in r["comparison"]]
        rec = [r["comparison"]["reference_vs_2level_UB_recovered"] for r in valid_rec]

        def avg(rows, scope, key):
            return _mean([row[scope][key] for row in rows])

        # Trial with the tightest recovered UB (min objective bound, the rule of
        # the framework), and whether it matches a reference site
        best_trial, best_bound = None, float("inf")
        for r in valid_rec:
            value = r.get("2level_UB_recovered_objective_bound")
            if value is not None and value < best_bound:
                best_trial, best_bound = r, value
        best_m2 = (
            best_trial["comparison"]["reference_vs_2level_UB_recovered"]["aggregate"]["is_match_2_rate"]
            if best_trial else None
        )
        scopes = [r.get("metric_scope", {}) for r in valid]

        out[f"{rate:.0%}"] = {
            "rate": rate,
            "k": valid[0]["k"],
            "avg_num_medoids": _mean([r["num_medoids"] for r in valid]),
            "valid_trials": len(valid),
            "valid_recovery_trials": len(valid_rec),
            "metric_scope": {
                "t2_t3_only_single_t3_reference_optimal_trials": sum(
                    1 for m in scopes
                    if m.get("metric_scope_used", "") == "t2_t3_only_single_t3_reference_optimal"
                ),
                "t2_t3_t4_general_case_trials": sum(
                    1 for m in scopes if m.get("metric_scope_used", "") == "t2_t3_t4_general_case"
                ),
                "avg_reference_t3_count": _mean([m.get("reference_t3_count", 0) for m in scopes]),
            },
            "reference_vs_2level_UB": {
                "aggregate": {
                    "avg_is_match_1_rate": avg(pre, "aggregate", "is_match_1_rate"),
                    "avg_is_in_rate": avg(pre, "aggregate", "is_in_rate"),
                    "avg_is_neighbor_rate": avg(pre, "aggregate", "is_neighbor_rate"),
                    "avg_is_total_rate": avg(pre, "aggregate", "is_total_rate"),
                    "avg_objective_gap": _mean([
                        r["comparison"]["2level_UB_objective_gap"]
                        for r in valid if "2level_UB_objective_gap" in r["comparison"]
                    ]),
                },
                "aggregate_all": {
                    "avg_is_match_1_rate": avg(pre, "aggregate_all", "is_match_1_rate"),
                    "avg_is_in_rate": avg(pre, "aggregate_all", "is_in_rate"),
                    "avg_is_neighbor_rate": avg(pre, "aggregate_all", "is_neighbor_rate"),
                    "avg_is_total_rate": avg(pre, "aggregate_all", "is_total_rate"),
                },
                "per_tech": {
                    tech: {
                        "avg_is_match_1_rate": avg(pre, tech, "is_match_1_rate"),
                        "avg_is_in_rate": avg(pre, tech, "is_in_rate"),
                        "avg_is_neighbor_rate": avg(pre, tech, "is_neighbor_rate"),
                        "avg_is_total_rate": avg(pre, tech, "is_total_rate"),
                    }
                    for tech in high_capex_techs
                },
            },
            "reference_vs_2level_UB_recovered": {
                "aggregate": {
                    "avg_is_match_2_rate": avg(rec, "aggregate", "is_match_2_rate"),
                    "avg_objective_gap": _mean([
                        r["comparison"]["2level_UB_recovered_objective_gap"]
                        for r in valid_rec if "2level_UB_recovered_objective_gap" in r["comparison"]
                    ]),
                },
                "aggregate_all": {
                    "avg_is_match_2_rate": avg(rec, "aggregate_all", "is_match_2_rate"),
                },
                "per_tech": {
                    tech: {"avg_is_match_2_rate": avg(rec, tech, "is_match_2_rate")}
                    for tech in high_capex_techs
                },
            },
            "t1_match": {
                "avg_match_rate": _mean([r["comparison"]["t1_match"]["match_rate"] for r in valid_rec]),
            },
            "is_best_and_match": {
                "selection_rule": "min recovered objective bound",
                "best_recovered_trial": best_trial["trial"] if best_trial else None,
                "best_recovered_objective": (
                    best_trial["2level_UB_recovered_objective"] if best_trial else None
                ),
                "best_recovered_objective_bound": best_bound if best_trial else None,
                "best_recovered_is_match_2_rate": best_m2,
                "is_best_and_match": (best_m2 > 0) if best_trial else None,
            },
        }
    return out


# CIQ step on run folders 


def _node(key):
    try:
        return int(key)
    except (TypeError, ValueError):
        return key


def load_facility_counts(path):
    with open(path, "r", encoding="utf-8") as f:
        return {ast.literal_eval(k): v for k, v in json.load(f).items()}


def level2_of(diagnostics):
    """Level 2 structure of a diagnostics.json, node ids as int."""
    level2 = diagnostics["level2"]
    return {
        "medoids": level2.get("medoids", []),
        "super_clusters": {_node(mu): [_node(p) for p in m] for mu, m in level2["super_clusters"].items()},
        "super_cluster_neighbors": {_node(mu): [_node(p) for p in m] for mu, m in level2["super_cluster_neighbors"].items()},
        "assignment": {_node(p): _node(mu) for p, mu in level2["assignment"].items()},
    }


def _trial_folders(root, pattern, rate_key):
    """(rate, trial) -> trial folder for every trial_summary.json under root."""
    out = {}
    for path in Path(root).glob(pattern):
        summary = read_json(path)
        out[(round(summary[rate_key], 6), int(summary["trial"]))] = path.parent
    return out


def ciq_variant(single_run, two_level_trials, variant, reference_super_clusters=None):
    """CIQ records of one variant; two_level_trials maps (rate, trial) -> folder."""
    records, excluded = [], []
    for path in sorted(Path(single_run).glob("iterations/iter_*/UB/trial_*/trial_summary.json")):
        sl_summary = read_json(path)
        key = (round(sl_summary["rate"], 6), int(sl_summary["trial"]))
        entry = {"rate": sl_summary["rate"], "trial": sl_summary["trial"]}
        tl_dir = two_level_trials.get(key)
        if tl_dir is None:
            excluded.append({**entry, "reason": "no two-level trial at this rate"})
            continue

        tl_summary = read_json(tl_dir / "trial_summary.json")
        statuses = {
            "single_level_UB": sl_summary["status_name"],
            "2level_UB": tl_summary.get("two_level_status"),
            "2level_UB_recovered": tl_summary.get("recovered_status"),
        }
        all_optimal = bool(sl_summary["optimal"]) and all(v == "OPTIMAL" for v in statuses.values())
        solutions = {
            "single_level_UB": (path.parent / "facility_counts.json", sl_summary.get("objective")),
            "2level_UB": (tl_dir / "two_level_facility_counts.json", tl_summary.get("two_level_objective")),
            "2level_UB_recovered": (tl_dir / "recovered_facility_counts.json", tl_summary.get("recovered_objective")),
        }
        missing = [n for n, (f, obj) in solutions.items() if obj is None or not f.exists()]
        if missing:
            excluded.append({**entry, "reason": "no solution", "missing": missing, "statuses": statuses})
            continue

        diagnostics = read_json(tl_dir / "diagnostics.json")
        pivots = read_json(path.parent / "pivots.json")
        if set(pivots) != set(diagnostics["level1"]["pivots"]):
            excluded.append({**entry, "reason": "pivot sets differ"})
            continue

        level2 = level2_of(diagnostics)
        reference = load_facility_counts(path.parent / "facility_counts.json")
        ref_t3_count = len(extract_tech_locations(reference, ["t3"]).get("t3", set()))
        single_t3 = ref_t3_count == 1
        scope_techs = ["t2", "t3"] if single_t3 else list(HIGH_CAPEX_TECHS)

        record = {
            **entry,
            "variant": variant,
            "all_optimal": all_optimal,
            "statuses": statuses,
            "k": len(pivots),
            "num_medoids": len(level2["medoids"]),
            "reference_objective": sl_summary["objective"],
            "2level_UB_objective": tl_summary["two_level_objective"],
            "2level_UB_recovered_objective": tl_summary["recovered_objective"],
            "2level_UB_recovered_objective_bound": tl_summary.get("recovered_objective_bound"),
            "two_level_trial_dir": str(tl_dir),
            "metric_scope": {
                "techs_used_for_aggregate": scope_techs,
                "metric_scope_used": (
                    "t2_t3_only_single_t3_reference_optimal" if single_t3 else "t2_t3_t4_general_case"
                ),
                "reference_is_optimal": bool(sl_summary["optimal"]),
                "reference_t3_count": ref_t3_count,
                "single_t3_in_reference_optimal": single_t3,
            },
            "comparison": compare_all_solutions(
                reference_counts=reference,
                twolevel_counts=load_facility_counts(tl_dir / "two_level_facility_counts.json"),
                recovery_counts=load_facility_counts(tl_dir / "recovered_facility_counts.json"),
                high_capex_techs=HIGH_CAPEX_TECHS,
                aggregate_techs=scope_techs,
                level2_assignment=level2["assignment"],
                super_clusters=level2["super_clusters"],
                super_cluster_neighbors=level2["super_cluster_neighbors"],
                reference_obj=sl_summary["objective"],
                twolevel_obj=tl_summary["two_level_objective"],
                recovery_obj=tl_summary["recovered_objective"],
            ),
        }
        # Unrestricted variant: are its super-clusters those of the two-level run?
        if reference_super_clusters is not None and key in reference_super_clusters:
            record["super_clusters_equal_to_two_level_run"] = level2["super_clusters"] == reference_super_clusters[key]
        records.append(record)
    return records, excluded


def run_ciq(single_run, two_level_run):
    """Write <single_run>/ciq/variant_*/ciq_trials.json and ciq_summary.json."""
    single_run = Path(single_run)
    out_dir = single_run / "ciq"
    out_dir.mkdir(exist_ok=True)

    restricted = _trial_folders(two_level_run, "iterations/iter_*/UB/trial_*/trial_summary.json", "ub_rate")
    restricted_super_clusters = {
        key: level2_of(read_json(d / "diagnostics.json"))["super_clusters"]
        for key, d in restricted.items()
        if (d / "diagnostics.json").exists()
    }
    variants = {"variant_restricted": (restricted, None)}
    unrestricted = _trial_folders(
        single_run, f"iterations/iter_*/{UNRESTRICTED_LANE}/trial_*/trial_summary.json", "rate"
    )
    if unrestricted:
        variants["variant_unrestricted"] = (unrestricted, restricted_super_clusters)

    for variant, (trials, reference_super_clusters) in variants.items():
        records, excluded = ciq_variant(single_run, trials, variant, reference_super_clusters)
        optimal = [r for r in records if r["all_optimal"]]
        variant_dir = out_dir / variant
        variant_dir.mkdir(exist_ok=True)
        write_json(variant_dir / "ciq_trials.json", records)
        write_json(variant_dir / "ciq_summary.json", {
            "single_level_run": str(single_run),
            "two_level_source": (
                str(two_level_run) if variant == "variant_restricted"
                else f"{single_run} ({UNRESTRICTED_LANE} lane)"
            ),
            "inclusion_rule": (
                "ciq_trials.json: every trial with a single-level UB, two-level UB and "
                "recovery solution, labelled all_optimal; aggregate_by_rate: all_optimal "
                "trials only"
            ),
            "trials_compared": len(records),
            "trials_all_optimal": len(optimal),
            "trials_not_all_optimal": [
                {"rate": r["rate"], "trial": r["trial"], "statuses": r["statuses"]}
                for r in records if not r["all_optimal"]
            ],
            "trials_excluded": excluded,
            "aggregate_by_rate": build_aggregate_by_rate(
                optimal, sorted({r["rate"] for r in optimal}), HIGH_CAPEX_TECHS
            ),
        })
        print(f"CIQ {variant}: {len(records)} trials compared ({len(optimal)} all OPTIMAL), "
              f"{len(excluded)} excluded -> {variant_dir}")
