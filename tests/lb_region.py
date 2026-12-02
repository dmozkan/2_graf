"""Solve the LB phase on given candidate regions and compare them.

The LB phase of the framework (graf.framework.solve_lb_trial) is a restricted,
feasible version of the full model (P): the high-capital technologies may be
sited only at the candidate nodes, the edges are sampled. Its objective is a
valid lower bound, so it can rank two sitings that the UB models cannot, e.g.
the recovered siting of a two-level trial against the single-level reference
of the same pivots. Every region is solved on the SAME seeded edge samples
(trial 1, sub-trials 1..n), so the regions differ only in the candidate nodes
and the warm start. The higher LB is the better feasible design.

Every region is passed as --region NAME=DEFINITION (NAME is a free label):
  NAME=<facility_counts.json>  facility counts of a solved UB model; candidate nodes =
                               the pivots where these counts site a high-capital
                               facility plus all nodes of their Level 1 clusters
                               (read from --clusters); warm start from these counts
  NAME=nodes:12,45,301         candidate nodes = exactly the listed nodes; no warm start

Shortcut for one trial of the recovery-region validation (recovered vs single-level
reference, SI S3):
  --two-level-trial  <two-level run>/iterations/iter_XX/UB/trial_YY
  --single-level-trial <single-level run>/iterations/iter_XX/UB/trial_YY
adds the regions "recovered" and "reference" and takes --clusters from the
two-level trial's diagnostics.json.

  uv run python tests/lb_region.py --two-level-trial <...> --single-level-trial <...> --rate 0.2
  uv run python tests/lb_region.py --clusters <...>/diagnostics.json \
      --region a=<...>/recovered_facility_counts.json --region b=nodes:12,45 --rate 0.2

Output: results/<data file>/lb_region/run_<timestamp>/
        parameters.json, comparison.json, <region>/trial_01/sub_trial_ZZ/...
"""

import argparse
import sys
from pathlib import Path

from graf.framework import lb_candidate_region, solve_lb_trial
from graf.model_builder import ModelBuilder
from graf.results import new_run_folder, read_json, resolve_data_path, write_json
from graf.solver import Resources

DATA = "data/NUTS3_Nodes_DE_NL_PL.xlsx"


def load_level1_clusters(diagnostics_path):
    """Level 1 clusters {pivot: [nodes]} of a diagnostics.json (int node ids)."""
    if diagnostics_path is None:
        return {}
    clusters = read_json(diagnostics_path)["level1"].get("clusters") or {}
    return {int(p): [int(n) for n in nodes] for p, nodes in clusters.items()}


def parse_regions(specs, clusters, high_capex):
    """{name: (candidate nodes, warm-start counts or None, description)}."""
    regions = {}
    for spec in specs:
        name, _, value = spec.partition("=")
        if not name or not value:
            sys.exit(f"ERROR: region '{spec}' is not NAME=SPEC")
        if value.startswith("nodes:"):
            nodes = sorted(int(n) for n in value[len("nodes:"):].split(",") if n.strip())
            regions[name] = (nodes, None, {"nodes": nodes})
        else:
            counts = read_json(value)
            if counts is None:
                sys.exit(f"ERROR: no facility counts file {value}")
            sited, nodes = lb_candidate_region(counts, clusters, high_capex)
            regions[name] = (nodes, counts, {"facility_counts": value, "high_capital_sites": sited})
    return regions


def main():
    r = Resources()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DATA)
    p.add_argument("--region", action="append", default=[], metavar="NAME=SPEC")
    p.add_argument("--clusters", default=None, help="diagnostics.json with the Level 1 clusters")
    p.add_argument("--two-level-trial", default=None, help="two-level UB trial folder (shortcut)")
    p.add_argument("--single-level-trial", default=None, help="single-level UB trial folder (shortcut)")
    p.add_argument("--rate", type=float, required=True, help="LB edge sampling rate")
    p.add_argument("--sub-trials", type=int, default=3, help="edge samples per region")
    p.add_argument("--mip-gap", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=42, help="seed of the edge samples")
    p.add_argument("--threads", type=int, default=r.threads, help="adapt to your computer")
    p.add_argument("--mem-limit", type=float, default=r.mem_limit_gb, help="GB; adapt to your computer")
    p.add_argument("--time-limit", type=float, default=r.time_limit, help="seconds")
    p.add_argument("--dry-run", action="store_true", help="print the regions and exit")
    args = p.parse_args()

    specs = list(args.region)
    clusters_path = args.clusters
    if args.two_level_trial:
        tl = Path(args.two_level_trial)
        specs.insert(0, f"recovered={tl / 'recovered_facility_counts.json'}")
        clusters_path = clusters_path or tl / "diagnostics.json"
    if args.single_level_trial:
        specs.append(f"reference={Path(args.single_level_trial) / 'facility_counts.json'}")
    if not specs:
        sys.exit("ERROR: give at least one --region (or the trial shortcuts)")

    data_path = resolve_data_path(args.data)
    network = ModelBuilder(str(data_path))
    regions = parse_regions(specs, load_level1_clusters(clusters_path), network.highCAPEXTech)
    for name, (nodes, counts, info) in regions.items():
        print(f"{name}: {len(nodes)} candidate nodes {nodes}"
              + (" (warm start)" if counts is not None else ""))
    if args.dry_run:
        return

    run_dir, timestamp = new_run_folder(data_path, "lb_region")
    resources = Resources(args.threads, args.mem_limit, args.time_limit)
    write_json(run_dir / "parameters.json", {
        "timestamp": timestamp, "data_path": str(data_path), "regions": specs,
        "clusters": str(clusters_path) if clusters_path else None, "rate": args.rate,
        "sub_trials": args.sub_trials, "mip_gap": args.mip_gap, "seed": args.seed,
        "threads": args.threads, "mem_limit_gb": args.mem_limit, "time_limit": args.time_limit,
    })

    comparison = []
    for name, (nodes, counts, info) in regions.items():
        print(f"\n=== region {name} ===")
        records, best = solve_lb_trial(
            network, nodes, counts, args.rate, 1, args.sub_trials, args.mip_gap,
            resources, args.seed, run_dir / name / "trial_01",
            csv_path=run_dir / "results.csv", csv_fields={"region": name},
        )
        comparison.append({
            "region": name,
            **info,
            "candidate_nodes": nodes,
            "candidate_nodes_count": len(nodes),
            "best_objective": best["objective"] if best else None,
            "best_sub_trial": best["sub_trial"] if best else None,
            "best_status": best["status"] if best else None,
            "sub_trials": records,
        })
        write_json(run_dir / "comparison.json", comparison)

    print("\n=== LB per region (higher = better feasible design) ===")
    for c in comparison:
        print(f"  {c['region']}: {c['best_objective']} (sub-trial {c['best_sub_trial']}, {c['best_status']})")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
