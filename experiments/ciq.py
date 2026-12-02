"""Validation of the recovery region against the single-level reference (SI, S3), no solves.

Compares, per (rate, trial), the single-level UB siting with the two-level and
recovered siting on the same pivots (graf/ciq.py):
  variant_restricted    two-level run folder (product-aware recovery)
  variant_unrestricted  UB_unrestricted lane of the single-level run (flow-preserved
                        recovery), if that lane ran

Run it after a single-level run whose pivots are those of the two-level run,
i.e. a seeded single-level run with the seed of a seeded two-level run, or a
single-level run started with --pivots-from. With --pivots-from the two-level
run is read from the single-level run's parameters.json.

  uv run python experiments/ciq.py --single-level-run <run> [--two-level-run <run>]

Output: <single-level run>/ciq/variant_*/ciq_trials.json, ciq_summary.json
"""

import argparse
import sys
from pathlib import Path

from graf.ciq import run_ciq
from graf.results import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--single-level-run", required=True, help="single-level run folder")
    p.add_argument("--two-level-run", default=None,
                   help="two-level run folder (default: two_level_run of the single-level run)")
    args = p.parse_args()

    two_level_run = args.two_level_run
    if two_level_run is None:
        params = read_json(Path(args.single_level_run) / "parameters.json") or {}
        two_level_run = params.get("two_level_run")
    if not two_level_run:
        sys.exit("ERROR: pass --two-level-run (the single-level run was not started with --pivots-from)")
    run_ciq(args.single_level_run, two_level_run)


if __name__ == "__main__":
    main()
