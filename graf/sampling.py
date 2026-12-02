"""Seeded pivot and edge samples.

With a seed, UB trial t at a given rate always draws the same pivots, and LB
sub-trial s of trial t the same edges. The two-level and the single-level
experiments therefore solve the same samples. Each seeded sample uses its own
random.Random instance and leaves the global random state untouched. With
seed None the samples come from the global random module (unseeded runs).

    pivot seed = seed + 1000 * trial + int(100 * rate)
    edge seed  = seed + 1,000,000 + 100,000 * sub_trial + 1000 * trial + int(100 * rate)
"""

import math
import random

DEFAULT_SEED = 42

# Offset that keeps the edge seeds apart from the pivot seeds
EDGE_SEED_OFFSET = 1_000_000


def pivot_seed(rate, trial, seed=DEFAULT_SEED):
    """Seed of the Level 1 pivot sample of UB trial ``trial`` at ``rate``."""
    if seed is None:
        return None
    return seed + trial * 1000 + int(rate * 100)


def edge_seed(rate, trial, sub_trial=0, seed=DEFAULT_SEED):
    """Seed of the LB edge sample of (trial, sub_trial) at ``rate``."""
    if seed is None:
        return None
    return seed + EDGE_SEED_OFFSET + sub_trial * 100_000 + trial * 1000 + int(rate * 100)


def sample_count(total, rate):
    """Number of sampled items at ``rate``: floor(total * rate), at least 1."""
    if rate >= 1.0:
        return total
    return max(1, min(int(math.floor(total * rate)), total))


def _rng(seed):
    return random if seed is None else random.Random(seed)


def sample_pivots(nodes, rate, trial, seed=DEFAULT_SEED):
    """Level 1 pivots of UB trial ``trial`` at ``rate`` (a list, in sample order)."""
    rng = _rng(pivot_seed(rate, trial, seed))
    return rng.sample(list(nodes), sample_count(len(nodes), rate))


def sample_edges(edges, rate, trial, sub_trial=0, seed=DEFAULT_SEED):
    """Directed edges of LB (trial, sub_trial) at ``rate`` (a set)."""
    rng = _rng(edge_seed(rate, trial, sub_trial, seed))
    return set(rng.sample(list(edges), sample_count(len(edges), rate)))
