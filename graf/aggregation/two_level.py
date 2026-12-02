"""Two-level aggregation UB and its recovery.

Level 1 aggregates the nodes onto the sampled pivots (single_level.aggregate_level1).
Level 2 solves a p-median over the pivots; the medoids are the only sites of
the high-capital technologies (t2, t3, t4) in the two-level model. Material
flows through three layers, each with its own distance matrix:

- Layer 1 (e.g. C&D-waste foam to the collection facilities): Level 1 distances
  (``distanceMatrix``).
- Layer 2, inputs of the high-capital technologies (pivot -> medoid) and their
  final products (medoid -> pivot): the per-pivot minimum distance to the
  medoid's super-cluster (``distanceMatrix_L2`` / ``distanceMatrix_L2_reverse``,
  zero inside a super-cluster; asymmetric).
- Layer 3, intermediates between high-capital technologies (medoid -> medoid):
  the minimum distance between the two super-clusters (``distanceMatrix_L3``).

Recovery re-solves the pivot model with Level 1 distances for every product
and the high-capital siting restricted to the pivots of the active
super-clusters (those hosting a screened high-capital facility in the two-level
solution) and their neighboring super-clusters.
"""

from collections import defaultdict
from itertools import combinations

from .. import solver
from ..timing import Stopwatch, empty_fields
from .pmedian import select_medoids
from .single_level import aggregate_level1


class TwoLevelAggregation:
    """Two-level UB aggregation.

    super_cluster_ratio: target pivots per super-cluster r; the number of
        super-clusters is m = min(k, max(min_super_clusters, round(k / r))).
    min_super_clusters: m_min; None means 2 * |T_H|.
    pmedian_time_limit: Gurobi time limit (s) of the Level 2 p-median.
    """

    def __init__(self, super_cluster_ratio=8, min_super_clusters=6, pmedian_time_limit=720):
        if super_cluster_ratio <= 0:
            raise ValueError("super_cluster_ratio must be > 0")
        if min_super_clusters is not None and min_super_clusters < 1:
            raise ValueError("min_super_clusters must be >= 1")
        self.super_cluster_ratio = float(super_cluster_ratio)
        self.min_super_clusters = min_super_clusters
        self.pmedian_time_limit = int(pmedian_time_limit)

    def apply(self, network, pivots):
        """Build the two-level network on ``pivots``; returns its structure.

        Afterwards ``network.createModel(UBmodel=True)`` builds the two-level
        model. The returned dict holds pivots, level1_clusters (pivot -> nodes), medoids, assignment
        (pivot -> medoid), super_clusters (medoid -> pivots) and super_cluster_neighbors
        (medoid -> neighbouring medoids).
        """
        pivots = list(pivots)
        level1_clusters = aggregate_level1(network, pivots)
        high_capex_techs = [t for t in ("t2", "t3", "t4") if t in network.tech]

        k = len(pivots)
        m_min = self.min_super_clusters or max(1, 2 * len(high_capex_techs))
        m = min(max(m_min, round(k / self.super_cluster_ratio)), k)

        # p-median on the original node distances (not the Level 1 minimums)
        level1_distance = {
            (p, q): float(network.distanceMatrix[p, q]) for p in pivots for q in pivots
        }
        pivot_distance = {
            (p, q): float(network._original_distanceMatrix[p, q])
            for p in pivots
            for q in pivots
        }
        medoids, assignment = select_medoids(pivots, pivot_distance, m, self.pmedian_time_limit)
        super_clusters = _super_clusters(medoids, assignment)
        super_cluster_neighbors = _neighbors(super_clusters, pivot_distance)

        network.distanceMatrix_L2 = _distance_l2(pivots, medoids, assignment, super_clusters, level1_distance)
        network.distanceMatrix_L2_reverse = _distance_l2_reverse(
            pivots, medoids, assignment, super_clusters, level1_distance
        )
        network.distanceMatrix_L3 = _distance_l3(super_clusters, level1_distance, network.distanceMatrix_L2)
        network.l2_products, network.l3_products, network.l2_products_reverse = _product_layers(
            network, high_capex_techs
        )

        # High-capital siting restricted to the medoids
        network.highCAPEXTech = high_capex_techs
        network.ub_high_capex_pivots = list(medoids)
        network.restrict_high_capex_siting = True

        return {
            "pivots": pivots,
            "level1_clusters": {p: list(nodes) for p, nodes in level1_clusters.items()},
            "medoids": list(medoids),
            "assignment": dict(assignment),
            "super_clusters": {mu: list(members) for mu, members in super_clusters.items()},
            "super_cluster_neighbors": {mu: list(nbrs) for mu, nbrs in super_cluster_neighbors.items()},
        }

    def recover(
        self,
        network,
        two_level_counts,
        structure,
        mip_gap,
        resources,
        warm_start=True,
        restrict_flows=True,
        stop_file=None,
    ):
        """Recovery solve after the two-level solve.

        Returns the solve outcome (solver.solve keys) plus counts (the facility counts), solution
        and timing (recovery_build / recovery_solve). Without an active
        super-cluster no model is solved and objective is None.
        restrict_flows=False keeps every Level 1 flow variable (flow-preserved
        recovery); the candidate region then restricts only the siting.
        """
        build_sw = Stopwatch().start()
        timing = {**empty_fields("recovery_build"), **empty_fields("recovery_solve")}
        empty = {"objective": None, "objective_bound": None, "solver_mip_gap": None,
                 "status_name": None, "has_solution": False, "counts": None, "solution": None}

        _, active_medoids, _, candidate_pivots = recovery_region(
            two_level_counts, structure["super_clusters"], structure["super_cluster_neighbors"], network.highCAPEXTech
        )
        if not active_medoids:
            timing.update(build_sw.stop().fields("recovery_build"))
            return {**empty, "timing": timing}

        # Level 1 distances for every product; the product layers stay, as the
        # UB flow restriction needs them
        saved = (
            network.distanceMatrix_L2,
            network.distanceMatrix_L3,
            network.distanceMatrix_L2_reverse,
            network.ub_high_capex_pivots,
        )
        try:
            network.distanceMatrix_L2 = None
            network.distanceMatrix_L3 = None
            network.distanceMatrix_L2_reverse = None
            network.ub_high_capex_pivots = list(candidate_pivots)
            network.restrict_high_capex_siting = True
            network.createModel(UBmodel=True, restrict_ub_flows_to_candidates=restrict_flows)
            if warm_start:
                solver.apply_warm_start(network.model, two_level_counts)
                solver.apply_t4_fallback_start(network.model, two_level_counts)
            solver.set_params(network.model, mip_gap, resources, solver.RECOVERY_PARAMS)
            timing.update(build_sw.stop().fields("recovery_build"))

            with Stopwatch() as solve_sw:
                result = solver.solve(network.model, stop_file)
            timing.update(solve_sw.fields("recovery_solve"))
            if not result["has_solution"]:
                return {**empty, **result, "timing": timing}
            return {
                **result,
                "counts": solver.extract_facility_counts(network.model),
                "solution": solver.extract_solution(network.model),
                "timing": timing,
            }
        finally:
            (
                network.distanceMatrix_L2,
                network.distanceMatrix_L3,
                network.distanceMatrix_L2_reverse,
                network.ub_high_capex_pivots,
            ) = saved


def recovery_region(two_level_counts, super_clusters, super_cluster_neighbors, high_capex_techs):
    """Candidate region of the recovery.

    Screening technologies: t2 and t3; t4 joins only when the t3 and t4 sites
    differ and t3 is sited at more than one node. Active super-clusters host a
    screened facility in the two-level solution; the recovery region adds their
    neighbouring super-clusters. Returns (screening_techs, active_medoids,
    region_medoids = active medoids plus their neighbours, candidate_pivots =
    all pivots of the region's super-clusters); the last three are sets.
    """
    t3 = {n for (n, t, _), v in two_level_counts.items() if t == "t3" and v > 0.5}
    t4 = {n for (n, t, _), v in two_level_counts.items() if t == "t4" and v > 0.5}
    base = ("t2", "t3")
    if t3 != t4 and len(t3) > 1 and "t4" in high_capex_techs:
        base = ("t2", "t3", "t4")
    screening_techs = [t for t in high_capex_techs if t in base]

    active_medoids = set()
    for (node, tech, _), value in two_level_counts.items():
        if tech in screening_techs and value > 0.5:
            for mu, members in super_clusters.items():
                if node in members or node == mu:
                    active_medoids.add(mu)
                    break

    region_medoids = set(active_medoids)
    for mu in list(active_medoids):
        for nbr in super_cluster_neighbors.get(mu, []):
            if nbr in super_clusters:
                region_medoids.add(nbr)

    candidate_pivots = set()
    for mu in region_medoids:
        candidate_pivots.update(super_clusters.get(mu, []))
    return screening_techs, active_medoids, region_medoids, candidate_pivots


# Level 2 structure


def _super_clusters(medoids, assignment):
    """medoid -> its pivots (the medoid included)."""
    clusters = {mu: [] for mu in medoids}
    for p, mu in assignment.items():
        clusters.setdefault(mu, []).append(p)
    for mu in medoids:
        if mu not in clusters[mu]:
            clusters[mu].append(mu)
    return clusters


def _neighbors(super_clusters, pivot_distance):
    """Neighbouring super-clusters: for every pivot, the nearest other medoid."""
    medoids = list(super_clusters.keys())
    assignment = {p: mu for mu, members in super_clusters.items() for p in members}
    neighbors = defaultdict(set)
    for p, mu in assignment.items():
        ranked = sorted(
            ((nu, float(pivot_distance[p, nu])) for nu in medoids if nu != mu),
            key=lambda x: (x[1], str(x[0])),
        )
        if ranked:
            nbr = ranked[0][0]
            neighbors[mu].add(nbr)
            neighbors[nbr].add(mu)
    return {mu: sorted(neighbors.get(mu, set())) for mu in medoids}


def _product_layers(network, high_capex_techs):
    """(layer-2 inputs, layer-3 intermediates, layer-2 final products)."""
    outputs = {
        pr for t in high_capex_techs for pr in network.prod if network.conversionMatrix[t, pr] > 0
    }
    inputs = {pr for t in high_capex_techs for pr in network.ref_prod[t]}
    layer2_inputs = {
        pr
        for t in high_capex_techs
        for pr in network.prod
        if network.conversionMatrix[t, pr] < 0 and pr not in outputs
    }
    return layer2_inputs, outputs & inputs, outputs - inputs


# Level 2 distance matrices


def _distance_l2(pivots, medoids, assignment, super_clusters, level1_distance):
    """d_L2(i, mu) = min over r in SC(mu) of d_L1(i, r); 0 inside a super-cluster.

    Only entries with a medoid as receiver change; all others keep Level 1 values.
    """
    dist = dict(level1_distance)
    for p in pivots:
        dist[p, p] = 0.0
    for i in pivots:
        for mu in medoids:
            if assignment[i] == assignment[mu]:
                dist[i, mu] = 0.0
            else:
                dist[i, mu] = min(float(level1_distance[i, r]) for r in super_clusters[mu])
    return dist


def _distance_l2_reverse(pivots, medoids, assignment, super_clusters, level1_distance):
    """d_L2rev(mu, i) = min over r in SC(mu) of d_L1(r, i); 0 inside a super-cluster."""
    dist = dict(level1_distance)
    for p in pivots:
        dist[p, p] = 0.0
    for mu in medoids:
        for i in pivots:
            if assignment[i] == assignment[mu]:
                dist[mu, i] = 0.0
            else:
                dist[mu, i] = min(float(level1_distance[r, i]) for r in super_clusters[mu])
    return dist


def _distance_l3(super_clusters, level1_distance, dist_l2):
    """d_L3(mu1, mu2) = min distance between the two super-clusters (symmetric).

    Only medoid-medoid entries change; all others keep their L2 values.
    """
    dist = dict(dist_l2)
    for mu1, mu2 in combinations(list(super_clusters.keys()), 2):
        d = min(
            float(level1_distance[r1, r2])
            for r1 in super_clusters[mu1]
            for r2 in super_clusters[mu2]
        )
        dist[mu1, mu2] = d
        dist[mu2, mu1] = d
    return dist
