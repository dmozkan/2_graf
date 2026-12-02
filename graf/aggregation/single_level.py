"""Level 1 pivot aggregation and the single-level UB.

Every node is assigned to its nearest pivot, supply and demand are summed onto
the pivots, and the distance between two pivots becomes the minimum distance
between their clusters. The single-level UB solves the full model on this
pivot network; the two-level UB adds Level 2 on top (two_level.py).
"""

from itertools import combinations

from .pmedian import assign_nodes


def aggregate_level1(network, pivots):
    """Reduce ``network`` to the pivot network; returns {pivot: [nodes]}."""
    level1_clusters = assign_nodes(network, pivots)

    for p1, p2 in combinations(pivots, 2):
        min_dist = float("inf")
        for i in level1_clusters[p1]:
            for j in level1_clusters[p2]:
                d = float(network.distanceMatrix[i, j])
                if d < min_dist:
                    min_dist = d
        network.distanceMatrix[p1, p2] = min_dist
        network.distanceMatrix[p2, p1] = min_dist

    network.active_UB_nodes = list(pivots)
    network.node = sorted(network.active_UB_nodes)
    network.source = [
        s for s in network._full_source if network.sup_node[s] in network.active_UB_nodes
    ]
    network.sink = [
        d for d in network._full_sink if network.dem_node[d] in network.active_UB_nodes
    ]

    # Supply and demand of a cluster, per product, at its pivot
    network.sup_cap = {
        s: sum(
            network._original_sup_cap[s_]
            for s_ in network._full_source
            if network.sup_node[s_] in level1_clusters[network.sup_node[s]]
            and network.sup_prod[s_] == network.sup_prod[s]
        )
        for s in network.source
    }
    network.dem_cap = {
        d: sum(
            network._original_dem_cap[d_]
            for d_ in network._full_sink
            if network.dem_node[d_] in level1_clusters[network.dem_node[d]]
            and network.dem_prod[d_] == network.dem_prod[d]
        )
        for d in network.sink
    }
    return level1_clusters


def aggregate_single_level(network, pivots):
    """Single-level UB network on ``pivots``; returns {pivot: [nodes]}.

    Every technology may be sited at every pivot (no siting restriction, unlike
    the medoid restriction of the two-level model).
    """
    level1_clusters = aggregate_level1(network, pivots)
    network.restrict_high_capex_siting = False
    return level1_clusters
