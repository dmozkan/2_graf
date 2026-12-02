"""p-median models used by the aggregation.

Level 1 assigns every node to its nearest pivot (p-median with the facilities
fixed at the pivots). Level 2 solves a p-median over the Level 1 pivots that
selects the super-cluster medoids.
"""

from collections import defaultdict

import gurobipy as gp


def assign_nodes(network, pivots):
    """Level 1: assign all nodes to the pivots; returns {pivot: [nodes]}.

    The assignment LP with the pivots fixed is integral (transportation
    polytope), i.e. every node goes to its nearest pivot.
    """
    all_nodes = network._full_node

    pm = gp.Model("level1_pmedian_assignment")
    pm.setParam("OutputFlag", 0)
    x = pm.addVars(all_nodes, pivots, vtype=gp.GRB.BINARY, name="x")
    pm.setObjective(
        gp.quicksum(
            float(network._original_distanceMatrix[i, p]) * x[i, p]
            for i in all_nodes
            for p in pivots
        ),
        gp.GRB.MINIMIZE,
    )
    pm.addConstrs(
        (gp.quicksum(x[i, p] for p in pivots) == 1 for i in all_nodes),
        name="assign_once",
    )
    pm.optimize()
    if pm.SolCount == 0:
        raise RuntimeError("Level 1 p-median assignment failed to find a solution.")

    level1_clusters = defaultdict(list)
    for i in all_nodes:
        level1_clusters[next(p for p in pivots if x[i, p].X > 0.5)].append(i)
    return level1_clusters


def select_medoids(pivots, distance, num_medoids, time_limit):
    """Level 2: p-median over the pivots; returns (medoids, {pivot: medoid})."""
    pm = gp.Model("level2_pmedian_assignment")
    pm.setParam("OutputFlag", 0)
    pm.setParam("TimeLimit", time_limit)

    y = pm.addVars(pivots, vtype=gp.GRB.BINARY, name="y")
    x = pm.addVars(pivots, pivots, vtype=gp.GRB.BINARY, name="x")
    pm.setObjective(
        gp.quicksum(float(distance[p, q]) * x[p, q] for p in pivots for q in pivots),
        gp.GRB.MINIMIZE,
    )
    pm.addConstrs(
        (gp.quicksum(x[p, q] for q in pivots) == 1 for p in pivots), name="assign_once"
    )
    pm.addConstrs((x[p, q] <= y[q] for p in pivots for q in pivots), name="assign_link")
    pm.addConstr(gp.quicksum(y[q] for q in pivots) == num_medoids, name="num_medoids")
    pm.addConstrs((x[q, q] >= y[q] for q in pivots), name="self_assign")
    pm.optimize()

    if pm.SolCount == 0:
        raise RuntimeError(
            "P-median did not find a feasible solution. "
            "Try increasing min_super_clusters or reducing super_cluster_ratio."
        )

    medoids = [q for q in pivots if y[q].X > 0.5]
    assignment = {}
    for p in pivots:
        chosen = [q for q in pivots if x[p, q].X > 0.5]
        if not chosen:
            chosen = [min(medoids, key=lambda q: float(distance[p, q]))]
        assignment[p] = chosen[0]
    return medoids, assignment
