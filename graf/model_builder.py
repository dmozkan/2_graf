"""Core graph-based optimization model builder.

This module contains the ModelBuilder class which is responsible for:
- Loading input data from Excel files
- Initializing graph structure and matrices
- Creating Gurobi optimization models
- Managing network modifications (aggregation for the UB, edge sampling for the LB)
"""

import math
import gurobipy as gp
import numpy as np
import pandas as pd
from itertools import product
from copy import deepcopy


class ModelBuilder:
    """
    Graph-based model builder for Circular Supply Chain Networks (CSCN).

    This class handles:
    - Data loading from Excel files
    - Graph structure initialization (nodes, edges, distances)
    - Gurobi model creation with full constraints
    - Network modifications for the UB aggregation and the LB edge sampling
    """

    # ──────────────── Configuration Parameters ────────────────

    # Geographical and operational parameters
    radius = 6371  # Radius of earth in km
    circuitFactor = 1.32  # Circuity factor for Germany
    workingDays = 330  # days (330 days: 7920 h total, 360 days: 8640 h total)

    # Economic parameters - Transportation costs
    fuelPrice = 1.75  # euro/lt
    tollCost = 0.198  # euro/km
    driverWage = 45500  # euro/year
    driverHours = 2070  # hours/year
    maxTime = 1  # hours

    # Financing parameters
    scalingFactor = 0.6
    period = 10  # years
    interestRate = 0.1  # interest rate of the annualized capital cost

    # Technology parameters
    lowCAPEXTech = ["t1"]
    highCAPEXTech = [
        "t2",
        "t3",
        "t4",
    ]  # High CAPEX technologies, whose siting the UB and LB phases restrict

    def __init__(self, data_path):
        """
        Initialize model builder by loading data from Excel file.

        Args:
            data_path (str): Path to Excel data file containing sheets:
                - Nodes: Location data (Node, Lat, Lon)
                - Sources: Supply sources (Source, Node, Product, Amount, Price)
                - Sinks: Demand sinks (Sink, Node, Product, Amount, Price)
                - Products: Product definitions
                - Technologies: Technology data with capacities and costs
                - Yields: Conversion matrix between technologies and products
        """
        # Load data from Excel
        self.model_data = pd.read_excel(
            data_path,
            sheet_name=[
                "Nodes",
                "Sources",
                "Products",
                "Technologies",
                "Yields",
                "Sinks",
            ],
        )

        self.node_data = self.model_data["Nodes"]
        self.supply_data = self.model_data["Sources"]
        self.product_data = self.model_data["Products"]
        self.technology_data = self.model_data["Technologies"]
        self.conversion_data = self.model_data["Yields"].set_index(
            self.model_data["Yields"].columns[0]
        )
        self.demand_data = self.model_data["Sinks"]

        # Creating sets
        self.node = self.node_data.loc[:, "Node"].tolist()
        self.source = self.supply_data.loc[:, "Source"].tolist()
        self.tech = self.technology_data.loc[:, "Technology"].tolist()
        self.prod = self.product_data.loc[:, "Product"].tolist()
        self.sink = self.demand_data.loc[:, "Sink"].tolist()

        # Creating copies to preserve the original network data
        self._full_node = deepcopy(self.node)
        self._full_source = deepcopy(self.source)
        self._full_sink = deepcopy(self.sink)

        # Creating necessary dictionaries from the data
        self.sup_node = dict(zip(self.source, self.supply_data.loc[:, "Node"]))
        self.sup_prod = dict(zip(self.source, self.supply_data.loc[:, "Product"]))
        self.sup_cap = dict(zip(self.source, self.supply_data.loc[:, "Amount (t/y)"]))
        self.sup_price = dict(
            zip(self.source, self.supply_data.loc[:, "Price (eur/t)"])
        )

        self.dem_node = dict(zip(self.sink, self.demand_data.loc[:, "Node"]))
        self.dem_prod = dict(zip(self.sink, self.demand_data.loc[:, "Product"]))
        self.dem_cap = dict(zip(self.sink, self.demand_data.loc[:, "Amount (t/y)"]))
        self.dem_price = dict(zip(self.sink, self.demand_data.loc[:, "Price (eur/t)"]))

        # Creating copies to preserve the original capacity data
        self._original_sup_cap = deepcopy(self.sup_cap)
        self._original_dem_cap = deepcopy(self.dem_cap)

        # Process technology data
        self.technology_data["refProd"] = self.technology_data["refProd"].str.split(
            ", "
        )
        self.ref_prod = self.technology_data.set_index("Technology")[
            "refProd"
        ].to_dict()

        self.technology_data["Scale"] = self.technology_data["Scale"].str.split(", ")
        self.tech_scale = self.technology_data.set_index("Technology")[
            "Scale"
        ].to_dict()

        self.technology_data["Size"] = self.technology_data["Size"].str.split(", ")
        self.tech_size = self.technology_data.set_index("Technology")["Size"].to_dict()

        self.tech_capacity = {}
        for t, scale in self.tech_scale.items():
            size = self.tech_size[t]
            if len(scale) == len(size):
                for key, value in zip(scale, size):
                    self.tech_capacity[(t, key)] = int(value)

        # Calculating the distances between nodes
        self.distanceMatrix = {}
        for i in range(len(self.node)):
            for j in range(len(self.node)):
                lat1 = self.node_data.loc[i, "Lat"] * np.pi / 180
                lon1 = self.node_data.loc[i, "Lon"] * np.pi / 180
                lat2 = self.node_data.loc[j, "Lat"] * np.pi / 180
                lon2 = self.node_data.loc[j, "Lon"] * np.pi / 180
                delta_lat = lat2 - lat1
                delta_lon = lon2 - lon1

                a = (np.sin(delta_lat / 2)) ** 2 + np.cos(lat1) * np.cos(lat2) * (
                    np.sin(delta_lon / 2)
                ) ** 2
                c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
                d = self.radius * c

                self.distanceMatrix[
                    self.node_data.loc[i, "Node"], self.node_data.loc[j, "Node"]
                ] = round(d * self.circuitFactor, 2)

        self._original_distanceMatrix = deepcopy(self.distanceMatrix)

        # Calculating the transportation cost of each product (euro per km per ton)
        self.transportMatrix = {}
        for pr in self.prod:
            self.transportMatrix[pr] = round(
                (
                    (
                        self.fuelPrice
                        * self.product_data.loc[
                            self.product_data["Product"] == pr, "fuelCons (lt/km)"
                        ].values[0]
                        + self.tollCost
                    )
                    + (
                        self.driverWage / self.driverHours
                        + self.product_data.loc[
                            self.product_data["Product"] == pr, "vehicleCost (eur/h)"
                        ].values[0]
                    )
                    / self.product_data.loc[
                        self.product_data["Product"] == pr, "avgSpeed (km/h)"
                    ].values[0]
                )
                / min(
                    self.product_data.loc[
                        self.product_data["Product"] == pr, "maxLoad (ton)"
                    ].values[0],
                    self.product_data.loc[
                        self.product_data["Product"] == pr, "maxVol (m3)"
                    ].values[0]
                    * self.product_data.loc[
                        self.product_data["Product"] == pr, "Density (ton/m3)"
                    ].values[0],
                ),
                3,
            )

        # Material conversion factors
        self.conversionMatrix = {}
        for t in self.tech:
            for pr in self.prod:
                self.conversionMatrix[t, pr] = self.conversion_data.loc[t, pr]

        # Network-wide throughput bounds and integer facility count bounds
        self._compute_throughput_bounds()

        # All directed edges (excluding self-loops)
        self._all_directed_edges = [
            (i, j) for (i, j) in self.distanceMatrix.keys() if i != j
        ]

        # Initialize model-related attributes (set by the aggregation / LB sampling)
        self.model = None
        self.active_LB_edges = None
        self.active_UB_nodes = None
        # True in the two-level UB model and the recovery: the high CAPEX
        # technologies may only be sited at ub_high_capex_pivots
        self.restrict_high_capex_siting = False

    def _compute_throughput_bounds(self):
        """Compute network-wide throughput bounds and facility count bounds.

        The availability of a product is its total source supply in the full
        network plus the maximal output of every technology producing it. The
        throughput bound U_t of a technology is the total availability of its
        reference products. Aggregation preserves the total supply and the LB
        restricts the network, so U_t bounds the throughput of t at any single
        node in (P), in the aggregated UB models and in the LB model.

        The count bound follows from the positive capital cost: in an optimal
        solution, removing any one facility of scale c leaves the throughput
        uncovered, so (n_itc - 1) * kappa_tc < U_t, i.e.
        n_itc <= ceil(U_t / kappa_tc).

        Sets:
            self.tech_throughput_ub (dict): t -> U_t (t/y of reference products)
            self.tech_output_scale_ub (dict): t -> bound on sum of
                (-x_ref / |yield_ref|), used for the output product bounds
            self.count_ub (dict): (t, c) -> upper bound on b[i, t, c]
        """
        avail = {pr: 0.0 for pr in self.prod}
        for ss in self._full_source:
            avail[self.sup_prod[ss]] += float(self._original_sup_cap[ss])

        self.tech_throughput_ub = {}
        self.tech_output_scale_ub = {}
        pending = list(self.tech)
        while pending:
            # A technology is ready once no pending technology produces
            # one of its reference products.
            ready = [
                t
                for t in pending
                if not any(
                    self.conversionMatrix[t2, ref_pr] > 0
                    for t2 in pending
                    if t2 != t
                    for ref_pr in self.ref_prod[t]
                )
            ]
            if not ready:
                raise RuntimeError(
                    f"Cyclic conversion chain among technologies {pending}; "
                    "throughput bounds cannot be computed."
                )
            for t in ready:
                self.tech_throughput_ub[t] = sum(
                    avail[ref_pr] for ref_pr in self.ref_prod[t]
                )
                self.tech_output_scale_ub[t] = sum(
                    avail[ref_pr] / abs(self.conversionMatrix[t, ref_pr])
                    for ref_pr in self.ref_prod[t]
                )
                for pr in self.prod:
                    if pr not in self.ref_prod[t] and self.conversionMatrix[t, pr] > 0:
                        avail[pr] += (
                            self.conversionMatrix[t, pr]
                            * self.tech_output_scale_ub[t]
                        )
                pending.remove(t)

        self.count_ub = {
            (t, c): max(
                1, math.ceil(self.tech_throughput_ub[t] / self.tech_capacity[t, c])
            )
            for t in self.tech
            for c in self.tech_scale[t]
        }

    def _classify_product_flow_edges(self, candidate_nodes, base_edges):
        """
        Classify products and build per-product edge sets for flow restriction.

        Uses the conversion matrix, reference products, highCAPEXTech, and
        supply/demand data to determine which edges each product needs.

        Product categories:
            - unrestricted: originates and consumed at unrestricted locations
              → uses base_edges (sampled or full)
            - inbound: originates anywhere, consumed only at restricted-tech
              locations -> all nodes -> candidate_nodes
            - outbound: produced only at restricted-tech locations, consumed
              anywhere -> candidate_nodes -> all nodes
            - internal: produced AND consumed only at restricted-tech locations
              → candidate_nodes -> candidate_nodes

        Args:
            candidate_nodes: list of node IDs where highCAPEXTech can be placed
            base_edges: list of (i,j) edges for unrestricted products
                        (sampled LB edges or full edge set)

        Returns:
            dict mapping product -> list of (i, j) edges for that product
            dict mapping product -> category string (for diagnostics)
        """
        candidate_set = set(candidate_nodes)
        all_nodes = self._full_node
        high_capex = set(self.highCAPEXTech)

        # Determine per-product properties from the conversion matrix
        product_edges = {}
        product_categories = {}

        for pr in self.prod:
            # Which tech types produce this product? (positive yield, not ref)
            restricted_producer = False
            unrestricted_producer = False
            for t in self.tech:
                is_output = (
                    self.conversionMatrix[t, pr] > 0 and pr not in self.ref_prod[t]
                )
                if is_output:
                    if t in high_capex:
                        restricted_producer = True
                    else:
                        unrestricted_producer = True

            # Which tech types consume this product? (reference product)
            restricted_consumer = False
            unrestricted_consumer = False
            for t in self.tech:
                if pr in self.ref_prod[t]:
                    if t in high_capex:
                        restricted_consumer = True
                    else:
                        unrestricted_consumer = True

            # Check external supply (can originate at any supply node)
            has_supply = any(self.sup_prod[ss] == pr for ss in self.source)

            # Check meaningful demand (can be consumed at demand nodes)
            has_demand = any(
                self.dem_prod[dd] == pr and self.dem_cap[dd] > 0 for dd in self.sink
            )

            # Determine origin: can this product originate at non-candidate nodes?
            can_originate_anywhere = has_supply or unrestricted_producer

            # Determine destination: can this product be consumed at non-candidate nodes?
            can_be_consumed_anywhere = has_demand or unrestricted_consumer

            # Classify
            if can_originate_anywhere and can_be_consumed_anywhere:
                category = "unrestricted"
                edges = base_edges
            elif can_originate_anywhere and not can_be_consumed_anywhere:
                category = "inbound"
                edges = [(i, j) for i in all_nodes for j in candidate_set if i != j]
            elif not can_originate_anywhere and can_be_consumed_anywhere:
                category = "outbound"
                edges = [(i, j) for i in candidate_set for j in all_nodes if i != j]
            else:
                category = "internal"
                edges = [(i, j) for i in candidate_set for j in candidate_set if i != j]

            product_edges[pr] = edges
            product_categories[pr] = category

        return product_edges, product_categories

    def _classify_ub_product_flow_edges(self, candidate_set):
        """
        Build per-product UB flow-edge lists from the explicit product partition.

        Mirrors `_classify_product_flow_edges` but for the UB pivot subgraph and
        uses the L2 / L3 / L2-reverse product sets directly (set by the two-level
        UB strategy), rather than inferring categories from the supply chain.

        Args:
            candidate_set: iterable of pivots where expensive techs can be
                installed. Medoids during two-level apply; recovery candidate
                pivots during the recovery.

        Returns:
            (product_edges, product_categories): dicts keyed by product. Edges
            exclude self-loops (i != j).

        Edge rules:
            - pr in l2_products            -> inbound:   all_pivots -> candidate_set
            - pr in l3_products            -> internal:  candidate_set -> candidate_set
            - pr in l2_products_reverse    -> outbound:  candidate_set -> all_pivots
            - otherwise (e.g. p1)          -> unrestricted: all_pivots x all_pivots
        """
        all_pivots = list(self.node)
        candidate_set = set(candidate_set)

        l2_prods = set(getattr(self, "l2_products", set()) or set())
        l3_prods = set(getattr(self, "l3_products", set()) or set())
        l2_rev_prods = set(
            getattr(self, "l2_products_reverse", set()) or set()
        )

        product_edges = {}
        product_categories = {}

        for pr in self.prod:
            if pr in l2_prods:
                category = "inbound"
                edges = [
                    (i, j)
                    for i in all_pivots
                    for j in candidate_set
                    if i != j
                ]
            elif pr in l3_prods:
                category = "internal"
                edges = [
                    (i, j)
                    for i in candidate_set
                    for j in candidate_set
                    if i != j
                ]
            elif pr in l2_rev_prods:
                category = "outbound"
                edges = [
                    (i, j)
                    for i in candidate_set
                    for j in all_pivots
                    if i != j
                ]
            else:
                category = "unrestricted"
                edges = [
                    (i, j)
                    for i in all_pivots
                    for j in all_pivots
                    if i != j
                ]

            product_edges[pr] = edges
            product_categories[pr] = category

        return product_edges, product_categories

    def createModel(
        self,
        LBmodel=False,
        UBmodel=False,
        restrict_flows_to_candidates=False,
        restrict_ub_flows_to_candidates=False,
    ):
        """
        Create and configure a Gurobi optimization model.

        Args:
            LBmodel (bool): If True, restrict to active_LB_edges (lower bound phase)
            UBmodel (bool): If True, use active_UB_nodes and, if
                restrict_high_capex_siting is True, restrict the high CAPEX siting
            restrict_flows_to_candidates (bool): If True and LBmodel=True and
                lb_high_capex_nodes is set, create flow variables per product
                based on supply chain position. Products consumed only at
                candidate nodes get inbound-only edges; products produced only
                at candidate nodes get outbound-only edges; intermediates
                between restricted techs get candidate-to-candidate edges only.
                This can reduce flow variables by ~10x.
            restrict_ub_flows_to_candidates (bool): If True and UBmodel=True and
                ub_high_capex_pivots is set, create UB flow variables per product
                using the explicit l2_products / l3_products / l2_products_reverse
                partition stored on the model builder by the two-level UB strategy.
                Mirrors the LB restriction with the candidate set being the medoids
                (during two-level apply) or the recovery candidate pivots (during
                the recovery).

        Note:
            UB model: when restrict_high_capex_siting is True (set by the two-level
            aggregation and the recovery), the high CAPEX technologies (t2, t3, t4)
            may only be sited at ub_high_capex_pivots. LB model: when
            lb_high_capex_nodes is set, they may only be sited there.

        Returns:
            None (stores model in self.model)
        """
        # Build Gurobi model
        model = gp.Model("CSCN-Model")

        ##### DECISION VARIABLES #####

        s = model.addVars(self.node, self.prod, vtype=gp.GRB.CONTINUOUS, lb=0, name="s")
        sup = model.addVars(self.source, vtype=gp.GRB.CONTINUOUS, lb=0, name="sup")
        d = model.addVars(self.node, self.prod, vtype=gp.GRB.CONTINUOUS, lb=0, name="d")
        dem = model.addVars(self.sink, vtype=gp.GRB.CONTINUOUS, lb=0, name="dem")

        # Flow variables - depend on LB model settings
        if LBmodel:
            if self.active_LB_edges is None:
                raise RuntimeError(
                    "Model set for LB but active_LB_edges not set. Call LB strategy first."
                )

            # Product-aware flow restriction
            if (
                restrict_flows_to_candidates
                and hasattr(self, "lb_high_capex_nodes")
                and self.lb_high_capex_nodes
            ):
                product_edges, product_categories = self._classify_product_flow_edges(
                    self.lb_high_capex_nodes, self.active_LB_edges
                )

                # Log classification for diagnostics
                total_flow_vars = 0
                for pr in self.prod:
                    n_edges = len(product_edges[pr])
                    total_flow_vars += n_edges
                    print(
                        f"  Flow restriction: {pr} -> "
                        f"{product_categories[pr]} ({n_edges:,} edges)"
                    )
                print(
                    f"  Total flow variables: {total_flow_vars:,} "
                    f"(vs {len(self.active_LB_edges) * len(self.prod):,} "
                    f"without restriction)"
                )

                # Store diagnostics for later retrieval
                self._flow_restriction_diagnostics = {
                    "categories": product_categories,
                    "edge_counts": {pr: len(product_edges[pr]) for pr in self.prod},
                    "total_flow_vars": total_flow_vars,
                    "unrestricted_flow_vars": (
                        len(self.active_LB_edges) * len(self.prod)
                    ),
                }

                f = model.addVars(
                    ((i, j, pr) for pr in self.prod for (i, j) in product_edges[pr]),
                    vtype=gp.GRB.CONTINUOUS,
                    lb=0,
                    name="f",
                )
            else:
                f = model.addVars(
                    ((i, j, pr) for (i, j) in self.active_LB_edges for pr in self.prod),
                    vtype=gp.GRB.CONTINUOUS,
                    lb=0,
                    name="f",
                )
        elif (
            UBmodel
            and restrict_ub_flows_to_candidates
            and hasattr(self, "ub_high_capex_pivots")
            and self.ub_high_capex_pivots
        ):
            # Product-aware UB flow restriction (parallel to LB path above).
            # Uses the explicit l2_products / l3_products / l2_products_reverse
            # partition set by the two-level UB strategy.

            # The restriction needs at least one of the three product sets; with
            # all of them empty, no product is restricted, so a warning is printed.
            _l2 = getattr(self, "l2_products", None) or set()
            _l3 = getattr(self, "l3_products", None) or set()
            _l2r = getattr(self, "l2_products_reverse", None) or set()
            if not (_l2 or _l3 or _l2r):
                print(
                    "  WARNING: restrict_ub_flows_to_candidates=True but "
                    "l2_products / l3_products / l2_products_reverse are all "
                    "empty/None. UB flow restriction will be a no-op "
                    "(every product classified as 'unrestricted'). The UB "
                    "strategy probably did not populate the product partition, "
                    "or it was cleared before createModel."
                )

            ub_product_edges, ub_product_categories = (
                self._classify_ub_product_flow_edges(self.ub_high_capex_pivots)
            )

            total_flow_vars = 0
            for pr in self.prod:
                n_edges = len(ub_product_edges[pr])
                total_flow_vars += n_edges
                print(
                    f"  UB flow restriction: {pr} -> "
                    f"{ub_product_categories[pr]} ({n_edges:,} edges)"
                )
            unrestricted_flow_vars = len(self.node) * len(self.node) * len(self.prod)
            print(
                f"  Total UB flow variables: {total_flow_vars:,} "
                f"(vs {unrestricted_flow_vars:,} without restriction)"
            )

            # The product sets can be non-empty and still contain none of the
            # products of this model; then no product is restricted either.
            if all(c == "unrestricted" for c in ub_product_categories.values()):
                print(
                    "  WARNING: every product was classified as 'unrestricted'. "
                    "Check that l2_products / l3_products / l2_products_reverse "
                    "are populated with the actual products in self.prod."
                )

            self._flow_restriction_diagnostics = {
                "categories": ub_product_categories,
                "edge_counts": {pr: len(ub_product_edges[pr]) for pr in self.prod},
                "total_flow_vars": total_flow_vars,
                "unrestricted_flow_vars": unrestricted_flow_vars,
            }

            f = model.addVars(
                (
                    (i, j, pr)
                    for pr in self.prod
                    for (i, j) in ub_product_edges[pr]
                ),
                vtype=gp.GRB.CONTINUOUS,
                lb=0,
                name="f",
            )
        else:
            # Flows between all pairs of nodes. If the UB flow restriction was
            # requested but no candidate pivots are set, a warning is printed.
            if UBmodel and restrict_ub_flows_to_candidates and not (
                hasattr(self, "ub_high_capex_pivots") and self.ub_high_capex_pivots
            ):
                print(
                    "  WARNING: restrict_ub_flows_to_candidates=True but "
                    "ub_high_capex_pivots is not set on the model builder. UB "
                    "flow variables will be created over the full pivot x "
                    "pivot grid (no restriction applied)."
                )
            f = model.addVars(
                (
                    (i, j, pr)
                    for i in self.node
                    for j in self.node
                    for pr in self.prod
                    if i != j
                ),
                vtype=gp.GRB.CONTINUOUS,
                lb=0,
                name="f",
            )

        # Precompute per-(product, tech) bounds for x variables
        # Ref products: x in [-U_t, 0] (consumed, bounded by network-wide throughput)
        # Output products: x in [0, yield * U_t] (produced, bounded by mass balance)
        # Uninvolved products: x = 0
        # Several facilities may share a node, so the top scale is not a bound.
        x_bounds = {}
        for t in self.tech:
            for pr in self.prod:
                if pr in self.ref_prod[t]:
                    x_bounds[pr, t] = (-self.tech_throughput_ub[t], 0)
                elif self.conversionMatrix[t, pr] > 0:
                    x_bounds[pr, t] = (
                        0,
                        self.conversionMatrix[t, pr] * self.tech_output_scale_ub[t],
                    )
                else:
                    x_bounds[pr, t] = (0, 0)

        p = model.addVars(
            self.node,
            self.prod,
            lb=-gp.GRB.INFINITY,
            ub=gp.GRB.INFINITY,
            vtype=gp.GRB.CONTINUOUS,
            name="p",
        )

        x_keys = [
            (i, pr, t)
            for i in self.node
            for pr in self.prod
            for t in self.tech
        ]
        x = model.addVars(
            x_keys,
            lb={k: x_bounds[k[1], k[2]][0] for k in x_keys},
            ub={k: x_bounds[k[1], k[2]][1] for k in x_keys},
            vtype=gp.GRB.CONTINUOUS,
            name="x",
        )

        # Facility count variables (integer) - depend on UB model settings
        # b[i, t, c] = number of facilities of technology t at scale c at node i
        if UBmodel and self.active_UB_nodes is None:
            raise RuntimeError(
                "Model set for UB but active_UB_nodes not set. Apply the aggregation first."
            )

        if UBmodel and self.restrict_high_capex_siting:
            # Two-level UB model and recovery:
            # Non-highCAPEX techs: all active nodes
            # highCAPEX techs: only ub_high_capex_pivots (medoids / recovery candidate pivots)
            b = model.addVars(
                [
                    (i, t, c)
                    for i in self.active_UB_nodes
                    for t in self.tech
                    if t not in self.highCAPEXTech
                    for c in self.tech_scale[t]
                ]
                + [
                    (i, t, c)
                    for i in self.ub_high_capex_pivots
                    for t in self.highCAPEXTech
                    for c in self.tech_scale[t]
                ],
                vtype=gp.GRB.INTEGER,
                name="b",
            )

        elif (
            LBmodel
            and hasattr(self, "lb_high_capex_nodes")
            and self.lb_high_capex_nodes
        ):
            # LB model restricted to the candidate region of a recovered UB:
            # Non-highCAPEX techs: all nodes
            # highCAPEX techs: only lb_high_capex_nodes (LB candidate nodes)
            b = model.addVars(
                [
                    (i, t, c)
                    for i in self.node
                    for t in self.tech
                    if t not in self.highCAPEXTech
                    for c in self.tech_scale[t]
                ]
                + [
                    (i, t, c)
                    for i in self.lb_high_capex_nodes
                    for t in self.highCAPEXTech
                    for c in self.tech_scale[t]
                ],
                vtype=gp.GRB.INTEGER,
                name="b",
            )

        else:
            b = model.addVars(
                (
                    (i, t, c)
                    for i in self.node
                    for t in self.tech
                    for c in self.tech_scale[t]
                ),
                vtype=gp.GRB.INTEGER,
                name="b",
            )

        # Count bounds n_itc <= ceil(U_t / kappa_tc), valid for any optimal solution
        for (i, t, c), var in b.items():
            var.ub = self.count_ub[t, c]

        ##### PSEUDO VARIABLES #####

        transportCost = model.addVar(vtype=gp.GRB.CONTINUOUS, name="Transport_Cost")
        operatingCost = model.addVar(vtype=gp.GRB.CONTINUOUS, name="Operating_Cost")
        capitalCost = model.addVar(vtype=gp.GRB.CONTINUOUS, name="Capital_Cost")
        supplyCost = model.addVar(
            vtype=gp.GRB.CONTINUOUS, lb=-gp.GRB.INFINITY, name="Supply_Cost"
        )
        demandRevenue = model.addVar(vtype=gp.GRB.CONTINUOUS, name="Demand_Revenue")
        profit = model.addVar(
            vtype=gp.GRB.CONTINUOUS, lb=-gp.GRB.INFINITY, name="Profit"
        )

        ##### CONSTRAINTS #####

        for ss in self.source:
            model.addConstr(sup[ss] <= self.sup_cap[ss], name=f"Supply_Capacity_{ss}")

        for dd in self.sink:
            model.addConstr(dem[dd] <= self.dem_cap[dd], name=f"Demand_Capacity_{dd}")

        for combination in product(self.node, self.prod):
            i, pr = combination
            model.addConstr(
                s[i, pr]
                == sum(
                    sup[ss]
                    for ss in self.source
                    if self.sup_node[ss] == i and self.sup_prod[ss] == pr
                ),
                name=f"Supply_Link_{i}_{pr}",
            )
            model.addConstr(
                d[i, pr]
                == sum(
                    dem[dd]
                    for dd in self.sink
                    if self.dem_node[dd] == i and self.dem_prod[dd] == pr
                ),
                name=f"Demand_Link_{i}_{pr}",
            )

        for combination in product(self.node, self.prod):
            i, pr = combination
            model.addConstr(
                f.sum(i, "*", pr) + d[i, pr] == s[i, pr] + p[i, pr] + f.sum("*", i, pr),
                name=f"Balance_{i}_{pr}",
            )

        for combination in product(self.node, self.tech):
            i, t = combination
            for pr in self.ref_prod[t]:
                model.addConstr(
                    x[i, pr, t] <= 0,
                    name=f"Negative_Conversion_{i}_{pr}_{t}",
                )

        for t in self.tech:
            for combination in product(self.node, self.prod):
                i, pr = combination
                if pr not in self.ref_prod[t]:
                    model.addConstr(
                        x[i, pr, t]
                        == self.conversionMatrix[t, pr]
                        * gp.quicksum(
                            x[i, ref_pr, t] / self.conversionMatrix[t, ref_pr]
                            for ref_pr in self.ref_prod[t]
                        ),
                        name=f"Conversion_{i}_{pr}_{t}",
                    )
                if pr in self.ref_prod[t]:
                    model.addConstr(
                        x[i, pr, t]
                        == self.conversionMatrix[t, pr]
                        / self.conversionMatrix[t, pr]
                        * x[i, pr, t],
                        name=f"Conversion_{i}_{pr}_{t}",
                    )

        for combination in product(self.node, self.prod):
            i, pr = combination
            model.addConstr(
                p[i, pr] == gp.quicksum(x[i, pr, t] for t in self.tech),
                name=f"Production_Link_{i}_{pr}",
            )

        for combination in product(self.node, self.tech):
            i, t = combination
            model.addConstr(
                gp.quicksum(-x[i, ref_pr, t] for ref_pr in self.ref_prod[t])
                <= gp.quicksum(
                    b[i, t, c] * self.tech_capacity[t, c]
                    for c in self.tech_scale[t]
                    if (i, t, c) in b
                ),
                name=f"Capacity_{i}_{t}",
            )

        # Calculate costs
        fixed_operating_cost, fixed_capital_cost, annual_fixed_capital_cost = {}, {}, {}
        opex, capex = {}, {}
        for t in self.tech:
            opex[t] = self.technology_data.loc[
                self.technology_data["Technology"] == t, "var opex (eur/t)"
            ].values[0]
            for c in self.tech_scale[t]:
                fixed_operating_cost[t, c] = (
                    self.technology_data.loc[
                        self.technology_data["Technology"] == t, "fixed opex (Meur/y)"
                    ].values[0]
                    * (
                        self.tech_capacity[t, c]
                        / self.technology_data.loc[
                            self.technology_data["Technology"] == t,
                            "ref capacity (t/y)",
                        ].values[0]
                    )
                    ** self.scalingFactor
                    * 1e6
                )
                fixed_capital_cost[t, c] = (
                    self.technology_data.loc[
                        self.technology_data["Technology"] == t, "ref capex (Meur)"
                    ].values[0]
                    * (
                        self.tech_capacity[t, c]
                        / self.technology_data.loc[
                            self.technology_data["Technology"] == t,
                            "ref capacity (t/y)",
                        ].values[0]
                    )
                    ** self.scalingFactor
                    * 1e6
                )
                annual_fixed_capital_cost[t, c] = (
                    fixed_capital_cost[t, c]
                    * self.interestRate
                    / (1 - (1 + self.interestRate) ** (-self.period))
                )
                capex[t, c] = (
                    fixed_operating_cost[t, c] + annual_fixed_capital_cost[t, c]
                )

        ##### OBJECTIVE FUNCTION #####

        # Transport cost - Product-specific distances for two-level UB
        if (
            UBmodel
            and hasattr(self, "distanceMatrix_L2")
            and self.distanceMatrix_L2 is not None
            and hasattr(self, "distanceMatrix_L3")
            and self.distanceMatrix_L3 is not None
            and hasattr(self, "distanceMatrix_L2_reverse")
            and self.distanceMatrix_L2_reverse is not None
        ):
            l2_prods = getattr(self, "l2_products", set()) or set()
            l3_prods = getattr(self, "l3_products", set()) or set()
            l2_rev_prods = getattr(self, "l2_products_reverse", set()) or set()

            def _get_dist(i, j, pr):
                if pr in l2_prods:
                    return self.distanceMatrix_L2[i, j]
                elif pr in l3_prods:
                    return self.distanceMatrix_L3[i, j]
                elif pr in l2_rev_prods:
                    return self.distanceMatrix_L2_reverse[i, j]
                else:
                    return self.distanceMatrix[i, j]

            model.addConstr(
                transportCost
                == gp.quicksum(
                    self.transportMatrix[pr] * _get_dist(i, j, pr)
                    * f[i, j, pr]
                    for (i, j, pr) in f.keys()
                ),
                name="Transport_Cost",
            )
        else:
            # Original: Single distance matrix
            model.addConstr(
                transportCost
                == gp.quicksum(
                    self.transportMatrix[pr] * self.distanceMatrix[i, j]
                    * f[i, j, pr]
                    for (i, j, pr) in f.keys()
                ),
                name="Transport_Cost",
            )
        model.addConstr(
            operatingCost
            == gp.quicksum(
                opex[t] * -x[i, ref_pr, t]
                for t in self.tech
                for ref_pr in self.ref_prod[t]
                for i in self.node
            ),
            name="Operating_Cost",
        )
        model.addConstr(
            capitalCost
            == gp.quicksum(
                capex[t, c] * b[i, t, c]
                for i in self.node
                for t in self.tech
                for c in self.tech_scale[t]
                if (i, t, c) in b
            ),
            name="Capital_Cost",
        )
        model.addConstr(
            supplyCost
            == gp.quicksum(
                sup[ss] * self.sup_price[ss]
                for ss in self.source
                if self.sup_node[ss] in self.node
            ),
            name="Supply_Cost",
        )
        model.addConstr(
            demandRevenue
            == gp.quicksum(
                dem[dd] * self.dem_price[dd]
                for dd in self.sink
                if self.dem_node[dd] in self.node
            ),
            name="Demand_Revenue",
        )
        model.addConstr(
            profit
            == demandRevenue
            - (supplyCost + transportCost + operatingCost + capitalCost),
            name="Profit",
        )

        model.setObjective(profit, gp.GRB.MAXIMIZE)
        model.update()

        self.model = model

    def resetNetwork(self):
        """Reset network to full graph, clearing all LB/UB modifications."""
        # Explicitly dispose of old Gurobi model to free memory immediately
        if hasattr(self, "model") and self.model is not None:
            try:
                self.model.dispose()
            except Exception:
                pass

        self.node = list(self._full_node)
        self.source = list(self._full_source)
        self.sink = list(self._full_sink)
        self.sup_cap = dict(self._original_sup_cap)
        self.dem_cap = dict(self._original_dem_cap)
        self.distanceMatrix = dict(self._original_distanceMatrix)
        self.active_LB_edges = None
        self.active_UB_nodes = None
        self.distanceMatrix_L2 = None
        self.distanceMatrix_L3 = None
        self.distanceMatrix_L2_reverse = None
        self.l2_products = None
        self.l3_products = None
        self.l2_products_reverse = None
        self.model = None
