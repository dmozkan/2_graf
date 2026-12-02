"""graf: two-level graph aggregation matheuristic for reverse supply chain network design.

Modules
  model_builder   the MILP (P) and its aggregated / restricted versions
  aggregation     Level 1 pivot aggregation, single-level and two-level UB, recovery
  framework       two-level iterative framework (UB phase, LB phase, adaptive rates)
  lanes           single-level iterative simulation (parallel UB / LB lanes)
  ciq             validation of the recovery region against the single-level reference
  sampling        seeded pivot and edge samples
  solver          Gurobi settings, solve, solution extraction, warm starts
  results         run folders and file writers
  timing          wall-clock and CPU timing
  affinity        CPU pinning
"""
