"""
Classical list scheduler — ASAP (As-Soon-As-Possible).

This is the same strategy used by LLVM's default instruction scheduler.
It performs a topological traversal of the dependency DAG and greedily
assigns each instruction to the earliest cycle where all predecessors
have completed (respecting latency).

Time complexity: O(n + e) where n=instructions, e=edges.
"""

from __future__ import annotations

from typing import Dict, List

import networkx as nx

from qco.models import BasicBlock, DependencyGraph, Instruction, Schedule


def asap_schedule(dag: DependencyGraph) -> Schedule:
    """Schedule instructions using ASAP list scheduling.

    Parameters
    ----------
    dag : DependencyGraph
        The hazard DAG for a basic block.

    Returns
    -------
    Schedule
        A mapping of Instruction → cycle (0-indexed), representing the
        earliest possible issue time for each instruction.
    """
    g = dag.graph
    assignments: Dict[Instruction, int] = {}

    # Process instructions in topological order (sources before sinks)
    try:
        topo_order: List[Instruction] = list(nx.topological_sort(g))
    except nx.NetworkXUnfeasible:
        raise ValueError(
            "Dependency graph contains a cycle — not a valid DAG."
        )

    for instr in topo_order:
        if g.in_degree(instr) == 0:
            # No predecessors → can issue at cycle 0
            assignments[instr] = 0
        else:
            # Must wait until all predecessors complete
            # Predecessor completes at: issue_cycle + latency
            earliest = 0
            for pred in g.predecessors(instr):
                edge_data = g[pred][instr]
                latency = edge_data.get("latency", 1)
                # predecessor occupies cycles [assignments[pred], assignments[pred] + latency)
                # so consumer can start at assignments[pred] + latency
                ready_after = assignments[pred] + latency
                if ready_after > earliest:
                    earliest = ready_after
            assignments[instr] = earliest

    return Schedule(block_name=dag.block.name, assignments=assignments)


def alap_schedule(dag: DependencyGraph) -> Schedule:
    """Schedule instructions using ALAP (As-Late-As-Possible).

    Useful for computing schedule urgency / priority in more advanced
    list schedulers. Not used directly for comparison but provided
    for completeness.
    """
    g = dag.graph
    asap = asap_schedule(dag)
    deadline = asap.length - 1  # last valid cycle

    # Reverse topological order
    try:
        topo_order = list(reversed(list(nx.topological_sort(g))))
    except nx.NetworkXUnfeasible:
        raise ValueError("Dependency graph contains a cycle.")

    assignments: Dict[Instruction, int] = {}

    for instr in topo_order:
        if g.out_degree(instr) == 0:
            assignments[instr] = deadline
        else:
            latest = deadline
            for succ in g.successors(instr):
                edge_data = g[instr][succ]
                latency = edge_data.get("latency", 1)
                # succ must start at assignments[succ]; instr must complete by then
                # instr completes at assignments[instr] + latency
                # so assignments[instr] + latency <= assignments[succ]
                must_before = assignments[succ] - latency
                if must_before < latest:
                    latest = must_before
            assignments[instr] = max(latest, asap.assignments[instr])

    return Schedule(block_name=dag.block.name + "_alap", assignments=assignments)
