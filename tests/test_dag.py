"""Tests for DependencyGraph (DAG builder)."""

from __future__ import annotations

import pytest
import networkx as nx

from qco.models import BasicBlock, DependencyGraph, HazardType, Instruction


def make_block(instrs):
    return BasicBlock(name="test", instructions=instrs)


class TestDependencyGraph:
    def test_empty_block(self):
        bb = make_block([])
        dag = DependencyGraph(bb)
        assert dag.graph.number_of_nodes() == 0
        assert dag.graph.number_of_edges() == 0

    def test_linear_chain_raw(self):
        """r1 = ADD r0 → r2 = MUL r1 → RAW edge 0→1"""
        instrs = [
            Instruction(0, "ADD", dst="r1", srcs=["r0"], latency=1),
            Instruction(1, "MUL", dst="r2", srcs=["r1"], latency=3),
        ]
        dag = DependencyGraph(make_block(instrs))
        assert dag.graph.number_of_edges() == 1
        (pred, succ, data) = list(dag.graph.edges(data=True))[0]
        assert pred.id == 0 and succ.id == 1
        assert data["hazard"] == HazardType.RAW
        assert data["latency"] == 1  # producer (ADD) latency

    def test_independent_instructions_no_edges(self):
        """Two instructions that don't share any registers → no edges."""
        instrs = [
            Instruction(0, "ADD", dst="r1", srcs=["r0"],  latency=1),
            Instruction(1, "MUL", dst="r3", srcs=["r2"],  latency=3),
        ]
        dag = DependencyGraph(make_block(instrs))
        assert dag.graph.number_of_edges() == 0

    def test_waw_hazard(self):
        """Two writes to the same register → WAW edge."""
        instrs = [
            Instruction(0, "ADD", dst="r1", srcs=[], latency=1),
            Instruction(1, "MUL", dst="r1", srcs=[], latency=3),
        ]
        dag = DependencyGraph(make_block(instrs))
        assert dag.graph.has_edge(instrs[0], instrs[1])
        data = dag.graph[instrs[0]][instrs[1]]
        assert data["hazard"] == HazardType.WAW

    def test_war_hazard(self):
        """Read then write to same register → WAR edge."""
        instrs = [
            Instruction(0, "ADD", dst="r2", srcs=["r1"], latency=1),
            Instruction(1, "MOV", dst="r1", srcs=["r0"], latency=1),
        ]
        dag = DependencyGraph(make_block(instrs))
        # i0 reads r1, i1 writes r1 → WAR: i0 must finish before i1
        assert dag.graph.has_edge(instrs[0], instrs[1])
        data = dag.graph[instrs[0]][instrs[1]]
        assert data["hazard"] == HazardType.WAR

    def test_linear_chain_is_path_graph(self):
        """n instructions in a linear RAW chain → path graph with n-1 edges."""
        n = 5
        instrs = [Instruction(0, "ADD", dst="r0", srcs=[], latency=1)]
        for i in range(1, n):
            instrs.append(Instruction(i, "ADD", dst=f"r{i}", srcs=[f"r{i-1}"], latency=1))
        dag = DependencyGraph(make_block(instrs))
        assert dag.graph.number_of_edges() == n - 1

    def test_dag_is_acyclic(self):
        """The dependency graph must always be a DAG."""
        from qco.benchmarks.blocks import make_complex_block
        block = make_complex_block()
        dag = DependencyGraph(block)
        assert nx.is_directed_acyclic_graph(dag.graph)

    def test_critical_path_linear_chain(self):
        """For a linear chain with latencies 1, critical path = n-1 + 1 = n."""
        n = 4
        instrs = [Instruction(0, "ADD", dst="r0", srcs=[], latency=1)]
        for i in range(1, n):
            instrs.append(Instruction(i, "ADD", dst=f"r{i}", srcs=[f"r{i-1}"], latency=1))
        dag = DependencyGraph(make_block(instrs))
        # longest path = 3 edges each latency=1 → longest path length = 3
        # critical_path_length adds 1 → 4
        assert dag.critical_path_length() == n

    def test_latency_propagated(self):
        """Latency on RAW edge equals the PRODUCER's latency."""
        instrs = [
            Instruction(0, "LOAD", dst="r1", srcs=[], latency=4),
            Instruction(1, "ADD",  dst="r2", srcs=["r1"], latency=1),
        ]
        dag = DependencyGraph(make_block(instrs))
        assert dag.graph[instrs[0]][instrs[1]]["latency"] == 4
