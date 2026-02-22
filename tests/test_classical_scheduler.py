"""Tests for the classical ASAP/ALAP scheduler."""

from __future__ import annotations

import pytest

from qco.classical_scheduler import asap_schedule, alap_schedule
from qco.models import BasicBlock, DependencyGraph, Instruction


def make_block(instrs):
    return BasicBlock(name="test", instructions=instrs)


class TestASAP:
    def test_single_instruction(self):
        instrs = [Instruction(0, "ADD", dst="r1", srcs=[], latency=1)]
        dag = DependencyGraph(make_block(instrs))
        sched = asap_schedule(dag)
        assert sched.assignments[instrs[0]] == 0
        assert sched.length == 1

    def test_independent_instructions_all_at_zero(self):
        """Independent instructions can all be issued at cycle 0."""
        instrs = [
            Instruction(0, "ADD", dst="r1", srcs=[], latency=1),
            Instruction(1, "MUL", dst="r2", srcs=[], latency=3),
            Instruction(2, "ADD", dst="r3", srcs=[], latency=1),
        ]
        dag = DependencyGraph(make_block(instrs))
        sched = asap_schedule(dag)
        for instr in instrs:
            assert sched.assignments[instr] == 0

    def test_linear_chain_respects_latency(self):
        """
        i0 ADD → latency 1 → i1 MUL → latency 3 → i2 ADD
        ASAP: i0@0, i1@1, i2@4
        """
        i0 = Instruction(0, "ADD",  dst="r1", srcs=[],      latency=1)
        i1 = Instruction(1, "MUL",  dst="r2", srcs=["r1"],  latency=3)
        i2 = Instruction(2, "ADD",  dst="r3", srcs=["r2"],  latency=1)
        dag = DependencyGraph(make_block([i0, i1, i2]))
        sched = asap_schedule(dag)
        assert sched.assignments[i0] == 0
        assert sched.assignments[i1] == 1   # i0 finishes at 0+1=1
        assert sched.assignments[i2] == 4   # i1 finishes at 1+3=4

    def test_load_use_latency(self):
        """LOAD latency=4 → consumer can't issue until cycle 4."""
        load = Instruction(0, "LOAD", dst="r1", srcs=[], latency=4)
        add  = Instruction(1, "ADD",  dst="r2", srcs=["r1"], latency=1)
        dag = DependencyGraph(make_block([load, add]))
        sched = asap_schedule(dag)
        assert sched.assignments[load] == 0
        assert sched.assignments[add]  == 4

    def test_critical_path_lower_bound(self):
        """Schedule length ≥ critical path length."""
        from qco.benchmarks.blocks import make_complex_block
        block = make_complex_block()
        dag = DependencyGraph(block)
        sched = asap_schedule(dag)
        assert sched.length >= dag.critical_path_length()

    def test_schedule_all_instructions_assigned(self):
        """Every instruction in the block must appear in the schedule."""
        from qco.benchmarks.blocks import make_medium_block
        block = make_medium_block()
        dag = DependencyGraph(block)
        sched = asap_schedule(dag)
        assert len(sched.assignments) == len(block)

    def test_precedence_satisfied(self):
        """For every DAG edge (pred→succ, latency l): sched[succ] ≥ sched[pred] + l."""
        from qco.benchmarks.blocks import make_medium_block
        block = make_medium_block()
        dag = DependencyGraph(block)
        sched = asap_schedule(dag)
        for pred, succ, data in dag.graph.edges(data=True):
            latency = data.get("latency", 1)
            assert sched.assignments[succ] >= sched.assignments[pred] + latency, (
                f"Constraint violated: {pred} → {succ} (latency {latency})"
            )
