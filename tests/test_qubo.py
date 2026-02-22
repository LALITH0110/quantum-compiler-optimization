"""Tests for the QUBO formulation."""

from __future__ import annotations

import numpy as np
import pytest

from qco.benchmarks.blocks import make_simple_block
from qco.models import BasicBlock, DependencyGraph, Instruction
from qco.qubo import build_qubo


def linear_chain(n: int, latency: int = 1) -> DependencyGraph:
    instrs = [Instruction(0, "ADD", dst="r0", srcs=[], latency=latency)]
    for i in range(1, n):
        instrs.append(
            Instruction(i, "ADD", dst=f"r{i}", srcs=[f"r{i-1}"], latency=latency)
        )
    bb = BasicBlock(name="chain", instructions=instrs)
    return DependencyGraph(bb)


class TestQUBO:
    def test_q_matrix_shape(self):
        dag = linear_chain(3)
        qubo = build_qubo(dag, n_cycles=5)
        assert qubo.Q.shape == (qubo.n_vars, qubo.n_vars)
        assert qubo.n_vars == 3 * 5

    def test_q_upper_triangular(self):
        """Q should be upper-triangular (off-diagonal entries only above diagonal)."""
        dag = linear_chain(2)
        qubo = build_qubo(dag, n_cycles=4)
        Q = qubo.Q
        for i in range(Q.shape[0]):
            for j in range(i):
                assert Q[i, j] == 0.0, f"Q[{i},{j}]={Q[i,j]} should be 0 (lower triangle)"

    def test_var_map_inv_map_consistent(self):
        dag = linear_chain(3)
        qubo = build_qubo(dag, n_cycles=5)
        for key, idx in qubo.var_map.items():
            assert qubo.inv_map[idx] == key

    def test_decode_all_zeros_gives_cycle_zero(self):
        dag = linear_chain(3)
        qubo = build_qubo(dag, n_cycles=4)
        bs = "0" * qubo.n_vars
        sched = qubo.decode(bs)
        # All instructions should default to cycle 0
        for instr in qubo.instrs:
            assert sched.assignments[instr] == 0

    def test_decode_valid_bitstring(self):
        """A bitstring that schedules instr[0] at t=0 and instr[1] at t=2."""
        dag = linear_chain(2)
        qubo = build_qubo(dag, n_cycles=4)  # vars: (0,0),(0,1),(0,2),(0,3),(1,0)...
        # Set x[0,0]=1 and x[1,2]=1
        bs = list("0" * qubo.n_vars)
        bs[qubo.var_map[(0, 0)]] = "1"
        bs[qubo.var_map[(1, 2)]] = "1"
        sched = qubo.decode("".join(bs))
        instrs = {instr.id: instr for instr in qubo.instrs}
        assert sched.assignments[instrs[0]] == 0
        assert sched.assignments[instrs[1]] == 2

    def test_energy_is_scalar(self):
        dag = linear_chain(2)
        qubo = build_qubo(dag, n_cycles=3)
        e = qubo.energy("0" * qubo.n_vars)
        assert isinstance(e, float)

    def test_simple_block_qubo_builds(self):
        """Simple block builds without errors."""
        block = make_simple_block()
        dag = DependencyGraph(block)
        qubo = build_qubo(dag)
        assert qubo.n_instrs == 6
        assert qubo.n_vars > 0
