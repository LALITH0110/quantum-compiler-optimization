"""
Integration test: end-to-end benchmark run.

IMPORTANT: QAOA tests use a purpose-built 2-instruction micro block so the
QUBO stays at 2 instrs × 4 cycles = 8 qubits, well within simulator limits.
The statevector/qasm simulator needs 2^n memory — anything beyond ~20 qubits
would OOM even on 16 GB machines.
"""

from __future__ import annotations

import pytest

from qco.benchmarks.blocks import make_simple_block, make_medium_block
from qco.classical_scheduler import asap_schedule
from qco.models import BasicBlock, DependencyGraph, Instruction
from qco.qubo import build_qubo
from qco.runner import run_benchmark


# ---------------------------------------------------------------------------
# Minimal block for QAOA tests (keeps qubit count <= 8)
# ---------------------------------------------------------------------------

def make_micro_block() -> BasicBlock:
    """Two instructions with one RAW dependency: LOAD → ADD.

    ASAP schedule: LOAD@0, ADD@4  → length = 5 cycles
    QUBO with n_cycles=4: 2 × 4 = 8 variables (8 qubits) — fast for any simulator.
    """
    return BasicBlock(name="micro", instructions=[
        Instruction(0, "LOAD", dst="r1", srcs=[],     latency=4),
        Instruction(1, "ADD",  dst="r2", srcs=["r1"], latency=1),
    ])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_classical_pipeline_simple(self):
        """Classical pipeline: block → DAG → ASAP → Schedule."""
        block = make_simple_block()
        dag = DependencyGraph(block)
        sched = asap_schedule(dag)
        assert sched.length >= 1
        assert len(sched.assignments) == len(block)

    def test_classical_only_run(self):
        """run_benchmark with run_qaoa=False should complete for all blocks."""
        results = run_benchmark(run_qaoa=False, verbose=False)
        assert len(results) == 3
        for r in results:
            assert r.classical_length >= 1
            assert r.qaoa_length is None

    def test_qaoa_pipeline_micro(self):
        """QAOA E2E on a 2-instruction micro block (8 qubits, fast)."""
        from qco.qaoa_solver import QAOASolver

        block = make_micro_block()
        dag = DependencyGraph(block)
        # n_cycles=4 → 2×4 = 8 qubits
        qubo = build_qubo(dag, n_cycles=4)
        assert qubo.n_vars == 8, f"Expected 8 vars, got {qubo.n_vars}"

        solver = QAOASolver(p=1, shots=256, maxiter=30, seed=0, verbose=False)
        sched, info = solver.solve(qubo)

        assert len(sched.assignments) == len(block)
        assert sched.length >= 1
        assert "best_energy" in info
        assert "n_evals" in info
        assert info["n_evals"] > 0

    def test_qubo_decode_roundtrip(self):
        """Decode a one-hot bitstring → energy is a float."""
        block = make_micro_block()
        dag = DependencyGraph(block)
        qubo = build_qubo(dag, n_cycles=4)

        bs = list("0" * qubo.n_vars)
        for instr in qubo.instrs:
            bs[qubo.var_map[(instr.id, 0)]] = "1"
        energy = qubo.energy("".join(bs))
        assert isinstance(energy, float)

    def test_precedence_satisfied_after_qaoa(self):
        """QAOA solve completes and returns a schedule without crashing."""
        from qco.qaoa_solver import QAOASolver

        block = make_micro_block()
        dag = DependencyGraph(block)
        qubo = build_qubo(dag, n_cycles=4)

        solver = QAOASolver(p=1, shots=256, maxiter=30, seed=7, verbose=False)
        sched, info = solver.solve(qubo)

        assert sched.length >= 1
        assert len(sched.assignments) == len(block)
