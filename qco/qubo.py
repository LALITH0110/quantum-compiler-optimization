"""
QUBO formulation for instruction scheduling.

We encode the problem: "assign each of n instructions to one of T time slots
such that all dependency constraints are satisfied and the schedule length
(= max cycle used) is minimized."

Binary variables
----------------
    x[i, t] = 1  iff instruction i is scheduled in cycle t

    where i ∈ {0, …, n-1}  and  t ∈ {0, …, T-1}

Penalty terms
-------------
A) One-hot (each instruction scheduled in exactly one cycle):
       P_A = λ_A * Σ_i ( 1 - Σ_t x[i,t] )²

B) Precedence / latency (for every DAG edge i→j with latency l):
       t_j  ≥  t_i + l   ⟹   Σ_t t·x[j,t] - Σ_t t·x[i,t] ≥ l
   Penalty: λ_B * max(0,  l - (t_j - t_i) )²  per edge

   In practice we enumerate all (t_i, t_j) pairs where t_j < t_i + l
   and add penalty  x[i,t_i] * x[j,t_j].

C) Objective — minimise total schedule length (= latest cycle used + 1):
       minimize  Σ_{i,t}  t * x[i,t]
   (This is linear; we include it as a small bias on diagonal QUBO entries.)

All terms are combined into a single Q matrix (upper-triangular convention):
    E(x) = x^T Q x

where x is the flattened binary vector of length n*T.

References
----------
Glover, Kochenberger, Du (2018) "A Tutorial on Formulating and Using QUBO Models"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from qco.models import DependencyGraph, Instruction, Schedule


@dataclass
class QUBOProblem:
    """Container for a QUBO instance.

    Attributes
    ----------
    Q         : (n_vars, n_vars) upper-triangular numpy array
    var_map   : dict mapping (instruction_id, cycle) → variable index
    inv_map   : reverse mapping variable index → (instruction_id, cycle)
    n_instrs  : number of instructions
    n_cycles  : number of time slots
    instrs    : ordered list of instructions (index == instruction.id)
    penalty_A : strength of one-hot penalty
    penalty_B : strength of precedence penalty
    """

    Q: np.ndarray
    var_map: Dict[Tuple[int, int], int]
    inv_map: Dict[int, Tuple[int, int]]
    n_instrs: int
    n_cycles: int
    instrs: List[Instruction]
    penalty_A: float
    penalty_B: float

    @property
    def n_vars(self) -> int:
        return self.n_instrs * self.n_cycles

    def decode(self, bitstring: str) -> Schedule:
        """Decode a binary string (MSB first) into a Schedule.

        Chooses the cycle with x=1 for each instruction; if the bitstring
        is infeasible (no 1 for an instruction), picks cycle 0.
        """
        assignments: Dict[Instruction, int] = {}
        idx_to_instr = {instr.id: instr for instr in self.instrs}

        # Parse bit assignments
        for var_idx, bit in enumerate(bitstring):
            if bit == "1":
                i_id, t = self.inv_map[var_idx]
                instr = idx_to_instr[i_id]
                # take the first 1 encountered per instruction
                if instr not in assignments:
                    assignments[instr] = t

        # Fill missing instructions with cycle 0
        for instr in self.instrs:
            if instr not in assignments:
                assignments[instr] = 0

        return Schedule(block_name="qaoa", assignments=assignments)

    def energy(self, bitstring: str) -> float:
        """Compute the QUBO energy E = x^T Q x for a given bitstring."""
        x = np.array([int(b) for b in bitstring], dtype=float)
        return float(x @ self.Q @ x)


def build_qubo(
    dag: DependencyGraph,
    n_cycles: int | None = None,
    penalty_A: float = 10.0,
    penalty_B: float = 10.0,
    obj_weight: float = 1.0,
) -> QUBOProblem:
    """Formulate the instruction-scheduling QUBO.

    Parameters
    ----------
    dag        : DependencyGraph for the basic block
    n_cycles   : number of time slots T to consider.
                 Defaults to 2 * number of instructions (safe upper bound).
    penalty_A  : penalty coefficient for the one-hot constraints.
    penalty_B  : penalty coefficient for the precedence constraints.
    obj_weight : weight for the schedule-length minimisation objective.

    Returns
    -------
    QUBOProblem
    """
    instrs = dag.block.instructions
    n = len(instrs)

    # Upper bound on schedule length: critical path + slack
    cp = dag.critical_path_length()
    if n_cycles is None:
        # Use critical path length + 20% buffer (but at least n)
        n_cycles = max(n, cp + max(2, cp // 5))

    T = n_cycles
    total_vars = n * T

    # Build variable index map: (instr_id, cycle) → flat index
    var_map: Dict[Tuple[int, int], int] = {}
    inv_map: Dict[int, Tuple[int, int]] = {}
    idx = 0
    for i, instr in enumerate(instrs):
        for t in range(T):
            var_map[(instr.id, t)] = idx
            inv_map[idx] = (instr.id, t)
            idx += 1

    Q = np.zeros((total_vars, total_vars), dtype=float)

    # ---------------------------------------------------------------
    # A) One-hot constraint: ( Σ_t x[i,t] - 1 )² = 0  for each i
    #    Expansion: Σ_t x[i,t]² + 2 Σ_{t<t'} x[i,t]·x[i,t'] - 2 Σ_t x[i,t] + 1
    #    Since x² = x for binary: diagonal -= 2λ; off-diag (same i) += 2λ
    # ---------------------------------------------------------------
    for instr in instrs:
        t_indices = [var_map[(instr.id, t)] for t in range(T)]
        # Diagonal: coefficient is (1 - 2) * λ = -λ  (from x_i^2 = x_i)
        for vi in t_indices:
            Q[vi, vi] += penalty_A * (1 - 2)   # = -penalty_A

        # Off-diagonal pairs (upper triangle only): +2λ
        for a in range(len(t_indices)):
            for b in range(a + 1, len(t_indices)):
                va, vb = t_indices[a], t_indices[b]
                Q[va, vb] += penalty_A * 2

    # ---------------------------------------------------------------
    # B) Precedence constraint: for each edge (pred→succ) with latency l,
    #    penalise assignments where t_succ < t_pred + l
    #    Penalty term: λ_B * x[pred, t_pred] * x[succ, t_succ]
    #                  for all (t_pred, t_succ) with t_succ < t_pred + l
    # ---------------------------------------------------------------
    for pred, succ, data in dag.graph.edges(data=True):
        latency = data.get("latency", 1)
        for t_pred in range(T):
            for t_succ in range(T):
                if t_succ < t_pred + latency:
                    vp = var_map[(pred.id, t_pred)]
                    vs = var_map[(succ.id, t_succ)]
                    # Ensure upper-triangular insertion
                    lo, hi = min(vp, vs), max(vp, vs)
                    if lo == hi:
                        Q[lo, lo] += penalty_B
                    else:
                        Q[lo, hi] += penalty_B

    # ---------------------------------------------------------------
    # C) Objective: minimise Σ_{i,t} t * x[i,t]
    #    (diagonal linear term — maps to x^T Q x via Q[v,v] += obj_weight*t)
    # ---------------------------------------------------------------
    for instr in instrs:
        for t in range(T):
            v = var_map[(instr.id, t)]
            Q[v, v] += obj_weight * t

    return QUBOProblem(
        Q=Q,
        var_map=var_map,
        inv_map=inv_map,
        n_instrs=n,
        n_cycles=T,
        instrs=instrs,
        penalty_A=penalty_A,
        penalty_B=penalty_B,
    )
