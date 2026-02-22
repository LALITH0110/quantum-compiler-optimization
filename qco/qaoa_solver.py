"""
QAOA (Quantum Approximate Optimization Algorithm) solver for QUBO problems.

Architecture
------------
1. build_qaoa_circuit(qubo, p) — returns a parameterized Qiskit QuantumCircuit
2. QAOASolver.solve(qubo)      — runs COBYLA optimization loop, returns Schedule

QAOA review
-----------
QAOA maps the QUBO energy to the expectation value of a cost Hamiltonian H_C:

    H_C = Σ_{i≤j} Q[i,j] * Z_i ⊗ Z_j    (diagonal in computational basis)

The QAOA ansatz alternates between:
  - Cost layer:    U_C(γ) = exp(-iγ H_C)    — encodes the problem
  - Mixer layer:   U_B(β) = exp(-iβ H_B)    — H_B = Σ_i X_i  (transverse field)

With p layers and 2p free parameters (γ_1…γ_p, β_1…β_p), the circuit is
classically optimized to minimise ⟨H_C⟩.

For small n_vars (≤ ~20) this runs instantly on the Aer statevector simulator.
For larger problems (20–36 vars) we use the qasm_simulator with shot sampling.

References
----------
Farhi, Goldstone, Gutmann (2014) "A Quantum Approximate Optimization Algorithm"
arXiv:1411.4028
"""

from __future__ import annotations

import time
import warnings
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

# Maximum qubit count for statevector simulation (2^MAX_SV_QUBITS states in memory)
MAX_STATEVECTOR_QUBITS = 20

from qco.models import Schedule
from qco.qubo import QUBOProblem

# Qiskit imports — wrapped to give a helpful error if not installed
try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import Sampler as AerSampler
    _QISKIT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _QISKIT_AVAILABLE = False


# ---------------------------------------------------------------------------
# Circuit builder
# ---------------------------------------------------------------------------

def build_qaoa_circuit(qubo: QUBOProblem, p: int = 1) -> "QuantumCircuit":
    """Build a p-layer QAOA circuit for the given QUBO.

    Parameters
    ----------
    qubo : QUBOProblem
    p    : number of QAOA layers (depth)

    Returns
    -------
    QuantumCircuit
        A parameterized circuit with parameters named γ_0…γ_{p-1}, β_0…β_{p-1}.
    """
    if not _QISKIT_AVAILABLE:
        raise ImportError("qiskit and qiskit-aer are required. pip install qiskit qiskit-aer")

    n = qubo.n_vars
    Q = qubo.Q

    gamma = ParameterVector("γ", p)
    beta = ParameterVector("β", p)

    qc = QuantumCircuit(n)

    # --- Initial state: uniform superposition |+⟩^n ---
    qc.h(range(n))

    for layer in range(p):
        # ---- Cost unitary U_C(γ) ----------------------------------------
        # For each diagonal term Q[i,i]: applies phase e^{-i γ Q[i,i] z_i}
        #   implemented as Rz(2 γ Q[i,i]) on qubit i
        for i in range(n):
            coeff = Q[i, i]
            if abs(coeff) > 1e-10:
                qc.rz(2 * gamma[layer] * coeff, i)

        # For each off-diagonal term Q[i,j] (i<j): applies ZZ interaction
        #   implemented as CNOT · Rz(2 γ Q[i,j]) · CNOT
        for i in range(n):
            for j in range(i + 1, n):
                coeff = Q[i, j]
                if abs(coeff) > 1e-10:
                    qc.cx(i, j)
                    qc.rz(2 * gamma[layer] * coeff, j)
                    qc.cx(i, j)

        # ---- Mixer unitary U_B(β) ----------------------------------------
        # H_B = Σ X_i  →  U_B(β) = ⊗_i Rx(2β)
        for i in range(n):
            qc.rx(2 * beta[layer], i)

    qc.measure_all()
    return qc


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

class QAOASolver:
    """Wraps QAOA circuit optimization into a simple solve() interface.

    Parameters
    ----------
    p       : QAOA depth (number of alternating layers)
    shots   : number of circuit samples per evaluation
    maxiter : maximum iterations for the classical optimizer (COBYLA)
    seed    : random seed for reproducibility
    verbose : print optimization progress
    """

    def __init__(
        self,
        p: int = 1,
        shots: int = 1024,
        maxiter: int = 200,
        seed: int = 42,
        verbose: bool = False,
    ):
        if not _QISKIT_AVAILABLE:
            raise ImportError("qiskit and qiskit-aer are required. pip install qiskit qiskit-aer")
        self.p = p
        self.shots = shots
        self.maxiter = maxiter
        self.seed = seed
        self.verbose = verbose
        self._n_evals = 0
        # Use qasm_simulator (shot-based) which works for any qubit count;
        # statevector needs 2^n complex amplitudes and OOMs beyond ~20 qubits.
        self._backend = AerSimulator(method="automatic")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self, qubo: QUBOProblem) -> Tuple[Schedule, dict]:
        """Run QAOA to minimize the QUBO energy and decode the best schedule.

        Parameters
        ----------
        qubo : QUBOProblem

        Returns
        -------
        schedule : Schedule — best schedule found
        info     : dict with keys: best_bitstring, best_energy, n_evals, elapsed_s,
                   optimal_params, all_bitstrings (list of (bitstring, count, energy))
        """
        if qubo.n_vars > MAX_STATEVECTOR_QUBITS:
            warnings.warn(
                f"QUBO has {qubo.n_vars} qubits (> {MAX_STATEVECTOR_QUBITS}). "
                "Using shot-based simulation (method=automatic). "
                "Results are approximate. Consider reducing n_cycles or block size.",
                UserWarning,
                stacklevel=2,
            )

        t0 = time.time()
        self._n_evals = 0
        self._qubo = qubo
        self._circuit = build_qaoa_circuit(qubo, self.p)
        self._best_energy = float("inf")
        self._best_bitstring = "0" * qubo.n_vars
        self._all_counts: dict = {}

        # Initial parameter guess: small random values
        rng = np.random.default_rng(self.seed)
        n_params = 2 * self.p  # p gammas + p betas
        x0 = rng.uniform(0, 2 * np.pi, n_params)

        result = minimize(
            self._objective,
            x0,
            method="COBYLA",
            options={"maxiter": self.maxiter, "rhobeg": 0.5},
        )

        elapsed = time.time() - t0

        # Decode best bitstring found during optimization
        schedule = qubo.decode(self._best_bitstring)

        # Build sorted list of (bitstring, count, energy) for all samples
        all_bs = sorted(
            (
                (bs, cnt, qubo.energy(bs))
                for bs, cnt in self._all_counts.items()
            ),
            key=lambda x: x[2],
        )

        info = {
            "best_bitstring": self._best_bitstring,
            "best_energy": self._best_energy,
            "n_evals": self._n_evals,
            "elapsed_s": elapsed,
            "optimal_params": result.x.tolist(),
            "converged": result.success,
            "all_bitstrings": all_bs[:20],  # top-20
        }

        return schedule, info

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _objective(self, params: np.ndarray) -> float:
        """Evaluate ⟨ψ(γ,β)|H_C|ψ(γ,β)⟩ by sampling the circuit."""
        self._n_evals += 1
        qubo = self._qubo
        circuit = self._circuit

        # Bind parameters
        param_dict = {}
        gamma_params = [p for p in circuit.parameters if "γ" in p.name]
        beta_params = [p for p in circuit.parameters if "β" in p.name]

        # Sort by index
        gamma_params = sorted(gamma_params, key=lambda p: p.name)
        beta_params  = sorted(beta_params,  key=lambda p: p.name)

        bound = circuit.assign_parameters(
            {gp: params[k] for k, gp in enumerate(gamma_params)} |
            {bp: params[self.p + k] for k, bp in enumerate(beta_params)}
        )

        # Run on Aer
        job = self._backend.run(bound, shots=self.shots, seed_simulator=self.seed)
        counts = job.result().get_counts()

        # Accumulate all counts for post-processing
        for bs, cnt in counts.items():
            # Qiskit returns bitstrings in little-endian; reverse to match var_map
            bs_rev = bs[::-1]
            self._all_counts[bs_rev] = self._all_counts.get(bs_rev, 0) + cnt

        # Compute expectation value ⟨H_C⟩
        total_shots = sum(counts.values())
        expectation = 0.0
        for bs, cnt in counts.items():
            bs_rev = bs[::-1]
            energy = qubo.energy(bs_rev)
            expectation += (cnt / total_shots) * energy

            # Track best (lowest energy) bitstring
            if energy < self._best_energy:
                self._best_energy = energy
                self._best_bitstring = bs_rev

        if self.verbose and self._n_evals % 20 == 0:
            print(f"  eval {self._n_evals:4d} | E={expectation:.4f} | best={self._best_energy:.4f}")

        return expectation
