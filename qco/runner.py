"""
Runner: orchestrates full benchmark runs (classical + QAOA) over all blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from qco.benchmarks.blocks import ALL_BLOCKS
from qco.classical_scheduler import asap_schedule
from qco.models import BasicBlock, DependencyGraph, Schedule
from qco.qubo import QUBOProblem, build_qubo
from qco.qaoa_solver import QAOASolver


@dataclass
class BlockResult:
    """All results for a single basic block."""
    block_name: str
    n_instrs: int

    # Classical
    classical_schedule: Schedule
    classical_length: int

    # QUBO info
    n_vars: int
    n_cycles: int
    critical_path: int

    # QAOA (populated by run_qaoa=True)
    qaoa_schedule: Optional[Schedule] = None
    qaoa_length: Optional[int] = None
    qaoa_info: Optional[dict] = None

    def as_row(self) -> dict:
        return {
            "block_name":      self.block_name,
            "n_instrs":        self.n_instrs,
            "classical_length": self.classical_length,
            "qaoa_length":     self.qaoa_length,
            "critical_path":   self.critical_path,
            "n_vars":          self.n_vars,
            "n_cycles":        self.n_cycles,
            "qaoa_n_evals":    self.qaoa_info["n_evals"] if self.qaoa_info else None,
            "qaoa_elapsed_s":  round(self.qaoa_info["elapsed_s"], 2) if self.qaoa_info else None,
        }


def run_benchmark(
    block_names: Optional[List[str]] = None,
    run_qaoa: bool = True,
    qaoa_p: int = 1,
    qaoa_shots: int = 1024,
    qaoa_maxiter: int = 200,
    qaoa_seed: int = 42,
    verbose: bool = False,
) -> List[BlockResult]:
    """Run classical and (optionally) QAOA scheduling on benchmark blocks.

    Parameters
    ----------
    block_names : list of block names to benchmark (default: all)
    run_qaoa    : whether to also solve with QAOA
    qaoa_p      : QAOA depth
    qaoa_shots  : shots per QAOA circuit evaluation
    qaoa_maxiter: max COBYLA iterations
    qaoa_seed   : RNG seed for reproducibility
    verbose     : print progress during QAOA optimization

    Returns
    -------
    List of BlockResult objects
    """
    if block_names is None:
        block_names = list(ALL_BLOCKS.keys())

    solver = QAOASolver(p=qaoa_p, shots=qaoa_shots, maxiter=qaoa_maxiter,
                        seed=qaoa_seed, verbose=verbose) if run_qaoa else None

    results: List[BlockResult] = []

    for name in block_names:
        if verbose:
            print(f"\n{'='*60}")
            print(f"  Block: {name}")
            print(f"{'='*60}")

        block = ALL_BLOCKS[name]()
        dag = DependencyGraph(block)
        cp = dag.critical_path_length()

        # --- Classical ---
        classical_sched = asap_schedule(dag)
        cl_len = classical_sched.length

        if verbose:
            print(f"  Classical ASAP: {cl_len} cycles  (critical path: {cp})")

        # --- QUBO formulation ---
        # For QAOA we want a small QUBO: cap T to just above the critical path
        # to keep qubit count manageable.
        t_max = cp + max(2, (cl_len - cp))
        qubo = build_qubo(dag, n_cycles=t_max)

        if verbose:
            print(f"  QUBO: {qubo.n_vars} variables ({block.instructions.__len__()} instrs × {qubo.n_cycles} cycles)")

        result = BlockResult(
            block_name=name,
            n_instrs=len(block),
            classical_schedule=classical_sched,
            classical_length=cl_len,
            n_vars=qubo.n_vars,
            n_cycles=qubo.n_cycles,
            critical_path=cp,
        )

        # --- QAOA ---
        if run_qaoa and solver is not None:
            if verbose:
                print(f"  Running QAOA (p={qaoa_p}, shots={qaoa_shots}, maxiter={qaoa_maxiter})...")
            try:
                qa_sched, qa_info = solver.solve(qubo)
                result.qaoa_schedule = qa_sched
                result.qaoa_length   = qa_sched.length
                result.qaoa_info     = qa_info

                if verbose:
                    print(f"  QAOA: {qa_sched.length} cycles  "
                          f"(energy={qa_info['best_energy']:.3f}, "
                          f"evals={qa_info['n_evals']}, "
                          f"time={qa_info['elapsed_s']:.1f}s)")
            except Exception as exc:
                if verbose:
                    print(f"  QAOA failed: {exc}")
                result.qaoa_length = None
                result.qaoa_info   = {"error": str(exc)}

        results.append(result)

    return results
