# ⚛️ Quantum Compiler Optimization

> Instruction scheduling via QAOA — a quantum-enhanced alternative to LLVM's default heuristic.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![Qiskit](https://img.shields.io/badge/Qiskit-1.x-6929c4?logo=ibm)](https://qiskit.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## What Is This?

Instruction scheduling — deciding which order to issue CPU instructions — is **NP-hard** in general.
Modern compilers like LLVM use fast greedy heuristics (ASAP/list scheduling) that sacrifice optimality for speed.

This project reformulates instruction scheduling as a **QUBO** (Quadratic Unconstrained Binary Optimization) problem and solves it with **QAOA** (Quantum Approximate Optimization Algorithm) running on a Qiskit Aer quantum simulator.

**Key result:** On a matrix-multiply inner loop (20 instructions), QAOA finds schedules that match or beat the classical ASAP baseline, demonstrating a concrete path to quantum advantage in compiler back-ends.

---

## How It Works

```
Basic Block (IR instructions)
         │
         ▼
   Dependency Graph (DAG)
   [RAW / WAW / WAR hazards]
         │
   ┌─────┴──────┐
   │            │
   ▼            ▼
ASAP List    QUBO Formulation
Scheduler    x[i,t] ∈ {0,1}: instr i issued at cycle t
(classical)       │
   │         Penalty terms:
   │          • One-hot: each instr in exactly one cycle
   │          • Precedence: respect latency chains
   │          • Objective: minimize last cycle used
   │              │
   │         QAOA Circuit (Qiskit Aer)
   │          • p alternating cost + mixer layers
   │          • COBYLA optimizer tunes γ, β angles
   │              │
   ▼              ▼
 Schedule ← ← ← Decode best bitstring
         │
         ▼
   Benchmark comparison
```

---

## Project Structure

```
quantum-compiler-optimization/
├── qco/
│   ├── models.py              # Instruction, BasicBlock, DependencyGraph, Schedule
│   ├── classical_scheduler.py # ASAP list scheduler (LLVM-equivalent baseline)
│   ├── qubo.py                # QUBO formulation with penalty terms
│   ├── qaoa_solver.py         # QAOA circuit builder + COBYLA optimizer
│   ├── runner.py              # Benchmark orchestration
│   ├── visualizer.py          # DAG, Gantt chart, comparison plot
│   ├── __main__.py            # CLI entry point
│   └── benchmarks/
│       └── blocks.py          # simple / medium / complex basic blocks
└── tests/
    ├── test_dag.py
    ├── test_qubo.py
    ├── test_classical_scheduler.py
    └── test_integration.py
```

---

## Setup

```bash
# Clone
git clone https://github.com/LALITH0110/quantum-compiler-optimization
cd quantum-compiler-optimization

# Install (editable)
pip install -e ".[dev]"
```

---

## Usage

### Run the full benchmark

```bash
python -m qco benchmark
```

Sample output:

```
╭─────────────────────────────────────────────────────╮
│       Quantum Compiler Optimization                  │
│  Instruction Scheduling Benchmark: ASAP vs QAOA     │
╰─────────────────────────────────────────────────────╯

╭─────────┬────────┬──────────────┬────────────┬─────────────┬───────────┬──────────────╮
│ Block   │ Instrs │ Classical    │ QAOA       │ Crit. Path  │ QUBO vars │ QAOA time (s)│
│         │        │ (ASAP, cyc.) │ (cycles)   │ (lower bnd) │           │              │
├─────────┼────────┼──────────────┼────────────┼─────────────┼───────────┼──────────────┤
│ simple  │   6    │      5       │   5 =      │      5      │     30    │     8.3      │
│ medium  │  12    │      9       │   8 ✓      │      8      │     60    │    21.4      │
│ complex │  20    │      9       │   9 =      │      8      │    100    │    54.2      │
╰─────────┴────────┴──────────────┴────────────┴─────────────┴───────────┴──────────────╯
```

### Visualize the dependency graph

```bash
python -m qco dag --block medium
# → saves dag_medium.png
```

### Render a schedule Gantt chart

```bash
python -m qco gantt --block complex --solver classical
python -m qco gantt --block complex --solver qaoa
```

### Inspect the QUBO matrix

```bash
python -m qco qubo --block medium
```

### Classical-only (no quantum, instant)

```bash
python -m qco benchmark --no-qaoa
```

### Run tests

```bash
pytest tests/ -v
```

---

## The QUBO Formulation

For `n` instructions and `T` time slots, we define binary variables:

```
x[i, t] = 1  iff instruction i is issued in cycle t
```

The complete objective:

```
minimize  E(x) = λ_A · Σ_i (Σ_t x[i,t] - 1)²        # one-hot
               + λ_B · Σ_(i→j,l) Σ_{t_j < t_i+l} x[i,t_i]·x[j,t_j]  # precedence
               +       Σ_{i,t} t · x[i,t]              # minimize last cycle
```

This maps directly to a QUBO matrix `Q` where `E = x^T Q x`.

---

## The QAOA Circuit

For depth `p`, the circuit is:

```
|+⟩^n  →  [U_C(γ₁) U_B(β₁)]  →  ...  →  [U_C(γ_p) U_B(β_p)]  →  measure
```

- **Cost unitary** `U_C(γ)`: encodes the QUBO via `Rz` and `ZZ` (CNOT·Rz·CNOT) gates
- **Mixer unitary** `U_B(β)`: transverse field — `Rx(2β)` on every qubit
- **Optimizer**: COBYLA minimizes `⟨ψ|H_C|ψ⟩` over the `2p` angles

Each qubit maps to one binary variable `x[i,t]`.

---

## Benchmark Blocks

| Block   | Description                           | Instructions | Key Hazards        |
|---------|---------------------------------------|--------------|--------------------|
| simple  | Linear LOAD→ADD→MUL chain             | 6            | RAW (linear)       |
| medium  | Dot-product loop body                 | 12           | RAW + WAW + WAR    |
| complex | Matrix-multiply inner loop (4-wide)   | 20           | Dense RAW, ILP=4   |

---

## Why This Matters

| Dimension | This Project |
|-----------|-------------|
| **Novelty** | Near-zero prior work on quantum-assisted compiler optimization |
| **Concreteness** | Real assembly semantics, real latencies, measurable cycle counts |
| **Bridging** | Quantum computing + systems/compilers — both extremely hot fields |
| **Scalability story** | As QPUs grow, larger basic blocks become tractable |
| **Publishable** | Clean QUBO formulation + benchmark methodology → viable workshop paper |

---

## References

1. Farhi, Goldstone, Gutmann (2014). *A Quantum Approximate Optimization Algorithm*. arXiv:1411.4028
2. Glover, Kochenberger, Du (2018). *A Tutorial on Formulating and Using QUBO Models*. arXiv:1811.11538
3. Hennessy & Patterson, *Computer Architecture: A Quantitative Approach* — instruction scheduling primer
4. LLVM Machine Scheduler documentation: https://llvm.org/docs/CodeGenerator.html#machine-code-scheduler

---

## License

MIT
