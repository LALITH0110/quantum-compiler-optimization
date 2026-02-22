"""
CLI entry point for the Quantum Compiler Optimization (qco) tool.

Usage
-----
    python -m qco benchmark               # all blocks, classical + QAOA
    python -m qco benchmark --block simple
    python -m qco benchmark --no-qaoa     # classical only (fast)
    python -m qco dag --block medium      # render dependency graph
    python -m qco gantt --block simple [--solver classical|qaoa]
    python -m qco help
"""

from __future__ import annotations

import argparse
import os
import sys

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from qco.benchmarks.blocks import ALL_BLOCKS, get_block
from qco.classical_scheduler import asap_schedule
from qco.models import DependencyGraph
from qco.qubo import build_qubo
from qco.runner import run_benchmark
from qco.visualizer import draw_dag, plot_comparison, plot_gantt

console = Console()


# ---------------------------------------------------------------------------
# Sub-commands
# ---------------------------------------------------------------------------

def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run instruction scheduling benchmark and print results table."""
    block_names = [args.block] if args.block else list(ALL_BLOCKS.keys())
    run_qaoa = not args.no_qaoa

    console.print(Panel.fit(
        "[bold cyan]Quantum Compiler Optimization[/bold cyan]\n"
        "[dim]Instruction Scheduling Benchmark: ASAP vs QAOA[/dim]",
        border_style="bright_blue",
    ))

    with console.status("[bold green]Running benchmarks…[/bold green]", spinner="dots"):
        results = run_benchmark(
            block_names=block_names,
            run_qaoa=run_qaoa,
            qaoa_p=args.p,
            qaoa_shots=args.shots,
            qaoa_maxiter=args.maxiter,
            qaoa_seed=args.seed,
            verbose=args.verbose,
        )

    # --- Results table ---
    table = Table(
        title="[bold]Benchmark Results[/bold]",
        box=box.ROUNDED,
        border_style="bright_blue",
        header_style="bold cyan",
        show_lines=True,
    )
    table.add_column("Block",       justify="left",   style="white",       min_width=10)
    table.add_column("Instrs",      justify="center",  style="dim white",   min_width=7)
    table.add_column("Classical\n(ASAP, cycles)", justify="center", style="bright_blue", min_width=12)
    table.add_column("QAOA\n(cycles)",  justify="center", style="yellow",    min_width=10)
    table.add_column("Crit. Path\n(lower bound)", justify="center", style="green", min_width=12)
    table.add_column("QUBO vars",   justify="center",  style="dim white",   min_width=9)
    table.add_column("QAOA time (s)", justify="center", style="dim white",  min_width=11)

    for r in results:
        row = r.as_row()
        cl_len   = str(row["classical_length"])
        qa_len   = str(row["qaoa_length"]) if row["qaoa_length"] is not None else "[dim]—[/dim]"
        cp       = str(row["critical_path"])
        n_vars   = str(row["n_vars"])
        qa_time  = f"{row['qaoa_elapsed_s']:.1f}" if row["qaoa_elapsed_s"] else "—"

        # Highlight improvement
        if row["qaoa_length"] is not None and row["qaoa_length"] < row["classical_length"]:
            qa_len = f"[bold green]{row['qaoa_length']} ✓[/bold green]"
        elif row["qaoa_length"] is not None and row["qaoa_length"] == row["classical_length"]:
            qa_len = f"[yellow]{row['qaoa_length']} =[/yellow]"
        elif row["qaoa_length"] is not None:
            qa_len = f"[red]{row['qaoa_length']}[/red]"

        table.add_row(
            f"[bold]{row['block_name']}[/bold]",
            str(row["n_instrs"]),
            cl_len, qa_len, cp, n_vars, qa_time,
        )

    console.print(table)

    # --- Comparison chart ---
    out_dir = args.output_dir or "."
    os.makedirs(out_dir, exist_ok=True)
    chart_path = os.path.join(out_dir, "comparison.png")
    row_dicts = [r.as_row() for r in results]
    plot_comparison(row_dicts, save_path=chart_path)
    console.print(f"\n[green]✓[/green] Comparison chart saved → [bold]{chart_path}[/bold]")

    # --- Summary ---
    console.print("\n[bold]Legend:[/bold]")
    console.print("  [bright_blue]Classical (ASAP)[/bright_blue]: same algorithm as LLVM's default instruction scheduler")
    console.print("  [yellow]QAOA[/yellow]: Quantum Approximate Optimization Algorithm (p=" + str(args.p) + ")")
    console.print("  [green]Crit. Path[/green]: theoretical lower bound (longest dependency chain)")
    console.print("\n[dim]QUBO vars = n_instructions × n_time_slots. Each maps to one qubit.[/dim]")


def cmd_dag(args: argparse.Namespace) -> None:
    """Render the dependency graph for a block."""
    block = get_block(args.block)
    dag = DependencyGraph(block)

    out_dir = args.output_dir or "."
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"dag_{args.block}.png")
    draw_dag(dag, save_path=path)
    console.print(f"[green]✓[/green] DAG saved → [bold]{path}[/bold]")
    console.print(f"  {dag.graph.number_of_nodes()} nodes, {dag.graph.number_of_edges()} edges")


def cmd_gantt(args: argparse.Namespace) -> None:
    """Render a Gantt chart for a scheduled block."""
    block = get_block(args.block)
    dag = DependencyGraph(block)

    if args.solver == "qaoa":
        from qco.qubo import build_qubo
        from qco.qaoa_solver import QAOASolver
        qubo = build_qubo(dag)
        solver = QAOASolver(p=1, shots=512, maxiter=100, verbose=True)
        schedule, _ = solver.solve(qubo)
        title = f"QAOA Schedule — {args.block}"
    else:
        schedule = asap_schedule(dag)
        title = f"Classical (ASAP) Schedule — {args.block}"

    out_dir = args.output_dir or "."
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"gantt_{args.block}_{args.solver}.png")
    plot_gantt(schedule, title=title, save_path=path)
    console.print(f"[green]✓[/green] Gantt chart saved → [bold]{path}[/bold]")
    console.print(f"  Schedule length: [bold]{schedule.length}[/bold] cycles")


def cmd_qubo(args: argparse.Namespace) -> None:
    """Print QUBO matrix info for a block."""
    block = get_block(args.block)
    dag = DependencyGraph(block)
    qubo = build_qubo(dag)

    console.print(Panel.fit(
        f"[bold]QUBO for '{args.block}' block[/bold]\n"
        f"  Instructions : {qubo.n_instrs}\n"
        f"  Time slots   : {qubo.n_cycles}\n"
        f"  Variables    : {qubo.n_vars} (= {qubo.n_instrs} × {qubo.n_cycles})\n"
        f"  Q matrix     : {qubo.n_vars}×{qubo.n_vars} ({qubo.n_vars**2:,} entries)\n"
        f"  Non-zero Q   : {int((qubo.Q != 0).sum()):,}\n"
        f"  Penalty A    : {qubo.penalty_A}  (one-hot)\n"
        f"  Penalty B    : {qubo.penalty_B}  (precedence)\n"
        f"  Critical path: {dag.critical_path_length()} cycles",
        title="[cyan]QUBO Summary[/cyan]",
        border_style="bright_blue",
    ))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qco",
        description="Quantum Compiler Optimization — Instruction Scheduling via QAOA",
    )
    sub = parser.add_subparsers(dest="command")

    # --- benchmark ---
    p_bench = sub.add_parser("benchmark", help="Run scheduling benchmarks")
    p_bench.add_argument("--block", choices=list(ALL_BLOCKS.keys()),
                          help="Run only this block (default: all)")
    p_bench.add_argument("--no-qaoa", action="store_true",
                          help="Skip QAOA (classical only)")
    p_bench.add_argument("--p", type=int, default=1, metavar="DEPTH",
                          help="QAOA depth (default: 1)")
    p_bench.add_argument("--shots", type=int, default=1024)
    p_bench.add_argument("--maxiter", type=int, default=200)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("-o", "--output-dir", default=".")
    p_bench.add_argument("-v", "--verbose", action="store_true")

    # --- dag ---
    p_dag = sub.add_parser("dag", help="Render dependency graph")
    p_dag.add_argument("--block", choices=list(ALL_BLOCKS.keys()), default="simple")
    p_dag.add_argument("-o", "--output-dir", default=".")

    # --- gantt ---
    p_gantt = sub.add_parser("gantt", help="Render schedule Gantt chart")
    p_gantt.add_argument("--block", choices=list(ALL_BLOCKS.keys()), default="simple")
    p_gantt.add_argument("--solver", choices=["classical", "qaoa"], default="classical")
    p_gantt.add_argument("-o", "--output-dir", default=".")

    # --- qubo ---
    p_qubo = sub.add_parser("qubo", help="Print QUBO matrix info")
    p_qubo.add_argument("--block", choices=list(ALL_BLOCKS.keys()), default="simple")

    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return

    dispatch = {
        "benchmark": cmd_benchmark,
        "dag":       cmd_dag,
        "gantt":     cmd_gantt,
        "qubo":      cmd_qubo,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
