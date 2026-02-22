"""
Visualization utilities: dependency graph rendering and benchmark comparison plots.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

from qco.models import DependencyGraph, Schedule
from qco.benchmarks.blocks import ALL_BLOCKS


# ---------------------------------------------------------------------------
# Color maps
# ---------------------------------------------------------------------------

_OPCODE_COLORS = {
    "LOAD":  "#4a9eff",
    "STORE": "#ff7043",
    "ADD":   "#66bb6a",
    "MUL":   "#ffa726",
    "MOV":   "#ab47bc",
    "CMP":   "#ec407a",
    "BR":    "#26c6da",
}
_DEFAULT_COLOR = "#90a4ae"


def _node_color(instr) -> str:
    return _OPCODE_COLORS.get(instr.opcode, _DEFAULT_COLOR)


# ---------------------------------------------------------------------------
# DAG drawing
# ---------------------------------------------------------------------------

def draw_dag(dag: DependencyGraph, save_path: str = "dag.png") -> str:
    """Render the dependency graph as a PNG.

    Nodes are colored by opcode type; edges are labeled with latency and
    hazard type. Uses hierarchical (Sugiyama) layout via longest-path layering.

    Returns the path to the saved PNG.
    """
    g = dag.graph
    instrs = dag.block.instructions

    fig, ax = plt.subplots(figsize=(max(10, len(instrs) * 0.8), 7))
    ax.set_title(f"Dependency Graph — {dag.block.name} block", fontsize=14, fontweight="bold")
    ax.axis("off")

    # Layout: use graphviz dot layout if available, else spring
    try:
        import pygraphviz  # noqa: F401
        pos = nx.nx_agraph.graphviz_layout(g, prog="dot")
    except Exception:
        # Fallback: layer nodes by topological depth
        pos = _layered_layout(g, instrs)

    node_colors = [_node_color(n) for n in g.nodes()]
    labels = {n: f"{n.id}\n{n.opcode}" for n in g.nodes()}

    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=node_colors,
                           node_size=1400, alpha=0.92)
    nx.draw_networkx_labels(g, pos, labels=labels, ax=ax,
                            font_size=8, font_weight="bold")

    edge_labels = {
        (u, v): f"{d.get('hazard','')}\nL={d.get('latency',1)}"
        for u, v, d in g.edges(data=True)
    }
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#555555",
                           arrows=True, arrowsize=18,
                           connectionstyle="arc3,rad=0.1",
                           width=1.5)
    nx.draw_networkx_edge_labels(g, pos, edge_labels=edge_labels, ax=ax,
                                 font_size=7, label_pos=0.35)

    # Legend
    legend_patches = [
        mpatches.Patch(color=color, label=opcode)
        for opcode, color in _OPCODE_COLORS.items()
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=8, title="Opcode")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def _layered_layout(g: nx.DiGraph, instrs) -> Dict:
    """Assign (x, y) positions using Coffman–Graham layer assignment."""
    try:
        for_longest = nx.dag_longest_path(g)
    except Exception:
        for_longest = []

    # Assign each node to a layer = its ASAP cycle depth
    layer: Dict = {}
    for node in nx.topological_sort(g):
        preds = list(g.predecessors(node))
        if not preds:
            layer[node] = 0
        else:
            layer[node] = max(
                layer[p] + g[p][node].get("latency", 1) for p in preds
            )

    # Group by layer
    from collections import defaultdict
    groups = defaultdict(list)
    for node, l in layer.items():
        groups[l].append(node)

    pos = {}
    max_layer = max(groups.keys()) if groups else 0
    for l, nodes in groups.items():
        x = l * 2.0
        for k, node in enumerate(nodes):
            y = -(k - (len(nodes) - 1) / 2.0) * 1.5
            pos[node] = (x, y)

    return pos


# ---------------------------------------------------------------------------
# Comparison bar chart
# ---------------------------------------------------------------------------

def plot_comparison(results: List[dict], save_path: str = "comparison.png") -> str:
    """Bar chart: classical vs QAOA schedule lengths per benchmark block.

    Parameters
    ----------
    results : list of dicts with keys:
                block_name, classical_length, qaoa_length, critical_path
    save_path : output PNG path

    Returns the path to the saved PNG.
    """
    block_names  = [r["block_name"]       for r in results]
    classical    = [r["classical_length"] for r in results]
    qaoa         = [r.get("qaoa_length", None) for r in results]
    crit_paths   = [r["critical_path"]    for r in results]

    x = range(len(block_names))
    width = 0.28

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#16213e")

    bars_class = ax.bar(
        [xi - width for xi in x], classical, width,
        label="Classical (ASAP)", color="#4a9eff", alpha=0.9, zorder=3
    )

    if any(v is not None for v in qaoa):
        qa_vals = [v if v is not None else 0 for v in qaoa]
        bars_qaoa = ax.bar(
            [xi for xi in x], qa_vals, width,
            label="QAOA", color="#ffa726", alpha=0.9, zorder=3
        )

    bars_crit = ax.bar(
        [xi + width for xi in x], crit_paths, width,
        label="Critical Path (lower bound)", color="#66bb6a", alpha=0.9, zorder=3
    )

    # Annotate values
    for bar in bars_class:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f"{int(bar.get_height())}", ha="center", va="bottom",
                fontsize=9, color="white", fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels(
        [f"{n}\n({r['n_instrs']} instrs)" for n, r in zip(block_names, results)],
        color="white", fontsize=10
    )
    ax.set_ylabel("Schedule Length (cycles)", color="white", fontsize=11)
    ax.set_title(
        "Instruction Scheduling: Classical vs Quantum (QAOA)",
        color="white", fontsize=13, fontweight="bold", pad=12
    )
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333366")
    ax.yaxis.grid(True, color="#333366", linestyle="--", alpha=0.5, zorder=0)
    ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    return save_path


# ---------------------------------------------------------------------------
# Schedule Gantt chart
# ---------------------------------------------------------------------------

def plot_gantt(schedule: Schedule, title: str = "", save_path: str = "gantt.png") -> str:
    """Render a Gantt chart of the schedule (instruction × cycle)."""
    cycle_map = schedule.cycle_map()
    max_cycle = schedule.length

    fig, ax = plt.subplots(figsize=(max(8, max_cycle * 0.8), max(4, len(schedule.assignments) * 0.4 + 1)))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#16213e")

    y_labels = []
    for y_idx, (instr, cycle) in enumerate(
        sorted(schedule.assignments.items(), key=lambda x: x[0].id)
    ):
        latency = instr.latency
        color = _node_color(instr)
        ax.barh(y_idx, latency, left=cycle, color=color, alpha=0.85,
                edgecolor="white", linewidth=0.5, height=0.6)
        ax.text(cycle + latency / 2, y_idx, f"{instr.opcode}",
                ha="center", va="center", fontsize=7, color="white", fontweight="bold")
        y_labels.append(f"[{instr.id}] {instr.dst or '_'}")

    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, color="white", fontsize=8)
    ax.set_xlabel("Cycle", color="white", fontsize=10)
    ax.set_title(title or f"Schedule Gantt — {schedule.block_name}",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333366")
    ax.xaxis.grid(True, color="#333366", linestyle="--", alpha=0.5)
    ax.set_xlim(0, max_cycle + 1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    return save_path
