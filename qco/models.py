"""
Data models for the quantum compiler optimization project.

Instruction  - a single IR instruction
BasicBlock   - an ordered list of instructions (a scheduler's unit of work)
DependencyGraph - a DAG of data hazards between instructions
Schedule     - the result of a scheduler (instruction → cycle assignment)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx


# ---------------------------------------------------------------------------
# Instruction
# ---------------------------------------------------------------------------

@dataclass
class Instruction:
    """A single pseudo-assembly instruction.

    Attributes
    ----------
    id        : unique integer id within the basic block (0-indexed)
    opcode    : mnemonic string, e.g. "ADD", "LOAD", "MUL"
    dst       : destination register name written by this instruction (or None)
    srcs      : list of source register names read by this instruction
    latency   : number of cycles between issue and result available
                (e.g. MUL=3, LOAD=4, ADD=1)
    """

    id: int
    opcode: str
    dst: Optional[str] = None
    srcs: List[str] = field(default_factory=list)
    latency: int = 1

    def __str__(self) -> str:
        dst_part = f"%-4s = " % self.dst if self.dst else "        "
        return f"[{self.id:2d}] {dst_part}{self.opcode} {', '.join(self.srcs)}"

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        return isinstance(other, Instruction) and self.id == other.id


# ---------------------------------------------------------------------------
# BasicBlock
# ---------------------------------------------------------------------------

@dataclass
class BasicBlock:
    """An ordered sequence of instructions with no internal branches."""

    name: str
    instructions: List[Instruction] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.instructions)

    def __repr__(self) -> str:
        return f"BasicBlock({self.name!r}, {len(self)} instructions)"


# ---------------------------------------------------------------------------
# DependencyGraph (DAG)
# ---------------------------------------------------------------------------

class HazardType:
    RAW = "RAW"   # Read-After-Write  (true dependence)
    WAW = "WAW"   # Write-After-Write (output dependence)
    WAR = "WAR"   # Write-After-Read  (anti-dependence)


class DependencyGraph:
    """Directed Acyclic Graph of data hazards between instructions.

    Nodes  : Instruction objects
    Edges  : (producer, consumer, {hazard: HazardType, latency: int})
    """

    def __init__(self, block: BasicBlock):
        self.block = block
        self.graph: nx.DiGraph = nx.DiGraph()
        self._build()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build(self) -> None:
        instrs = self.block.instructions
        g = self.graph

        # Add all nodes first
        for instr in instrs:
            g.add_node(instr)

        # last_writer[reg] = (Instruction that last wrote reg)
        last_writer: Dict[str, Instruction] = {}
        # all_readers[reg] = [Instructions that read reg since last write]
        all_readers: Dict[str, List[Instruction]] = {}

        for instr in instrs:
            # --- RAW: instr reads something a previous instr wrote ---
            for src in instr.srcs:
                if src in last_writer:
                    producer = last_writer[src]
                    lat = producer.latency
                    if not g.has_edge(producer, instr):
                        g.add_edge(producer, instr, hazard=HazardType.RAW, latency=lat)
                    else:
                        # keep highest latency
                        g[producer][instr]["latency"] = max(
                            g[producer][instr]["latency"], lat
                        )

            # --- WAR: instr writes something a previous instr was reading ---
            if instr.dst:
                for reader in all_readers.get(instr.dst, []):
                    if reader is not instr:
                        if not g.has_edge(reader, instr):
                            g.add_edge(reader, instr, hazard=HazardType.WAR, latency=0)

            # --- WAW: instr writes something a previous instr wrote ---
            if instr.dst and instr.dst in last_writer:
                prev_writer = last_writer[instr.dst]
                if prev_writer is not instr:
                    lat = prev_writer.latency
                    if not g.has_edge(prev_writer, instr):
                        g.add_edge(prev_writer, instr, hazard=HazardType.WAW, latency=lat)

            # Update tracking tables
            if instr.dst:
                last_writer[instr.dst] = instr
                all_readers[instr.dst] = []  # reset readers after new write

            for src in instr.srcs:
                all_readers.setdefault(src, []).append(instr)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def nodes(self):
        return list(self.graph.nodes)

    @property
    def edges(self):
        return list(self.graph.edges(data=True))

    def predecessors(self, instr: Instruction) -> List[Instruction]:
        return list(self.graph.predecessors(instr))

    def successors(self, instr: Instruction) -> List[Instruction]:
        return list(self.graph.successors(instr))

    def latency(self, src: Instruction, dst: Instruction) -> int:
        return self.graph[src][dst]["latency"]

    def critical_path_length(self) -> int:
        """Return the length of the critical path (lower bound on schedule length)."""
        # Longest path in the DAG weighted by latency
        try:
            return nx.dag_longest_path_length(self.graph, weight="latency") + 1
        except Exception:
            return len(self.block)

    def __repr__(self) -> str:
        return (
            f"DependencyGraph({self.block.name!r}, "
            f"{self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges)"
        )


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------

@dataclass
class Schedule:
    """Maps each Instruction to the cycle it is issued (0-indexed)."""

    block_name: str
    assignments: Dict[Instruction, int] = field(default_factory=dict)

    @property
    def length(self) -> int:
        """Total number of cycles (max cycle + 1)."""
        if not self.assignments:
            return 0
        return max(self.assignments.values()) + 1

    def cycle_map(self) -> Dict[int, List[Instruction]]:
        """Return dict cycle → [instructions issued in that cycle]."""
        result: Dict[int, List[Instruction]] = {}
        for instr, cycle in self.assignments.items():
            result.setdefault(cycle, []).append(instr)
        return result

    def __repr__(self) -> str:
        return f"Schedule({self.block_name!r}, length={self.length} cycles)"
