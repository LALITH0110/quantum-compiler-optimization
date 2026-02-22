"""
Pre-built basic blocks for benchmarking.

Each block represents a realistic compiler IR scenario:

  simple_block  — 6 instructions, linear RAW chain (like: a=b+c; d=a*e; ...)
  medium_block  — 12 instructions, mixed RAW + WAW hazards (loop body)
  complex_block — 20 instructions, dense dependency graph (matrix-multiply inner)
"""

from __future__ import annotations

from qco.models import BasicBlock, Instruction


def make_simple_block() -> BasicBlock:
    """
    6-instruction linear chain resembling:

        r1 = LOAD  mem[0]         # latency 4
        r2 = LOAD  mem[1]         # latency 4
        r3 = ADD   r1, r2         # latency 1
        r4 = MUL   r3, r3         # latency 3
        r5 = ADD   r4, r1         # latency 1
        r6 = STORE r5, mem[2]     # latency 1
    """
    instrs = [
        Instruction(0, "LOAD",  dst="r1", srcs=[],        latency=4),
        Instruction(1, "LOAD",  dst="r2", srcs=[],        latency=4),
        Instruction(2, "ADD",   dst="r3", srcs=["r1","r2"],latency=1),
        Instruction(3, "MUL",   dst="r4", srcs=["r3","r3"],latency=3),
        Instruction(4, "ADD",   dst="r5", srcs=["r4","r1"],latency=1),
        Instruction(5, "STORE", dst=None, srcs=["r5"],    latency=1),
    ]
    return BasicBlock(name="simple", instructions=instrs)


def make_medium_block() -> BasicBlock:
    """
    12-instruction dot-product loop body with mixed hazards:

        r0  = LOAD  A[i]           # latency 4
        r1  = LOAD  B[i]           # latency 4
        r2  = MUL   r0, r1         # latency 3  (RAW on r0,r1)
        r3  = ADD   acc, r2        # latency 1  (RAW on r2)
        acc = MOV   r3             # (WAW on acc; WAR from r3 read)
        r4  = LOAD  A[i+1]         # latency 4
        r5  = LOAD  B[i+1]         # latency 4
        r6  = MUL   r4, r5         # latency 3
        r7  = ADD   acc, r6        # latency 1
        acc = MOV   r7
        r8  = CMP   i, n           # latency 1
        r9  = BR    loop_top        # latency 1
    """
    instrs = [
        Instruction(0,  "LOAD", dst="r0",  srcs=[],          latency=4),
        Instruction(1,  "LOAD", dst="r1",  srcs=[],          latency=4),
        Instruction(2,  "MUL",  dst="r2",  srcs=["r0","r1"], latency=3),
        Instruction(3,  "ADD",  dst="r3",  srcs=["acc","r2"],latency=1),
        Instruction(4,  "MOV",  dst="acc", srcs=["r3"],      latency=1),
        Instruction(5,  "LOAD", dst="r4",  srcs=[],          latency=4),
        Instruction(6,  "LOAD", dst="r5",  srcs=[],          latency=4),
        Instruction(7,  "MUL",  dst="r6",  srcs=["r4","r5"], latency=3),
        Instruction(8,  "ADD",  dst="r7",  srcs=["acc","r6"],latency=1),
        Instruction(9,  "MOV",  dst="acc", srcs=["r7"],      latency=1),
        Instruction(10, "CMP",  dst="r8",  srcs=["i","n"],   latency=1),
        Instruction(11, "BR",   dst=None,  srcs=["r8"],      latency=1),
    ]
    return BasicBlock(name="medium", instructions=instrs)


def make_complex_block() -> BasicBlock:
    """
    20-instruction matrix-multiply inner-loop body.
    Dense dependency graph with multiple independent multiply chains that
    can be overlap-scheduled, creating room for QAOA to outperform ASAP.

        C[0] += A[0]*B[0] + A[1]*B[4] + A[2]*B[8] + A[3]*B[12]
    """
    instrs = [
        # Load A row
        Instruction(0,  "LOAD", dst="a0",  srcs=[],          latency=4),
        Instruction(1,  "LOAD", dst="a1",  srcs=[],          latency=4),
        Instruction(2,  "LOAD", dst="a2",  srcs=[],          latency=4),
        Instruction(3,  "LOAD", dst="a3",  srcs=[],          latency=4),
        # Load B column
        Instruction(4,  "LOAD", dst="b0",  srcs=[],          latency=4),
        Instruction(5,  "LOAD", dst="b4",  srcs=[],          latency=4),
        Instruction(6,  "LOAD", dst="b8",  srcs=[],          latency=4),
        Instruction(7,  "LOAD", dst="b12", srcs=[],          latency=4),
        # Multiply pairs
        Instruction(8,  "MUL",  dst="p0",  srcs=["a0","b0"], latency=3),
        Instruction(9,  "MUL",  dst="p1",  srcs=["a1","b4"], latency=3),
        Instruction(10, "MUL",  dst="p2",  srcs=["a2","b8"], latency=3),
        Instruction(11, "MUL",  dst="p3",  srcs=["a3","b12"],latency=3),
        # Reduction tree
        Instruction(12, "ADD",  dst="s0",  srcs=["p0","p1"], latency=1),
        Instruction(13, "ADD",  dst="s1",  srcs=["p2","p3"], latency=1),
        Instruction(14, "ADD",  dst="s2",  srcs=["s0","s1"], latency=1),
        # Load existing C[0], accumulate, store
        Instruction(15, "LOAD", dst="c0",  srcs=[],          latency=4),
        Instruction(16, "ADD",  dst="c1",  srcs=["c0","s2"], latency=1),
        Instruction(17, "STORE",dst=None,  srcs=["c1"],      latency=1),
        # Increment loop counter
        Instruction(18, "ADD",  dst="i",   srcs=["i","one"], latency=1),
        Instruction(19, "BR",   dst=None,  srcs=["i"],       latency=1),
    ]
    return BasicBlock(name="complex", instructions=instrs)


# Registry for easy lookup by name
ALL_BLOCKS = {
    "simple":  make_simple_block,
    "medium":  make_medium_block,
    "complex": make_complex_block,
}


def get_block(name: str) -> BasicBlock:
    if name not in ALL_BLOCKS:
        raise ValueError(f"Unknown block {name!r}. Choose from: {list(ALL_BLOCKS)}")
    return ALL_BLOCKS[name]()
