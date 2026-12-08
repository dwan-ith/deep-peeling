"""
Reader for ISCAS ``.bench`` netlists (ISCAS-85 combinational benchmarks).

Each netlist is converted to an and-inverter graph (``AigerCircuit``), so the
EPFL machinery is reused unchanged: bit-parallel simulation as a black box,
and a Z3 reference used only for the final proof.  The reader only parses
names and gate types; nothing in a file is ever executed.

Format::

    INPUT(a)
    OUTPUT(z)
    z = NAND(a, b)        # AND NAND OR NOR XOR XNOR NOT BUFF / BUF
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

from neural_circuits.hybrid.aiger import AigerCircuit

_LINE = re.compile(r"^\s*([^\s=]+)\s*=\s*([A-Za-z]+)\s*\(([^)]*)\)\s*$")
_IO = re.compile(r"^\s*(INPUT|OUTPUT)\s*\(\s*([^)\s]+)\s*\)\s*$", re.I)


def read_bench(path: str) -> AigerCircuit:
    inputs: List[str] = []
    outputs: List[str] = []
    gates: Dict[str, Tuple[str, List[str]]] = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            m = _IO.match(line)
            if m:
                (inputs if m.group(1).upper() == "INPUT" else outputs).append(m.group(2))
                continue
            m = _LINE.match(line)
            if not m:
                raise ValueError(f"{path}: cannot parse line: {raw.strip()!r}")
            name, op, args = m.group(1), m.group(2).upper(), [a.strip() for a in m.group(3).split(",") if a.strip()]
            if name in gates or name in inputs:
                raise ValueError(f"{path}: signal {name} defined twice")
            gates[name] = (op, args)

    I = len(inputs)
    lit: Dict[str, int] = {nm: 2 * (i + 1) for i, nm in enumerate(inputs)}
    ands: List[Tuple[int, int, int]] = []

    def new_and(a: int, b: int) -> int:
        lhs = 2 * (I + len(ands) + 1)
        ands.append((lhs, a, b))
        return lhs

    def and_all(ls: List[int]) -> int:
        acc = ls[0]
        for l in ls[1:]:
            acc = new_and(acc, l)
        return acc

    def xor2(a: int, b: int) -> int:  # a ^ b = NOT(AND(NOT(a & ~b), NOT(~a & b)))
        return new_and(new_and(a, b ^ 1) ^ 1, new_and(a ^ 1, b) ^ 1) ^ 1

    visiting = set()

    def build(nm: str) -> int:
        """Literal of a signal; iterative-safe for deep netlists via explicit stack."""
        if nm in lit:
            return lit[nm]
        stack = [nm]
        while stack:
            cur = stack[-1]
            if cur in lit:
                stack.pop()
                continue
            if cur not in gates:
                raise ValueError(f"{path}: undefined signal {cur}")
            op, args = gates[cur]
            missing = [a for a in args if a not in lit]
            if missing:
                if cur in visiting:
                    raise ValueError(f"{path}: combinational loop at {cur}")
                visiting.add(cur)
                stack += missing
                continue
            visiting.discard(cur)
            ls = [lit[a] for a in args]
            if op in ("BUFF", "BUF"):
                out = ls[0]
            elif op == "NOT":
                out = ls[0] ^ 1
            elif op in ("AND", "NAND"):
                out = and_all(ls) ^ (op == "NAND")
            elif op in ("OR", "NOR"):
                out = and_all([l ^ 1 for l in ls]) ^ 1 ^ (op == "NOR")
            elif op in ("XOR", "XNOR"):
                out = ls[0]
                for l in ls[1:]:
                    out = xor2(out, l)
                out ^= (op == "XNOR")
            else:
                raise ValueError(f"{path}: unknown gate type {op}")
            lit[cur] = out
            stack.pop()
        return lit[nm]

    outs = [build(o) for o in outputs]
    c = AigerCircuit(I, outs, ands, name=os.path.splitext(os.path.basename(path))[0])
    c.input_names, c.output_names = inputs, outputs
    return c
