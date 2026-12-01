"""
Reader for (combinational) AIGER files, binary ``aig`` or ASCII ``aag``.

Used to turn external benchmark circuits (e.g. the EPFL suite) into black
boxes we can query, and into a Z3 reference for the *final* proof only.  The
reader only parses integers; nothing in a file is ever executed.

Format (Biere, "The AIGER And-Inverter Graph format"): header
``aig M I L O A``; inputs are the literals 2, 4, ..., 2I (implicit in binary
files); then L latch lines and O output lines (ASCII literals); then A AND
gates.  In binary files each gate is two variable-length unsigned deltas:
lhs = 2 * (I + L + i + 1), rhs0 = lhs - d0, rhs1 = rhs0 - d1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


@dataclass
class AigerCircuit:
    n_inputs: int
    outputs: List[int]                    # literals
    ands: List[Tuple[int, int, int]]      # (lhs, rhs0, rhs1), topologically ordered
    name: str = ""

    @property
    def n_outputs(self) -> int:
        return len(self.outputs)

    def simulate(self, X: np.ndarray) -> np.ndarray:
        """Outputs (rows x O, uint8) for the input rows X (rows x I).

        Bit-parallel: 64 rows per uint64 word, so memory is
        (gates x rows / 8) bytes."""
        X = np.asarray(X, dtype=np.uint8)
        rows = X.shape[0]
        words = (rows + 63) // 64
        pad = np.zeros((words * 64 - rows, X.shape[1]), dtype=np.uint8)
        packed = np.packbits(np.vstack([X, pad]).T, axis=1, bitorder="little")  # (I, words*8)
        packed = np.ascontiguousarray(packed).view(np.uint64)  # (I, words)
        nvars = 1 + self.n_inputs + len(self.ands)
        val = np.zeros((nvars, words), dtype=np.uint64)
        val[1:1 + self.n_inputs] = packed
        full = np.uint64(0xFFFFFFFFFFFFFFFF)
        for lhs, a, b in self.ands:
            va = val[a >> 1] ^ full if a & 1 else val[a >> 1]
            vb = val[b >> 1] ^ full if b & 1 else val[b >> 1]
            val[lhs >> 1] = va & vb
        outs = np.stack([(val[o >> 1] ^ full) if o & 1 else val[o >> 1] for o in self.outputs])  # (O, words)
        bits = np.unpackbits(np.ascontiguousarray(outs).view(np.uint8), axis=1, bitorder="little")[:, :rows]
        return bits.T.astype(np.uint8)

    def z3(self, xs: Sequence) -> List:
        import z3

        ex = [z3.BoolVal(False)] + list(xs) + [None] * len(self.ands)

        def lit(l):
            e = ex[l >> 1]
            return z3.Not(e) if l & 1 else e

        for lhs, a, b in self.ands:
            ex[lhs >> 1] = z3.And(lit(a), lit(b))
        return [lit(o) for o in self.outputs]


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    x, shift = 0, 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated AIGER file")
        ch = buf[pos]
        pos += 1
        x |= (ch & 0x7F) << shift
        if not ch & 0x80:
            return x, pos
        shift += 7
        if shift > 63:
            raise ValueError("malformed varint")


def read_aiger(path: str) -> AigerCircuit:
    with open(path, "rb") as fh:
        buf = fh.read()
    nl = buf.index(b"\n")
    head = buf[:nl].split()
    if len(head) < 6 or head[0] not in (b"aig", b"aag"):
        raise ValueError(f"not an AIGER file: {path}")
    M, I, L, O, A = (int(t) for t in head[1:6])
    if L != 0:
        raise ValueError("sequential AIGER (latches) is not supported")
    if min(M, I, O, A) < 0 or M < I + A:
        raise ValueError("inconsistent AIGER header")
    pos = nl + 1
    binary = head[0] == b"aig"

    def line():
        nonlocal pos
        end = buf.index(b"\n", pos)
        s = buf[pos:end]
        pos = end + 1
        return s

    if not binary:
        for _ in range(I):
            line()
    outputs = [int(line().split()[0]) for _ in range(O)]
    ands = []
    if binary:
        for i in range(A):
            lhs = 2 * (I + i + 1)
            d0, pos = _read_varint(buf, pos)
            d1, pos = _read_varint(buf, pos)
            r0 = lhs - d0
            r1 = r0 - d1
            if r0 < 0 or r1 < 0:
                raise ValueError("malformed AND gate")
            ands.append((lhs, r0, r1))
    else:
        for _ in range(A):
            lhs, r0, r1 = (int(t) for t in line().split()[:3])
            ands.append((lhs, r0, r1))
        ands.sort()
    for o in outputs:
        if o >> 1 > M:
            raise ValueError("output literal out of range")
    import os

    return AigerCircuit(I, outputs, ands, name=os.path.splitext(os.path.basename(path))[0])
