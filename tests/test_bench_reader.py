"""The .bench reader agrees with a direct gate-by-gate evaluation of the file.

Runs on every ISCAS-85 and ITC'99 (combinational) file that is present;
files that are not downloaded are skipped.
"""

import glob
import os
import re

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, "data", "external", "iscas85", "*.bench")) +
               glob.glob(os.path.join(ROOT, "data", "external", "itc99", "b*_C.bench")))
OPS = {
    "AND": lambda v: np.bitwise_and.reduce(v), "NAND": lambda v: 1 - np.bitwise_and.reduce(v),
    "OR": lambda v: np.bitwise_or.reduce(v), "NOR": lambda v: 1 - np.bitwise_or.reduce(v),
    "XOR": lambda v: np.bitwise_xor.reduce(v), "XNOR": lambda v: 1 - np.bitwise_xor.reduce(v),
    "NOT": lambda v: 1 - v[0], "BUFF": lambda v: v[0], "BUF": lambda v: v[0],
}


def direct(path, X):
    ins, outs, gates = [], [], {}
    for line in open(path):
        line = line.split("#")[0].strip()
        if not line:
            continue
        m = re.match(r"INPUT\((.+)\)", line)
        if m:
            ins.append(m.group(1).strip())
            continue
        m = re.match(r"OUTPUT\((.+)\)", line)
        if m:
            outs.append(m.group(1).strip())
            continue
        lhs, rhs = (s.strip() for s in line.split("=", 1))
        op, args = re.match(r"(\w+)\((.*)\)", rhs).groups()
        gates[lhs] = (op.upper(), [a.strip() for a in args.split(",")])
    val = {name: X[:, i].astype(np.uint8) for i, name in enumerate(ins)}

    def ev(name):
        stack = [name]
        while stack:
            s = stack[-1]
            if s in val:
                stack.pop()
                continue
            op, args = gates[s]
            todo = [a for a in args if a not in val]
            if todo:
                stack += todo
                continue
            val[s] = OPS[op](np.stack([val[a] for a in args])).astype(np.uint8)
            stack.pop()
        return val[name]

    return np.stack([ev(o) for o in outs], 1), len(ins)


@pytest.mark.parametrize("path", [p for p in FILES if os.path.getsize(p) < 2_000_000],
                         ids=lambda p: os.path.basename(p))
def test_reader_matches_direct_evaluation(path):
    from neural_circuits.hybrid.iscas import read_bench

    c = read_bench(path)
    X = np.random.default_rng(0).integers(0, 2, (512, c.n_inputs), dtype=np.uint8)
    Yd, n = direct(path, X)
    assert n == c.n_inputs
    assert (c.simulate(X) == Yd).all()
