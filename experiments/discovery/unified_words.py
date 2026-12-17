"""word_suite.TASKS (arithmetic, comparisons, mux, shifts, bitwise logic,
popcount, and composites of these) from shuffled raw pins, no word-boundary
or operator hint: the same protocol raw_words.trial uses, with the joint and
unified arms from unified_suite.py added.
"""
import json

import numpy as np
import z3

from web.expressions import parse, symbolic
from .unified_suite import compare
from .word_suite import TASKS


def trial(expr, seed=0, width=8, time_limit=60.0):
    names, tree = parse(expr)
    n = len(names) * width
    rng = np.random.default_rng(seed)
    pins = rng.permutation(n)
    order = rng.permutation(2 * width)

    def ask(X):
        from neural_circuits.hybrid.words import evaluate
        words = X[:, pins].reshape(len(X), len(names), width) @ (1 << np.arange(width))
        y = np.array([evaluate(tree, dict(zip(names, row.tolist())), 2 * width) for row in words])
        return ((y[:, None] >> order) & 1).astype(np.uint8)

    xs = z3.Bools(" ".join(f"x{i}" for i in range(n)))
    bv = [z3.If(xs[i], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for i in pins]
    args = {name: z3.ZeroExt(width, z3.Concat(*reversed(bv[j * width:(j + 1) * width])))
            for j, name in enumerate(names)}
    target = symbolic(tree, args, 2 * width)
    ref = [z3.Extract(int(i), int(i), target) == 1 for i in order]
    for row in compare(n, ask, xs, ref, seed, time_limit=time_limit):
        yield dict(expression=expr, width=width, **row)


if __name__ == "__main__":
    import sys

    limit = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    for seed in (0, 1, 2):
        for expr in TASKS:
            for row in trial(expr, seed, time_limit=limit):
                print(json.dumps(row, default=str), flush=True)
