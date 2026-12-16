"""Specialized passive learner for unsigned adders with unknown pin permutations."""
from itertools import combinations
from math import ceil, comb, log

import numpy as np

from .deep import DeepModel, Signal


def sufficient_rows(width, delta=0.01):
    if width < 1 or not 0 < delta < 1:
        raise ValueError("positive width and 0 < delta < 1 required")
    candidates = (width + 1)**2 * (1 + comb(2 * width, 2))
    return ceil((log(candidates) - log(delta)) / log(4 / 3))


def fit(X, Y, *, forest=False):
    """Return a potentially partial DeepModel. No oracle, wiring or bit order supplied.

    Match a pair XOR plus the preceding count bit, then advance that bit.
    forest=True allows multiple roots and reuse of any earlier count bit.
    Greedy ties may fail on small samples. A fit alone is never a certificate.
    """
    X, Y = np.asarray(X), np.asarray(Y)
    if (X.ndim != 2 or Y.ndim != 2 or not len(X) or len(X) != len(Y)
            or X.shape[1] < 2 or not Y.shape[1]
            or (not forest and X.shape[1] != 2 * (Y.shape[1] - 1))
            or not np.isin(X, [0, 1]).all() or not np.isin(Y, [0, 1]).all()):
        raise ValueError("expected nonempty binary matrices with 2w inputs and w+1 outputs")

    def pack(A):
        return [int.from_bytes(v.tobytes(), "little") for v in
                np.packbits(A.astype(np.uint8).T, axis=1)]

    x, y = pack(X), pack(Y)
    n = len(x)
    pairs = {}
    for i, j in combinations(range(n), 2):
        pairs.setdefault(x[i] ^ x[j], (i, j))
    pool = [Signal("input", (i,), f"x{i}") for i in range(n)]
    outputs = [None] * len(y)
    used = set()
    if forest:
        # Every new count is tried once against all unresolved outputs.
        # No operand grouping, number of stages, chain lengths or order.
        pending = [(0, None, 0)]
        for carry, prev, depth in pending:
            for o, col in enumerate(y):
                if outputs[o] is not None:
                    continue
                if prev is not None and col == carry:
                    outputs[o] = prev
                    continue
                pair = pairs.get(col ^ carry)
                if pair is None or used.intersection(pair):
                    continue
                used.update(pair)
                i, j = pair
                S = pair if prev is None else (*pair, prev)
                outputs[o] = len(pool)
                pool.append(Signal("parity", (S, 0), f"y{o}", depth + 1))
                next_bit = (x[i] & x[j]) | ((x[i] ^ x[j]) & carry)
                pending.append((next_bit, len(pool), depth + 1))
                pool.append(Signal("count", (S, 1), f"c{len(pool)}", depth + 1))
        return DeepModel(n, pool, outputs)
    carry, prev = 0, None
    for stage in range(n // 2):
        for o, col in enumerate(y):
            if outputs[o] is not None:
                continue
            pair = pairs.get(col ^ carry)
            if pair is None or used.intersection(pair):
                continue
            used.update(pair)
            i, j = pair
            S = pair if prev is None else (*pair, prev)
            outputs[o] = len(pool)
            pool.append(Signal("parity", (S, 0), f"y{o}", stage + 1))
            prev = len(pool)
            pool.append(Signal("count", (S, 1), f"c{stage+1}", stage + 1))
            carry = (x[i] & x[j]) | ((x[i] ^ x[j]) & carry)
            break
        else:
            return DeepModel(n, pool, outputs)
    last = outputs.index(None)
    if y[last] == carry:
        outputs[last] = prev
    return DeepModel(n, pool, outputs)
