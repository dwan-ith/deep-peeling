"""
Multi-output circuit families for deep peeling, each with an exact checker.

Arithmetic families come from ``deep.arithmetic`` and are proved with Z3.
Non-arithmetic families (the "is the count rule just an arithmetic prior?"
test in GOAL.md) are checked exhaustively over all 2^n inputs, which is a
proof for n <= ~22.

Every checker returns ({output: "proven" | "counterexample" | "unsolved"},
[counterexample inputs]).
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .deep import DeepModel, arithmetic, prove


class Z3Checker:
    def __init__(self, z3ref: Callable, timeout_ms: int = 600_000, budget_s: Optional[float] = None):
        # budget_s bounds the whole proof (all outputs), counted from the check call
        self.z3ref, self.timeout_ms, self.budget_s = z3ref, timeout_ms, budget_s

    def check(self, model: DeepModel):
        deadline = None if self.budget_s is None else time.time() + self.budget_s
        return prove(model, self.z3ref, self.timeout_ms, counterexamples=True, deadline=deadline)


class ExhaustiveChecker:
    """Compare against the reference on every one of the 2^n inputs."""

    def __init__(self, f: Callable, n: int, chunk: int = 1 << 15, max_cex: int = 4):
        if n > 24:
            raise ValueError("exhaustive check only up to 24 inputs")
        self.f, self.n, self.chunk, self.max_cex = f, n, chunk, max_cex

    def check(self, model: DeepModel):
        k = len(model.outputs)
        wrong = np.zeros(k, dtype=bool)
        cex: List[np.ndarray] = []
        for start in range(0, 1 << self.n, self.chunk):
            idx = np.arange(start, min(start + self.chunk, 1 << self.n), dtype=np.int64)
            X = ((idx[:, None] >> np.arange(self.n)) & 1).astype(np.uint8)
            bad = model.predict(X) != self.f(X)
            for j in range(k):
                if model.outputs[j] is None:
                    continue
                rows = np.nonzero(bad[:, j])[0]
                if len(rows):
                    wrong[j] = True
                    if len(cex) < self.max_cex:
                        cex.append(X[rows[0]])
        status = {j: ("unsolved" if model.outputs[j] is None else ("counterexample" if wrong[j] else "proven"))
                  for j in range(k)}
        return status, cex


def _bits(v: np.ndarray, width: int) -> np.ndarray:
    return ((v[:, None] >> np.arange(width)) & 1).astype(np.uint8)


def _val(B: np.ndarray) -> np.ndarray:
    return (B.astype(np.int64) << np.arange(B.shape[1])).sum(1)


# --------------------------------------------------------------------------- #
# non-arithmetic families (n = number of inputs kept <= 20 for exhaustive proof)
# --------------------------------------------------------------------------- #
def popcount(m: int):
    """Binary count of ones in m inputs."""
    k = int(np.floor(np.log2(m))) + 1
    return m, k, (lambda X: _bits(X.sum(1).astype(np.int64), k))


def priority(m: int):
    """Priority encoder: index of the highest set input (log2 m bits) + valid bit."""
    w = int(np.ceil(np.log2(m)))

    def f(X):
        any_ = X.any(1)
        hi = np.where(any_, m - 1 - np.argmax(X[:, ::-1], axis=1), 0)
        return np.hstack([_bits(hi.astype(np.int64), w), any_[:, None].astype(np.uint8)])

    return m, w + 1, f


def shifter(m: int):
    """Barrel rotator: m data bits rotated left by a log2(m)-bit amount."""
    s = int(np.log2(m))

    def f(X):
        d, sh = X[:, :m], _val(X[:, m:m + s])
        idx = (np.arange(m)[None, :] - sh[:, None]) % m
        return np.take_along_axis(d, idx, axis=1)

    return m + s, m, f


def comparator(m: int):
    """[a > b, a == b] for two m-bit numbers."""

    def f(X):
        a, b = _val(X[:, :m]), _val(X[:, m:2 * m])
        return np.stack([a > b, a == b], axis=1).astype(np.uint8)

    return 2 * m, 2, f


def hamming(r: int):
    """Hamming(2^r - 1) encoder: the r parity bits of 2^r - r - 1 data bits."""
    nd = 2 ** r - r - 1
    pos = [p for p in range(1, 2 ** r) if p & (p - 1)]  # non-power-of-two positions hold data
    M = np.array([[1 if (p >> i) & 1 else 0 for p in pos] for i in range(r)], dtype=np.int64)

    def f(X):
        return ((X.astype(np.int64) @ M.T) % 2).astype(np.uint8)

    return nd, r, f


def vote(groups: int, size: int = 3):
    """Two-level voting: majority of each group, then majority of those."""

    def f(X):
        g = (X.reshape(len(X), groups, size).sum(2) * 2 > size).astype(np.uint8)
        top = (g.sum(1) * 2 > groups).astype(np.uint8)
        return np.hstack([g, top[:, None]])

    return groups * size, groups + 1, f


def decoder(k: int):
    """k-bit binary to one-hot of 2^k outputs."""

    def f(X):
        v = _val(X)
        return (v[:, None] == np.arange(2 ** k)[None, :]).astype(np.uint8)

    return k, 2 ** k, f


NONARITH_FAMILIES = {
    "popcount": popcount, "priority": priority, "shifter": shifter, "comparator": comparator,
    "hamming": hamming, "vote": vote, "decoder": decoder,
}

NONARITH = [
    ("hamming", 4, 2000),     # 11 inputs, pure parity (control: should be trivial)
    ("decoder", 4, 2000),     # 4 inputs, 16 one-hot outputs
    ("vote", 5, 4000),        # 15 inputs, two-level majority
    ("popcount", 16, 4000),   # 16 inputs, 5 outputs (closest to the count rule)
    ("comparator", 8, 4000),  # 16 inputs, a > b and a == b
    ("priority", 16, 4000),   # 16 inputs, 5 outputs
    ("shifter", 8, 4000),     # 11 inputs, 8 outputs (multiplexers)
    ("shifter", 16, 8000),    # 20 inputs, 16 outputs
]


def get_family(name: str, m: int, max_cex: int = 4) -> Tuple[int, int, Callable, object]:
    if name in NONARITH_FAMILIES:
        n, k, f = NONARITH_FAMILIES[name](m)
        return n, k, f, ExhaustiveChecker(f, n, max_cex=max_cex)
    n, k, f, z3ref = arithmetic(name, m)
    checker = ExhaustiveChecker(f, n, max_cex=max_cex) if n <= 20 else Z3Checker(z3ref)
    return n, k, f, checker
