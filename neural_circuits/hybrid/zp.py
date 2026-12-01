"""
Exact linear algebra over the prime field Z_p = GF(p).

This is the "modular perceptron" learning rule.  A modular unit

    u(x) = 1[ a . x + b == 0  (mod p) ]

is learned from examples by *solving equations*, not by gradient descent:
every example with ``u(x) = 1`` contributes the linear equation
``a . x + b == 0 (mod p)`` in the unknowns ``(a, b)``.  The set of all
consistent ``(a, b)`` is the null space of the augmented example matrix
``[X | 1]`` over Z_p, which Gaussian elimination computes exactly.

Everything here is integer arithmetic.  Nothing is approximate.

The implementation is deliberately plain numpy.  GF(2) uses XOR row
operations on ``uint8``; odd primes use ``int64`` arithmetic reduced mod p.
For the large example sets used by the learner, :func:`nullspace_streaming`
runs elimination on a small working set of rows and only *checks* the rest
by a matrix product, adding violating rows until the answer is stable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "is_prime",
    "rref_mod_p",
    "rank_mod_p",
    "nullspace_mod_p",
    "solve_mod_p",
    "nullspace_streaming",
    "NullspaceReport",
]


def is_prime(p: int) -> bool:
    p = int(p)
    if p < 2:
        return False
    if p < 4:
        return True
    if p % 2 == 0:
        return False
    f = 3
    while f * f <= p:
        if p % f == 0:
            return False
        f += 2
    return True


def _check_prime(p: int) -> int:
    if not is_prime(p):
        raise ValueError(f"modulus must be prime for field arithmetic, got {p}")
    return int(p)


def rref_mod_p(A: np.ndarray, p: int) -> Tuple[np.ndarray, List[int]]:
    """Reduced row-echelon form of ``A`` over Z_p.

    Returns ``(R, pivots)`` where ``R`` holds only the non-zero rows (one per
    pivot) and ``pivots[j]`` is the pivot column of row ``j``.
    """
    p = _check_prime(p)
    A = np.asarray(A)
    if A.ndim != 2:
        raise ValueError("A must be a 2-D matrix")
    m, k = A.shape
    if p == 2:
        M = (A.astype(np.int64) & 1).astype(np.uint8)
    elif p < 128:
        # entries < p and products < p^2 fit comfortably in int16 / int32;
        # the narrower type roughly halves memory traffic per row operation
        M = np.mod(A.astype(np.int64), p).astype(np.int32 if p > 11 else np.int16)
    else:
        M = np.mod(A.astype(np.int64), p)
    r = 0
    pivots: List[int] = []
    for c in range(k):
        if r == m:
            break
        nz = np.flatnonzero(M[r:, c])
        if nz.size == 0:
            continue
        i = r + int(nz[0])
        if i != r:
            M[[r, i]] = M[[i, r]]
        if p != 2:
            inv = pow(int(M[r, c]), -1, p)
            M[r] = (M[r] * inv) % p
        col = M[:, c].copy()
        col[r] = 0
        rows = np.flatnonzero(col)
        if rows.size:
            if p == 2:
                M[rows] ^= M[r]
            else:
                M[rows] = (M[rows] - np.outer(col[rows], M[r])) % p
        pivots.append(c)
        r += 1
    return M[:r].copy(), pivots


def rank_mod_p(A: np.ndarray, p: int) -> int:
    return len(rref_mod_p(A, p)[1])


def nullspace_mod_p(A: np.ndarray, p: int) -> np.ndarray:
    """Basis of ``{v : A v == 0 (mod p)}`` as the columns of a ``k x d`` matrix."""
    p = _check_prime(p)
    A = np.asarray(A)
    k = A.shape[1]
    R, pivots = rref_mod_p(A, p)
    pivset = set(pivots)
    free = [c for c in range(k) if c not in pivset]
    basis = np.zeros((k, len(free)), dtype=np.int64)
    for j, f in enumerate(free):
        basis[f, j] = 1
        for row, pc in enumerate(pivots):
            basis[pc, j] = (-int(R[row, f])) % p
    return basis


def solve_mod_p(A: np.ndarray, b: Sequence[int], p: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Solve ``A x == b (mod p)``.

    Returns ``(x0, N)`` with a particular solution ``x0`` and a null-space
    basis ``N`` (so every solution is ``x0 + N t``), or ``None`` when the
    system is inconsistent.
    """
    p = _check_prime(p)
    A = np.asarray(A, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64).reshape(-1, 1)
    k = A.shape[1]
    aug = np.hstack([A, b])
    R, pivots = rref_mod_p(aug, p)
    if k in pivots:  # a pivot in the right-hand-side column: 0 = nonzero
        return None
    x0 = np.zeros(k, dtype=np.int64)
    for row, pc in enumerate(pivots):
        x0[pc] = int(R[row, k]) % p
    return x0, nullspace_mod_p(A, p)


@dataclass
class NullspaceReport:
    """Result of :func:`nullspace_streaming`.

    ``basis``  : ``k x d`` null-space basis of *all* rows.
    ``rank``   : rank of all rows (``k - d``).
    ``n_rows`` : number of rows examined.
    ``surplus``: ``n_rows - rank`` -- how many rows were *redundant*.  This
                 is the statistical evidence for real structure: random
                 rows over Z_p are almost never redundant, so a large
                 surplus with ``d > 0`` means the rows genuinely lie in a
                 proper subspace.
    """

    basis: np.ndarray
    rank: int
    n_rows: int

    @property
    def dim(self) -> int:
        return int(self.basis.shape[1])

    @property
    def surplus(self) -> int:
        return self.n_rows - self.rank


def nullspace_streaming(
    A: np.ndarray,
    p: int,
    *,
    working: Optional[int] = None,
    max_rounds: int = 30,
    rng: Optional[np.random.Generator] = None,
) -> NullspaceReport:
    """Null space of a tall matrix without eliminating every row.

    Elimination runs on a working set of about ``k + 32`` rows.  All rows
    are then checked against the candidate null space with one matrix
    product; any row that violates it is added to the working set and the
    elimination is repeated.  The result is exact: the returned basis
    annihilates every row of ``A``.
    """
    p = _check_prime(p)
    A = np.asarray(A, dtype=np.int64)
    m, k = A.shape
    if m == 0:
        return NullspaceReport(np.eye(k, dtype=np.int64), 0, 0)
    rng = rng or np.random.default_rng(0)
    size = min(m, working if working is not None else k + 32)
    idx = rng.choice(m, size=size, replace=False) if size < m else np.arange(m)
    work = A[idx]
    for _ in range(max_rounds):
        basis = nullspace_mod_p(work, p)
        if basis.shape[1] == 0:
            return NullspaceReport(basis, k, m)
        resid = (A @ basis) % p
        bad = np.flatnonzero(resid.any(axis=1))
        if bad.size == 0:
            return NullspaceReport(basis, k - basis.shape[1], m)
        add = bad if bad.size <= 64 else rng.choice(bad, size=64, replace=False)
        work = np.vstack([work, A[add]])
    basis = nullspace_mod_p(A, p)  # fall back to the full elimination
    return NullspaceReport(basis, k - basis.shape[1], m)
