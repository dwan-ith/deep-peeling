"""
Peel-and-learn: an exact learner for threshold-modular circuits.

The two classical perceptrons each have an exact learning rule:

* a threshold unit  1[w.x >= theta]          -- linear programming /
  the perceptron rule (realisable data => it converges);
* a modular unit    1[a.x + b == 0 (mod p)]  -- Gaussian elimination
  over Z_p (every positive example is one linear equation).

Mixed functions break both rules on their own: Gaussian elimination needs
labels that are *linear*, and gradient / correlation methods cannot find
the parity part (the statistical-query barrier).  Peeling combines them:

    1.  If  f = M AND R  with M a system of congruences mod p, then every
        positive example of f satisfies M.  So the null space of the
        positive examples' matrix [X_pos | 1] over Z_p *is* M (once enough
        positives have been seen) -- whatever R is.  This is exact
        algebra on a subset of the data that the threshold part cannot
        contaminate.
    2.  Restricted to the examples where M holds, the label equals R(x),
        and R is learned by an ordinary method.  When R is a threshold
        unit it is fitted exactly by an L1-minimal linear program.
    3.  The same is tried on the complement (f = NOT(M AND R), i.e. an OR
        for p = 2) and with no peeling at all.  The smallest candidate
        that is exactly consistent with every training example wins.

Statistical evidence for a peeled factor is the *surplus*: random 0/1
rows over Z_p are essentially never linearly dependent, so a null space
that survives ``slack`` redundant rows is real structure, not chance
(false-accept probability about p^-slack).

``certify`` closes the loop with an oracle: Z3 proves the learned circuit
equal to the reference, or returns a counterexample that is added to the
data (counterexample-guided refinement).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .circuit import (
    And,
    Const,
    HybridCircuit,
    ModUnit,
    Not,
    PolyModUnit,
    ThrUnit,
    Var,
    Xor,
    check_equivalence,
)
from .zp import nullspace_mod_p, nullspace_streaming, rref_mod_p

__all__ = [
    "HybridModel",
    "PeelLearner",
    "peel_congruences",
    "fit_halfspace_exact",
    "certify",
    "CertifyReport",
]


# --------------------------------------------------------------------------- #
# step 1: peel a system of congruences from the positive examples
# --------------------------------------------------------------------------- #
def _basis_to_units(basis: np.ndarray, p: int, n: int) -> List[ModUnit]:
    """Turn null-space vectors (a_0..a_{n-1}, b) into ModUnits, reduced so
    each vector is as sparse as row-reduction makes it."""
    if basis.shape[1] == 0:
        return []
    R, _ = rref_mod_p(basis.T, p)  # rows span the same space, reduced
    units = []
    for row in R:
        a, b = row[:n], int(row[n]) % p
        coeffs = tuple((int(i), int(a[i])) for i in np.flatnonzero(a))
        if not coeffs:
            continue  # a constant constraint; cannot occur for real positives
        units.append(ModUnit(p, coeffs, b).canonical())
    return units


def peel_congruences(
    X_pos: np.ndarray,
    p: int,
    *,
    slack: int = 24,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[ModUnit], Dict]:
    """Return the congruences mod p satisfied by every positive example.

    Empty list when there is no structure or not enough evidence for it.
    """
    m, n = X_pos.shape
    info = {"p": p, "positives": int(m)}
    if m == 0:
        info["reason"] = "no positives"
        return [], info
    A = np.hstack([X_pos.astype(np.int64), np.ones((m, 1), dtype=np.int64)])
    rep = nullspace_streaming(A, p, rng=rng)
    info.update(dim=rep.dim, rank=rep.rank, surplus=rep.surplus)
    if rep.dim == 0:
        info["reason"] = "full rank: no congruence holds"
        return [], info
    if rep.surplus < slack:
        info["reason"] = f"insufficient evidence (surplus {rep.surplus} < {slack})"
        return [], info
    units = _basis_to_units(rep.basis, p, n)
    info["reason"] = "accepted"
    info["units"] = len(units)
    return units, info


def monomials(n: int, degree: int) -> List[Tuple[int, ...]]:
    """All multilinear monomials of degree 1..``degree`` over n variables."""
    from itertools import combinations

    out: List[Tuple[int, ...]] = []
    for d in range(1, degree + 1):
        out.extend(combinations(range(n), d))
    return out


def lift(X: np.ndarray, monos: Sequence[Tuple[int, ...]]) -> np.ndarray:
    """Evaluate every monomial on every row (0/1 products)."""
    X = np.asarray(X, dtype=np.uint8)
    cols = np.empty((X.shape[0], len(monos)), dtype=np.uint8)
    for j, m in enumerate(monos):
        if len(m) == 1:
            cols[:, j] = X[:, m[0]]
        else:
            cols[:, j] = np.bitwise_and.reduce(X[:, list(m)], axis=1)
    return cols


def peel_polynomial(
    X_pos: np.ndarray,
    p: int,
    degree: int,
    *,
    slack: int = 24,
    max_features: int = 4000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[PolyModUnit], Dict]:
    """Polynomial congruences of degree <= ``degree`` (mod p) that every
    positive example satisfies.

    Same algebra as :func:`peel_congruences`, on the lifted features
    (all monomials up to ``degree``).  The number of features is
    sum_{j<=d} C(n, j), so the examples needed grow like n^d: degree is a
    price paid only for the *modular* part of the function.
    """
    m, n = X_pos.shape
    monos = monomials(n, degree)
    info = {"p": p, "degree": degree, "positives": int(m), "features": len(monos)}
    if len(monos) > max_features:
        info["reason"] = f"too many features ({len(monos)} > {max_features})"
        return [], info
    if m == 0:
        info["reason"] = "no positives"
        return [], info
    A = np.hstack([lift(X_pos, monos).astype(np.int64), np.ones((m, 1), dtype=np.int64)])
    rep = nullspace_streaming(A, p, rng=rng)
    info.update(dim=rep.dim, rank=rep.rank, surplus=rep.surplus)
    if rep.dim == 0:
        info["reason"] = "full rank: no polynomial congruence holds"
        return [], info
    if rep.surplus < slack:
        info["reason"] = f"insufficient evidence (surplus {rep.surplus} < {slack})"
        return [], info
    R, _ = rref_mod_p(rep.basis.T, p)
    units = []
    for row in R:
        terms = tuple((monos[j], int(row[j])) for j in np.flatnonzero(row[:-1]))
        if terms:
            units.append(PolyModUnit(p, terms, int(row[-1])))
    info["reason"] = "accepted"
    info["units"] = len(units)
    return units, info


def peel_congruences_robust(
    X_pos: np.ndarray,
    p: int,
    *,
    tolerance: float,
    trials: int = 200,
    slack: int = 24,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[ModUnit], Dict]:
    """RANSAC variant for noisy labels: solve on random subsets of the
    positives and keep the congruence system that most positives satisfy.

    Each trial succeeds only if its subset is noise-free, which happens with
    probability (1 - eta)^(n + slack).  This is the honest limit of the
    method: with noise rate eta >> 1/n it degrades, as the hardness of
    learning parity with noise predicts it must.
    """
    rng = rng or np.random.default_rng(0)
    m, n = X_pos.shape
    size = n + 1 + slack
    info = {"p": p, "positives": int(m), "robust": True}
    if m < size:
        info["reason"] = "too few positives for a robust solve"
        return [], info
    A = np.hstack([X_pos.astype(np.int64), np.ones((m, 1), dtype=np.int64)])
    best, best_frac = None, -1.0
    for _ in range(trials):
        idx = rng.choice(m, size=size, replace=False)
        basis = nullspace_mod_p(A[idx], p)
        if basis.shape[1] == 0:
            continue
        frac = float(((A @ basis) % p == 0).all(axis=1).mean())
        if frac > best_frac:
            best, best_frac = basis, frac
            if frac >= 1.0 - tolerance / 2:
                break
    info["best_fraction"] = best_frac
    if best is None or best_frac < 1.0 - tolerance:
        info["reason"] = "no congruence explains enough positives"
        return [], info
    info["reason"] = "accepted"
    return _basis_to_units(best, p, n), info


# --------------------------------------------------------------------------- #
# step 2: fit the residual threshold exactly
# --------------------------------------------------------------------------- #
def _lp_halfspace(X: np.ndarray, y: np.ndarray, soft: bool = False, C: float = 10.0):
    """L1-minimal separating halfspace with margin 1 (scipy HiGHS)."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack as sp_hstack, identity

    N, n = X.shape
    s = np.where(y == 1, 1.0, -1.0)  # want s*(w.x - theta) >= 1
    Xs = csr_matrix(X.astype(np.float64))
    # constraint rows:  -s*(u - v).x + s*theta <= -1   (minus slack if soft)
    SX = Xs.multiply(s[:, None]).tocsr()
    blocks = [-SX, SX, csr_matrix(s[:, None])]
    c = [np.ones(n), np.ones(n), np.zeros(1)]
    bounds = [(0, None)] * (2 * n) + [(None, None)]
    if soft:
        blocks.append(-identity(N, format="csr"))
        c.append(np.full(N, C))
        bounds += [(0, None)] * N
    A_ub = sp_hstack(blocks).tocsr()
    res = linprog(
        np.concatenate(c), A_ub=A_ub, b_ub=-np.ones(N), bounds=bounds, method="highs"
    )
    if res.status != 0:
        return None
    z = res.x
    w = z[:n] - z[n : 2 * n]
    theta = z[2 * n]
    return w, theta


def _integerise(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> Optional[ThrUnit]:
    """Snap real weights to small integers that still separate the data."""
    mags = np.abs(w)
    if mags.max() <= 1e-9:
        return None
    support = np.flatnonzero(mags > 1e-6 * mags.max())
    base = w[support] / mags[support].min()
    Xs = X[:, support].astype(np.int64)
    for mult in (1, 2, 3, 4, 6, 12, 60, 1000):
        wi = np.rint(base * mult).astype(np.int64)
        if not wi.any():
            continue
        score = Xs @ wi
        pos, neg = score[y == 1], score[y == 0]
        if pos.size == 0 or neg.size == 0:
            continue
        theta = int(pos.min())
        if neg.max() < theta:
            keep = wi != 0
            return ThrUnit(tuple((int(i), int(v)) for i, v in zip(support[keep], wi[keep])), theta)
    return None


def _looks_separable(X: np.ndarray, y: np.ndarray, min_acc: float = 0.995) -> bool:
    """Cheap screen before the exact LP.

    Proving a large dense LP infeasible is slow (minutes at n = 1000), while
    a linear SVM fits in seconds.  On data that a halfspace separates, a
    high-C linear SVM reaches (near-)perfect training accuracy, so a clearly
    lower accuracy means the exact LP would fail anyway.  This only ever
    *skips* a candidate; it never accepts one -- acceptance is still the LP.
    """
    from sklearn.svm import LinearSVC

    if X.shape[0] > 20_000:
        idx = np.random.default_rng(0).choice(X.shape[0], 20_000, replace=False)
        X, y = X[idx], y[idx]
    try:
        clf = LinearSVC(C=100.0, max_iter=5000, dual="auto").fit(X, y)
    except Exception:
        return True
    return float((clf.predict(X) == y).mean()) >= min_acc


def fit_halfspace_exact(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_rows: int = 600,
    max_rounds: int = 40,
    screen: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Optional[ThrUnit]:
    """Integer threshold unit consistent with *every* row, or ``None``.

    Uses a cutting-plane loop so the LP only ever sees a few hundred rows:
    solve on a working set, check all rows, add the violated ones.
    """
    rng = rng or np.random.default_rng(0)
    X = np.asarray(X, dtype=np.uint8)
    y = np.asarray(y, dtype=np.uint8)
    N = X.shape[0]
    if N == 0 or y.min() == y.max():
        return None
    if screen and not _looks_separable(X, y):
        return None
    # The working set must be larger than the dimension: with fewer rows than
    # inputs *any* labelling is linearly separable, and the cutting-plane loop
    # would only discover infeasibility slowly.  Keep both classes in it.
    n = X.shape[1]
    rows = max(max_rows, 2 * n + 64)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    take = lambda idx, k: idx if idx.size <= k else rng.choice(idx, size=k, replace=False)
    work = np.concatenate([take(pos, rows // 2), take(neg, rows // 2)])
    for _ in range(max_rounds):
        sol = _lp_halfspace(X[work], y[work])
        if sol is None:
            return None  # infeasible on a subset => infeasible overall
        unit = _integerise(sol[0], X[work], y[work])
        if unit is None:
            return None
        pred = unit.evaluate(X)
        bad = np.flatnonzero(pred != y)
        if bad.size == 0:
            return unit
        add = bad if bad.size <= 200 else rng.choice(bad, size=200, replace=False)
        work = np.unique(np.concatenate([work, add]))
    return None


def fit_halfspace_soft(
    X: np.ndarray, y: np.ndarray, *, max_rows: int = 3000, rng: Optional[np.random.Generator] = None
) -> Optional[ThrUnit]:
    """Integer threshold unit for *noisy* labels: soft-margin L1 LP on a
    subsample, then integer weights and the threshold with fewest errors."""
    rng = rng or np.random.default_rng(0)
    X = np.asarray(X, dtype=np.uint8)
    y = np.asarray(y, dtype=np.uint8)
    if X.shape[0] == 0 or y.min() == y.max():
        return None
    idx = np.arange(X.shape[0]) if X.shape[0] <= max_rows else rng.choice(X.shape[0], max_rows, replace=False)
    sol = _lp_halfspace(X[idx], y[idx], soft=True, C=1.0)
    if sol is None:
        return None
    w = sol[0]
    mags = np.abs(w)
    if mags.max() <= 1e-9:
        return None
    support = np.flatnonzero(mags > 0.05 * mags.max())  # drop weights the noise created
    base = w[support] / mags[support].min()
    Xs = X[:, support].astype(np.int64)
    best, best_err = None, np.inf
    for mult in (1, 2, 3, 4, 6, 12):
        wi = np.rint(base * mult).astype(np.int64)
        if not wi.any():
            continue
        score = Xs @ wi
        for theta in np.unique(score):
            err = float(((score >= theta).astype(np.uint8) != y).mean())
            if err < best_err:
                keep = wi != 0
                best_err = err
                best = ThrUnit(tuple((int(i), int(v)) for i, v in zip(support[keep], wi[keep])), int(theta))
    return best


def perceptron_integer(
    X: np.ndarray, y: np.ndarray, *, max_epochs: int = 200
) -> Optional[ThrUnit]:
    """Rosenblatt's perceptron with integer updates.

    By the perceptron convergence theorem it terminates on separable data
    after at most (R/gamma)^2 mistakes; ``None`` if the budget runs out.
    Kept as the classical alternative to the LP (ablation).
    """
    X = np.asarray(X, dtype=np.int64)
    s = np.where(np.asarray(y) == 1, 1, -1)
    n = X.shape[1]
    w = np.zeros(n, dtype=np.int64)
    b = 0
    for _ in range(max_epochs):
        mistakes = 0
        for i in range(X.shape[0]):
            if s[i] * (X[i] @ w + b) <= 0:
                w += s[i] * X[i]
                b += s[i]
                mistakes += 1
        if mistakes == 0:
            nz = np.flatnonzero(w)
            # w.x + b > 0  <=>  w.x >= 1 - b  (integers)
            return ThrUnit(tuple((int(i), int(w[i])) for i in nz), int(1 - b))
    return None


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# XOR peeling: y = parity(S) XOR g(x) with |S| small
# --------------------------------------------------------------------------- #
def xor_screen(
    X: np.ndarray,
    y: np.ndarray,
    max_support: int = 2,
    top: int = 6,
    max_rows: int = 4096,
    rng: Optional[np.random.Generator] = None,
) -> List[Tuple[float, Tuple[int, ...]]]:
    """Rank small parities S by how linear ``y XOR x_S`` looks.

    A halfspace has a large degree-1 Fourier weight, so if y = x_S XOR h(x)
    with h a halfspace then z = y XOR x_S has large
    W1(z) = sum_m E[z~ x~_m]^2  (+-1 encoding).  For |S| = 2 these are the
    degree-3 coefficients E[y~ x~_i x~_j x~_m] of y, computed for all (i, j, m)
    with n matrix products of size (rows x n)^T (rows x n): O(n^3 rows) flops.
    Returns the ``top`` (score, S) pairs; acceptance is decided by exact fit,
    never by the score.
    """
    X = np.asarray(X)
    n = X.shape[1]
    if len(X) > max_rows:
        idx = (rng or np.random.default_rng(0)).choice(len(X), max_rows, replace=False)
        X, y = X[idx], y[idx]
    M = (1.0 - 2.0 * X).astype(np.float32)
    Y = (1.0 - 2.0 * np.asarray(y)).astype(np.float32)
    N = float(len(M))
    base = float(((M.T @ Y / N) ** 2).sum())  # W1 of y itself, for reference
    scored: List[Tuple[float, Tuple[int, ...]]] = []
    for i in range(n):
        A = M * (Y * M[:, i])[:, None]
        if max_support >= 2:
            C = (A.T @ M) / N  # C[j, m] = E[y x_i x_j x_m]
            w = (C ** 2).sum(1)
            for j in range(i + 1, n):
                scored.append((float(w[j]), (i, j)))
        w1 = float(((M.T @ (Y * M[:, i]) / N) ** 2).sum())  # S = {i}
        scored.append((w1, (i,)))
    scored.sort(key=lambda t: -t[0])
    return [t for t in scored[:top] if t[0] > base]


@dataclass
class HybridModel:
    """What the learner returns.

    ``circuit`` is set when the model is an exact threshold-modular circuit
    (consistent with every training example).  Otherwise ``predictor`` is an
    approximate fallback and ``exact`` is False.
    """

    n_inputs: int
    circuit: Optional[HybridCircuit] = None
    predictor: Optional[Callable[[np.ndarray], np.ndarray]] = None
    info: Dict = field(default_factory=dict)

    @property
    def exact(self) -> bool:
        return self.circuit is not None

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.circuit is not None:
            return self.circuit.evaluate(X)
        return np.asarray(self.predictor(X), dtype=np.uint8)

    def describe(self) -> str:
        if self.circuit is not None:
            return self.circuit.describe()
        return f"<approximate {self.info.get('fallback', 'model')}>"


def _complexity(c: HybridCircuit) -> Tuple[int, int]:
    s = c.size()
    return (s["threshold_units"] + s["modular_units"], s["wires"])


class PeelLearner:
    """Exact learner for threshold-modular circuits by algebraic peeling.

    Parameters
    ----------
    primes      : moduli to try when peeling.
    slack       : redundant rows required before a congruence is accepted.
    noise       : expected label-noise rate; > 0 switches peeling to RANSAC.
    residual    : "lp" (exact, default) or "perceptron" for the threshold fit.
    degree      : maximum degree for polynomial peeling (1 = linear only).
                  Tried only when linear peeling finds nothing; costs
                  sum_{j<=degree} C(n, j) features, capped by max_features.
    xor_support : XOR peeling: if nothing linear is exact, look for a parity
                  x_S with |S| <= xor_support such that y XOR x_S is
                  (linearly) peelable.  0 disables it.
    fallback    : when no exact candidate exists, fit this approximate model
                  ("tree" or "none").
    """

    def __init__(
        self,
        primes: Sequence[int] = (2, 3, 5),
        *,
        slack: int = 24,
        noise: float = 0.0,
        residual: str = "lp",
        fallback: str = "tree",
        degree: int = 1,
        max_features: int = 4000,
        xor_support: int = 2,
        xor_top: int = 6,
        seed: int = 0,
    ):
        self.xor_support = int(xor_support)
        self.xor_top = int(xor_top)
        self.degree = int(degree)
        self.max_features = int(max_features)
        self.primes = tuple(primes)
        self.slack = slack
        self.noise = noise
        self.residual = residual
        self.fallback = fallback
        self.seed = seed

    # ------------------------------------------------------------------ #
    def _fit_residual(self, X, y, rng):
        if X.shape[0] == 0:
            return Const(1), "empty"
        if y.min() == y.max():
            return Const(int(y[0])), "constant"
        if self.noise > 0:
            unit = fit_halfspace_soft(X, y, rng=rng)
        elif self.residual == "perceptron":
            unit = perceptron_integer(X, y)
        else:
            unit = fit_halfspace_exact(X, y, rng=rng)
        return unit, "threshold"

    def _candidate(self, X, y, polarity, rng, log, polynomial=False):
        """Peel on examples labelled ``polarity``; return a circuit or None.

        ``polynomial=False``: linear congruences only.  ``True``: skip the
        linear step and try polynomial degrees 2..self.degree.
        """
        target = (y == polarity).astype(np.uint8)
        X_pos = X[target == 1]
        factors: List = []
        peel_log = []
        if polynomial:
            for d in range(2, self.degree + 1):
                for p in self.primes:
                    units, info = peel_polynomial(
                        X_pos, p, d, slack=self.slack, max_features=self.max_features, rng=rng
                    )
                    peel_log.append(info)
                    factors.extend(units)
                if factors:
                    break
            return self._finish_candidate(X, target, polarity, factors, peel_log, rng, log)
        # Label noise contaminates the *positives* at rate about
        # eta * #negatives / #positives, which is much larger than eta when
        # positives are rare; the RANSAC acceptance tolerance must use that.
        n_pos = max(1, int(target.sum()))
        contamination = self.noise * (len(target) - n_pos) / n_pos
        for p in self.primes:
            if self.noise > 0:
                units, info = peel_congruences_robust(
                    X_pos, p, tolerance=min(0.45, 3 * contamination + 0.002), slack=self.slack, rng=rng
                )
            else:
                units, info = peel_congruences(X_pos, p, slack=self.slack, rng=rng)
            peel_log.append(info)
            factors.extend(units)
        return self._finish_candidate(X, target, polarity, factors, peel_log, rng, log)

    def _finish_candidate(self, X, target, polarity, factors, peel_log, rng, log):
        if not factors:
            log.append({"polarity": polarity, "peel": peel_log, "result": "nothing peeled"})
            return None
        self.peeled_[polarity] = list(factors)  # kept even if the residual fails
        inside = np.ones(X.shape[0], dtype=bool)
        for u in factors:
            inside &= u.evaluate(X).astype(bool)
        if self.noise == 0 and target[~inside].any():
            log.append({"polarity": polarity, "peel": peel_log, "result": "positives outside"})
            return None
        res, kind = self._fit_residual(X[inside], target[inside], rng)
        if res is None:
            log.append({"polarity": polarity, "peel": peel_log, "result": "residual not a threshold"})
            return None
        units: List = list(factors)
        nodes = [Var(i) for i in range(len(factors))]
        if isinstance(res, ThrUnit):
            units.append(res)
            nodes.append(Var(len(units) - 1))
        elif isinstance(res, Const) and res.value == 0:
            nodes = [Const(0)]
        formula = And(tuple(nodes)) if len(nodes) > 1 else nodes[0]
        if polarity == 0:
            formula = Not(formula)
        c = HybridCircuit(X.shape[1], tuple(units), formula)
        log.append({"polarity": polarity, "peel": peel_log, "result": f"ok ({kind})"})
        return c

    def _xor_candidates(self, X, y, rng, log):
        """XOR peeling: parity(S) XOR (linearly peelable circuit)."""
        out = []
        inner = PeelLearner(
            self.primes, slack=self.slack, residual=self.residual, fallback="none",
            degree=1, xor_support=0, seed=self.seed,
        )
        for score, S in xor_screen(X, y, self.xor_support, self.xor_top, rng=rng):
            par = np.bitwise_xor.reduce(X[:, list(S)], axis=1).astype(np.uint8)
            sub = inner.fit(X, y ^ par)
            log.append({"xor": list(S), "score": round(score, 4), "result": "ok" if sub.exact else "no"})
            if not sub.exact:
                continue
            c = sub.circuit
            pu = ModUnit(2, tuple((int(i), 1) for i in S), 1)  # = XOR of x_S
            units = tuple(c.units) + (pu,)
            formula = Xor((c.formula, Var(len(units) - 1)))
            out.append((f"xor-peel(S={list(S)})", HybridCircuit(X.shape[1], units, formula)))
            break  # the screen is ranked; first exact hit wins
        return out

    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray, y: np.ndarray) -> HybridModel:
        t0 = time.time()
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.uint8)
        y = np.asarray(y, dtype=np.uint8)
        n = X.shape[1]
        log: List[Dict] = []
        cands: List[Tuple[str, HybridCircuit]] = []
        self.peeled_: Dict[int, List[ModUnit]] = {}

        for polarity in (1, 0):
            c = self._candidate(X, y, polarity, rng, log)
            if c is not None:
                cands.append((f"peel(polarity={polarity})", c))

        # no peeling: a single threshold unit (or constant) on all data
        res, kind = self._fit_residual(X, y, rng)
        if isinstance(res, ThrUnit):
            cands.append(("threshold-only", HybridCircuit(n, (res,), Var(0))))
        elif isinstance(res, Const):
            cands.append(("constant", HybridCircuit(n, (), res)))

        tol = 3 * self.noise + (0.002 if self.noise > 0 else 0.0)

        def consistent(cs):
            out = []
            for name, c in cs:
                err = float((c.evaluate(X) != y).mean())
                if err <= tol:
                    out.append((_complexity(c), name, c, err))
            return out

        exact = consistent(cands)
        # polynomial peeling is expensive (n^d features): only when nothing
        # linear explains the data exactly
        if not exact and self.degree > 1 and self.noise == 0:
            poly = []
            for polarity in (1, 0):
                c = self._candidate(X, y, polarity, rng, log, polynomial=True)
                if c is not None:
                    poly.append((f"poly-peel(polarity={polarity})", c))
            cands += poly
            exact = consistent(poly)
        if not exact and self.xor_support > 0 and self.noise == 0:
            xc = self._xor_candidates(X, y, rng, log)
            cands += xc
            exact = consistent(xc)
        info = {"log": log, "candidates": [n for n, _ in cands], "seconds": None}
        if exact:
            exact.sort(key=lambda t: t[0])
            _, name, c, err = exact[0]
            info.update(chosen=name, train_error=err, seconds=time.time() - t0)
            return HybridModel(n, circuit=c, info=info)

        # no exact candidate: approximate fallback (reported as such)
        if self.fallback == "tree":
            from sklearn.tree import DecisionTreeClassifier

            tree = DecisionTreeClassifier(random_state=self.seed).fit(X, y)
            info.update(chosen="fallback", fallback="decision tree", seconds=time.time() - t0)
            return HybridModel(n, predictor=lambda Z: tree.predict(Z), info=info)
        info.update(chosen="none", seconds=time.time() - t0)
        return HybridModel(n, predictor=lambda Z: np.zeros(len(Z), dtype=np.uint8), info=info)




# --------------------------------------------------------------------------- #
# step 3: certification against a reference (counterexample-guided)
# --------------------------------------------------------------------------- #
@dataclass
class CertifyReport:
    proven: bool
    rounds: int
    counterexamples: int
    model: HybridModel
    proof_seconds: float
    status: str
    history: List[Dict] = field(default_factory=list)


def certify(
    learner: PeelLearner,
    X: np.ndarray,
    y: np.ndarray,
    reference: HybridCircuit,
    *,
    max_rounds: int = 25,
    timeout_ms: int = 60_000,
) -> CertifyReport:
    """Learn, then prove equivalence to ``reference`` with Z3.

    Each counterexample (an input where learned and reference differ) is
    labelled by the reference and added to the training data.  This is the
    exact-learning model with equivalence queries (Angluin); the number of
    rounds is reported so that the oracle's contribution is never hidden.
    """
    X = np.asarray(X, dtype=np.uint8)
    y = np.asarray(y, dtype=np.uint8)
    history = []
    proof_time = 0.0
    model = learner.fit(X, y)
    for r in range(max_rounds + 1):
        if not model.exact:
            history.append({"round": r, "status": "not exact"})
            return CertifyReport(False, r, r, model, proof_time, "learner produced no exact circuit", history)
        eq = check_equivalence(model.circuit, reference, timeout_ms=timeout_ms)
        proof_time += eq.seconds
        history.append({"round": r, "status": eq.status, "describe": model.describe()})
        if eq.proven:
            return CertifyReport(True, r, r, model, proof_time, "equivalent", history)
        if eq.status != "counterexample":
            return CertifyReport(False, r, r, model, proof_time, "solver unknown", history)
        cex = eq.counterexample[None, :]
        X = np.vstack([X, cex])
        y = np.concatenate([y, reference.evaluate(cex)])
        model = learner.fit(X, y)
    return CertifyReport(False, max_rounds, max_rounds, model, proof_time, "round budget exhausted", history)
