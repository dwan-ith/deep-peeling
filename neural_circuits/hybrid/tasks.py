"""
Ground-truth threshold-modular functions at arbitrary input width.

Every task is a known :class:`HybridCircuit` over ``n`` inputs, of which
only a few are relevant.  Learners see random labelled examples; the
ground truth is used only to label examples, to measure test accuracy, and
(by a Z3 miter) to *prove* that a learned circuit is exactly right.

Each family carries a *prediction* from the theory in ``docs/HYBRID.md``:

* ``peelable``   -- the function has the form  M(x) AND R(x)  (or the
  complement does), with M a system of congruences mod p.  Algebraic
  peeling should learn it with O(n) examples, while gradient-trained
  networks face the n^Omega(k) statistical-query barrier of sparse parity.
* ``sq-easy``    -- no modular structure; everyone should succeed.
* ``algebra-easy`` -- pure congruence; Gaussian elimination alone succeeds.
* ``xor-peelable`` -- y = parity(S) XOR (peelable), |S| <= 2: learned by
  XOR peeling (a degree-3 Fourier screen picks S, then exact fitting).
* ``hybrid``     -- peelable, but the residual is not a single threshold:
  peeling + a learned residual model (e.g. an MLP).
* ``boundary``   -- no peelable side exists (e.g. parity XOR threshold).
  The theory predicts that *both* peeling and gradient methods fail; this
  family exists to test that prediction, not to make the method look good.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .circuit import And, HybridCircuit, ModUnit, Or, PolyModUnit, ThrUnit, Var, Xor

__all__ = ["Task", "FAMILIES", "make_task", "sample_inputs"]


@dataclass
class Task:
    family: str
    n: int
    truth: HybridCircuit
    prediction: str
    params: Dict = field(default_factory=dict)

    def sample(self, N: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        X = sample_inputs(N, self.n, rng)
        return X, self.truth.evaluate(X)

    @property
    def name(self) -> str:
        return f"{self.family}[n={self.n}]"


def sample_inputs(N: int, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2, size=(N, n), dtype=np.uint8)


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #
def _subsets(rng: np.random.Generator, n: int, sizes: List[int]) -> List[np.ndarray]:
    """Disjoint random index sets of the requested sizes."""
    total = sum(sizes)
    if total > n:
        raise ValueError(f"need {total} distinct inputs but n={n}")
    perm = rng.permutation(n)
    out, pos = [], 0
    for s in sizes:
        out.append(np.sort(perm[pos : pos + s]))
        pos += s
    return out


def _mod_unit(rng, idx, p) -> ModUnit:
    if p == 2:
        coeffs = [(int(i), 1) for i in idx]
    else:
        coeffs = [(int(i), int(rng.integers(1, p))) for i in idx]
    return ModUnit(p, tuple(coeffs), int(rng.integers(0, p)))


def _majority(idx) -> ThrUnit:
    k = len(idx)
    return ThrUnit(tuple((int(i), 1) for i in idx), (k + 1) // 2)


def _weighted_thr(rng, idx) -> ThrUnit:
    w = rng.integers(1, 4, size=len(idx))
    theta = int(np.ceil(w.sum() / 2))
    return ThrUnit(tuple((int(i), int(v)) for i, v in zip(idx, w)), theta)


# --------------------------------------------------------------------------- #
# families
# --------------------------------------------------------------------------- #
def _par_and_thr(n, rng, k_mod=6, k_thr=7, p=2):
    S, T = _subsets(rng, n, [k_mod, k_thr])
    units = (_mod_unit(rng, S, p), _majority(T))
    return HybridCircuit(n, units, And((Var(0), Var(1)))), "peelable"


def _modp_and_thr(p):
    def build(n, rng, k_mod=6, k_thr=7):
        return _par_and_thr(n, rng, k_mod=k_mod, k_thr=k_thr, p=p)

    return build


def _code_and_weight(n, rng, k_mod=6, r=3, k_thr=7):
    sets = _subsets(rng, n, [k_mod] * r + [k_thr])
    units = tuple(_mod_unit(rng, s, 2) for s in sets[:r]) + (_majority(sets[r]),)
    return HybridCircuit(n, units, And(tuple(Var(i) for i in range(r + 1)))), "peelable"


def _mixed_primes(n, rng, k_mod=5, k_thr=7):
    S2, S3, T = _subsets(rng, n, [k_mod, k_mod, k_thr])
    units = (_mod_unit(rng, S2, 2), _mod_unit(rng, S3, 3), _majority(T))
    return HybridCircuit(n, units, And((Var(0), Var(1), Var(2)))), "peelable"


def _par_or_thr(n, rng, k_mod=6, k_thr=7):
    S, T = _subsets(rng, n, [k_mod, k_thr])
    units = (_mod_unit(rng, S, 2), _majority(T))
    return HybridCircuit(n, units, Or((Var(0), Var(1)))), "peelable"


def _mod3_or_thr(n, rng, k_mod=6, k_thr=7):
    S, T = _subsets(rng, n, [k_mod, k_thr])
    units = (_mod_unit(rng, S, 3), _majority(T))
    # not linearly peelable; its complement's modular side a.x != 0 (mod 3)
    # is the degree-2 congruence (a.x)^2 == 1 (Fermat), so degree-2 peeling works
    return HybridCircuit(n, units, Or((Var(0), Var(1)))), "poly-peelable"


def residue_set_unit(p: int, coeffs, b: int, residues) -> "PolyModUnit":
    """``1[ (a.x + b) mod p  in  residues ]`` as one polynomial congruence:
    prod_{r in residues} (a.x + b - r) == 0 (mod p), expanded multilinearly
    (x_i^2 = x_i on Boolean inputs).  Degree = len(residues)."""
    poly = {frozenset(): 1}
    for r in residues:
        factor = {frozenset([int(i)]): int(a) % p for i, a in coeffs}
        factor[frozenset()] = (int(b) - int(r)) % p
        new: Dict = {}
        for m1, c1 in poly.items():
            for m2, c2 in factor.items():
                m = m1 | m2
                new[m] = (new.get(m, 0) + c1 * c2) % p
        poly = {m: c for m, c in new.items() if c}
    const = poly.pop(frozenset(), 0)
    return PolyModUnit(p, tuple((tuple(sorted(m)), c) for m, c in poly.items()), const)


def _mod5_set_and_thr(n, rng, k_mod=6, k_thr=7):
    S, T = _subsets(rng, n, [k_mod, k_thr])
    coeffs = [(int(i), int(rng.integers(1, 5))) for i in S]
    unit = residue_set_unit(5, coeffs, int(rng.integers(0, 5)), (0, 1))
    return HybridCircuit(n, (unit, _majority(T)), And((Var(0), Var(1)))), "poly-peelable"


def _par_xor_thr(n, rng, k_mod=6, k_thr=7):
    S, T = _subsets(rng, n, [k_mod, k_thr])
    units = (_mod_unit(rng, S, 2), _majority(T))
    return HybridCircuit(n, units, Xor((Var(0), Var(1)))), "boundary"


def _par2_xor_thr(n, rng, k_mod=2, k_thr=15):
    """Small parity XOR a weighted threshold: XOR peeling with |S| <= 2."""
    S, T = _subsets(rng, n, [k_mod, k_thr])
    units = (_mod_unit(rng, S, 2), _weighted_thr(rng, T))
    return HybridCircuit(n, units, Xor((Var(0), Var(1)))), "xor-peelable"


def _adder_sum(n, rng, m=None):
    """Bit m-1 of a + b for two m-bit numbers placed at random input positions.

    s_{m-1} = a_{m-1} XOR b_{m-1} XOR carry_{m-1}, and the carry is the
    threshold  sum_{i<m-1} 2^i (a_i + b_i) >= 2^{m-1}.  This is the shape of
    the IWLS 2020 adder benchmarks ex00-ex08 (there with all inputs relevant).
    """
    m = min(n // 2, 24) if m is None else m
    A, B = _subsets(rng, n, [m, m])
    carry = ThrUnit(
        tuple((int(A[i]), 2 ** i) for i in range(m - 1)) + tuple((int(B[i]), 2 ** i) for i in range(m - 1)),
        2 ** (m - 1),
    )
    top = ModUnit(2, ((int(A[m - 1]), 1), (int(B[m - 1]), 1)), 1)  # a XOR b
    return HybridCircuit(n, (top, carry), Xor((Var(0), Var(1)))), "xor-peelable"


def _par_and_2thr(n, rng, k_mod=6, k_thr=7, weighted=False):
    """Parity AND (majority A OR majority B).

    The residual inside the parity subspace is an OR of two thresholds, which
    is not a single halfspace, so exact peeling cannot finish it; and the
    parity part defeats gradient training.  The test case for the neural
    hybrid: algebra for the parity, a network for the residual.
    """
    S, A, B = _subsets(rng, n, [k_mod, k_thr, k_thr])
    thr = (lambda idx: _weighted_thr(rng, idx)) if weighted else _majority
    units = (_mod_unit(rng, S, 2), thr(A), thr(B))
    return HybridCircuit(n, units, And((Var(0), Or((Var(1), Var(2)))))), "hybrid"


def _thr_only(n, rng, k_thr=9):
    (T,) = _subsets(rng, n, [k_thr])
    return HybridCircuit(n, (_weighted_thr(rng, T),), Var(0)), "sq-easy"


def _par_only(n, rng, k_mod=6):
    (S,) = _subsets(rng, n, [k_mod])
    return HybridCircuit(n, (_mod_unit(rng, S, 2),), Var(0)), "algebra-easy"


FAMILIES: Dict[str, Callable] = {
    "par_and_thr": _par_and_thr,
    "mod3_and_thr": _modp_and_thr(3),
    "mod5_and_thr": _modp_and_thr(5),
    "code_and_weight": _code_and_weight,
    "mixed_primes": _mixed_primes,
    "par_or_thr": _par_or_thr,
    "par_xor_thr": _par_xor_thr,
    "mod3_or_thr": _mod3_or_thr,
    "mod5_set_and_thr": _mod5_set_and_thr,
    "par2_xor_thr": _par2_xor_thr,
    "adder_sum": _adder_sum,
    "par_and_2thr": _par_and_2thr,
    "thr_only": _thr_only,
    "par_only": _par_only,
}

DESCRIPTIONS = {
    "par_and_thr": "parity of 6 hidden bits AND majority of 7 others",
    "mod3_and_thr": "weighted sum of 6 bits = 0 (mod 3) AND majority of 7",
    "mod5_and_thr": "weighted sum of 6 bits = 0 (mod 5) AND majority of 7",
    "code_and_weight": "3 parity checks (a linear code) AND majority of 7",
    "mixed_primes": "parity of 5 AND mod-3 check of 5 AND majority of 7",
    "par_or_thr": "parity of 6 OR majority of 7",
    "par_xor_thr": "parity of 6 XOR majority of 7  (predicted hard for everyone)",
    "mod3_or_thr": "mod-3 check of 6 OR majority of 7 (needs degree-2 peeling)",
    "mod5_set_and_thr": "weighted sum of 6 bits mod 5 in {0,1} AND majority of 7 (degree 2)",
    "par2_xor_thr": "parity of 2 XOR weighted threshold of 15 (needs XOR peeling)",
    "adder_sum": "sum bit m-1 of an m-bit adder = a XOR b XOR carry (XOR peeling)",
    "par_and_2thr": "parity of 6 AND (majority A OR majority B) (needs algebra + a network)",
    "thr_only": "weighted threshold of 9 bits (no modular structure)",
    "par_only": "parity of 6 bits (pure modular structure)",
}


def make_task(family: str, n: int, seed: int = 0, **params) -> Task:
    if family not in FAMILIES:
        raise KeyError(f"unknown family {family!r}; choose from {sorted(FAMILIES)}")
    # zlib.crc32, not hash(): str hashes are randomised per process
    rng = np.random.default_rng(10_007 * seed + 31 * n + zlib.crc32(family.encode()) % 997)
    truth, pred = FAMILIES[family](n, rng, **params)
    return Task(family, n, truth, pred, dict(params, seed=seed))
