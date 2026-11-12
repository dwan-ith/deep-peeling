"""
High level conversions between the three representations used by the project.

    1. gate algebra        -- AND / OR / XOR / NOT over concrete wires
    2. Boolean ring (F_2)  -- the algebraic normal form
    3. real polynomials    -- used for gradient based training

The project keeps (2) and (3) strictly separate and computes the conversion
between them.  It also exposes the *canonical exact* real form, which is the
guaranteed-correct baseline every learned circuit is measured against.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from neural_circuits.algebra.anf import (
    anf_support,
    anf_to_real_coeffs,
    real_coeffs_to_anf,
    supports_from_masks,
    truth_table_to_anf,
    truth_table_to_real_coeffs,
)
from neural_circuits.algebra.boolean_ring import BooleanRing
from neural_circuits.algebra.real_polynomial import RealPolynomial

Monomial = Tuple[int, ...]

__all__ = [
    "truth_table_to_ring",
    "ring_to_truth_table",
    "truth_table_to_canonical_real",
    "canonical_real_to_ring",
    "ring_to_canonical_real",
    "threshold_polynomial_to_ring",
    "threshold_polynomial_to_truth_table",
    "anf_coefficients",
]


def anf_coefficients(truth_table: Sequence[int]) -> List[int]:
    """F_2 coefficients of the ANF of a truth table (indexed by mask)."""
    return truth_table_to_anf(truth_table)


def truth_table_to_ring(truth_table: Sequence[int], n_inputs: int) -> BooleanRing:
    """Truth table -> Boolean ring element (via the ANF)."""
    anf = truth_table_to_anf(truth_table)
    return BooleanRing.from_support(anf_support(anf, n_inputs))


def ring_to_truth_table(ring: BooleanRing, n_inputs: int) -> List[int]:
    """Boolean ring element -> truth table."""
    return ring.truth_table(n_inputs)


def truth_table_to_canonical_real(truth_table: Sequence[int]) -> RealPolynomial:
    """The unique exact real multilinear polynomial of the function.

    ``p(x) == f(x)`` for every Boolean assignment, so ``1[p(x) > 0] == f(x)``
    with integer coefficients.  This is *always* available, and gives an
    honest upper bound on the size of any exact threshold representation.
    """
    coeffs = truth_table_to_real_coeffs(truth_table)
    n = len(coeffs).bit_length() - 1
    weights = {m: float(c) for m, c in zip(supports_from_masks(range(1 << n), n), coeffs)}
    return RealPolynomial.from_coeffs(weights)


def canonical_real_to_ring(poly: RealPolynomial, n_inputs: int) -> BooleanRing:
    """Exact real polynomial -> its ANF (via the induced truth table)."""
    return truth_table_to_ring(poly.threshold_truth_table(n_inputs), n_inputs)


def ring_to_canonical_real(ring: BooleanRing, n_inputs: int) -> RealPolynomial:
    """ANF -> the exact real multilinear polynomial of the same function."""
    return truth_table_to_canonical_real(ring.truth_table(n_inputs))


def threshold_polynomial_to_truth_table(
    poly: RealPolynomial, n_inputs: int
) -> List[int]:
    """Induced truth table of ``1[p(x) > 0]``."""
    return poly.threshold_truth_table(n_inputs)


def threshold_polynomial_to_ring(
    poly: RealPolynomial, n_inputs: int
) -> BooleanRing:
    """Induced ANF of the threshold function ``1[p(x) > 0]``."""
    return truth_table_to_ring(poly.threshold_truth_table(n_inputs), n_inputs)


def anf_to_real_polynomial(anf: Sequence[int], n_inputs: int) -> RealPolynomial:
    """Convert an F_2 ANF coefficient vector into the exact real form."""
    coeffs = anf_to_real_coeffs(anf)
    weights = {m: float(c) for m, c in zip(supports_from_masks(range(1 << n_inputs), n_inputs), coeffs)}
    return RealPolynomial.from_coeffs(weights)


def real_polynomial_to_anf(poly: RealPolynomial, n_inputs: int) -> List[int]:
    """ANF coefficient vector of the function induced by ``1[p(x) > 0]``."""
    return real_coeffs_to_anf(
        [
            int(v)
            for v in _real_coeffs_of_truth_table(poly.threshold_truth_table(n_inputs))
        ]
    )


def _real_coeffs_of_truth_table(tt: Sequence[int]) -> List[int]:
    return truth_table_to_real_coeffs(tt)
