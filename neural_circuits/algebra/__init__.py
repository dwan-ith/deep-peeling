"""
Algebraic layer: real polynomials, the Boolean ring over F_2, and ANF.

See :mod:`neural_circuits.algebra.anf` for the index conventions and the
precise relationship (and non-relationship) between the F_2 and the real
representations.
"""

from neural_circuits.algebra.anf import (
    anf_support,
    anf_to_real_coeffs,
    anf_to_truth_table,
    counting_ones,
    mask_of,
    mobius_f2,
    mobius_int,
    real_coeffs_support,
    real_coeffs_to_anf,
    real_coeffs_to_truth_table,
    supports_from_masks,
    truth_table_to_anf,
    truth_table_to_real_coeffs,
    x_of,
)
from neural_circuits.algebra.boolean_ring import BooleanRing
from neural_circuits.algebra.real_polynomial import (
    RealPolynomial,
    integer_polynomial,
    monomial_key,
    polynomial_from_threshold_coeffs,
)
from neural_circuits.algebra.transformations import (
    anf_coefficients,
    canonical_real_to_ring,
    ring_to_canonical_real,
    ring_to_truth_table,
    threshold_polynomial_to_ring,
    threshold_polynomial_to_truth_table,
    truth_table_to_canonical_real,
    truth_table_to_ring,
)

__all__ = [
    "RealPolynomial",
    "BooleanRing",
    "polynomial_from_threshold_coeffs",
    "integer_polynomial",
    "monomial_key",
    "truth_table_to_anf",
    "anf_to_truth_table",
    "truth_table_to_real_coeffs",
    "real_coeffs_to_truth_table",
    "anf_to_real_coeffs",
    "real_coeffs_to_anf",
    "anf_support",
    "real_coeffs_support",
    "supports_from_masks",
    "mask_of",
    "x_of",
    "mobius_f2",
    "mobius_int",
    "counting_ones",
    "truth_table_to_ring",
    "ring_to_truth_table",
    "truth_table_to_canonical_real",
    "canonical_real_to_ring",
    "ring_to_canonical_real",
    "threshold_polynomial_to_ring",
    "threshold_polynomial_to_truth_table",
    "anf_coefficients",
]
