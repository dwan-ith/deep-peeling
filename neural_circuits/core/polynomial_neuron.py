"""
Backwards-compatible shim.

The implementation now lives in :mod:`neural_circuits.neurons.polynomial`.
This module keeps the historic import path working and preserves the original
public API (``PolynomialNeuron``, ``train_polynomial_circuit``,
``get_multilinear_subsets``, ``subset_to_str``, ``verify_circuit_exhaustive``,
``verify_circuit_z3``).

Note on naming: ``verify_circuit_z3`` is an *exhaustive* check.  The genuine
SMT proof lives in :mod:`neural_circuits.verification.z3_verifier` and is
re-exported as ``verify_circuit_z3_smt``.
"""

from neural_circuits.neurons.polynomial import (  # noqa: F401
    PolynomialNeuron,
    get_multilinear_subsets,
    rank_monomials_against_target,
    subset_to_str,
    train_polynomial_circuit,
    verify_circuit_exhaustive,
    verify_circuit_z3,
)
from neural_circuits.verification.z3_verifier import (  # noqa: F401
    Z3_AVAILABLE,
    verify_circuit_z3 as verify_circuit_z3_smt,
    verify_netlists_z3,
)

__all__ = [
    "PolynomialNeuron",
    "train_polynomial_circuit",
    "get_multilinear_subsets",
    "subset_to_str",
    "rank_monomials_against_target",
    "verify_circuit_exhaustive",
    "verify_circuit_z3",
    "verify_circuit_z3_smt",
    "verify_netlists_z3",
    "Z3_AVAILABLE",
]
