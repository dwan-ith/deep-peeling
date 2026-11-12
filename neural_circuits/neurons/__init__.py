"""Neuron models: the higher-order polynomial unit."""

from neural_circuits.neurons.polynomial import (
    PolynomialNeuron,
    get_multilinear_subsets,
    rank_monomials_against_target,
    subset_to_str,
    train_polynomial_circuit,
    verify_circuit_exhaustive,
    verify_circuit_z3,
)

__all__ = [
    "PolynomialNeuron",
    "train_polynomial_circuit",
    "get_multilinear_subsets",
    "subset_to_str",
    "rank_monomials_against_target",
    "verify_circuit_exhaustive",
    "verify_circuit_z3",
]
