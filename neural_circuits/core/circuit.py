"""
Backwards-compatible shim for the circuit architectures.

The implementation now lives in :mod:`neural_circuits.architecture.circuit`.
"""

from neural_circuits.architecture.circuit import (  # noqa: F401
    CompositionalNeuralCircuit,
    LinearPerceptron,
    MultiOutputNeuralCircuit,
    PolynomialLayer,
    StandardMLP,
)

__all__ = [
    "MultiOutputNeuralCircuit",
    "CompositionalNeuralCircuit",
    "PolynomialLayer",
    "StandardMLP",
    "LinearPerceptron",
]
