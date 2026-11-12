"""Circuit architectures and their discrete topology."""

from neural_circuits.architecture.circuit import (
    CompositionalNeuralCircuit,
    LinearPerceptron,
    MultiOutputNeuralCircuit,
    PolynomialLayer,
    StandardMLP,
)
from neural_circuits.architecture.connections import HardConcreteMask
from neural_circuits.architecture.pruning import (
    ReductionReport,
    reduce_circuit,
    reduce_direct_circuit,
    structural_signature,
)
from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron

__all__ = [
    "DiscreteCircuit",
    "DiscreteNeuron",
    "MultiOutputNeuralCircuit",
    "CompositionalNeuralCircuit",
    "PolynomialLayer",
    "HardConcreteMask",
    "StandardMLP",
    "LinearPerceptron",
    "reduce_circuit",
    "reduce_direct_circuit",
    "ReductionReport",
    "structural_signature",
]
