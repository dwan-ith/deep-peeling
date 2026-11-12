"""Tests for verification: exhaustive enumeration and the SMT miter."""


import pytest

from neural_circuits.algebra.transformations import truth_table_to_canonical_real
from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron
from neural_circuits.verification.exhaustive import verify_exhaustive
from neural_circuits.verification.z3_verifier import (
    Z3_AVAILABLE,
    verify_circuit_z3,
    verify_netlists_z3,
)


def xor_circuit() -> DiscreteCircuit:
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="xor",
            inputs=[0, 1],
            weights={(0,): 1, (1,): 1, (0, 1): -2},
            bias=0,
            role="output",
        )
    )
    circuit.outputs = [2]
    circuit.output_names = ["xor"]
    return circuit


def wrong_circuit() -> DiscreteCircuit:
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="and",
            inputs=[0, 1],
            weights={(0,): 1, (1,): 1},
            bias=-1,
            role="output",
        )
    )
    circuit.outputs = [2]
    circuit.output_names = ["and"]
    return circuit


def test_exhaustive_verification_accepts_correct_circuit():
    result = verify_exhaustive(xor_circuit(), lambda a, b: a ^ b)
    assert result.equivalent
    assert result.method == "exhaustive"
    assert result.checked_rows == 4


def test_exhaustive_verification_reports_counterexample():
    result = verify_exhaustive(wrong_circuit(), lambda a, b: a ^ b)
    assert not result.equivalent
    assert result.counterexample is not None
    expected, actual = result.expected, result.actual
    assert expected != actual


@pytest.mark.skipif(not Z3_AVAILABLE, reason="z3 is not installed")
def test_z3_miter_proves_equivalence():
    result = verify_circuit_z3(xor_circuit(), lambda a, b: a ^ b)
    assert result.equivalent
    assert result.solver_status == "unsat"


@pytest.mark.skipif(not Z3_AVAILABLE, reason="z3 is not installed")
def test_z3_miter_finds_counterexample():
    result = verify_circuit_z3(wrong_circuit(), lambda a, b: a ^ b)
    assert not result.equivalent
    assert result.solver_status == "sat"
    assert result.counterexample is not None


@pytest.mark.skipif(not Z3_AVAILABLE, reason="z3 is not installed")
def test_netlist_miter_proves_equivalence_of_two_circuits():
    canonical = DiscreteCircuit.empty(2, ["a", "b"])
    poly = truth_table_to_canonical_real([0, 1, 1, 0])
    canonical.add_neuron(
        DiscreteNeuron(
            name="canonical",
            inputs=[0, 1],
            weights={m: int(c) for m, c in poly.coeffs.items() if m},
            bias=int(poly.bias),
            role="output",
        )
    )
    canonical.outputs = [2]
    result = verify_netlists_z3(xor_circuit(), canonical)
    assert result.equivalent


def test_verification_is_independent_of_training_accuracy():
    """A circuit can be 100% accurate on the training rows and still be wrong.

    This is the reason the pipeline separates 'accuracy' from 'verified'.
    """
    # a circuit that is right on 3 of the 4 rows
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="bad",
            inputs=[0, 1],
            weights={(0,): 1},
            bias=-1,
            role="output",
        )
    )
    circuit.outputs = [2]
    result = verify_exhaustive(circuit, lambda a, b: a ^ b)
    assert not result.equivalent
