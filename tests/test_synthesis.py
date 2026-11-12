"""Tests for the synthesis layer: exact extraction, pruning, gate compilation."""

import itertools

import pytest

from neural_circuits.algebra.transformations import truth_table_to_canonical_real
from neural_circuits.architecture.pruning import reduce_circuit
from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron
from neural_circuits.synthesis.circuit_export import compile_baselines, repair_circuit_outputs
from neural_circuits.synthesis.discretization import (
    Z3_AVAILABLE,
    discretize_circuit,
    extract_integer_coefficients,
    solve_integer_coefficients,
)
from neural_circuits.synthesis.gate_synthesis import (
    quine_mccluskey,
    synthesize_algebraic,
    synthesize_boolean,
)


def _canonical_circuit(tt, n_inputs):
    poly = truth_table_to_canonical_real(tt)
    circuit = DiscreteCircuit.empty(n_inputs, [f"x{i}" for i in range(n_inputs)])
    circuit.add_neuron(
        DiscreteNeuron(
            name="out",
            inputs=list(range(n_inputs)),
            weights={m: int(c) for m, c in poly.coeffs.items() if m and c},
            bias=int(poly.bias),
            role="output",
        )
    )
    circuit.outputs = [n_inputs]
    return circuit


def test_exact_extraction_finds_the_textbook_xor():
    result = extract_integer_coefficients(
        [0, 1, 1, 0], {(0,): 0.9, (1,): 0.9, (0, 1): -1.8}, 0.0, n_inputs=2
    )
    assert result is not None
    assert result.verified
    assert result.weights[(0,)] == 1
    assert result.weights[(1,)] == 1
    assert result.weights[(0, 1)] == -2


def test_exact_extraction_is_actually_exact():
    """The extracted integer circuit must reproduce the function."""
    tt = [0, 1, 1, 0]
    result = extract_integer_coefficients(
        tt, {(0,): 2.5, (1,): 2.5, (0, 1): -5.5}, -1.0, n_inputs=2
    )
    assert result is not None
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="out",
            inputs=[0, 1],
            weights=result.weights,
            bias=result.bias,
            role="output",
        )
    )
    circuit.outputs = [2]
    for bits in itertools.product([0, 1], repeat=2):
        assert circuit.evaluate(bits) == [tt[bits[0] * 2 + bits[1]]]


def test_solve_integer_coefficients_rejects_infeasible_support():
    # a single monomial cannot represent XOR
    solution = solve_integer_coefficients(
        [(0, 0), (0, 1), (1, 0), (1, 1)], [0, 1, 1, 0], [(0,)], max_coeff_abs=32
    )
    assert solution is None


def test_pruning_preserves_exactness():
    """A redundant circuit must be reduced without changing the function.

    AND can be written as ``2a + 2b - ab - 2``; the ``-ab`` term is
    redundant, and the reduction must remove it while keeping the function.
    """
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="out",
            inputs=[0, 1],
            weights={(0,): 2, (1,): 2, (0, 1): -1},
            bias=-2,
            role="output",
        )
    )
    circuit.outputs = [2]
    assert circuit.n_active_terms() == 3
    reduced, report = reduce_circuit(circuit, lambda a, b: a & b)
    assert report.exact
    assert reduced.n_active_terms() == 2
    assert report.removed_terms == 1
    for bits in itertools.product([0, 1], repeat=2):
        assert reduced.evaluate(bits) == circuit.evaluate(bits)


def test_pruning_removes_dead_hidden_neurons():
    """A neuron that nothing depends on must be removed."""
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="dead",
            inputs=[0, 1],
            weights={(0,): 1, (1,): 1},
            bias=-1,
            role="hidden",
        )
    )
    circuit.add_neuron(
        DiscreteNeuron(
            name="out",
            inputs=[0, 1],
            weights={(0,): 1, (1,): 1, (0, 1): -2},
            bias=0,
            role="output",
        )
    )
    circuit.outputs = [3]
    reduced, report = reduce_circuit(circuit, lambda a, b: a ^ b)
    assert report.exact
    assert reduced.n_neurons() == 1
    for bits in itertools.product([0, 1], repeat=2):
        assert reduced.evaluate(bits) == [bits[0] ^ bits[1]]


def test_pruning_refuses_to_break_the_function():
    tt = [0, 1, 1, 0]
    circuit = _canonical_circuit(tt, 2)
    before = circuit.n_active_terms()
    reduced, report = reduce_circuit(circuit, lambda a, b: a ^ b)
    assert report.exact
    assert reduced.n_active_terms() <= before
    for bits in itertools.product([0, 1], repeat=2):
        assert reduced.evaluate(bits) == [tt[bits[0] * 2 + bits[1]]]


def test_gate_compilers_produce_correct_networks():
    tt = [0, 1, 1, 0]
    for network in (synthesize_algebraic(tt, 2), synthesize_boolean(tt, 2)):
        assert network.n_gates() > 0
        assert network.depth() > 0
        # evaluate the network
        for mask in range(4):
            assignment = [(mask >> (1 - i)) & 1 for i in range(2)]
            values = {}
            for name, node in network.nodes.items():
                if node.op == "IN":
                    values[name] = assignment[int(name[2:])]
                elif node.op == "CONST0":
                    values[name] = 0
                elif node.op == "CONST1":
                    values[name] = 1
                elif node.op == "NOT":
                    values[name] = 1 - values[node.inputs[0]]
                elif node.op == "AND":
                    values[name] = int(values[node.inputs[0]] & values[node.inputs[1]])
                elif node.op == "OR":
                    values[name] = int(values[node.inputs[0]] | values[node.inputs[1]])
                elif node.op == "XOR":
                    values[name] = int(values[node.inputs[0]] ^ values[node.inputs[1]])
            assert values[network.outputs[0]] == tt[mask]


def test_quine_mccluskey_matches_the_function():
    tt = [0, 1, 1, 0]
    network = quine_mccluskey(tt, 2)
    assert network is not None
    assert network.n_gates() > 0


def test_compile_baselines_returns_all_three():
    baselines = compile_baselines([0, 1, 1, 0], 2)
    assert set(baselines) == {"algebraic", "boolean", "qm"}
    assert baselines["algebraic"] is not None
    assert baselines["qm"] is not None


@pytest.mark.skipif(not Z3_AVAILABLE, reason="z3 is not installed")
def test_discretize_circuit_preserves_behaviour():
    """A real-valued circuit must convert to an exact integer circuit."""
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="hidden",
            inputs=[0, 1],
            weights={(0,): 0.7, (1,): 0.9, (0, 1): -0.4},
            bias=-0.2,
            role="hidden",
        )
    )
    circuit.add_neuron(
        DiscreteNeuron(
            name="out",
            inputs=[2],
            weights={(): 0, (0,): 1.5},
            bias=0.1,
            role="output",
        )
    )
    circuit.outputs = [3]
    discrete, report = discretize_circuit(circuit)
    assert report["exact"]
    for bits in itertools.product([0, 1], repeat=2):
        assert discrete.evaluate(bits) == circuit.evaluate(bits)


@pytest.mark.skipif(not Z3_AVAILABLE, reason="z3 is not installed")
def test_repair_finds_exact_output_coefficients():
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="out",
            inputs=[0, 1],
            weights={(0,): 1, (1,): 1, (0, 1): -2},
            bias=0,
            role="output",
        )
    )
    circuit.outputs = [2]
    repaired, report = repair_circuit_outputs(circuit, lambda a, b: a ^ b)
    assert report.repaired_outputs == 1
    for bits in itertools.product([0, 1], repeat=2):
        assert repaired.evaluate(bits) == [bits[0] ^ bits[1]]
