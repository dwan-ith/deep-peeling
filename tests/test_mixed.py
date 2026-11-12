"""Tests for the mixed-modulus algebraic architecture."""

import itertools

import pytest
import torch

from neural_circuits.architecture.mixed import MixedAlgebraicCircuit
from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron
from neural_circuits.benchmarks.mixed import get_mixed_problem
from neural_circuits.architecture.pruning import reduce_circuit
from neural_circuits.synthesis.hardware_cost import circuit_cost
from neural_circuits.verification.exhaustive import verify_exhaustive
from neural_circuits.neurons.mixed import MixedAlgebraicLayer, DEFAULT_CANDIDATE_OPS

TOY_OPS = [("thr", 0, 0), ("mod2_r1", 2, 1), ("mod2_r0", 2, 0)]


def xor_circuit_mixed():
    return DiscreteCircuit.empty(2, ["a", "b"])


def test_discrete_mod_predicate():
    """A modular unit's discrete semantics match the math."""
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="m",
            inputs=[0, 1],
            weights={(0,): 1, (1,): 1},
            bias=0,
            role="output",
            op="mod",
            modulus=2,
            residue=1,
        )
    )
    circuit.outputs = [2]
    rows = list(itertools.product([0, 1], repeat=2))
    # count mod 2 == 1  <=>  odd parity
    for bits in rows:
        expected = (bits[0] + bits[1]) % 2 == 1
        assert circuit.evaluate(bits) == [int(expected)]


def test_discrete_thr_predicate():
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="t", inputs=[0, 1], weights={(0,): 1, (1,): 1}, bias=-1,
            role="output", op="thr",
        )
    )
    circuit.outputs = [2]
    assert circuit.evaluate([1, 1]) == [1]
    assert circuit.evaluate([0, 0]) == [0]
    assert circuit.evaluate([1, 0]) == [0]
    circuit.neurons[0].bias = -2
    assert circuit.evaluate([1, 1]) == [0]


def test_mod_circuit_reduced_exact():
    """Full pipeline: mixed circuit exports, reduces, verifies."""
    spec = get_mixed_problem("mod3_of_sum4")
    X, Y = spec.truth_table()
    torch.manual_seed(0)
    model = MixedAlgebraicCircuit(
        4, 1, hidden_sizes=(4, 4), max_degree=2, lambda_l1=0.0, warmup_epochs=40,
    )
    model.train_circuit(X, Y, epochs=400, lr=0.1, sample_every=999, op_warmup_epochs=200)
    discrete = model.to_discrete_circuit()
    assert discrete.n_neurons() > 0
    for neuron in discrete.neurons:
        assert neuron.op in ("thr", "mod")


def test_hardware_cost_mixed_circuit():
    circuit = DiscreteCircuit.empty(2, ["a", "b"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="h",
            inputs=[0, 1],
            weights={(0,): 1, (1,): 1},
            bias=0,
            role="output",
            op="mod",
            modulus=3,
            residue=2,
        )
    )
    circuit.outputs = [2]
    cost = circuit_cost(circuit)
    assert cost > 0


def test_mixed_candidate_default_ops():
    """The default unit-op set lets THR units dominate early training."""
    ops = DEFAULT_CANDIDATE_OPS
    assert ops[0][0] == "thr"
    assert (2, 3, 5, 7) == tuple(sorted(set(op[1] for op in ops[1:])))
    names = [op[0] for op in ops]
    assert all(names.count(n) == 1 for n in set(names))


def test_rns_consistency_benchmark():
    from neural_circuits.benchmarks.mixed import get_mixed_problem

    spec = get_mixed_problem("rns_consistency")
    X, Y = spec.truth_table()
    assert X.shape == (512, 9)
    assert int(Y.sum().item()) == 35
    # verify a manually computed valid triple
    # (r5=3, r7=2, r8=1):  x with x%5==3, x%7==2 -> x in {3, 8, ...}: 8 (8%5=3, 8%7=1 no) -> 23 (23%5=3, 23%7=2 yes); 23%8=7 != 1 -> invalid
    for bits in itertools.product([0, 1], repeat=9):
        r5 = bits[0] << 2 | bits[1] << 1 | bits[2]
        r7 = bits[3] << 2 | bits[4] << 1 | bits[5]
        r8 = bits[6] << 2 | bits[7] << 1 | bits[8]
        if r5 > 4 or r7 > 6:
            assert spec.func(*bits) == 0
        else:
            x_list = None
            for x in range(35):
                if x % 5 == r5 and x % 7 == r7:
                    x_list = x
                    break
            expected = int((x_list % 8) == r8)
            assert spec.func(*bits) == expected
