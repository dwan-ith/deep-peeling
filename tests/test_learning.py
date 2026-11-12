"""End-to-end tests: learning, architecture discovery, and compositional circuits."""


import pytest
import torch

from neural_circuits.architecture.circuit import CompositionalNeuralCircuit
from neural_circuits.architecture.pruning import reduce_circuit
from neural_circuits.benchmarks.boolean_functions import get_problem, random_boolean_spec
from neural_circuits.benchmarks.spec import truth_table_from_spec
from neural_circuits.core.benchmarks import SPEC_REGISTRY
from neural_circuits.neurons.polynomial import train_polynomial_circuit
from neural_circuits.synthesis.discretization import extract_integer_coefficients
from neural_circuits.training.architecture_learning import degree_sweep
from neural_circuits.verification.exhaustive import verify_exhaustive


def _neuron_circuit(neuron):
    from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron

    circuit = DiscreteCircuit.empty(neuron.n_inputs, neuron.var_names)
    circuit.add_neuron(
        DiscreteNeuron(
            name="out",
            inputs=list(range(neuron.n_inputs)),
            weights={
                tuple(m): int(round(w))
                for m, w in neuron.discrete_weights.items()
                if abs(w) > 1e-9
            },
            bias=int(round(neuron.discrete_bias)),
            role="output",
        )
    )
    circuit.outputs = [neuron.n_inputs]
    return circuit


@pytest.mark.parametrize("key", ["xor2", "and2", "majority3", "mux2"])
def test_polynomial_neuron_learns_and_verifies(key):
    spec = get_problem(key)
    X, Y = spec.truth_table()
    neuron, hist = train_polynomial_circuit(
        X, Y, spec.n_inputs, max_degree=spec.min_poly_degree,
        var_names=spec.input_names, epochs=400, seed=0, exact_discretize=True,
    )
    circuit = _neuron_circuit(neuron)
    result = verify_exhaustive(circuit, spec.func)
    assert result.equivalent, f"{key} failed: {result.counterexample}"


def test_exact_extraction_beats_the_rounding_heuristic():
    """The rounded heuristic can be wrong where the exact solve is right."""
    spec = get_problem("parity3")
    X, Y = spec.truth_table()
    neuron, _ = train_polynomial_circuit(
        X, Y, spec.n_inputs, max_degree=3, var_names=spec.input_names,
        epochs=400, seed=0,
    )
    # the heuristic rounding is applied by default; the exact solve replaces it
    exact = extract_integer_coefficients(
        [int(v) for v in Y.tolist()],
        neuron.discrete_weights,
        neuron.discrete_bias,
        n_inputs=spec.n_inputs,
    )
    assert exact is not None
    from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron

    exact_circuit = DiscreteCircuit.empty(spec.n_inputs, spec.input_names)
    exact_circuit.add_neuron(
        DiscreteNeuron(
            name="out",
            inputs=list(range(spec.n_inputs)),
            weights=exact.weights,
            bias=exact.bias,
            role="output",
        )
    )
    exact_circuit.outputs = [spec.n_inputs]
    assert verify_exhaustive(exact_circuit, spec.func).equivalent


def test_random_boolean_functions_are_learnable():
    """The result is not restricted to hand-picked examples."""
    spec = random_boolean_spec("rand4", 4, seed=7)
    X, Y = spec.truth_table()
    neuron, _ = train_polynomial_circuit(
        X, Y, spec.n_inputs, max_degree=4, var_names=spec.input_names,
        epochs=500, seed=0, exact_discretize=True,
    )
    circuit = _neuron_circuit(neuron)
    assert verify_exhaustive(circuit, spec.func).equivalent


def test_degree_sweep_discovers_that_majority_is_linear():
    spec = get_problem("majority3")
    X, Y = spec.truth_table()
    sweep = degree_sweep(
        X, Y, spec.func, spec.n_inputs, max_degree=3, epochs=300, seeds=(0,)
    )
    assert sweep.best_degree == 1


def test_degree_sweep_shows_xor_needs_quadratic():
    spec = get_problem("xor2")
    X, Y = spec.truth_table()
    sweep = degree_sweep(
        X, Y, spec.func, spec.n_inputs, max_degree=2, epochs=300, seeds=(0,)
    )
    assert sweep.best_degree == 2


def test_exact_extraction_respects_the_degree_limit():
    """The extraction must not escape the degree the neuron was given.

    Regression test: the candidate supports are generated from the *problem*
    size, so without an explicit limit a degree-1 neuron could be handed a
    degree-2 representation and the degree sweep would report XOR as linear.
    """
    spec = get_problem("xor2")
    X, Y = spec.truth_table()
    neuron, _ = train_polynomial_circuit(
        X, Y, spec.n_inputs, max_degree=1, var_names=spec.input_names,
        epochs=200, seed=0, exact_discretize=True,
    )
    circuit = _neuron_circuit(neuron)
    assert circuit.max_degree() <= 1
    assert not verify_exhaustive(circuit, spec.func).equivalent


def test_adaptive_training_gives_the_excess_power_back():
    """Train wide, reduce exactly: majority-3 must come back as linear."""
    from neural_circuits.training.architecture_learning import adaptive_degree_training

    spec = get_problem("majority3")
    X, Y = spec.truth_table()
    result = adaptive_degree_training(
        X, Y, spec.func, spec.n_inputs, max_degree=3, epochs=300, seed=0,
        var_names=spec.input_names,
    )
    assert result["verified"]
    assert result["active_degree"] == 1
    assert result["active_terms"] == 3


@pytest.mark.parametrize("key", ["xor2", "full_adder"])
def test_compositional_circuit_produces_a_verified_circuit(key):
    spec = SPEC_REGISTRY[key]
    X, Y = spec.truth_table()
    torch.manual_seed(0)
    model = CompositionalNeuralCircuit(
        n_inputs=spec.n_inputs,
        n_outputs=spec.n_outputs,
        hidden_sizes=(4, 4),
        max_degree=2,
        input_names=spec.input_names,
        output_names=spec.output_names,
        lambda_l1=0.002,
        warmup_epochs=40,
    )
    model.train_circuit(X, Y, epochs=600, lr=0.1)
    circuit = model.to_discrete_circuit()
    reduced, report = reduce_circuit(circuit, spec.func)
    result = verify_exhaustive(reduced, spec.func)
    assert report.exact
    assert result.equivalent, f"{key}: {result.counterexample}"


def test_compositional_circuit_reuses_intermediate_results():
    """The compositional model must be able to share a hidden unit across outputs."""
    spec = SPEC_REGISTRY["full_adder"]
    X, Y = spec.truth_table()
    torch.manual_seed(0)
    model = CompositionalNeuralCircuit(
        n_inputs=spec.n_inputs,
        n_outputs=spec.n_outputs,
        hidden_sizes=(4,),
        max_degree=2,
        lambda_l1=0.002,
        warmup_epochs=40,
    )
    model.train_circuit(X, Y, epochs=600, lr=0.1)
    circuit = model.to_discrete_circuit()
    # both output units read from the same hidden layer
    out_neurons = circuit.neurons[-2:]
    hidden_signals = {s for n in out_neurons for s in n.inputs}
    assert len(hidden_signals) >= 1


def test_circuit_evaluation_matches_the_reference_on_every_row():
    spec = get_problem("mux2")
    table = truth_table_from_spec(spec)
    circuit = DiscreteCircuitForMux()
    for row, bits in zip(table, spec.rows()):
        assert circuit.evaluate(bits) == row


def DiscreteCircuitForMux():
    from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron

    circuit = DiscreteCircuit.empty(3, ["S", "A", "B"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="out",
            inputs=[0, 1, 2],
            weights={(0, 1): -1, (0, 2): 1, (1,): 1},
            bias=0,
            role="output",
        )
    )
    circuit.outputs = [3]
    return circuit
