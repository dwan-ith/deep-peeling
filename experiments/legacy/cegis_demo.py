"""CEGIS on a hard problem: counterexample-guided synthesis.

The 4-bit ripple-carry adder is too hard for the compositional model to
learn in one shot from the full truth table.  CEGIS closes the loop: train,
verify, add the counterexample, retrain.
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from neural_circuits.architecture.circuit import CompositionalNeuralCircuit  # noqa: E402
from neural_circuits.core.benchmarks import SPEC_REGISTRY  # noqa: E402
from neural_circuits.synthesis.circuit_export import repair_circuit_outputs  # noqa: E402
from neural_circuits.training.cegis import run_cegis  # noqa: E402


def run(key="ripple_add4", iterations=6, epochs=500, hidden=(8, 8)):
    spec = SPEC_REGISTRY[key]
    X, Y = spec.truth_table()
    print(f"{spec.name}: {X.shape[0]} rows, {spec.n_outputs} outputs")

    def train_fn(Xs, Ys):
        torch.manual_seed(0)
        model = CompositionalNeuralCircuit(
            n_inputs=spec.n_inputs,
            n_outputs=spec.n_outputs,
            hidden_sizes=hidden,
            max_degree=2,
            input_names=spec.input_names,
            output_names=spec.output_names,
            lambda_l1=0.0,
            warmup_epochs=60,
        )
        hist = model.train_circuit(Xs, Ys, epochs=epochs, lr=0.1)
        return model, hist

    def to_circuit(model):
        circuit = model.to_discrete_circuit()
        repaired, _ = repair_circuit_outputs(circuit, spec.func)
        return repaired

    t0 = time.time()
    result = run_cegis(
        train_fn, X, Y, spec.func, to_circuit,
        max_iterations=iterations, initial_fraction=0.5, verbose=True,
    )
    print(f"\nverified={result.verified} iterations={result.iterations} "
          f"counterexamples={len(result.counterexamples)} ({time.time() - t0:.0f}s)")
    if result.circuit is not None:
        print("circuit:", result.circuit.summary())


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "ripple_add4")
