"""Experiment: direct polynomial units vs. a compositional circuit.

The direct model gives every output bit its own polynomial over the raw
inputs.  The compositional model lets neurons compute intermediate results
and share them.  On a 4-bit ripple-carry adder the question is concrete:
does composition produce a smaller circuit than one big polynomial per
output?
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from neural_circuits.architecture.circuit import (  # noqa: E402
    CompositionalNeuralCircuit,
    MultiOutputNeuralCircuit,
)
from neural_circuits.architecture.pruning import reduce_circuit
from neural_circuits.core.benchmarks import SPEC_REGISTRY
from neural_circuits.synthesis.circuit_export import repair_circuit_outputs
from neural_circuits.verification.exhaustive import verify_exhaustive


def run(key: str = "ripple_add4", seeds=(0, 1, 2), epochs: int = 500):
    spec = SPEC_REGISTRY[key]
    X, Y = spec.truth_table()
    print(f"=== {spec.name}  ({spec.n_inputs} inputs, {spec.n_outputs} outputs, {X.shape[0]} rows)")

    # ---- direct: one polynomial unit per output bit ----------------------
    print("\n-- direct multi-output polynomial model --")
    for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        direct = MultiOutputNeuralCircuit(
            spec.n_inputs,
            spec.n_outputs,
            max_degree=4,
            input_names=spec.input_names,
            output_names=spec.output_names,
        )
        direct.train_circuit(X, Y, epochs=epochs, lr=0.05, lambda_l1=0.02)

        circuit = direct.to_discrete_circuit()
        ver = verify_exhaustive(circuit, spec.func)
        print(
            f"   seed {seed}: exact={ver.equivalent} terms={circuit.n_active_terms()} "
            f"neurons={circuit.n_neurons()} depth={circuit.depth()} "
            f"max|c|={circuit.max_abs_coeff()} ({time.time() - t0:.0f}s)"
        )

    # ---- compositional ----------------------------------------------------
    print("\n-- compositional circuit --")
    for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        model = CompositionalNeuralCircuit(
            n_inputs=spec.n_inputs,
            n_outputs=spec.n_outputs,
            hidden_sizes=(6, 6),
            max_degree=2,
            input_names=spec.input_names,
            output_names=spec.output_names,
            lambda_l1=0.002,
            warmup_epochs=60,
        )
        hist = model.train_circuit(X, Y, epochs=epochs, lr=0.1)
        circuit = model.to_discrete_circuit()
        repaired, _ = repair_circuit_outputs(circuit, spec.func)
        reduced, _ = reduce_circuit(repaired, spec.func)
        ver = verify_exhaustive(reduced, spec.func)
        print(
            f"   seed {seed}: exact={ver.equivalent} terms={reduced.n_active_terms()} "
            f"neurons={reduced.n_neurons()} wires={reduced.n_connections()} "
            f"depth={reduced.depth()} max|c|={reduced.max_abs_coeff()} "
            f"({time.time() - t0:.0f}s)"
        )


if __name__ == "__main__":
    import sys

    run(sys.argv[1] if len(sys.argv) > 1 else "ripple_add4")
