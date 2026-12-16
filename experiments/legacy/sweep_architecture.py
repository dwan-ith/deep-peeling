"""Sweep the compositional architecture on a hard multi-output problem."""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from neural_circuits.architecture.circuit import CompositionalNeuralCircuit  # noqa: E402
from neural_circuits.core.benchmarks import SPEC_REGISTRY  # noqa: E402
from neural_circuits.verification.exhaustive import verify_exhaustive  # noqa: E402


def sweep(key="ripple_add4"):
    spec = SPEC_REGISTRY[key]
    X, Y = spec.truth_table()
    print(f"{key}: {X.shape[0]} rows, {spec.n_outputs} outputs")

    configs = [
        # hidden, degree, fan_in, lr, epochs
        ((8, 8), 2, 8, 0.1, 1000),
        ((6, 6), 2, 8, 0.1, 1000),
        ((8, 8), 3, 8, 0.1, 1000),
        ((10, 10), 2, 8, 0.1, 1200),
        ((8, 8), 2, 6, 0.1, 1000),
        ((4,), 3, 8, 0.1, 1000),
    ]
    for hidden, degree, fan_in, lr, epochs in configs:
        t0 = time.time()
        torch.manual_seed(0)
        model = CompositionalNeuralCircuit(
            n_inputs=spec.n_inputs,
            n_outputs=spec.n_outputs,
            hidden_sizes=hidden,
            max_degree=degree,
            input_names=spec.input_names,
            output_names=spec.output_names,
            lambda_l1=0.002,
            warmup_epochs=60,
        )
        hist = model.train_circuit(X, Y, epochs=epochs, lr=lr)
        circuit = model.to_discrete_circuit()
        ver = verify_exhaustive(circuit, spec.func)
        print(
            f"  hidden={hidden} deg={degree} fan_in={fan_in} lr={lr} ep={epochs}: "
            f"train_acc={hist['final_accuracy']:.3f} exact={ver.equivalent} "
            f"terms={circuit.n_active_terms()} ({time.time() - t0:.0f}s)"
        )


if __name__ == "__main__":
    sweep(sys.argv[1] if len(sys.argv) > 1 else "ripple_add4")
