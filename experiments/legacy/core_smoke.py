"""
Smoke test: learn XOR from scratch and verify the result.

Run directly (``python experiments/legacy/core_smoke.py``).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from neural_circuits.core.benchmarks import get_problem_dict
from neural_circuits.neurons.polynomial import train_polynomial_circuit
from neural_circuits.verification.exhaustive import verify_exhaustive
from neural_circuits.verification.z3_verifier import verify_circuit_z3


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("PyTorch loaded:", torch.__version__, flush=True)

    prob = get_problem_dict("xor2")
    print(f"Problem: {prob['name']}", flush=True)

    model, hist = train_polynomial_circuit(
        X_train=prob["X"],
        Y_train=prob["Y"],
        n_inputs=prob["n_inputs"],
        max_degree=2,
        var_names=prob["input_names"],
        epochs=400,
        lr=0.05,
        lambda_l1=0.01,
        seed=0,
        exact_discretize=True,
        verbose=True,
    )

    print("\nFinal Results")
    print("  discrete accuracy :", hist["final_accuracy"] * 100, "%")
    print("  symbolic form     :", hist["symbolic_expr"])
    print("  algebraic normal  :", hist["boolean_ring"])
    print("  active terms      :", hist["active_terms"], "degree", hist["active_degree"])

    from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron

    circuit = DiscreteCircuit.empty(prob["n_inputs"], prob["input_names"])
    circuit.add_neuron(
        DiscreteNeuron(
            name="xor_out",
            inputs=list(range(prob["n_inputs"])),
            weights={
                tuple(m): int(round(w))
                for m, w in model.discrete_weights.items()
                if abs(w) > 1e-9
            },
            bias=int(round(model.discrete_bias)),
            role="output",
        )
    )
    circuit.outputs = [prob["n_inputs"]]

    exhaustive = verify_exhaustive(circuit, prob["func"])
    smt = verify_circuit_z3(circuit, prob["func"])
    print("  exhaustive check  :", exhaustive.equivalent, exhaustive.detail)
    print("  z3 miter          :", smt.solver_status, "-", smt.detail)

    assert exhaustive.equivalent, "the learned circuit is not equivalent"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
