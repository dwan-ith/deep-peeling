import sys
import io
sys.stdout.reconfigure(encoding='utf-8')
print("Python started...", flush=True)

import torch
print(f"PyTorch loaded: {torch.__version__}", flush=True)

from neural_circuits.core.benchmarks import get_xor_problem
from neural_circuits.core.polynomial_neuron import train_polynomial_circuit, verify_circuit_z3

prob = get_xor_problem()
print(f"Problem: {prob['name']}", flush=True)

model, hist = train_polynomial_circuit(
    X_train=prob["X"],
    Y_train=prob["Y"],
    n_inputs=prob["n_inputs"],
    max_degree=2,
    var_names=prob["input_names"],
    epochs=300,
    lr=0.08,
    lambda_l1=0.01,
    verbose=True
)

print("\nFinal Results:")
print("Discrete Accuracy:", hist["final_accuracy"] * 100, "%")
print("Symbolic Expression:", hist["symbolic_expr"])
print("Boolean Ring / ANF:", hist["boolean_ring"])
print("Discrete Parameters:", hist["discrete_info"])

verified = verify_circuit_z3(model, prob["func"])
print("Z3 Verified:", verified)
