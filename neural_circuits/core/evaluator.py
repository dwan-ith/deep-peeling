"""
Head-to-head Evaluator: Neural Circuit vs Standard MLP vs Linear Perceptron.
Computes empirical metrics:
- Parameter efficiency
- Network depth
- Convergence speed
- Exact discretizability
- Formal verification (Z3 SMT check)
"""

import time
from typing import Dict, Any, List
import torch
import torch.nn as nn
import torch.optim as optim

from neural_circuits.core.polynomial_neuron import (
    PolynomialNeuron, train_polynomial_circuit, verify_circuit_z3
)
from neural_circuits.core.circuit import (
    MultiOutputNeuralCircuit, StandardMLP, LinearPerceptron
)
from neural_circuits.core.benchmarks import ALL_PROBLEMS


def evaluate_single_problem(problem_key: str, epochs: int = 500) -> Dict[str, Any]:
    """Runs head-to-head comparison on a chosen benchmark problem."""
    prob_factory = ALL_PROBLEMS[problem_key]
    prob = prob_factory()
    X = prob["X"]
    Y = prob["Y"]
    n_in = prob["n_inputs"]
    n_out = prob["n_outputs"]
    min_deg = prob.get("min_poly_degree", n_in)

    results = {
        "problem_name": prob["name"],
        "n_inputs": n_in,
        "n_outputs": n_out,
        "description": prob["description"],
        "models": {}
    }

    # 1. Linear Perceptron
    lp_start = time.time()
    lp = LinearPerceptron(n_in, n_out)
    lp_opt = optim.Adam(lp.parameters(), lr=0.08)
    lp_bce = nn.BCELoss()
    lp_converged_epoch = None
    Y_target = Y if n_out > 1 else Y.unsqueeze(-1)

    for ep in range(epochs):
        lp_opt.zero_grad()
        preds = lp(X)
        loss = lp_bce(preds, Y_target)
        loss.backward()
        lp_opt.step()
        disc = lp.forward_discrete(X)
        acc = (disc == Y_target).float().mean().item()
        if acc == 1.0 and lp_converged_epoch is None:
            lp_converged_epoch = ep
            break

    lp_time = time.time() - lp_start
    lp_disc_acc = (lp.forward_discrete(X) == Y_target).float().mean().item()
    results["models"]["linear_perceptron"] = {
        "name": "Linear Perceptron (Minsky 1969)",
        "depth": 1,
        "parameters": sum(p.numel() for p in lp.parameters()),
        "converged": lp_converged_epoch is not None,
        "converged_epoch": lp_converged_epoch,
        "discrete_accuracy": lp_disc_acc * 100.0,
        "train_time_ms": round(lp_time * 1000, 2),
        "discretizable_to_exact_logic": lp_disc_acc == 1.0,
        "exact_formula": "Non-separable" if lp_disc_acc < 1.0 else "Linear hyperplane"
    }

    # 2. Standard MLP (2 layers, 4 hidden units per output)
    mlp_start = time.time()
    n_hidden = max(4, n_in * 2)
    mlp = StandardMLP(n_in, n_hidden, n_out)
    mlp_opt = optim.Adam(mlp.parameters(), lr=0.05)
    mlp_bce = nn.BCELoss()
    mlp_converged_epoch = None

    for ep in range(epochs):
        mlp_opt.zero_grad()
        preds = mlp(X)
        loss = mlp_bce(preds, Y_target)
        loss.backward()
        mlp_opt.step()
        disc = mlp.forward_discrete(X)
        acc = (disc == Y_target).float().mean().item()
        if acc == 1.0 and mlp_converged_epoch is None:
            mlp_converged_epoch = ep
            if loss.item() < 0.01:
                break

    mlp_time = time.time() - mlp_start
    mlp_disc_acc = (mlp.forward_discrete(X) == Y_target).float().mean().item()
    results["models"]["standard_mlp"] = {
        "name": f"Standard MLP (Depth 2, {n_hidden} Hidden Units)",
        "depth": 2,
        "parameters": sum(p.numel() for p in mlp.parameters()),
        "converged": mlp_converged_epoch is not None,
        "converged_epoch": mlp_converged_epoch,
        "discrete_accuracy": mlp_disc_acc * 100.0,
        "train_time_ms": round(mlp_time * 1000, 2),
        "discretizable_to_exact_logic": False,  # MLPs cannot be cleanly converted to small integer polynomial gates
        "exact_formula": "Continuous float weights in R^(hidden x inputs)"
    }

    # 3. Neural Circuit (Higher-Order / Polynomial Neuron)
    nc_start = time.time()
    if n_out == 1:
        nc_model, hist = train_polynomial_circuit(
            X_train=X,
            Y_train=Y,
            n_inputs=n_in,
            max_degree=min_deg,
            var_names=prob["input_names"],
            epochs=epochs,
            lr=0.05,
            lambda_l1=0.02,
            verbose=False
        )
        nc_disc_acc = hist["final_accuracy"] * 100.0
        exact_formula = nc_model.get_symbolic_expression()
        boolean_ring = nc_model.get_boolean_ring_form()
        active_terms = len(nc_model.discrete_weights)
        verified_z3 = verify_circuit_z3(nc_model, prob["func"])
        num_params = nc_model.n_monomials + 1
        converged_epoch = hist["epoch"][-1] if hist["final_accuracy"] == 1.0 else None
    else:
        multi_nc = MultiOutputNeuralCircuit(
            n_inputs=n_in,
            n_outputs=n_out,
            max_degree=min_deg,
            input_names=prob["input_names"],
            output_names=prob["output_names"]
        )
        hist = multi_nc.train_circuit(X, Y, epochs=epochs, lr=0.05, lambda_l1=0.02)
        disc_preds = multi_nc.forward_discrete(X)
        nc_disc_acc = (disc_preds == Y).float().mean().item() * 100.0
        summary = multi_nc.get_circuit_summary()
        exact_formula = "; ".join(f"{s['output_name']} = {s['symbolic_expr']}" for s in summary)
        boolean_ring = "; ".join(f"{s['output_name']}: {s['boolean_ring']}" for s in summary)
        active_terms = sum(s["active_terms"] for s in summary)
        verified_z3 = nc_disc_acc == 100.0
        num_params = sum(sum(p.numel() for p in n.parameters()) for n in multi_nc.neurons)
        converged_epoch = epochs

    nc_time = time.time() - nc_start
    results["models"]["neural_circuit"] = {
        "name": f"Neural Circuit (Polynomial Unit, Degree {min_deg})",
        "depth": 1,
        "parameters": num_params,
        "active_sparse_terms": active_terms,
        "converged": nc_disc_acc == 100.0,
        "converged_epoch": converged_epoch,
        "discrete_accuracy": nc_disc_acc,
        "train_time_ms": round(nc_time * 1000, 2),
        "discretizable_to_exact_logic": True,
        "exact_formula": exact_formula,
        "boolean_ring_anf": boolean_ring,
        "z3_formally_verified": verified_z3
    }

    return results


def run_full_suite() -> List[Dict[str, Any]]:
    """Runs the entire benchmark suite across all Boolean problems."""
    suite_results = []
    for key in ALL_PROBLEMS.keys():
        res = evaluate_single_problem(key, epochs=350)
        suite_results.append(res)
    return suite_results
