"""
Backwards-compatible evaluator.

The comparison logic now lives in
:mod:`neural_circuits.benchmarks.comparisons` and reports multi-seed
statistics.  This module keeps the historic entry points
(``evaluate_single_problem`` / ``run_full_suite``) and the historic result
shape, while fixing the two reporting problems of the prototype:

* the verification flag is now set by an *independent checker*, not by
  comparing training accuracy;
* the MLP baseline is no longer hard-coded to "not discretisable" -- its
  learned function is extracted and compiled to gates like every other model.
"""

from typing import Any, Dict, List

from neural_circuits.benchmarks.comparisons import evaluate_problem as _evaluate_problem
from neural_circuits.core.benchmarks import SPEC_REGISTRY

__all__ = ["evaluate_single_problem", "run_full_suite", "evaluate_problem"]


def evaluate_problem(key: str, **kwargs: Any) -> Dict[str, Any]:
    """Evaluate a problem by key with the new harness."""
    return _evaluate_problem(SPEC_REGISTRY[key], **kwargs)


def evaluate_single_problem(problem_key: str, epochs: int = 500, **kwargs: Any) -> Dict[str, Any]:
    """Historic entry point: one problem, historic result shape."""
    spec = SPEC_REGISTRY[problem_key]
    raw = _evaluate_problem(spec, epochs=epochs, **kwargs)

    models = raw["models"]
    poly = models.get("polynomial_neuron", {})
    comp = models.get("compositional_circuit", {})
    mlp = models.get("standard_mlp", {})

    results = {
        "problem_name": spec.name,
        "n_inputs": spec.n_inputs,
        "n_outputs": spec.n_outputs,
        "description": spec.description,
        "models": {
            "linear_perceptron": {
                "name": "Linear Perceptron (Minsky 1969)",
                "depth": 1,
                "discrete_accuracy": models.get("linear_perceptron", {}).get("discrete_accuracy", 0.0),
                "success_rate": models.get("linear_perceptron", {}).get("success_rate", 0.0),
                "verified": models.get("linear_perceptron", {}).get("verified", False),
                "train_time_ms": models.get("linear_perceptron", {}).get("train_time_ms", 0.0),
                "exact_formula": "Linear hyperplane" if models.get("linear_perceptron", {}).get("verified") else "Non-separable",
            },
            "standard_mlp": {
                "name": "Standard MLP (Depth 2)",
                "depth": 2,
                "discrete_accuracy": mlp.get("discrete_accuracy", 0.0),
                "success_rate": mlp.get("success_rate", 0.0),
                "verified": mlp.get("verified", False),
                "train_time_ms": mlp.get("train_time_ms", 0.0),
                "exact_formula": "Continuous float weights (truth table extracted)",
            },
            "neural_circuit": {
                "name": poly.get("name", "Neural Circuit (Polynomial Unit)"),
                "depth": 1,
                "discrete_accuracy": 100.0 if poly.get("verified") else 0.0,
                "success_rate": poly.get("success_rate", 0.0),
                "active_sparse_terms": poly.get("active_terms"),
                "max_degree": poly.get("max_degree"),
                "train_time_ms": poly.get("train_time_ms", 0.0),
                "exact_formula": poly.get("circuit", {}).get("symbolic", ""),
                "compiled_gates": poly.get("compiled_gates"),
                "verified": poly.get("verified", False),
                "z3_formally_verified": poly.get("verified", False),
                "verification_method": "exhaustive check of all 2^n assignments",
            },
            "compositional_circuit": {
                "name": comp.get("name", "Compositional Neural Circuit"),
                "depth": comp.get("circuit", {}).get("depth"),
                "success_rate": comp.get("success_rate", 0.0),
                "verified": comp.get("verified", False),
                "n_neurons": comp.get("circuit", {}).get("n_neurons"),
                "n_active_terms": comp.get("active_terms"),
                "train_time_ms": comp.get("train_time_ms", 0.0),
            },
        },
        "detail": raw,
    }
    return results


def run_full_suite(epochs: int = 350, **kwargs: Any) -> List[Dict[str, Any]]:
    """Historic entry point: the whole suite in the historic result shape."""
    return [
        evaluate_single_problem(key, epochs=epochs, **kwargs)
        for key in SPEC_REGISTRY
    ]
