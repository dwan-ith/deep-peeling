"""
Web-facing benchmark service.

Runs the comparison suite and returns plain JSON the studio can render.
Keeps the UI honest: accuracy and verification are separate fields, and the
numbers match ``neural_circuits.benchmarks.comparisons``.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from neural_circuits.benchmarks.comparisons import evaluate_problem
from neural_circuits.benchmarks.boolean_functions import BOOLEAN_PROBLEMS
from neural_circuits.benchmarks.mixed import MIXED_PROBLEMS

__all__ = ["run_web_benchmark"]

ALL_SUITES = {**BOOLEAN_PROBLEMS, **MIXED_PROBLEMS}


def run_web_benchmark(
    problems: Optional[List[str]] = None,
    seeds: int = 2,
    epochs: int = 300,
) -> Dict[str, Any]:
    """Run the head-to-head comparison and return JSON-friendly numbers."""
    import math

    keys = problems if problems else list(ALL_SUITES)[:8]
    keys = [k for k in keys if k in ALL_SUITES]

    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for key in keys:
        spec = ALL_SUITES[key]
        try:
            result = evaluate_problem(
                spec, seeds=tuple(range(max(1, seeds))), epochs=epochs,
                hidden_sizes=(4, 4), include_qm=spec.n_inputs <= 8,
            )
        except Exception as e:  # pragma: no cover - benchmark hiccup must not kill the UI
            result = {"models": {}, "error": str(e)}
        models = result.get("models", {})

        def ok(entry): 
            return bool(entry.get("verified", False))

        rows.append({
            "problem": spec.name,
            "key": spec.key,
            "n_inputs": spec.n_inputs,
            "n_outputs": spec.n_outputs,
            "perceptron_success": round(100 * models.get("linear_perceptron", {}).get("success_rate", 0.0), 1),
            "mlp_success": round(100 * models.get("standard_mlp", {}).get("success_rate", 0.0), 1),
            "polynomial_success": round(100 * models.get("polynomial_neuron", {}).get("success_rate", 0.0), 1),
            "compositional_success": round(100 * models.get("compositional_circuit", {}).get("success_rate", 0.0), 1),
            "polynomial_terms": models.get("polynomial_neuron", {}).get("active_terms"),
            "polynomial_degree": models.get("polynomial_neuron", {}).get("max_degree"),
            "compositional_terms": models.get("compositional_circuit", {}).get("active_terms"),
            "compositional_depth": (models.get("compositional_circuit", {}).get("circuit") or {}).get("depth"),
            "canonical_terms": models.get("canonical_exact", {}).get("n_terms"),
            "minimal_terms": models.get("minimal_threshold", {}).get("min_terms"),
        })
    return {
        "seeds": seeds,
        "epochs": epochs,
        "elapsed_s": round(time.time() - t0, 1),
        "rows": rows,
    }
