"""
Run the whole benchmark suite and print a report.

Run directly (``python experiments/legacy/evaluator.py``).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_circuits.benchmarks.boolean_functions import BOOLEAN_PROBLEMS
from neural_circuits.benchmarks.comparisons import evaluate_problem

SEEDS = (0, 1, 2)
EPOCHS = 300


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("Running the full benchmark suite...", flush=True)

    results = []
    for spec in BOOLEAN_PROBLEMS.values():
        results.append(evaluate_problem(spec, seeds=SEEDS, epochs=EPOCHS))

    print("\n" + "=" * 96)
    print(
        f"{'PROBLEM':<28} | {'PERCEPTRON':>10} | {'MLP':>8} | "
        f"{'POLY NEURON':>11} | {'COMPOSITIONAL':>13} | {'MINIMAL':>8}"
    )
    print("=" * 96)

    for r in results:
        models = r["models"]
        name = r["problem"]["name"][:28]

        def rate(key):
            entry = models.get(key, {})
            value = entry.get("success_rate")
            return f"{value * 100:.0f}%" if value is not None else "-"

        minimal = models.get("minimal_threshold", {})
        min_terms = minimal.get("min_terms")
        print(
            f"{name:<28} | {rate('linear_perceptron'):>10} | {rate('standard_mlp'):>8} | "
            f"{rate('polynomial_neuron'):>11} | {rate('compositional_circuit'):>13} | "
            f"{(str(min_terms) if min_terms else '-'):>8}"
        )
    print("=" * 96)
    print("Success rate = fraction of seeds whose circuit was *proved* equivalent.")

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved benchmark_results.json successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
