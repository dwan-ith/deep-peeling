"""Benchmark problems and the multi-seed comparison harness."""

from neural_circuits.benchmarks.arithmetic import (
    ARITHMETIC_PROBLEMS,
    get_arithmetic_problem,
)
from neural_circuits.benchmarks.boolean_functions import (
    BOOLEAN_PROBLEMS,
    get_problem,
    random_boolean_spec,
)
from neural_circuits.benchmarks.comparisons import evaluate_problem, run_suite
from neural_circuits.benchmarks.spec import ProblemSpec, generate_truth_table

__all__ = [
    "ProblemSpec",
    "generate_truth_table",
    "BOOLEAN_PROBLEMS",
    "get_problem",
    "random_boolean_spec",
    "ARITHMETIC_PROBLEMS",
    "get_arithmetic_problem",
    "evaluate_problem",
    "run_suite",
]
