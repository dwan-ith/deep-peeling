"""Synthesis: exact integer extraction, gate compilation, export."""

from neural_circuits.synthesis.circuit_export import (
    RepairReport,
    compile_baselines,
    compile_function,
    repair_circuit_outputs,
)
from neural_circuits.synthesis.discretization import (
    DiscretizationResult,
    candidate_supports,
    extract_integer_coefficients,
    snap_to_half_integers,
    snap_to_integers,
    solve_integer_coefficients,
)
from neural_circuits.synthesis.gate_synthesis import (
    GateNetwork,
    GateNode,
    compile_circuit_function,
    quine_mccluskey,
    synthesize_algebraic,
    synthesize_boolean,
)

__all__ = [
    "DiscretizationResult",
    "extract_integer_coefficients",
    "solve_integer_coefficients",
    "candidate_supports",
    "snap_to_integers",
    "snap_to_half_integers",
    "GateNetwork",
    "GateNode",
    "synthesize_algebraic",
    "synthesize_boolean",
    "quine_mccluskey",
    "compile_circuit_function",
    "compile_baselines",
    "compile_function",
    "repair_circuit_outputs",
    "RepairReport",
]
