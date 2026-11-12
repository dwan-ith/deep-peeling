"""
Repairing and compiling learned circuits.

Two capabilities live here:

``repair_circuit_outputs``
    Given a *learned topology* (which neurons exist and which wires connect
    them), solve exactly for the integer coefficients of the output units.
    The structure comes from gradient descent; the coefficients come from an
    exact integer-arithmetic solve.  This separates "what the circuit looks
    like" from "what the circuit computes", and removes the approximation
    introduced by rounding continuous weights.

``compile_function``
    Compile the function that a circuit realises into a gate-level network,
    so that a learned circuit and a classical minimised circuit can be
    compared on the same metric (gate count and depth).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from neural_circuits.architecture.topology import DiscreteCircuit
from neural_circuits.synthesis.discretization import (
    Z3_AVAILABLE,
    solve_integer_coefficients,
)
from neural_circuits.synthesis.gate_synthesis import (
    GateNetwork,
    compile_circuit_function,
    quine_mccluskey,
    synthesize_algebraic,
    synthesize_boolean,
)

__all__ = [
    "RepairReport",
    "repair_circuit_outputs",
    "compile_function",
    "compile_baselines",
]


@dataclass
class RepairReport:
    """Outcome of repairing the coefficients of a learned circuit."""

    repaired_outputs: int = 0
    failed_outputs: int = 0
    method: str = ""

    def to_dict(self) -> dict:
        return {
            "repaired_outputs": self.repaired_outputs,
            "failed_outputs": self.failed_outputs,
            "method": self.method,
        }


def repair_circuit_outputs(
    circuit: DiscreteCircuit,
    target: Callable[..., object],
    max_coeff_abs: int = 64,
    timeout_ms: int = 0,
) -> Tuple[DiscreteCircuit, RepairReport]:
    """Solve for exact output coefficients of a learned circuit.

    The hidden part of the circuit is left untouched.  For each output unit
    the solver is given the *discrete* values of that unit's incoming
    signals and asked for integer weights and bias that reproduce the
    specification exactly.
    """
    report = RepairReport(method="z3-integer-linear" if Z3_AVAILABLE else "unavailable")
    if not Z3_AVAILABLE:  # pragma: no cover - depends on environment
        return circuit.clone(), report

    rows = list(itertools.product([0, 1], repeat=circuit.n_inputs))
    expected: List[List[int]] = []
    for bits in rows:
        raw = target(*bits)
        if isinstance(raw, (list, tuple)):
            expected.append([int(bool(v)) for v in raw])
        else:
            expected.append([int(bool(raw))])

    work = circuit.clone()
    signal_values = _signal_values_per_row(work, rows)

    for out_idx, signal in enumerate(work.outputs):
        neuron_idx = signal - work.n_inputs
        if neuron_idx < 0 or neuron_idx >= len(work.neurons):
            continue
        neuron = work.neurons[neuron_idx]
        column = [
            exp[out_idx] if out_idx < len(exp) else 0 for exp in expected
        ]
        input_values = [
            tuple(signal_values[row][neuron.inputs[pos]] for pos in range(len(neuron.inputs)))
            for row in range(len(rows))
        ]
        support = sorted(neuron.weights.keys()) or [(i,) for i in range(len(neuron.inputs))]
        solution = solve_integer_coefficients(
            input_values,
            column,
            support,
            max_coeff_abs=max_coeff_abs,
            timeout_ms=timeout_ms,
        )
        if solution is None:
            report.failed_outputs += 1
            continue
        bias, weights = solution
        neuron.bias = bias
        neuron.weights = weights
        report.repaired_outputs += 1

    return work, report


def _signal_values_per_row(
    circuit: DiscreteCircuit, rows: Sequence[Tuple[int, ...]]
) -> List[Dict[int, int]]:
    """Evaluate the circuit on every row, keeping all intermediate signals."""
    out: List[Dict[int, int]] = []
    for bits in rows:
        signals: Dict[int, int] = {i: int(b) for i, b in enumerate(bits)}
        for idx, neuron in enumerate(circuit.neurons):
            values = [signals[s] for s in neuron.inputs]
            signals[circuit.n_inputs + idx] = neuron.output_from_local(values)
        out.append(signals)
    return out


def compile_function(
    circuit: DiscreteCircuit, target: Optional[Callable[..., object]] = None
) -> Optional[GateNetwork]:
    """Compile the function realised by a circuit into gates."""
    if target is not None:
        rows = list(itertools.product([0, 1], repeat=circuit.n_inputs))
        table: List[int] = []
        for bits in rows:
            raw = target(*bits)
            value = raw[0] if isinstance(raw, (list, tuple)) else raw
            table.append(int(bool(value)))
    else:
        table = [row[0] for row in circuit.truth_table()]
    return compile_circuit_function(table, circuit.n_inputs)


def compile_baselines(
    truth_table: Sequence[int],
    n_inputs: int,
    include_qm: bool = True,
) -> Dict[str, Optional[GateNetwork]]:
    """Compile the classical baselines for a truth table.

    * ``algebraic`` -- AND/XOR/NOT network (Shannon expansion).
    * ``boolean``  -- AND/OR/NOT network (Shannon expansion, De Morgan).
    * ``qm``       -- minimal sum-of-products (Quine-McCluskey, exact).
    """
    out: Dict[str, Optional[GateNetwork]] = {
        "algebraic": synthesize_algebraic(truth_table, n_inputs),
        "boolean": synthesize_boolean(truth_table, n_inputs),
        "qm": None,
    }
    if include_qm:
        try:
            out["qm"] = quine_mccluskey(truth_table, n_inputs)
        except Exception:  # pragma: no cover - QM is best-effort
            out["qm"] = None
    return out
