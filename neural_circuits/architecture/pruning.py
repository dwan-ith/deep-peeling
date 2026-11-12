"""
Exactness-preserving structural reduction.

$L_1$ regularisation encourages sparse weights but proves nothing about
minimality.  This module provides the missing guarantee: a *reduction* of a
discrete circuit that is **verified to compute exactly the same function**
after every removal.

The reduction runs four passes, in this order, and repeats until nothing
changes:

1. **Monomial removal** -- drop a term if the circuit stays exact.
2. **Neuron silencing** -- force a hidden neuron to a constant 0 if the
   circuit stays exact (its consumers' contributions through that wire then
   vanish, which is what makes the wire removable).
3. **Wire removal** -- drop an input wire that no remaining monomial uses.
4. **Neuron deletion** -- remove a neuron that nothing references any more.

Because every step is validated against the full specification, the output
of this module is *exact by construction* -- not approximately right.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, List, Sequence, Set, Tuple

from neural_circuits.architecture.topology import DiscreteCircuit

Monomial = Tuple[int, ...]

__all__ = [
    "ReductionReport",
    "reduce_circuit",
    "reduce_direct_circuit",
    "structural_signature",
    "is_exact",
    "expected_rows",
]


@dataclass
class ReductionReport:
    """What a reduction removed."""

    removed_terms: int = 0
    removed_wires: int = 0
    removed_neurons: int = 0
    checks: int = 0
    exact: bool = True

    def to_dict(self) -> dict:
        return {
            "removed_terms": self.removed_terms,
            "removed_wires": self.removed_wires,
            "removed_neurons": self.removed_neurons,
            "checks": self.checks,
            "exact": self.exact,
        }


def expected_rows(target: Callable[..., object], n_inputs: int) -> List[List[int]]:
    """Evaluate a reference specification on every Boolean assignment."""
    rows: List[List[int]] = []
    for bits in itertools.product([0, 1], repeat=n_inputs):
        raw = target(*bits)
        if isinstance(raw, (list, tuple)):
            rows.append([int(bool(v)) for v in raw])
        else:
            rows.append([int(bool(raw))])
    return rows


def is_exact(
    circuit: DiscreteCircuit,
    rows: Sequence[Sequence[int]],
    assignments: Sequence[Tuple[int, ...]],
) -> bool:
    """Check the circuit against pre-computed expected rows."""
    for idx, bits in enumerate(assignments):
        if circuit.evaluate(bits) != list(rows[idx]):
            return False
    return True


def reduce_circuit(
    circuit: DiscreteCircuit,
    target: Callable[..., object],
    max_passes: int = 4,
) -> Tuple[DiscreteCircuit, ReductionReport]:
    """Remove structure from ``circuit`` while preserving exactness."""
    report = ReductionReport()
    assignments = list(itertools.product([0, 1], repeat=circuit.n_inputs))
    rows = expected_rows(target, circuit.n_inputs)
    current = circuit.clone()

    if not is_exact(current, rows, assignments):
        report.exact = False
        return current, report

    for _ in range(max_passes):
        changed = False
        changed |= _remove_monomials(current, rows, assignments, report)
        changed |= _silence_neurons(current, rows, assignments, report)
        changed |= _remove_wires(current, rows, assignments, report)
        changed |= _delete_unreferenced_neurons(current, rows, assignments, report)
        if not changed:
            break

    return current, report


# --------------------------------------------------------------------------- #
# passes
# --------------------------------------------------------------------------- #
def _remove_monomials(
    circuit: DiscreteCircuit,
    rows: Sequence[Sequence[int]],
    assignments: Sequence[Tuple[int, ...]],
    report: ReductionReport,
) -> bool:
    changed = False
    for neuron in circuit.neurons:
        for mon in list(neuron.weights.keys()):
            if neuron.weights.get(mon, 0) == 0:
                continue
            saved = neuron.weights[mon]
            neuron.weights[mon] = 0
            report.checks += 1
            if is_exact(circuit, rows, assignments):
                report.removed_terms += 1
                changed = True
            else:
                neuron.weights[mon] = saved
    return changed


def _constant_zero_settings(neuron: DiscreteNeuron):
    """Weights/bias that make a unit's output identically 0.

    Works for either predicate: for ``thr`` any non-positive bias works; for
    ``mod`` the bias must fall on a residue other than ``residue``.
    """
    if neuron.op == "mod":
        alternatives = [(neuron.residue + 1) % neuron.modulus]
        # the listed value has residue != residue by construction
        return {}, alternatives[0]
    return {}, -1


def _silence_neurons(
    circuit: DiscreteCircuit,
    rows: Sequence[Sequence[int]],
    assignments: Sequence[Tuple[int, ...]],
    report: ReductionReport,
) -> bool:
    """Force hidden neurons to a constant 0 whenever that stays exact."""
    changed = False
    for idx, neuron in enumerate(circuit.neurons):
        if neuron.role == "output":
            continue
        if circuit.n_inputs + idx in circuit.outputs:
            continue
        saved_weights = dict(neuron.weights)
        saved_bias = neuron.bias
        zero_weights, zero_bias = _constant_zero_settings(neuron)
        neuron.weights = zero_weights
        neuron.bias = zero_bias
        report.checks += 1
        if is_exact(circuit, rows, assignments):
            report.removed_neurons += 1
            changed = True
        else:
            neuron.weights = saved_weights
            neuron.bias = saved_bias
    return changed


def _remove_wires(
    circuit: DiscreteCircuit,
    rows: Sequence[Sequence[int]],
    assignments: Sequence[Tuple[int, ...]],
    report: ReductionReport,
) -> bool:
    changed = False
    for neuron in circuit.neurons:
        used: Set[int] = set()
        for mon in neuron.weights:
            used.update(mon)
        for pos in range(len(neuron.inputs) - 1, -1, -1):
            if pos in used:
                continue
            saved_inputs = list(neuron.inputs)
            saved_weights = dict(neuron.weights)
            neuron.inputs.pop(pos)
            neuron.weights = {
                tuple(p - 1 if p > pos else p for p in mon): w
                for mon, w in neuron.weights.items()
            }
            report.checks += 1
            if is_exact(circuit, rows, assignments):
                report.removed_wires += 1
                changed = True
            else:
                neuron.inputs = saved_inputs
                neuron.weights = saved_weights
    return changed


def _delete_unreferenced_neurons(
    circuit: DiscreteCircuit,
    rows: Sequence[Sequence[int]],
    assignments: Sequence[Tuple[int, ...]],
    report: ReductionReport,
) -> bool:
    """Delete neurons that no remaining neuron references."""
    changed = False
    for idx in range(len(circuit.neurons) - 1, -1, -1):
        signal = circuit.n_inputs + idx
        if signal in circuit.outputs:
            continue
        referenced = any(
            signal in other.inputs
            for k, other in enumerate(circuit.neurons)
            if k != idx
        )
        if referenced:
            continue
        saved_neurons = list(circuit.neurons)
        saved_outputs = list(circuit.outputs)
        _delete_neuron(circuit, idx)
        report.checks += 1
        if is_exact(circuit, rows, assignments):
            changed = True
        else:
            circuit.neurons = saved_neurons
            circuit.outputs = saved_outputs
    return changed


def _delete_neuron(circuit: DiscreteCircuit, idx: int) -> None:
    """Remove neuron ``idx``, dropping the wires that referenced it."""
    deleted_signal = circuit.n_inputs + idx
    for k, neuron in enumerate(circuit.neurons):
        if k == idx:
            continue
        if deleted_signal in neuron.inputs:
            pos = neuron.inputs.index(deleted_signal)
            neuron.inputs.pop(pos)
            neuron.weights = {
                tuple(p - 1 if p > pos else p for p in mon): w
                for mon, w in neuron.weights.items()
                if pos not in mon
            }
        neuron.inputs = [s - 1 if s > deleted_signal else s for s in neuron.inputs]
    del circuit.neurons[idx]
    circuit.outputs = [
        s - 1 if s > deleted_signal else s for s in circuit.outputs
    ]


def reduce_direct_circuit(
    circuit: DiscreteCircuit,
    target: Callable[..., object],
) -> Tuple[DiscreteCircuit, ReductionReport]:
    """Reduce a single-output polynomial unit over the raw inputs."""
    return reduce_circuit(circuit, target, max_passes=4)


def structural_signature(circuit: DiscreteCircuit) -> Tuple:
    """A canonical, comparable description of a circuit's structure."""
    parts: List[Tuple] = []
    for neuron in circuit.neurons:
        parts.append(
            (
                neuron.name,
                tuple(neuron.inputs),
                tuple(sorted((m, w) for m, w in neuron.weights.items() if w != 0)),
                neuron.bias,
            )
        )
    return (circuit.n_inputs, tuple(parts), tuple(circuit.outputs))
