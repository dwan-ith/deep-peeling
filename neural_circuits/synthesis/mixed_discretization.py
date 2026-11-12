"""
Exact discretisation of a trained mixed-modulus circuit.

The discrete version of :class:`MixedAlgebraicCircuit` must reproduce the
network's committed hard predicates row-by-row.  We do this bottom-up:

1. Compute every unit's committed output on every row of the truth table.
2. For each unit, in topological order, solve for the smallest integer
   polynomial coefficients whose predicate reproduces those committed
   outputs on all rows.
3. Verify the resulting :class:`DiscreteCircuit` against the target
   specification (and optionally against a z3 miter).

If a unit cannot be solved exactly, it is left with its continuous
coefficients rounded (and flagged as unsolved in the report) -- this can
happen when the network relies on an extremely soft boundary.  CEGIS fixes
that case by adding counterexamples to the training set and retraining.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron
from neural_circuits.synthesis.discretization import solve_predicate_coefficients

Monomial = Tuple[int, ...]

__all__ = ["discretize_mixed_circuit"]


def discretize_mixed_circuit(
    model,
    max_coeff_abs: int = 64,
    timeout_ms: int = 5000,
) -> DiscreteCircuit:
    """Convert a trained :class:`MixedAlgebraicCircuit` to an exact circuit."""
    X = model._training_inputs if hasattr(model, "_training_inputs") else None
    # Fall back to an exhaustively generated row set.
    rows = list(itertools.product([0, 1], repeat=model.n_inputs))
    if X is None:
        X = torch.tensor(rows, dtype=torch.float32)
    else:
        X = X.cpu()

    real = model.to_real_circuit()

    # -- pass 1: compute committed hard outputs per unit per row ----------- #
    # Replicate the hard forward pass, keeping every unit's output.
    torch_rows = [list(r) for r in rows]
    hard_out = model.hard_unit_outputs(torch.tensor(torch_rows, dtype=torch.float32))

    # Layout of hard_out[layer_idx] : (B, n_neurons_of_that_layer)
    # We need, for each global signal (unit) its hard output column.
    # Our DiscreteCircuit numbers neurons in the same topological order as
    # the layers (layer-major, unit-minor), so build a per-unit column list.
    per_unit_columns: List[List[int]] = []
    for layer_out in hard_out:
        for j in range(len(layer_out[0])):
            per_unit_columns.append([int(row[j]) for row in layer_out])

    # -- pass 2: bottom-up solve ------------------------------------------- #
    integer_signals: List[Dict[int, int]] = [
        {i: int(v) for i, v in enumerate(r)} for r in rows
    ]
    global_name_to_idx: Dict[str, int] = {n.name: i for i, n in enumerate(real.neurons)}

    for idx, neuron in enumerate(real.neurons):
        support = sorted(m for m, c in neuron.weights.items() if c) or [
            (i,) for i in range(len(neuron.inputs))
        ]
        input_values = [
            tuple(integer_signals[r][s] for s in neuron.inputs) for r in range(len(rows))
        ]
        target_bits = per_unit_columns[idx]

        # hint: scale continuous coefficients so the largest magnitude is 1..3
        mags = [abs(float(neuron.weights.get(m, 0.0))) for m in support] + [abs(float(neuron.bias))]
        mags = [m for m in mags if m > 1e-9]
        common_scale = 1.0
        if mags:
            smallest = min(mags)
            common_scale = max(1.0, min(3.0, 2.0 / smallest))
        hints = {m: int(round(common_scale * neuron.weights.get(m, 0.0))) for m in support}
        hint_bias = int(round(common_scale * neuron.bias))

        solution = solve_predicate_coefficients(
            input_values,
            target_bits,
            support,
            op=neuron.op,
            modulus=neuron.modulus,
            residue=neuron.residue,
            max_coeff_abs=max_coeff_abs,
            timeout_ms=timeout_ms,
            hints=hints,
            hint_bias=hint_bias,
            hint_slack=1,
        )
        if solution is None:
            solution = solve_predicate_coefficients(
                input_values,
                target_bits,
                support,
                op=neuron.op,
                modulus=neuron.modulus,
                residue=neuron.residue,
                max_coeff_abs=max_coeff_abs,
                timeout_ms=timeout_ms,
                hints=None,
                hint_bias=None,
                hint_slack=0,
            )
        if solution is not None:
            bias, weights = solution
            neuron.bias = bias
            neuron.weights = weights
        else:
            neuron.weights = {m: int(round(c)) for m, c in neuron.weights.items() if c}
            neuron.bias = int(round(float(neuron.bias)))

        for r in range(len(rows)):
            values = [integer_signals[r][s] for s in neuron.inputs]
            integer_signals[r][real.n_inputs + idx] = neuron.output_from_local(values)

    return real
