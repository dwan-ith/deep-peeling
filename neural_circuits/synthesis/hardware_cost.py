"""
Mapped hardware-cost model for *mixed-modulus* units.

Gate-level costs here feed the central question of the research: *is a
mixed heterogeneous algebraic circuit smaller / faster than a
polynomial-threshold-only circuit, or a classical gate-level one, after
normalisation to a common hardware basis?*

Cost model (NAND2 equivalents; deliberately simple, documented, and
consistent across all unit types):

    monomial product of degree m    (m - 1) AND2
    integer weighting by |w|       ceil(log2|w|) ripple adders, widening
    integer sum tree               binary tree of ripple adders
    threshold predicate            comparator against 0, one gate per result bit
    modular predicate              mod-m reduction + comparator, ~10 per bit

Both THR and MOD units are charged the integer-sum cost, because both must
materialise P(x) exactly.  The difference is the comparator: THR uses a
sign comparison; MOD uses a modular reduction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

__all__ = ["UnitCost", "circuit_cost", "circuit_cost_breakdown"]

NAND2 = 1
AND2 = 1
INV = 1
FULL_ADDER = 9
COMPARATOR_PER_BIT = 10


@dataclass
class UnitCost:
    """NAND2-equivalent cost of one unit."""

    monomial_gates: int = 0
    weighting_gates: int = 0
    summation_gates: int = 0
    predicate_gates: int = 0
    result_width: int = 0

    @property
    def total(self) -> int:
        return (
            self.monomial_gates
            + self.weighting_gates
            + self.summation_gates
            + self.predicate_gates
        )

    def as_dict(self) -> Dict[str, int]:
        return {
            "monomial_gates": self.monomial_gates,
            "weighting_gates": self.weighting_gates,
            "summation_gates": self.summation_gates,
            "predicate_gates": self.predicate_gates,
            "result_width": self.result_width,
            "total": self.total,
        }


def _weighting(magnitudes: Sequence[int]) -> int:
    total = 0
    for magnitude in magnitudes:
        if magnitude <= 1:
            continue
        steps = int(math.ceil(math.log2(magnitude)))
        for level in range(1, steps + 1):
            total += FULL_ADDER * (level + 1)
    return total


def _summation(n_terms: int, max_magnitude: int) -> Tuple[int, int]:
    total = 0
    level_terms = n_terms
    level_width = max(1, int(math.ceil(math.log2(max(1, max_magnitude)))) + 1)
    while level_terms > 1:
        adders = (level_terms + 1) // 2
        total += adders * FULL_ADDER * level_width
        level_terms = adders
        level_width += 1
    return total, level_width


def unit_cost_of(terms: Sequence[Tuple[int, int]], bias: int, op: str = "thr",
                 modulus: int = 2, residue: int = 0) -> UnitCost:
    cost = UnitCost()
    if not terms:
        # still need the comparator of a constant bias unit
        cost.predicate_gates = COMPARATOR_PER_BIT * 2
        cost.result_width = 2
        return cost

    for degree, _ in terms:
        if degree > 1:
            cost.monomial_gates += (degree - 1) * AND2

    magnitudes = [abs(w) for _, w in terms] + [abs(bias)]
    cost.weighting_gates = _weighting(magnitudes)
    n_terms = len(terms) + (1 if bias else 0)
    sum_cost, width = _summation(n_terms, max(magnitudes))
    cost.summation_gates = sum_cost
    cost.result_width = width

    if op == "mod":
        # reduce the width-bit value mod m, then compare to residue
        cost.predicate_gates = COMPARATOR_PER_BIT * (
            max(1, int(math.ceil(math.log2(max(2, modulus)))))
            + max(1, int(math.ceil(math.log2(modulus + 1))))
        )
    else:
        cost.predicate_gates = COMPARATOR_PER_BIT * width
    return cost


def circuit_cost(circuit) -> int:
    """Total NAND2-equivalent cost of a DiscreteCircuit."""
    total = 0
    for neuron in circuit.neurons:
        terms = [
            (len(mon), abs(w))
            for mon, w in neuron.weights.items()
            if w != 0
        ]
        total += unit_cost_of(terms, neuron.bias, neuron.op, neuron.modulus, neuron.residue).total
    return total


def circuit_cost_breakdown(circuit) -> List[Dict[str, int]]:
    out: List[Dict[str, int]] = []
    for neuron in circuit.neurons:
        terms = [
            (len(mon), abs(w))
            for mon, w in neuron.weights.items()
            if w != 0
        ]
        cost = unit_cost_of(terms, neuron.bias, neuron.op, neuron.modulus, neuron.residue)
        out.append({"name": neuron.name, **cost.as_dict()})
    return out
