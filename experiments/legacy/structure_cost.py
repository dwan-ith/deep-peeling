"""
What does a polynomial-threshold unit actually cost in gates?

Our compiled gate counts so far are *function level*: we compile the Boolean
function the circuit realises, with Shannon expansion.  That measures the
function, not the structure -- and it makes the "simpler circuit" claim
circular, because a classical minimiser would produce the same gates.

This script measures the **structure level** cost of a polynomial-threshold
unit: the monomial products, the integer weighting, the adder tree and the
final comparison.  A degree-d unit is *not* a cheap primitive: it is a
multiplier bank plus an adder tree plus a comparator.

Cost model (NAND2 equivalents, deliberately simple and stated):

    AND2            1
    INV             1
    XOR2            4
    full adder      9
    ripple adder    9 * width
    comparator      10 * width  (subtract + borrow)

Monomial of degree m        (m - 1) AND2 gates
Weighting by |w|            ceil(log2 |w|) ripple adders, widening
Summation                   binary tree of ripple adders over the partial sums
Comparison against zero     one gate per bit of the result width

Run:  python experiments/legacy/structure_cost.py
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from neural_circuits.benchmarks.boolean_functions import BOOLEAN_PROBLEMS  # noqa: E402
from neural_circuits.core.benchmarks import SPEC_REGISTRY  # noqa: E402
from neural_circuits.neurons.polynomial import train_polynomial_circuit  # noqa: E402
from neural_circuits.synthesis.gate_synthesis import quine_mccluskey  # noqa: E402

NAND2 = 1
AND2 = 1
INV = 1
FULL_ADDER = 9
COMPARATOR_PER_BIT = 10


@dataclass
class UnitCost:
    """NAND2-equivalent cost of one polynomial-threshold unit."""

    monomial_gates: int = 0
    weighting_gates: int = 0
    summation_gates: int = 0
    comparison_gates: int = 0
    result_width: int = 0

    @property
    def total(self) -> int:
        return (
            self.monomial_gates
            + self.weighting_gates
            + self.summation_gates
            + self.comparison_gates
        )


def unit_cost(
    terms: Sequence[Tuple[int, int]], bias: int
) -> UnitCost:
    """Cost of ``1[bias + sum w_S * m_S(x) > 0]``.

    ``terms`` is a list of ``(degree, |coefficient|)`` pairs.
    """
    cost = UnitCost()
    if not terms:
        return cost

    # 1. monomial products
    for degree, _ in terms:
        if degree > 1:
            cost.monomial_gates += (degree - 1) * AND2

    # 2. weighting: multiply each monomial by |w|
    magnitudes = [abs(w) for _, w in terms] + [abs(bias)]
    for magnitude in magnitudes:
        if magnitude <= 1:
            continue
        steps = int(math.ceil(math.log2(magnitude)))
        for level in range(1, steps + 1):
            # the accumulator grows as we shift and add
            cost.weighting_gates += FULL_ADDER * (level + 1)

    # 3. summation: a tree of adders over the scaled terms plus the bias
    n_terms = len(terms) + (1 if bias else 0)
    max_magnitude = max(magnitudes) if magnitudes else 1
    level_terms = n_terms
    level_width = max(1, int(math.ceil(math.log2(max(1, max_magnitude)))) + 1)
    while level_terms > 1:
        adders = (level_terms + 1) // 2
        cost.summation_gates += adders * FULL_ADDER * level_width
        level_terms = adders
        level_width += 1

    # 4. comparison against zero
    cost.result_width = level_width
    cost.comparison_gates = COMPARATOR_PER_BIT * level_width
    return cost


def learned_unit_for(key: str, seed: int = 0):
    """Train the polynomial unit for a problem and return its discrete form."""
    spec = SPEC_REGISTRY[key]
    X, Y = spec.truth_table()
    neuron, _ = train_polynomial_circuit(
        X,
        Y if spec.n_outputs == 1 else Y[:, 0],
        n_inputs=spec.n_inputs,
        max_degree=spec.min_poly_degree,
        var_names=spec.input_names,
        epochs=400,
        seed=seed,
        exact_discretize=True,
    )
    terms = [
        (len(mon), int(round(abs(w))))
        for mon, w in neuron.discrete_weights.items()
        if abs(w) > 1e-9
    ]
    return spec, terms, int(round(neuron.discrete_bias))


def qm_cost(key: str) -> int:
    """Gate count of the QM-minimised sum-of-products for the same function."""
    spec = SPEC_REGISTRY[key]
    rows = []
    for bits in spec.rows():
        value = spec.func(*bits)
        rows.append(int(bool(value[0] if isinstance(value, (list, tuple)) else value)))
    network = quine_mccluskey(rows, spec.n_inputs)
    return network.n_gates() if network else 0


def main() -> None:
    print(f"{'PROBLEM':<24} | {'TERMS':>5} | {'DEG':>3} | {'UNIT (NAND2)':>12} | "
          f"{'QM GATES':>9} | RATIO")
    print("-" * 88)
    rows_out = []
    for key in [
        "and2", "or2", "nand2", "nor2", "majority3", "xor2", "xnor2", "mux2",
        "parity3", "eq2", "mux4", "odd_count4",
    ]:
        spec, terms, bias = learned_unit_for(key)
        cost = unit_cost(terms, bias)
        qm = qm_cost(key)
        degree = max((d for d, _ in terms), default=0)
        ratio = cost.total / qm if qm else float("nan")
        print(
            f"{spec.name[:24]:<24} | {len(terms):>5} | {degree:>3} | "
            f"{cost.total:>12} | {qm:>9} | {ratio:>5.1f}x"
        )
        rows_out.append((spec.name, len(terms), degree, cost.total, qm))

    print()
    print("breakdown for a few representative units:")
    for key in ["xor2", "parity3", "majority3"]:
        spec, terms, bias = learned_unit_for(key)
        cost = unit_cost(terms, bias)
        print(
            f"  {spec.name}: monomials={cost.monomial_gates} "
            f"weighting={cost.weighting_gates} summation={cost.summation_gates} "
            f"compare={cost.comparison_gates} -> {cost.total} NAND2 "
            f"(result width {cost.result_width} bits)"
        )


if __name__ == "__main__":
    main()
