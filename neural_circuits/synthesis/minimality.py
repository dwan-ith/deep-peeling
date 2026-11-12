"""
The minimal threshold representation oracle.

This module answers a question the prototype could not: *is the circuit we
learned actually as small as it could possibly be?*

For a Boolean function ``f`` on ``n`` variables, a **threshold
representation of degree ``d``** is a polynomial

    P(x) = b + sum_{S : |S| <= d} w_S prod_{i in S} x_i

with real (or integer) coefficients such that ``1[P(x) > 0] == f(x)`` for
every ``x in {0,1}^n``.

Deciding whether such a representation exists is decidable: the coefficients
are integers (a rational solution can always be scaled), so the question
becomes integer linear arithmetic with strict inequalities over the ``2**n``
rows, which Z3 decides exactly.  With a cardinality constraint on the number
of non-zero terms it also yields the *minimum number of monomials* at a given
degree.

The result is a **provably minimal** reference point.  A learned circuit that
matches it is optimal in the polynomial-threshold model -- a claim that no
amount of "we found a small circuit" can make on its own.

The search is exponential in the number of variables, so it is offered for
small problems (a handful of variables and a bounded number of candidate
monomials) and it is used by the benchmark harness to tell the difference
between "compact" and "provably minimal".
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron

try:  # pragma: no cover - import guard
    import z3

    Z3_AVAILABLE = True
except ImportError:  # pragma: no cover - import guard
    z3 = None  # type: ignore
    Z3_AVAILABLE = False

Monomial = Tuple[int, ...]

__all__ = [
    "ThresholdOracleResult",
    "minimal_degree_threshold",
    "min_degree_threshold_representation",
]


@dataclass
class ThresholdOracleResult:
    """What the oracle found."""

    feasible: bool = False
    min_degree: Optional[int] = None
    min_terms: Optional[int] = None
    representation: Optional[Dict[Monomial, int]] = None
    bias: int = 0
    per_degree: Dict[int, Dict[str, object]] = field(default_factory=dict)
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "feasible": self.feasible,
            "min_degree": self.min_degree,
            "min_terms": self.min_terms,
            "representation": (
                {str(m): w for m, w in sorted(self.representation.items())}
                if self.representation
                else None
            ),
            "bias": self.bias,
            "per_degree": self.per_degree,
            "detail": self.detail,
        }


def _candidate_monomials(n_inputs: int, max_degree: int) -> List[Monomial]:
    out: List[Monomial] = []
    for size in range(1, min(max_degree, n_inputs) + 1):
        out.extend(itertools.combinations(range(n_inputs), size))
    return out


def _solve_degree(
    rows: Sequence[Tuple[int, ...]],
    truth_table: Sequence[int],
    monomials: Sequence[Monomial],
    max_terms: Optional[int],
    max_coeff_abs: int,
    timeout_ms: int,
) -> Optional[Tuple[int, Dict[Monomial, int], int]]:
    """Look for an exact threshold representation over ``monomials``.

    Returns ``(bias, weights, n_terms)`` or ``None``.
    """
    if not Z3_AVAILABLE:  # pragma: no cover - depends on environment
        return None

    weights = {m: z3.Int(f"w_{'_'.join(map(str, m))}") for m in monomials}
    present = {m: z3.Bool(f"p_{'_'.join(map(str, m))}") for m in monomials}
    bias = z3.Int("bias")

    solver = z3.Optimize()
    if timeout_ms:
        solver.set("timeout", int(timeout_ms))
    solver.set("priority", "lex")

    for row_idx, row in enumerate(rows):
        terms = []
        for mon in monomials:
            prod = 1
            for i in mon:
                if not row[i]:
                    prod = 0
                    break
            if prod:
                terms.append(z3.If(present[mon], weights[mon], 0))
        z_expr = bias + (z3.Sum(terms) if terms else 0)
        target = z3.BoolVal(bool(truth_table[row_idx]))
        solver.add(z_expr > 0 if target else z_expr <= 0)

    for var in list(weights.values()) + [bias]:
        solver.add(var >= -max_coeff_abs, var <= max_coeff_abs)

    n_present = z3.Sum([z3.If(p, 1, 0) for p in present.values()])
    if max_terms is not None:
        solver.add(n_present <= max_terms)
    solver.minimize(n_present)

    try:
        if solver.check() != z3.sat:
            return None
        model = solver.model()
    except z3.Z3Exception:  # pragma: no cover - solver hiccups
        return None

    out: Dict[Monomial, int] = {}
    used = 0
    for mon in monomials:
        flag = model.eval(present[mon], model_completion=True)
        if not z3.is_true(flag):
            continue
        value = model.eval(weights[mon], model_completion=True)
        if not z3.is_int_value(value):
            return None
        ival = value.as_long()
        used += 1
        if ival != 0:
            out[mon] = ival
    bias_value = model.eval(bias, model_completion=True)
    if not z3.is_int_value(bias_value):
        return None
    return int(bias_value.as_long()), out, used


def min_degree_threshold_representation(
    truth_table: Sequence[int],
    n_inputs: int,
    max_degree: Optional[int] = None,
    max_terms: Optional[int] = None,
    max_coeff_abs: Optional[int] = None,
    timeout_ms: int = 20000,
) -> ThresholdOracleResult:
    """Find a provably minimal threshold representation of a truth table.

    Searches degrees from 1 upwards.  At each degree it asks whether an
    exact representation exists, and (optionally) how few monomials it needs.
    """
    result = ThresholdOracleResult()
    if not Z3_AVAILABLE:  # pragma: no cover - depends on environment
        result.detail = "z3 is not installed"
        return result

    rows = list(itertools.product([0, 1], repeat=n_inputs))
    degree_limit = max_degree if max_degree is not None else n_inputs
    coeff_bound = max_coeff_abs if max_coeff_abs is not None else (1 << n_inputs)

    for degree in range(1, degree_limit + 1):
        monomials = _candidate_monomials(n_inputs, degree)
        found = _solve_degree(
            rows, truth_table, monomials, max_terms, coeff_bound, timeout_ms
        )
        if found is None:
            result.per_degree[degree] = {"feasible": False}
            continue
        bias, weights, used = found
        result.per_degree[degree] = {
            "feasible": True,
            "n_terms": used,
            "max_abs_coeff": max((abs(w) for w in weights.values()), default=0),
        }
        if result.min_degree is None:
            result.min_degree = degree
            result.min_terms = used
            result.representation = weights
            result.bias = bias
            result.feasible = True
            result.detail = (
                f"provably minimal: degree {degree}, {used} monomial(s)"
            )

    return result


def minimal_degree_threshold(
    spec, max_degree: Optional[int] = None, timeout_ms: int = 20000
) -> ThresholdOracleResult:
    """Convenience wrapper around a :class:`ProblemSpec`."""
    column = []
    for bits in spec.rows():
        value = spec.func(*bits)
        if isinstance(value, (list, tuple)):
            column.append(int(bool(value[0])))
        else:
            column.append(int(bool(value)))
    return min_degree_threshold_representation(
        column, spec.n_inputs, max_degree=max_degree, timeout_ms=timeout_ms
    )


def oracle_circuit(
    result: ThresholdOracleResult, n_inputs: int, name: str = "oracle"
) -> DiscreteCircuit:
    """Build a discrete circuit from an oracle result."""
    circuit = DiscreteCircuit.empty(n_inputs, [f"x{i}" for i in range(n_inputs)])
    weights = result.representation or {}
    circuit.add_neuron(
        DiscreteNeuron(
            name=name,
            inputs=list(range(n_inputs)),
            weights=dict(weights),
            bias=result.bias,
            role="output",
        )
    )
    circuit.outputs = [n_inputs]
    return circuit
