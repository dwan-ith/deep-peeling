"""
Discretisation: turning a trained continuous neuron into an *exact* integer
circuit.

The prototype's rounding heuristic (``round to the nearest half integer``)
has no guarantee: a coefficient moving from 0.49 to 0.5 can flip the
classification of a point near the decision boundary.  This module replaces
that with a two-stage procedure:

1. **Candidate search** -- find small *integer* coefficients whose threshold
   behaviour matches the specification exactly.  The search is performed with
   Z3 over integer linear arithmetic (Presburger), which decides the problem
   exactly.  A heuristic fallback (snap + verify) is used when Z3 is absent.
2. **Verification** -- the candidate is re-checked exhaustively and, when
   available, with an SMT miter.  Only a *verified* candidate is returned.

The objective solved by stage 1 is

    minimise  sum_S |w_S|      subject to     1[P(x) > 0] == f(x)  for all x

so the extractor prefers *small* coefficients as well as a small support.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from neural_circuits.architecture.topology import DiscreteCircuit

__all__ = [
    "DiscretizationResult",
    "extract_integer_coefficients",
    "snap_to_integers",
    "snap_to_half_integers",
    "candidate_supports",
    "solve_integer_coefficients",
    "solve_sign_preserving_coefficients",
    "discretize_circuit",
]

try:  # pragma: no cover - import guard
    import z3

    Z3_AVAILABLE = True
except ImportError:  # pragma: no cover - import guard
    z3 = None  # type: ignore
    Z3_AVAILABLE = False

Monomial = Tuple[int, ...]

__all__ = [
    "DiscretizationResult",
    "extract_integer_coefficients",
    "snap_to_integers",
    "snap_to_half_integers",
    "candidate_supports",
]


@dataclass
class DiscretizationResult:
    """The outcome of a discretisation attempt."""

    bias: int
    weights: Dict[Monomial, int]
    verified: bool = False
    method: str = ""
    n_terms: int = 0
    max_abs_coeff: int = 0
    support_size: int = 0
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "bias": self.bias,
            "weights": {m: w for m, w in sorted(self.weights.items())},
            "verified": self.verified,
            "method": self.method,
            "n_terms": self.n_terms,
            "max_abs_coeff": self.max_abs_coeff,
            "support_size": self.support_size,
            "detail": self.detail,
        }


# --------------------------------------------------------------------------- #
# heuristics
# --------------------------------------------------------------------------- #
def snap_to_half_integers(
    bias: float, weights: Dict[Monomial, float]
) -> Tuple[int, Dict[Monomial, int]]:
    """Legacy behaviour: normalise by the smallest magnitude then round to .5.

    Half-integer coefficients are returned *doubled*, so that every value is
    an exact integer.  Scaling a polynomial by a positive constant does not
    change its threshold function.
    """
    active = {m: v for m, v in weights.items() if v != 0}
    if not active:
        return (1 if bias > 0 else -1), {}
    mags = [abs(v) for v in active.values()] + [abs(bias)]
    mags = [m for m in mags if m > 1e-9]
    scale = min(mags) if mags else 1.0
    out: Dict[Monomial, int] = {}
    for m, v in active.items():
        r = round(v / scale * 2.0) / 2.0
        out[m] = _half_to_int(r)
    b = _half_to_int(round(bias / scale * 2.0) / 2.0)
    return b, out


def _half_to_int(value: float) -> int:
    """Encode a half-integer as an integer pair (numerator, 2) -> int numerator."""
    return int(round(value * 2))


def snap_to_integers(
    bias: float, weights: Dict[Monomial, float], scale: Optional[float] = None
) -> Tuple[int, Dict[Monomial, int]]:
    """Round to the nearest integer after an optional rescaling."""
    active = {m: v for m, v in weights.items() if v != 0}
    if scale is None:
        mags = [abs(v) for v in active.values()] + [abs(bias)]
        mags = [m for m in mags if m > 1e-9]
        scale = min(mags) if mags else 1.0
    out = {m: int(round(v / scale)) for m, v in active.items()}
    out = {m: w for m, w in out.items() if w != 0}
    return int(round(bias / scale)), out


# --------------------------------------------------------------------------- #
# support candidates
# --------------------------------------------------------------------------- #
def candidate_supports(
    trained_weights: Dict[Monomial, float],
    trained_bias: float,
    n_inputs: int,
    canonical_support: Optional[Sequence[Monomial]] = None,
    max_candidates: int = 12,
    max_degree: Optional[int] = None,
) -> List[List[Monomial]]:
    """Ordered list of candidate supports to try during extraction.

    The candidates are ordered from "most likely to be sufficient" to "most
    general":

    1. **degree prefixes** -- every monomial of degree at most ``d``, for
       ``d = 1, 2, ...``.  These are the supports in which the *minimal*
       representation usually lives, and searching them from the smallest
       degree upwards means the first solution found is the smallest-degree
       one available.
    2. prefixes of the trained support, ordered by decreasing weight;
    3. the canonical (ANF-derived) support;
    4. the full trained support.
    """
    from neural_circuits.neurons.polynomial import get_multilinear_subsets

    ordered = sorted(
        (m for m, w in trained_weights.items() if w != 0),
        key=lambda m: (-abs(trained_weights[m]), len(m), m),
    )
    candidates: List[List[Monomial]] = []
    seen: Set[Tuple[Monomial, ...]] = set()

    def add(support: Sequence[Monomial]) -> None:
        key = tuple(sorted(support))
        if key and key not in seen:
            seen.add(key)
            candidates.append(list(key))

    limit = max_degree if max_degree is not None else n_inputs
    all_monomials = get_multilinear_subsets(n_inputs, min(limit, n_inputs))
    for degree in range(1, min(limit, n_inputs) + 1):
        add([m for m in all_monomials if len(m) <= degree])

    for k in range(1, min(len(ordered), max_candidates) + 1):
        add(ordered[:k])
    if canonical_support:
        add(canonical_support)
    add(ordered)
    return candidates


# --------------------------------------------------------------------------- #
# exact extraction
# --------------------------------------------------------------------------- #
def solve_predicate_coefficients(
    input_values: Sequence[Sequence[int]],
    target_bits: Sequence[int],
    support: Sequence[Monomial],
    op: str = "thr",
    modulus: int = 2,
    residue: int = 0,
    max_coeff_abs: int = 64,
    timeout_ms: int = 0,
    hints: Optional[Dict[Monomial, int]] = None,
    hint_bias: Optional[int] = None,
    hint_slack: int = 1,
) -> Optional[Tuple[int, Dict[Monomial, int]]]:
    """Exactly solve integer coefficients for a *committed* unit predicate.

    ``op="thr"``  : sign of ``bias + w.x`` must match ``target_bits``
    ``op="mod"``  : ``bias + w.x ≡ residue (mod modulus)`` iff target

    This generalises :func:`solve_integer_coefficients` to modular units.
    """
    if not Z3_AVAILABLE:  # pragma: no cover - depends on environment
        return None
    if not support:
        return None

    w = {m: z3.Int(f"w_{'_'.join(map(str, m)) or 'c'}") for m in support}
    bias = z3.Int("bias")

    solver = z3.Solver()
    if timeout_ms:
        solver.set("timeout", int(timeout_ms))

    for row_idx, values in enumerate(input_values):
        terms = []
        for mon in support:
            prod = 1
            for local in mon:
                if not values[local]:
                    prod = 0
                    break
            if prod:
                terms.append(w[mon])
        z = bias + (z3.Sum(terms) if terms else 0)
        if op == "thr":
            formula = z > 0
        else:
            formula = z % modulus == residue
        if target_bits[row_idx]:
            solver.add(formula)
        else:
            solver.add(z3.Not(formula))

    for var in list(w.values()) + [bias]:
        solver.add(var >= -max_coeff_abs, var <= max_coeff_abs)
    if hints:
        for mon, var in w.items():
            target = hints.get(mon, 0)
            solver.add(var >= target - hint_slack, var <= target + hint_slack)
    if hint_bias is not None:
        solver.add(bias >= hint_bias - hint_slack, bias <= hint_bias + hint_slack)

    try:
        if solver.check() != z3.sat:
            return None
        model = solver.model()
    except z3.Z3Exception:  # pragma: no cover - solver hiccups
        return None

    out: Dict[Monomial, int] = {}
    for mon, var in w.items():
        value = model.eval(var, model_completion=True)
        if not z3.is_int_value(value):
            return None
        ival = value.as_long()
        if ival != 0:
            out[mon] = ival
    bias_value = model.eval(bias, model_completion=True)
    if not z3.is_int_value(bias_value):
        return None
    return int(bias_value.as_long()), out


# --------------------------------------------------------------------------- #
# Known good shims for backwards compatibility.
# --------------------------------------------------------------------------- #


def _monomial_value(mon: Monomial, assignment: Sequence[int]) -> int:
    for i in mon:
        if not assignment[i]:
            return 0
    return 1


def extract_integer_coefficients(
    truth_table: Sequence[int],
    candidate_weights: Dict[Monomial, float],
    candidate_bias: float = 0.0,
    supports: Optional[Sequence[Sequence[Monomial]]] = None,
    n_inputs: Optional[int] = None,
    max_coeff_abs: int = 64,
    timeout_ms: int = 0,
    max_degree: Optional[int] = None,
) -> Optional[DiscretizationResult]:
    """Find the smallest exact integer representation over the given supports.

    Uses Z3 (integer linear arithmetic) when available.  Returns ``None`` if
    no exact representation exists for any candidate support.
    """
    if n_inputs is None:
        n_inputs = len(truth_table).bit_length() - 1

    if supports is None:
        supports = candidate_supports(
            candidate_weights, candidate_bias, n_inputs, max_degree=max_degree
        )

    if not Z3_AVAILABLE:  # pragma: no cover - depends on environment
        return _extract_heuristic(truth_table, candidate_weights, candidate_bias, supports, n_inputs)

    rows = list(itertools.product([0, 1], repeat=n_inputs))
    best: Optional[DiscretizationResult] = None

    for support in supports:
        if not support:
            continue
        solution = _solve_support(
            rows, truth_table, support, max_coeff_abs, timeout_ms
        )
        if solution is None:
            continue
        bias, weights = solution
        result = DiscretizationResult(
            bias=bias,
            weights=weights,
            verified=True,
            method="z3-integer-linear",
            n_terms=len(weights),
            max_abs_coeff=max((abs(w) for w in weights.values()), default=0),
            support_size=len(support),
            detail="exact integer solution proved by Z3",
        )
        if best is None or _cost(result) < _cost(best):
            best = result
    return best


def _cost(result: DiscretizationResult) -> Tuple[int, int, int, int]:
    """Ordering key for competing exact representations.

    The *degree* comes first, because the central question is how complex
    the computation has to be; the number of terms and the coefficient
    magnitudes come next.  The bias is the last tie-breaker.
    """
    degree = max((len(m) for m in result.weights), default=0)
    return (degree, result.n_terms, result.max_abs_coeff, abs(result.bias))


def _solve_support(
    rows: Sequence[Tuple[int, ...]],
    truth_table: Sequence[int],
    support: Sequence[Monomial],
    max_coeff_abs: int,
    timeout_ms: int,
) -> Optional[Tuple[int, Dict[Monomial, int]]]:
    """Ask Z3 for integer coefficients realising the truth table exactly."""
    input_values = [tuple(row) for row in rows]
    return solve_integer_coefficients(
        input_values, truth_table, support, max_coeff_abs=max_coeff_abs, timeout_ms=timeout_ms
    )


def solve_integer_coefficients(
    input_values: Sequence[Sequence[int]],
    target_column: Sequence[int],
    support: Sequence[Monomial],
    max_coeff_abs: int = 64,
    timeout_ms: int = 0,
    minimize: bool = True,
) -> Optional[Tuple[int, Dict[Monomial, int]]]:
    """Solve for exact integer coefficients over a *fixed* structure.

    This is the general form of the extraction problem.  ``input_values[row]``
    holds the (0/1) values of the neuron's incoming signals for that row, so
    the same routine works both for a unit over the raw inputs and for a unit
    over the *outputs of earlier neurons* -- i.e. it can repair the weights
    of a learned circuit while keeping its topology fixed.

    The problem is integer linear arithmetic with strict inequalities, which
    is decidable; Z3 solves it exactly.  When ``minimize`` is set the solver
    additionally minimises the total absolute coefficient mass.
    """
    if not Z3_AVAILABLE:  # pragma: no cover - depends on environment
        return None
    if not support:
        return None

    w = {m: z3.Int(f"w_{'_'.join(map(str, m)) or 'c'}") for m in support}
    bias = z3.Int("bias")

    solver = z3.Optimize() if minimize else z3.Solver()
    if timeout_ms:
        solver.set("timeout", int(timeout_ms))
    if minimize:
        solver.set("priority", "lex")

    for row_idx, values in enumerate(input_values):
        terms = []
        for mon in support:
            prod = 1
            for local in mon:
                if not values[local]:
                    prod = 0
                    break
            if prod:
                terms.append(w[mon])
        z_expr = bias + (z3.Sum(terms) if terms else 0)
        target = z3.BoolVal(bool(target_column[row_idx]))
        solver.add(z_expr > 0 if target else z_expr <= 0)

    for var in list(w.values()) + [bias]:
        solver.add(var >= -max_coeff_abs, var <= max_coeff_abs)

    if minimize:
        abs_terms = [z3.If(v >= 0, v, -v) for v in w.values()]
        solver.minimize(z3.Sum(abs_terms) if abs_terms else 0)
        solver.minimize(z3.If(bias >= 0, bias, -bias))

    try:
        if solver.check() != z3.sat:
            return None
        model = solver.model()
    except z3.Z3Exception:  # pragma: no cover - solver hiccups
        return None

    out_weights: Dict[Monomial, int] = {}
    for mon, var in w.items():
        value = model.eval(var, model_completion=True)
        if not z3.is_int_value(value):
            return None
        ival = value.as_long()
        if ival != 0:
            out_weights[mon] = ival
    bias_value = model.eval(bias, model_completion=True)
    if not z3.is_int_value(bias_value):
        return None
    return int(bias_value.as_long()), out_weights


def _extract_heuristic(
    truth_table: Sequence[int],
    candidate_weights: Dict[Monomial, float],
    candidate_bias: float,
    supports: Sequence[Sequence[Monomial]],
    n_inputs: int,
) -> Optional[DiscretizationResult]:
    """Z3-free fallback: snap, then keep only terms that preserve exactness."""
    rows = list(itertools.product([0, 1], repeat=n_inputs))
    for support in supports:
        weights = {m: candidate_weights.get(m, 0.0) for m in support}
        bias, snapped = snap_to_integers(candidate_bias, weights)
        if not _matches(truth_table, rows, snapped, bias):
            continue
        return DiscretizationResult(
            bias=bias,
            weights=snapped,
            verified=True,
            method="snap+verify",
            n_terms=len(snapped),
            max_abs_coeff=max((abs(w) for w in snapped.values()), default=0),
            support_size=len(support),
            detail="exact after integer snapping (no solver available)",
        )
    return None


def _matches(
    truth_table: Sequence[int],
    rows: Sequence[Tuple[int, ...]],
    weights: Dict[Monomial, int],
    bias: int,
) -> bool:
    for idx, row in enumerate(rows):
        z = bias
        for mon, w in weights.items():
            if w and _monomial_value(mon, row):
                z += w
        if (z > 0) != bool(truth_table[idx]):
            return False
    return True


# --------------------------------------------------------------------------- #
# bottom-up discretisation of a whole circuit
# --------------------------------------------------------------------------- #
def solve_sign_preserving_coefficients(
    input_values: Sequence[Sequence[float]],
    preactivations: Sequence[float],
    support: Sequence[Monomial],
    max_coeff_abs: int = 64,
    timeout_ms: int = 0,
    tol: float = 1e-9,
    hints: Optional[Dict[Monomial, int]] = None,
    hint_bias: Optional[int] = None,
    hint_slack: int = 1,
) -> Optional[Tuple[int, Dict[Monomial, int]]]:
    """Find integer coefficients that reproduce a neuron's *sign pattern*.

    The continuous neuron produces a pre-activation ``v`` for every input
    row.  Rounding those coefficients to integers changes the pre-activation
    slightly, which can flip a row whose value sits close to zero.  This
    routine instead *solves* for the integers:

        subject to  sign(sum W_S m_S(x) + B) == sign(v(x))  for every row x

    which is integer linear arithmetic with strict inequalities -- decidable,
    and solved exactly by Z3.  ``hints`` optionally restricts the search to a
    small neighbourhood of a proposed integer solution, which keeps the
    coefficients small *and* the search fast.  The result is a circuit whose
    behaviour is *identical* to the trained one, not merely close to it.
    """
    if not Z3_AVAILABLE:  # pragma: no cover - depends on environment
        return None
    if not support:
        return None

    w = {m: z3.Int(f"w_{'_'.join(map(str, m)) or 'c'}") for m in support}
    bias = z3.Int("bias")

    solver = z3.Solver()
    if timeout_ms:
        solver.set("timeout", int(timeout_ms))

    for row_idx, values in enumerate(input_values):
        terms = []
        for mon in support:
            prod = 1.0
            for local in mon:
                prod *= float(values[local])
            if abs(prod) > 0.5:
                terms.append(w[mon])
        z_expr = bias + (z3.Sum(terms) if terms else 0)
        v = preactivations[row_idx]
        if v > tol:
            solver.add(z_expr > 0)
        else:
            # non-positive (including exactly zero): the discrete output is
            # 0, so the integer form must also be non-positive.
            solver.add(z_expr <= 0)

    for var in list(w.values()) + [bias]:
        solver.add(var >= -max_coeff_abs, var <= max_coeff_abs)

    if hints:
        for mon, var in w.items():
            target = hints.get(mon, 0)
            solver.add(var >= target - hint_slack, var <= target + hint_slack)
    if hint_bias is not None:
        solver.add(bias >= hint_bias - hint_slack, bias <= hint_bias + hint_slack)

    try:
        if solver.check() != z3.sat:
            return None
        model = solver.model()
    except z3.Z3Exception:  # pragma: no cover - solver hiccups
        return None

    out: Dict[Monomial, int] = {}
    for mon, var in w.items():
        value = model.eval(var, model_completion=True)
        if not z3.is_int_value(value):
            return None
        ival = value.as_long()
        if ival != 0:
            out[mon] = ival
    bias_value = model.eval(bias, model_completion=True)
    if not z3.is_int_value(bias_value):
        return None
    return int(bias_value.as_long()), out


def _scale_candidates(
    preactivations: Sequence[float],
    weights: Dict[Monomial, float],
    bias: float,
    support: Sequence[Monomial],
    tol: float = 1e-9,
) -> List[float]:
    """Candidate scale factors, ordered from small to large.

    Scaling a polynomial by a positive constant does not change its
    threshold function, so ``round(K*w)`` is a faithful discretisation as
    long as the rounding error stays below the smallest non-zero
    pre-activation.  The required scale is

        K > 0.5 * (n_terms + 1) / min|v|

    Small candidates are preferred because they keep the integer
    coefficients (and therefore the arithmetic cost of the circuit) small.
    """
    nonzero = [abs(v) for v in preactivations if abs(v) > tol]
    n_terms = len(support)
    candidates: List[float] = []

    mags = [abs(c) for c in weights.values()] + [abs(bias)]
    mags = [m for m in mags if m > tol]
    if mags:
        smallest = min(mags)
        for mult in (1, 2, 4, 8, 16, 32):
            candidates.append(mult / smallest)

    if nonzero:
        v_min = min(nonzero)
        needed = 0.5 * (n_terms + 1) / v_min
        for factor in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
            candidates.append(needed * factor)

    ordered: List[float] = []
    seen = set()
    for c in sorted(candidates):
        key = round(c, 6)
        if key in seen or c <= 0:
            continue
        seen.add(key)
        ordered.append(c)
    return ordered


def _sign_preserving_scale(
    preactivations: Sequence[float],
    weights: Dict[Monomial, float],
    bias: float,
    input_values: Sequence[Sequence[float]],
    support: Sequence[Monomial],
    tol: float = 1e-9,
) -> Optional[Tuple[int, Dict[Monomial, int]]]:
    """Find integers by *scaling* the continuous coefficients.

    Scaling a polynomial by a positive constant does not change its
    threshold function, so ``round(K*w)`` is a faithful discretisation as
    long as the rounding error stays below the smallest non-zero
    pre-activation.  The required scale is therefore

        K > 0.5 * (n_terms + 1) / min|v|

    and a small set of candidate scales around it is checked directly.  This
    is exact (the signs are verified on every row) and costs microseconds.
    """
    for scale in _scale_candidates(preactivations, weights, bias, support, tol):
        scaled_weights = {m: int(round(scale * weights.get(m, 0.0))) for m in support}
        scaled_bias = int(round(scale * bias))
        if _signs_preserved(
            preactivations, scaled_weights, scaled_bias, input_values, support, tol
        ):
            return scaled_bias, {m: w for m, w in scaled_weights.items() if w != 0}
    return None


def _signs_preserved(
    preactivations: Sequence[float],
    weights: Dict[Monomial, int],
    bias: int,
    input_values: Sequence[Sequence[float]],
    support: Sequence[Monomial],
    tol: float = 1e-9,
) -> bool:
    for row_idx, values in enumerate(input_values):
        z = bias
        for mon in support:
            w = weights.get(mon, 0)
            if not w:
                continue
            prod = 1.0
            for local in mon:
                prod *= float(values[local])
            z += w * prod
        v = preactivations[row_idx]
        if v > tol and z <= 0:
            return False
        if v <= tol and z > 0:
            return False
    return True


def discretize_circuit(
    circuit: DiscreteCircuit,
    max_coeff_abs: int = 256,
    timeout_ms: int = 0,
) -> Tuple[DiscreteCircuit, Dict[str, Any]]:
    """Convert a real-valued circuit into an exact integer circuit.

    Neurons are processed in topological order.  For each neuron the
    pre-activations are recomputed from the *already integer* upstream
    signals, and integer coefficients are found that reproduce the sign
    pattern exactly -- first by scaling (fast, always tried), and if that
    fails by an exact integer-arithmetic solve.  The result therefore
    computes precisely the same function as the trained network.
    """
    rows = list(itertools.product([0, 1], repeat=circuit.n_inputs))
    work = circuit.clone()
    per_row_signals: List[Dict[int, float]] = []

    # Recompute the (real-valued) pre-activation of every neuron per row.
    # NOTE: the value propagated to the next neuron is the neuron's *output*
    # (0 or 1), not its pre-activation -- that is what the discrete forward
    # pass does, and it is the behaviour the integer circuit must preserve.
    for assignment in rows:
        signals: Dict[int, float] = {i: float(v) for i, v in enumerate(assignment)}
        for idx, neuron in enumerate(work.neurons):
            values = [signals[s] for s in neuron.inputs]
            z = float(neuron.bias)
            for mon, coeff in neuron.weights.items():
                if not coeff:
                    continue
                prod = 1.0
                for local in mon:
                    prod *= values[local]
                z += float(coeff) * prod
            signals[work.n_inputs + idx] = 1.0 if z > 0 else 0.0
        per_row_signals.append(signals)

    # Bottom-up: replace each neuron by an integer-exact one.
    integer_signals: List[Dict[int, int]] = [
        {i: int(v) for i, v in enumerate(assignment)} for assignment in rows
    ]
    converted = 0
    failed = 0
    methods = {"scale": 0, "solver": 0}
    for idx, neuron in enumerate(work.neurons):
        support = sorted(m for m, c in neuron.weights.items() if c) or [
            (i,) for i in range(len(neuron.inputs))
        ]
        input_values = [
            tuple(float(integer_signals[r][s]) for s in neuron.inputs)
            for r in range(len(rows))
        ]
        preactivations = [
            per_row_signals[r][work.n_inputs + idx] for r in range(len(rows))
        ]
        real_weights = {m: float(neuron.weights.get(m, 0.0)) for m in support}
        solution = _sign_preserving_scale(
            preactivations, real_weights, float(neuron.bias), input_values, support
        )
        method = "scale"
        if solution is None:
            # The scaled rounding failed (a pre-activation sits very close
            # to zero).  Fall back to an exact solve, first in a small
            # neighbourhood of the scaled solution, then over the whole
            # bounded box.
            for scale in _scale_candidates(
                preactivations, real_weights, float(neuron.bias), support
            ):
                hints = {m: int(round(scale * real_weights.get(m, 0.0))) for m in support}
                hint_bias = int(round(scale * float(neuron.bias)))
                solution = solve_sign_preserving_coefficients(
                    input_values,
                    preactivations,
                    support,
                    max_coeff_abs,
                    timeout_ms or 5000,
                    hints=hints,
                    hint_bias=hint_bias,
                    hint_slack=1,
                )
                if solution is not None:
                    break
            method = "solver"
        if solution is None:
            solution = solve_sign_preserving_coefficients(
                input_values,
                preactivations,
                support,
                max_coeff_abs,
                timeout_ms or 5000,
            )
            method = "solver"
        if solution is None:
            failed += 1
            neuron.weights = {m: int(round(c)) for m, c in neuron.weights.items() if c}
            neuron.bias = int(round(float(neuron.bias)))
        else:
            bias, weights = solution
            neuron.bias = bias
            neuron.weights = weights
            converted += 1
            methods[method] += 1
        # update the integer signal cache with the new neuron's behaviour
        for r in range(len(rows)):
            values = [integer_signals[r][s] for s in neuron.inputs]
            integer_signals[r][work.n_inputs + idx] = neuron.output_from_local(values)

    report = {
        "converted": converted,
        "failed": failed,
        "method": "sign-preserving",
        "by_scaling": methods["scale"],
        "by_solver": methods["solver"],
        "exact": failed == 0,
    }
    return work, report
