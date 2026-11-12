"""
Real multilinear polynomials over the reals.

A :class:`RealPolynomial` is a sparse map from monomials (tuples of variable
indices) to real coefficients.  Because the inputs are Boolean, only
multilinear terms are meaningful (``x_i**2 == x_i``), and this class enforces
that invariant.

Two operations matter for Neural Circuits:

* **evaluation** -- used by the differentiable training path;
* **thresholding** -- ``1[p(x) > 0]`` -- used by the discrete path.

A polynomial whose *integer* coefficients happen to reproduce a Boolean
function exactly (``p(x) in {0, 1}``) is a "canonical" real form; see
:mod:`neural_circuits.algebra.anf`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

Monomial = Tuple[int, ...]


def monomial_key(monomial: Iterable[int]) -> Monomial:
    """Canonical (sorted, de-duplicated) form of a monomial."""
    return tuple(sorted(set(int(i) for i in monomial)))


@dataclass(frozen=True)
class RealPolynomial:
    """A sparse multilinear real polynomial."""

    coeffs: Mapping[Monomial, float] = field(default_factory=dict)

    # -- construction ------------------------------------------------------- #
    @classmethod
    def from_coeffs(cls, coeffs: Mapping[Iterable[int], float]) -> "RealPolynomial":
        out: Dict[Monomial, float] = {}
        for m, c in coeffs.items():
            key = monomial_key(m)
            if c == 0:
                continue
            out[key] = float(out.get(key, 0.0)) + float(c)
        return cls(out)

    @classmethod
    def zero(cls) -> "RealPolynomial":
        return cls({})

    @classmethod
    def constant(cls, c: float) -> "RealPolynomial":
        return cls({(): float(c)}) if c != 0 else cls({})

    # -- basic properties --------------------------------------------------- #
    @property
    def bias(self) -> float:
        return float(self.coeffs.get((), 0.0))

    def degree(self) -> int:
        """Highest degree of a non-zero term (0 for the zero polynomial)."""
        if not self.coeffs:
            return 0
        return max((len(m) for m, c in self.coeffs.items() if c != 0), default=0)

    def n_terms(self) -> int:
        """Number of non-zero monomials, excluding the bias."""
        return sum(1 for m, c in self.coeffs.items() if c != 0 and m)

    def n_active(self) -> int:
        """Number of non-zero coefficients, including the bias."""
        return sum(1 for c in self.coeffs.values() if c != 0)

    def max_abs_coeff(self) -> float:
        if not self.coeffs:
            return 0.0
        return max(abs(c) for c in self.coeffs.values())

    def total_abs_coeff(self) -> float:
        return sum(abs(c) for c in self.coeffs.values())

    def terms(self) -> List[Tuple[Monomial, float]]:
        """Sorted ``(monomial, coefficient)`` pairs (by degree, then indices)."""
        return sorted(
            ((m, c) for m, c in self.coeffs.items() if c != 0),
            key=lambda item: (len(item[0]), item[0]),
        )

    def degree_histogram(self) -> Dict[int, int]:
        hist: Dict[int, int] = {}
        for m, c in self.coeffs.items():
            if c != 0:
                hist[len(m)] = hist.get(len(m), 0) + 1
        return hist

    # -- evaluation --------------------------------------------------------- #
    def evaluate(self, x: Sequence[float]) -> float:
        """Evaluate the polynomial at a single assignment."""
        total = 0.0
        for m, c in self.coeffs.items():
            if c == 0:
                continue
            prod = 1.0
            for i in m:
                prod *= float(x[i])
                if prod == 0.0:
                    break
            total += c * prod
        return total

    def evaluate_many(self, X: Sequence[Sequence[float]]) -> List[float]:
        return [self.evaluate(row) for row in X]

    def threshold(self, x: Sequence[float]) -> int:
        """The discrete output ``1[p(x) > 0]``."""
        return 1 if self.evaluate(x) > 0.0 else 0

    def threshold_truth_table(self, n_inputs: int) -> List[int]:
        """Truth table of ``1[p(x) > 0]`` over all ``2**n`` assignments."""
        out: List[int] = []
        for mask in range(1 << n_inputs):
            x = [(mask >> (n_inputs - 1 - i)) & 1 for i in range(n_inputs)]
            out.append(self.threshold(x))
        return out

    # -- algebra ------------------------------------------------------------ #
    def __add__(self, other: "RealPolynomial") -> "RealPolynomial":
        out = dict(self.coeffs)
        for m, c in other.coeffs.items():
            out[m] = out.get(m, 0.0) + c
        return RealPolynomial.from_coeffs(out)

    def __sub__(self, other: "RealPolynomial") -> "RealPolynomial":
        out = dict(self.coeffs)
        for m, c in other.coeffs.items():
            out[m] = out.get(m, 0.0) - c
        return RealPolynomial.from_coeffs(out)

    def scale(self, k: float) -> "RealPolynomial":
        return RealPolynomial.from_coeffs({m: c * k for m, c in self.coeffs.items()})

    def restricted_to(self, var_map: Mapping[int, Optional[float]]) -> "RealPolynomial":
        """Substitute constants for some variables.

        ``var_map`` maps a variable index to a constant value, or to ``None``
        to keep the variable symbolic.
        """
        out: Dict[Monomial, float] = {}
        for m, c in self.coeffs.items():
            coeff = c
            new_m: List[int] = []
            for i in m:
                if i in var_map and var_map[i] is not None:
                    coeff *= float(var_map[i])
                else:
                    new_m.append(i)
            key = monomial_key(new_m)
            out[key] = out.get(key, 0.0) + coeff
        return RealPolynomial.from_coeffs(out)

    # -- presentation ------------------------------------------------------- #
    def symbolic(self, var_names: Optional[Sequence[str]] = None, threshold: bool = True) -> str:
        """Human readable expression, e.g. ``1[ 2*a + 2*b - 4*a*b - 1 > 0 ]``."""
        names = list(var_names) if var_names else None

        def name(i: int) -> str:
            return names[i] if names and i < len(names) else f"x{i}"

        parts: List[str] = []
        for m, c in self.terms():
            if not m:
                continue
            mon = "*".join(name(i) for i in m)
            if c < 0:
                parts.append(f"- {abs(c):g}*{mon}")
            else:
                parts.append(f"+ {c:g}*{mon}")
        b = self.bias
        if b != 0:
            parts.append(f"{'+' if b > 0 else '-'} {abs(b):g}")
        body = " ".join(parts) if parts else "0"
        if not threshold:
            return body
        return f"1[ {body} > 0 ]"

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"RealPolynomial(terms={self.n_active()}, degree={self.degree()})"


def polynomial_from_threshold_coeffs(
    bias: float, weights: Mapping[Monomial, float]
) -> RealPolynomial:
    """Build a :class:`RealPolynomial` from a bias and monomial weights."""
    coeffs: Dict[Monomial, float] = {(): float(bias)}
    for m, w in weights.items():
        coeffs[monomial_key(m)] = float(w)
    return RealPolynomial.from_coeffs(coeffs)


def integer_polynomial(
    bias: int, weights: Mapping[Monomial, int]
) -> RealPolynomial:
    """Same as above but with integer coefficients (exact / discrete)."""
    return polynomial_from_threshold_coeffs(bias, weights)


def coefficient_magnitude_cost(poly: RealPolynomial) -> float:
    """A simple measure of arithmetic cost: sum of |coefficients|."""
    return poly.total_abs_coeff()


def numeric_scale_suggestion(poly: RealPolynomial) -> Optional[float]:
    """Smallest plausible common scale factor for the coefficients.

    Returns the smallest non-zero absolute coefficient, which is the natural
    normalisation point when snapping to rationals.
    """
    mags = [abs(c) for c in poly.coeffs.values() if c != 0]
    if not mags:
        return None
    return min(mags)
