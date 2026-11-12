"""
The Boolean ring over F_2.

Elements are square-free polynomials over F_2: a set of monomials, combined
with XOR (symmetric difference of supports) for addition and AND
(convolution mod 2) for multiplication.  This is the *algebraic normal form*
of a Boolean function.

This module deliberately keeps the F_2 ring separate from the real polynomial
ring used for training.  The two are **not** isomorphic:

* over F_2, ``a XOR b = a + b``;
* over the reals, ``a XOR b = a + b - 2ab``.

Confusing the two produces wrong "algebraic normal forms".  Conversions
between the rings are computed explicitly in
:mod:`neural_circuits.algebra.transformations`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Sequence, Tuple

Monomial = Tuple[int, ...]


@dataclass(frozen=True)
class BooleanRing:
    """An element of the Boolean ring F_2[x_1, ..., x_n] / (x_i^2 - x_i)."""

    support: FrozenSet[Monomial] = frozenset()

    # -- construction ------------------------------------------------------- #
    @classmethod
    def from_support(cls, terms: Iterable[Iterable[int]]) -> "BooleanRing":
        norm = {tuple(sorted(set(int(i) for i in t))) for t in terms}
        return cls(frozenset(norm))

    @classmethod
    def zero(cls) -> "BooleanRing":
        return cls(frozenset())

    @classmethod
    def one(cls) -> "BooleanRing":
        return cls(frozenset({()}))

    @classmethod
    def variable(cls, index: int) -> "BooleanRing":
        return cls(frozenset({(index,)}))

    # -- properties --------------------------------------------------------- #
    @property
    def is_zero(self) -> bool:
        return not self.support

    @property
    def is_one(self) -> bool:
        return self.support == frozenset({()})

    def n_terms(self) -> int:
        return len(self.support)

    def degree(self) -> int:
        if not self.support:
            return 0
        return max(len(m) for m in self.support)

    def terms(self) -> List[Monomial]:
        return sorted(self.support, key=lambda m: (len(m), m))

    # -- ring operations ---------------------------------------------------- #
    def xor(self, other: "BooleanRing") -> "BooleanRing":
        return BooleanRing(self.support ^ other.support)

    def __xor__(self, other: "BooleanRing") -> "BooleanRing":
        return self.xor(other)

    def __add__(self, other: "BooleanRing") -> "BooleanRing":
        return self.xor(other)

    def and_(self, other: "BooleanRing") -> "BooleanRing":
        """Convolution mod 2 of the two supports."""
        out: set = set()
        for a in self.support:
            for b in other.support:
                merged = tuple(sorted(set(a) | set(b)))
                if merged in out:
                    out.discard(merged)
                else:
                    out.add(merged)
        return BooleanRing(frozenset(out))

    def __and__(self, other: "BooleanRing") -> "BooleanRing":
        return self.and_(other)

    def __mul__(self, other: "BooleanRing") -> "BooleanRing":
        return self.and_(other)

    def not_(self) -> "BooleanRing":
        """Ring complement ``1 + f`` (XOR with the constant 1)."""
        return BooleanRing(self.support ^ frozenset({()}))

    def __invert__(self) -> "BooleanRing":
        return self.not_()

    # -- evaluation --------------------------------------------------------- #
    def evaluate(self, x: Sequence[int]) -> int:
        acc = 0
        for m in self.support:
            prod = 1
            for i in m:
                if not x[i]:
                    prod = 0
                    break
            acc ^= prod
        return acc

    def truth_table(self, n_inputs: int) -> List[int]:
        return [
            self.evaluate([(mask >> (n_inputs - 1 - i)) & 1 for i in range(n_inputs)])
            for mask in range(1 << n_inputs)
        ]

    # -- presentation ------------------------------------------------------- #
    def symbolic(self, var_names: Sequence[str]) -> str:
        """Render as a XOR of AND-terms, e.g. ``a*b XOR c``."""
        names = list(var_names)
        parts: List[str] = []
        for m in self.terms():
            if not m:
                parts.append("1")
            elif len(m) == 1:
                parts.append(names[m[0]])
            else:
                parts.append("*".join(names[i] for i in m))
        if not parts:
            return "0"
        return " XOR ".join(parts)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"BooleanRing(terms={self.n_terms()}, degree={self.degree()})"


def anf_dict_from_support(support: Iterable[Iterable[int]]) -> Dict[Monomial, int]:
    """Convenience: ``{monomial: 1}`` mapping."""
    return {tuple(sorted(set(int(i) for i in t))): 1 for t in support}
