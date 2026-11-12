"""
Algebraic normal form (ANF) over F_2 and the canonical real multilinear form.

Index conventions
-----------------
A truth table over ``n`` Boolean variables is stored as a list of length
``2 ** n`` indexed by a *mask*.  Variable ``i`` (0-based; ``i = 0`` is the
first / most significant variable) occupies bit ``n - 1 - i``.  This matches
``itertools.product([0, 1], repeat=n)`` row order, so row ``r`` of that
iterator corresponds to mask ``r``.

Two distinct canonical forms are exposed:

``anf``   -- the *algebraic normal form* over the Boolean ring F_2, where
             addition is XOR and multiplication is AND.  This is the unique
             square-free polynomial over F_2 representing the function.

``real``  -- the *real multilinear* polynomial
             ``p(x) = sum_S c_S prod_{i in S} x_i`` with integer coefficients
             such that ``p(x) == f(x)`` exactly (not merely up to a threshold)
             for every ``x in {0,1}^n``.  Because ``p`` takes only the values
             0 and 1, ``1[p(x) > 0] == f(x)``; this makes the real form a
             *guaranteed exact* threshold representation and therefore the
             canonical upper-bound baseline against which learned circuits are
             compared.

The two forms are *not* the same object.  XOR is ``a + b`` over F_2 but
``a + b - 2ab`` over the reals.  Conversions are always computed, never
guessed from a pattern match.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

__all__ = [
    "mask_of",
    "x_of",
    "mobius_f2",
    "mobius_int",
    "truth_table_to_anf",
    "anf_to_truth_table",
    "truth_table_to_real_coeffs",
    "real_coeffs_to_truth_table",
    "anf_to_real_coeffs",
    "real_coeffs_to_anf",
    "anf_support",
    "real_coeffs_support",
    "supports_from_masks",
    "counting_ones",
]

Monomial = Tuple[int, ...]


# --------------------------------------------------------------------------- #
# mask helpers
# --------------------------------------------------------------------------- #
def mask_of(x: Sequence[int]) -> int:
    """Convert a variable assignment to its bitmask index."""
    n = len(x)
    mask = 0
    for i, v in enumerate(x):
        if v:
            mask |= 1 << (n - 1 - i)
    return mask


def x_of(mask: int, n: int) -> Tuple[int, ...]:
    """Inverse of :func:`mask_of`."""
    return tuple((mask >> (n - 1 - i)) & 1 for i in range(n))


def supports_from_masks(masks: Iterable[int], n: int) -> List[Monomial]:
    """Convert masks to monomial tuples given an explicit variable count."""
    return [tuple(i for i in range(n) if m & (1 << (n - 1 - i))) for m in masks]


def counting_ones(n: int) -> List[int]:
    """Popcount of every mask in ``[0, 2**n)`` (used for degree bookkeeping)."""
    return [bin(m).count("1") for m in range(1 << n)]


# --------------------------------------------------------------------------- #
# Mobius transforms
# --------------------------------------------------------------------------- #
def mobius_f2(values: Sequence[int]) -> List[int]:
    """Mobius transform over GF(2) (XOR arithmetic)."""
    out = [int(v) & 1 for v in values]
    n = len(out).bit_length() - 1
    for i in range(n):
        bit = 1 << (n - 1 - i)
        for m in range(len(out)):
            if m & bit:
                out[m] ^= out[m ^ bit]
    return out


def mobius_int(values: Sequence[int]) -> List[int]:
    """Mobius transform over the integers (subtraction arithmetic)."""
    out = [int(v) for v in values]
    n = len(out).bit_length() - 1
    for i in range(n):
        bit = 1 << (n - 1 - i)
        for m in range(len(out)):
            if m & bit:
                out[m] -= out[m ^ bit]
    return out


# --------------------------------------------------------------------------- #
# truth table <-> ANF
# --------------------------------------------------------------------------- #
def truth_table_to_anf(tt: Sequence[int]) -> List[int]:
    """Return the F_2 algebraic normal form coefficients of a truth table.

    ``result[mask]`` is the coefficient of the monomial whose support is the
    set of variables set in ``mask``.
    """
    return mobius_f2([1 if v else 0 for v in tt])


def anf_to_truth_table(anf: Sequence[int]) -> List[int]:
    """Evaluate an ANF (F_2) on all ``2**n`` assignments."""
    n = len(anf).bit_length() - 1
    out = [0] * len(anf)
    for mask in range(len(anf)):
        acc = 0
        s = mask
        while True:
            acc ^= anf[s] & 1
            if s == 0:
                break
            s = (s - 1) & mask
        out[mask] = acc
    assert len(out) == 1 << n
    return out


# --------------------------------------------------------------------------- #
# truth table <-> real multilinear coefficients
# --------------------------------------------------------------------------- #
def truth_table_to_real_coeffs(tt: Sequence[int]) -> List[int]:
    """Canonical integer coefficients of the real multilinear polynomial.

    ``p(x) = sum_S c_S prod_{i in S} x_i`` with ``p(x) == f(x)`` exactly.
    """
    return mobius_int([int(v) for v in tt])


def real_coeffs_to_truth_table(coeffs: Sequence[int]) -> List[int]:
    """Evaluate the real multilinear polynomial on all assignments."""
    n = len(coeffs).bit_length() - 1
    out = [0] * len(coeffs)
    for mask in range(len(coeffs)):
        acc = 0
        s = mask
        while True:
            acc += coeffs[s]
            if s == 0:
                break
            s = (s - 1) & mask
        out[mask] = acc
    assert len(out) == 1 << n
    return out


# --------------------------------------------------------------------------- #
# cross conversions
# --------------------------------------------------------------------------- #
def anf_to_real_coeffs(anf: Sequence[int]) -> List[int]:
    """Convert an F_2 ANF into the equivalent exact real multilinear form."""
    return truth_table_to_real_coeffs(anf_to_truth_table(anf))


def real_coeffs_to_anf(coeffs: Sequence[int]) -> List[int]:
    """Convert exact real multilinear coefficients into the F_2 ANF."""
    return truth_table_to_anf(real_coeffs_to_truth_table(coeffs))


# --------------------------------------------------------------------------- #
# supports
# --------------------------------------------------------------------------- #
def anf_support(anf: Sequence[int], n: int) -> List[Monomial]:
    """Monomials with a non-zero F_2 coefficient."""
    return supports_from_masks((m for m, c in enumerate(anf) if c & 1), n)


def real_coeffs_support(coeffs: Sequence[int], n: int) -> List[Monomial]:
    """Monomials with a non-zero real coefficient."""
    return supports_from_masks((m for m, c in enumerate(coeffs) if c != 0), n)
