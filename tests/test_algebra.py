"""Tests for the algebraic layer: ANF, Boolean ring, and real polynomials."""

import itertools

import pytest

from neural_circuits.algebra import (
    BooleanRing,
    RealPolynomial,
    anf_to_real_coeffs,
    anf_to_truth_table,
    mobius_f2,
    mobius_int,
    real_coeffs_to_truth_table,
    truth_table_to_anf,
    truth_table_to_canonical_real,
    truth_table_to_real_coeffs,
    truth_table_to_ring,
    x_of,
)


def test_mobius_transforms_agree_on_xor():
    tt = [0, 1, 1, 0]
    assert truth_table_to_anf(tt) == [0, 1, 1, 0]
    assert truth_table_to_real_coeffs(tt) == [0, 1, 1, -2]


def test_anf_roundtrip_for_all_two_variable_functions():
    for bits in itertools.product([0, 1], repeat=4):
        anf = truth_table_to_anf(list(bits))
        assert anf_to_truth_table(anf) == list(bits)


def test_real_form_roundtrip_for_all_two_variable_functions():
    for bits in itertools.product([0, 1], repeat=4):
        coeffs = truth_table_to_real_coeffs(list(bits))
        assert real_coeffs_to_truth_table(coeffs) == list(bits)


def test_canonical_real_polynomial_is_exact():
    """The canonical form reproduces the function *exactly*, not just up to a threshold."""
    for bits in itertools.product([0, 1], repeat=4):
        tt = [int(b) for b in bits]
        poly = truth_table_to_canonical_real(tt)
        for mask in range(4):
            x = x_of(mask, 2)
            assert poly.evaluate(x) == pytest.approx(tt[mask])


def test_xor_is_quadratic_not_linear():
    """XOR needs the interaction term -- this is the paper's central example."""
    tt = [0, 1, 1, 0]
    poly = truth_table_to_canonical_real(tt)
    assert poly.degree() == 2
    assert (0, 1) in poly.coeffs
    assert poly.coeffs[(0, 1)] == -2.0


def test_majority_is_linear_as_a_threshold_function():
    """Majority has a *linear* threshold representation.

    Note the distinction from the canonical *interpolant*: the canonical
    real form must reproduce the function's 0/1 values exactly, which costs
    a cubic term, while a threshold only has to get the sign right, which
    costs one linear term.  Both facts are true and both are checked.
    """
    tt = [1 if sum(b) >= 2 else 0 for b in itertools.product([0, 1], repeat=3)]
    poly = truth_table_to_canonical_real(tt)
    assert poly.degree() == 3  # the exact interpolant

    from neural_circuits.synthesis.minimality import min_degree_threshold_representation

    oracle = min_degree_threshold_representation(tt, 3)
    assert oracle.min_degree == 1
    assert oracle.min_terms == 3


def test_boolean_ring_is_f2_not_reals():
    """The F_2 form of XOR is 'a + b'; the real form is 'a + b - 2ab'."""
    ring = truth_table_to_ring([0, 1, 1, 0], 2)
    assert ring.symbolic(["a", "b"]) == "a XOR b"
    assert ring.n_terms() == 2


def test_boolean_ring_operations():
    a = BooleanRing.variable(0)
    b = BooleanRing.variable(1)
    assert a.xor(b).evaluate([1, 0]) == 1
    assert a.and_(b).evaluate([1, 1]) == 1
    assert a.and_(b).evaluate([1, 0]) == 0
    assert a.not_().evaluate([0, 0]) == 1
    assert (a.and_(b)).xor(a.and_(b)).is_zero


def test_real_and_f2_forms_are_not_identical():
    """The two representations must not be conflated."""
    tt = [0, 1, 1, 0]
    anf = truth_table_to_anf(tt)
    real = anf_to_real_coeffs(anf)
    assert real != anf


def test_real_polynomial_evaluation():
    poly = RealPolynomial.from_coeffs({(): -1.0, (0,): 2.0, (1,): 2.0, (0, 1): -4.0})
    assert poly.threshold([0, 0]) == 0
    assert poly.threshold([0, 1]) == 1
    assert poly.threshold([1, 0]) == 1
    assert poly.threshold([1, 1]) == 0
    assert poly.degree() == 2
    assert poly.n_terms() == 3


def test_mobius_over_f2_is_an_involution():
    """Over GF(2) the Mobius transform is its own inverse."""
    values = [1, 3, 5, 7]
    assert mobius_f2(mobius_f2(values)) == [v & 1 for v in values]


def test_mobius_over_integers_inverts_the_zeta_transform():
    """Over the integers it inverts the subset-sum (zeta) transform, not itself."""
    values = [1, 3, 5, 7]
    zeta = [0] * len(values)
    for mask in range(len(values)):
        total = 0
        sub = mask
        while True:
            total += values[sub]
            if sub == 0:
                break
            sub = (sub - 1) & mask
        zeta[mask] = total
    assert mobius_int(zeta) == values
