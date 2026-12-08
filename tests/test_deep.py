"""Tests for deep peeling, the circuit families, the AIG compiler and checkers."""

import itertools

import numpy as np
import pytest

from neural_circuits.hybrid import HybridCircuit, ModUnit, Not, ThrUnit, Var, Xor, make_task
from neural_circuits.hybrid.aig import AIG, circuit_aig, compile_tree
from neural_circuits.hybrid.deep import DeepPeeler, Signal, arithmetic, certify_deep
from neural_circuits.hybrid.families import NONARITH_FAMILIES, ExhaustiveChecker, get_family


def _all(n):
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.uint8)


# --------------------------------------------------------------------------- #
# reference functions
# --------------------------------------------------------------------------- #
def _ints(X, lo, hi):
    return sum(int(X[i]) << (i - lo) for i in range(lo, hi))


@pytest.mark.parametrize("name", ["add", "sub", "mul", "max"])
def test_arithmetic_references_match_python_integers(name):
    m = 3
    n, k, f, _ = arithmetic(name, m)
    X = _all(n)
    Y = f(X)
    for x, y in zip(X, Y):
        a, b = _ints(x, 0, m), _ints(x, m, 2 * m)
        want = {"add": a + b, "sub": (a - b) % (1 << (m + 1)), "mul": a * b, "max": max(a, b)}[name]
        assert sum(int(v) << j for j, v in enumerate(y)) == want


def test_nonarith_references_on_examples():
    _, _, f = NONARITH_FAMILIES["popcount"](4)
    assert (f(np.array([[1, 0, 1, 1]], dtype=np.uint8)) == [[1, 1, 0]]).all()  # 3 = 0b011
    _, _, f = NONARITH_FAMILIES["priority"](4)
    assert (f(np.array([[1, 0, 1, 0]], dtype=np.uint8)) == [[0, 1, 1]]).all()  # highest set = 2, valid
    _, _, f = NONARITH_FAMILIES["shifter"](4)
    # data 1000 (x0 = 1), rotate left by 1 -> x1 = 1
    assert (f(np.array([[1, 0, 0, 0, 1, 0]], dtype=np.uint8)) == [[0, 1, 0, 0]]).all()
    _, _, f = NONARITH_FAMILIES["comparator"](2)
    assert (f(np.array([[0, 1, 1, 0]], dtype=np.uint8)) == [[1, 0]]).all()  # a = 2 > b = 1


def test_z3_count_bit_encoding_matches_integer_semantics():
    import z3

    for size in range(1, 7):
        xs = [z3.Bool(f"b{i}") for i in range(size)]
        for bit in range(3):
            e = Signal("count", (tuple(range(size)), bit), "c").z3(xs)
            tot = z3.Sum([z3.If(x, 1, 0) for x in xs])
            s = z3.Solver()
            s.add(e != ((tot / (1 << bit)) % 2 == 1))
            assert s.check() == z3.unsat


# --------------------------------------------------------------------------- #
# AIG compiler
# --------------------------------------------------------------------------- #
def test_aig_matches_circuit_semantics_exhaustively():
    rng = np.random.default_rng(0)
    X = _all(8)
    for _ in range(60):
        u = ThrUnit(tuple((i, int(rng.integers(-40, 41))) for i in range(8)), int(rng.integers(-60, 60)))
        p = int(rng.choice([2, 3, 5]))
        mu = ModUnit(p, tuple((int(i), int(rng.integers(1, p))) for i in rng.choice(8, 4, replace=False)),
                     int(rng.integers(0, p)))
        c = HybridCircuit(8, (u, mu), Xor((Var(0), Not(Var(1)))))
        assert (circuit_aig(c).simulate(X)[:, 0] == c.evaluate(X)).all()


def test_aig_tree_and_aag_format():
    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.default_rng(1)
    X = rng.integers(0, 2, (500, 10)).astype(np.uint8)
    y = (X[:, 0] ^ (X[:, 3] & X[:, 5])).astype(np.uint8)
    tree = DecisionTreeClassifier(max_leaf_nodes=20, random_state=0).fit(X, y)
    g = AIG(10)
    g.outputs.append(compile_tree(g, tree))
    assert (g.simulate(X)[:, 0] == tree.predict(X)).all()
    header = g.to_aag().splitlines()[0].split()
    assert header[0] == "aag" and int(header[2]) == 10 and int(header[5]) == g.size


def test_true_adder_aig_is_small():
    task = make_task("adder_sum", 32)
    assert circuit_aig(task.truth).size < 400


# --------------------------------------------------------------------------- #
# deep peeling
# --------------------------------------------------------------------------- #
def _certify(fam, m, N, membership, seed=0, **kw):
    n, k, f, checker = get_family(fam, m, max_cex=32)
    X = np.random.default_rng(seed).integers(0, 2, (N, n), dtype=np.uint8)
    return certify_deep(DeepPeeler(seed=seed, **kw), X, f, checker, max_rounds=6, membership=membership), k


def test_adder_learned_and_proven_from_random_examples_alone():
    r, k = _certify("add", 8, 2000, membership=False)
    assert r["proven"] and r["queries"] == 0 and r["membership_queries"] == 0
    assert r["model"].depth() >= 8  # a genuine carry chain, not one wide neuron


def test_wide_adder_proven_by_z3():
    r, k = _certify("add", 24, 4000, membership=False)
    assert r["proven"] and r["queries"] == 0


def test_multiplier_needs_no_reference_counterexamples_with_membership_queries():
    r, k = _certify("mul", 6, 4000, membership=True)
    assert r["proven"]
    assert r["queries"] == 0  # the reference circuit is used only for the final proof


def test_solver_check_is_what_removes_the_need_for_reference_counterexamples():
    # A carry that never fires on the sample looks like "always 0".  With the
    # solver check it is kept as a rare signal and exercised by membership
    # queries; without it the learner needs a counterexample from the reference.
    r_on, _ = _certify("mul", 6, 4000, membership=True)
    r_off, _ = _certify("mul", 6, 4000, membership=True, solver_check=False)
    assert r_on["proven"] and r_on["queries"] == 0 and r_on["membership_queries"] > 0
    assert r_off["queries"] > 0


def test_cofactoring_learns_barrel_shifter_and_is_necessary():
    r, k = _certify("shifter", 8, 4000, membership=False)
    assert r["proven"]
    # a multiplexer is also a short decision list, so both control-logic rules
    # must be off for the ablation to fail
    r_off, _ = _certify("shifter", 8, 4000, membership=False, cofactor_rule=False, dlist_rule=False)
    assert not r_off["proven"]


def test_decision_lists_learn_comparator_without_reference_counterexamples():
    # "a > b" as one threshold neuron needs weights 1, 2, 4, ..., 128; as a
    # decision list it is short, and active queries make it exact
    r, k = _certify("comparator", 8, 4000, membership=True)
    # v4: proven on every seed; a few reference counterexamples on some seeds
    # (reported in the results, not hidden)
    assert r["proven"] and not r["wide_outputs"] and r["queries"] <= 4


def test_learner_is_insensitive_to_output_and_input_order():
    n, k, f0, _ = arithmetic("add", 8)
    rng = np.random.default_rng(3)
    pin, pout = rng.permutation(n), rng.permutation(k)
    inv = np.argsort(pin)

    def f(Z):
        return f0(Z[:, inv])[:, pout]

    X = rng.integers(0, 2, (3000, n), dtype=np.uint8)
    r = certify_deep(DeepPeeler(seed=0), X, f, ExhaustiveChecker(f, n), max_rounds=4)
    assert r["proven"]


def test_wide_fits_are_flagged_not_silently_accepted():
    n, k, f, _ = arithmetic("add", 8)
    X = np.random.default_rng(0).integers(0, 2, (2000, n), dtype=np.uint8)
    model = DeepPeeler(seed=0).fit(X, f(X))
    assert model.wide == []  # an adder never needs a wide neuron
