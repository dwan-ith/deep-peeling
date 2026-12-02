"""Tests for the hybrid threshold-modular learner (neural_circuits.hybrid)."""

import itertools

import numpy as np
import pytest

from neural_circuits.hybrid import (
    And,
    HybridCircuit,
    ModUnit,
    Or,
    PeelLearner,
    ThrUnit,
    Var,
    Xor,
    certify,
    check_equivalence,
    fit_halfspace_exact,
    make_task,
    peel_congruences,
    perceptron_integer,
    FAMILIES,
)
from neural_circuits.hybrid.baselines import fit_gauss
from neural_circuits.hybrid.zp import (
    is_prime,
    nullspace_mod_p,
    nullspace_streaming,
    rank_mod_p,
    solve_mod_p,
)


# --------------------------------------------------------------------------- #
# Z_p linear algebra
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("p", [2, 3, 5, 7])
def test_nullspace_annihilates_and_has_right_dimension(p):
    rng = np.random.default_rng(p)
    A = rng.integers(0, p, size=(7, 12))
    N = nullspace_mod_p(A, p)
    assert ((A @ N) % p == 0).all()
    assert N.shape[1] == 12 - rank_mod_p(A, p)


@pytest.mark.parametrize("p", [2, 3, 5])
def test_solve_mod_p_particular_solution(p):
    rng = np.random.default_rng(10 + p)
    A = rng.integers(0, p, size=(6, 9))
    x = rng.integers(0, p, size=9)
    b = (A @ x) % p
    x0, N = solve_mod_p(A, b, p)
    assert ((A @ x0 - b) % p == 0).all()


def test_solve_detects_inconsistency():
    A = np.array([[1, 1], [1, 1]])
    assert solve_mod_p(A, [0, 1], 2) is None


def test_streaming_matches_full_nullspace():
    rng = np.random.default_rng(3)
    a = np.zeros(41, dtype=np.int64)
    a[[2, 7, 30]] = 1
    X = rng.integers(0, 2, size=(5000, 40))
    rows = X[(X @ a[:40] + 1) % 2 == 0]  # rows satisfying x2+x7+x30+1 = 0
    A = np.hstack([rows, np.ones((len(rows), 1), dtype=np.int64)])
    rep = nullspace_streaming(A, 2)
    assert rep.dim == 1 and rep.surplus > 1000
    assert ((A @ rep.basis) % 2 == 0).all()


def test_is_prime():
    assert [q for q in range(20) if is_prime(q)] == [2, 3, 5, 7, 11, 13, 17, 19]
    with pytest.raises(ValueError):
        nullspace_mod_p(np.eye(2), 4)


# --------------------------------------------------------------------------- #
# circuit semantics and Z3 equivalence
# --------------------------------------------------------------------------- #
def _all_inputs(n):
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.uint8)


def test_units_evaluate_correctly():
    X = _all_inputs(4)
    m = ModUnit(3, ((0, 1), (1, 2), (3, 1)), 1)
    t = ThrUnit(((0, 2), (2, 1), (3, -1)), 1)
    for x, vm, vt in zip(X.astype(int), m.evaluate(X), t.evaluate(X)):
        assert vm == int((x[0] + 2 * x[1] + x[3] + 1) % 3 == 0)
        assert vt == int(2 * x[0] + x[2] - x[3] >= 1)


@pytest.mark.parametrize("gate", [And, Or, Xor])
def test_z3_equivalence_agrees_with_enumeration(gate):
    n = 6
    rng = np.random.default_rng(0)
    X = _all_inputs(n)
    for trial in range(8):
        units = (
            ModUnit(int(rng.choice([2, 3])), tuple((i, int(rng.integers(1, 3))) for i in rng.choice(n, 3, replace=False)), int(rng.integers(0, 3))),
            ThrUnit(tuple((int(i), int(rng.integers(-2, 3))) for i in range(n)), int(rng.integers(-1, 3))),
        )
        a = HybridCircuit(n, units, gate((Var(0), Var(1))))
        b = HybridCircuit(n, units[::-1], gate((Var(1), Var(0))))
        assert check_equivalence(a, b).proven  # same function, different order
        c = HybridCircuit(n, units, Var(0))
        same = (a.evaluate(X) == c.evaluate(X)).all()
        r = check_equivalence(a, c)
        assert r.proven == same
        if not same:
            cex = r.counterexample[None, :]
            assert a.evaluate(cex)[0] != c.evaluate(cex)[0]


def test_parity_canonical_form():
    u = ModUnit(3, ((1, 2), (4, 1)), 2)
    c = u.canonical()
    X = _all_inputs(5)
    assert (u.evaluate(X) == c.evaluate(X)).all()
    assert c.coeffs[0][1] == 1


# --------------------------------------------------------------------------- #
# learning components
# --------------------------------------------------------------------------- #
def test_peel_recovers_parity_under_a_threshold():
    task = make_task("par_and_thr", 48, seed=1)
    rng = np.random.default_rng(0)
    X, y = task.sample(3000, rng)
    units, info = peel_congruences(X[y == 1], 2)
    assert info["reason"] == "accepted" and len(units) == 1
    true_mod = task.truth.units[0].canonical()
    assert units[0] == true_mod


def test_peel_rejects_unstructured_positives():
    task = make_task("thr_only", 48, seed=0)
    rng = np.random.default_rng(0)
    X, y = task.sample(3000, rng)
    for p in (2, 3, 5):
        units, info = peel_congruences(X[y == 1], p)
        assert units == []


def test_peel_needs_evidence():
    # too few positives: a null space exists but carries no evidence
    task = make_task("par_and_thr", 64, seed=0)
    rng = np.random.default_rng(0)
    X, y = task.sample(100, rng)
    units, info = peel_congruences(X[y == 1], 2)
    assert units == []
    assert "insufficient" in info["reason"] or info["reason"].startswith("full")


def test_halfspace_fit_is_exact_and_integer():
    task = make_task("thr_only", 40, seed=2)
    rng = np.random.default_rng(1)
    X, y = task.sample(2000, rng)
    u = fit_halfspace_exact(X, y)
    assert u is not None and (u.evaluate(X) == y).all()
    assert all(isinstance(w, int) for _, w in u.weights)


def test_halfspace_fit_rejects_parity():
    X = _all_inputs(4)
    y = (X.sum(1) % 2).astype(np.uint8)
    assert fit_halfspace_exact(X, y) is None


def test_perceptron_converges_on_separable_data():
    X = _all_inputs(5)
    y = (X.sum(1) >= 3).astype(np.uint8)
    u = perceptron_integer(X, y)
    assert u is not None and (u.evaluate(X) == y).all()


def test_gauss_baseline_learns_pure_parity_only():
    task = make_task("par_only", 40, seed=0)
    rng = np.random.default_rng(0)
    X, y = task.sample(400, rng)
    Xt, yt = task.sample(2000, rng)
    assert (fit_gauss(X, y)(Xt) == yt).all()


# --------------------------------------------------------------------------- #
# end-to-end: learn, then prove
# --------------------------------------------------------------------------- #
PEELABLE = [f for f in FAMILIES
            if make_task(f, 40).prediction not in ("boundary", "poly-peelable", "xor-peelable", "hybrid")]
POLY = [f for f in FAMILIES if make_task(f, 40).prediction == "poly-peelable"]


@pytest.mark.parametrize("family", PEELABLE)
def test_learner_recovers_and_proves(family):
    task = make_task(family, 40, seed=0)
    rng = np.random.default_rng(5)
    X, y = task.sample(40 * 40, rng)
    model = PeelLearner(seed=0).fit(X, y)
    assert model.exact, model.info
    assert (model.predict(X) == y).all()
    assert check_equivalence(model.circuit, task.truth).proven, model.describe()


@pytest.mark.parametrize("family", ["par_xor_thr", "mod3_or_thr", "mod5_set_and_thr"])
def test_not_linearly_peelable_families_are_not_learned_at_degree_1(family):
    # the learner must say "no exact circuit" rather than guess
    task = make_task(family, 40, seed=0)
    rng = np.random.default_rng(5)
    X, y = task.sample(1600, rng)
    model = PeelLearner(seed=0).fit(X, y)
    assert not model.exact


@pytest.mark.parametrize("family", POLY)
def test_polynomial_peeling_recovers_and_proves(family):
    task = make_task(family, 20, seed=0)
    rng = np.random.default_rng(5)
    X, y = task.sample(6000, rng)
    model = PeelLearner(degree=2, seed=0).fit(X, y)
    assert model.exact, model.info.get("chosen")
    assert check_equivalence(model.circuit, task.truth).proven, model.describe()


def test_residue_set_unit_matches_definition():
    from neural_circuits.hybrid.tasks import residue_set_unit

    coeffs = [(0, 2), (2, 3), (4, 1)]
    u = residue_set_unit(5, coeffs, 1, (0, 1, 3))
    X = _all_inputs(5)
    z = (2 * X[:, 0].astype(int) + 3 * X[:, 2] + X[:, 4] + 1) % 5
    assert (u.evaluate(X) == np.isin(z, (0, 1, 3))).all()
    assert u.degree == 3


def test_xor_peeling_recovers_and_proves_small_parity_xor_threshold():
    task = make_task("par2_xor_thr", 64, seed=0)
    rng = np.random.default_rng(2)
    X, y = task.sample(4096, rng)
    model = PeelLearner(seed=0).fit(X, y)
    assert model.exact and model.info["chosen"].startswith("xor-peel"), model.info.get("chosen")
    assert check_equivalence(model.circuit, task.truth).proven


def test_xor_peeling_off_means_not_learned():
    task = make_task("par2_xor_thr", 64, seed=0)
    rng = np.random.default_rng(2)
    X, y = task.sample(4096, rng)
    assert not PeelLearner(xor_support=0, seed=0).fit(X, y).exact


def test_xor_peeling_on_adder_sum_bit_generalises():
    # exponential carry weights cannot be pinned exactly from random examples,
    # but the structure (top-bit parity XOR carry threshold) must be found
    task = make_task("adder_sum", 32, seed=0)
    X, y = task.sample(8192, np.random.default_rng(0))
    Xt, yt = task.sample(20000, np.random.default_rng(1))
    model = PeelLearner(seed=0).fit(X, y)
    top = {i for i, _ in task.truth.units[0].coeffs}
    assert model.info["chosen"] == f"xor-peel(S={sorted(top)})"
    assert (model.predict(Xt) == yt).mean() > 0.99


def test_xor_screen_ranks_true_pair_first():
    from neural_circuits.hybrid.learner import xor_screen

    task = make_task("par2_xor_thr", 48, seed=1)
    X, y = task.sample(4096, np.random.default_rng(0))
    S = tuple(sorted(i for i, _ in task.truth.units[0].coeffs))
    assert xor_screen(X, y)[0][1] == S


def test_parity_xor_threshold_stays_unlearned_at_degree_2():
    task = make_task("par_xor_thr", 20, seed=0)
    rng = np.random.default_rng(5)
    X, y = task.sample(4000, rng)
    assert not PeelLearner(degree=2, seed=0).fit(X, y).exact


def test_certify_uses_counterexamples_and_proves():
    task = make_task("par_and_thr", 40, seed=3)
    rng = np.random.default_rng(0)
    X, y = task.sample(700, rng)  # deliberately small
    rep = certify(PeelLearner(seed=0), X, y, task.truth, max_rounds=40)
    assert rep.proven, rep.history[-1]


def test_noise_mode_recovers_exact_rule_under_small_noise():
    task = make_task("par_and_thr", 48, seed=0)
    rng = np.random.default_rng(1)
    X, y = task.sample(8000, rng)
    y = (y ^ (rng.random(len(y)) < 0.01)).astype(np.uint8)
    model = PeelLearner(noise=0.01, seed=0).fit(X, y)
    assert model.exact
    assert check_equivalence(model.circuit, task.truth).proven


def test_verilog_export_mentions_every_unit():
    task = make_task("mixed_primes", 30, seed=0)
    v = task.truth.to_verilog("m")
    assert v.startswith("//") and "module m" in v and "endmodule" in v
    assert v.count("wire u") == len(task.truth.units)


def test_large_n_proof_without_enumeration():
    task = make_task("code_and_weight", 400, seed=0)
    rng = np.random.default_rng(0)
    X, y = task.sample(14_000, rng)
    model = PeelLearner(seed=0).fit(X, y)
    assert model.exact
    assert check_equivalence(model.circuit, task.truth).proven  # 2^400 inputs
