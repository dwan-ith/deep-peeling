"""UnifiedLearner (neural_circuits/hybrid/unified.py): front end + joint fallback + repair."""
import itertools

import numpy as np
import pytest

from neural_circuits.hybrid.unified import UnifiedLearner

W = 4
N_IN = 2 * W + 2
ALL = np.array(list(itertools.product([0, 1], repeat=N_IN)), np.uint8)


def _word(X, lo, w):
    return (X[:, lo:lo + w].astype(np.int64) << np.arange(w)).sum(1)


def alu(X):
    X = np.asarray(X, np.uint8)
    a, b = _word(X, 0, W), _word(X, W, W)
    op = X[:, 2 * W] + 2 * X[:, 2 * W + 1]
    r = np.select([op == 0, op == 1, op == 2, op == 3], [a + b, a & b, a | b, a ^ b])
    return ((r[:, None] >> np.arange(W + 1)) & 1).astype(np.uint8)


def learn_exact(U, F, X_all, rounds=200):
    Y = F(X_all)
    for _ in range(rounds):
        P = U.predict(X_all)
        bad = np.nonzero((P != Y).any(0))[0]
        if not len(bad):
            return True
        o = int(bad[0])
        w = np.nonzero(P[:, o] != Y[:, o])[0][0]
        U.repair(o, X_all[w])
    return False


def test_front_end_alone_solves_a_permuted_comparator():
    """A function the shared-probe front end is known to recover (majority chain):
    no leftover output should reach the joint learner."""
    p = np.random.default_rng(77).permutation(12)

    def f(X):
        a, b = np.split(X[:, p], 2, axis=1)
        weights = 1 << np.arange(6)
        return (a @ weights < b @ weights).astype(np.uint8)[:, None]

    U = UnifiedLearner(f, 12, 1, seed=0, time_limit=10).fit()
    assert U.owner == {0: "probe"} and U.peeler is None
    x = ((np.arange(4096)[:, None] >> np.arange(12)) & 1).astype(np.uint8)
    assert np.array_equal(U.predict(x), f(x))


def test_joint_fills_what_the_front_end_cannot_on_an_alu():
    """An opcode-selected ALU is not a single routing/XOR/majority/table shape the
    front end fits directly; the joint learner (v4 + control split + decomposition)
    must pick up whatever is left, and repair must reach full agreement."""
    U = UnifiedLearner(alu, N_IN, W + 1, seed=0, time_limit=30,
                        joint_kw=dict(rows=2000, node_v4=10)).fit()
    assert U.rest, "expected at least one output left for the joint learner"
    assert learn_exact(U, alu, ALL)


def test_refuted_probe_output_is_demoted_and_repaired():
    """Directly corrupt a front-end answer (as a stand-in for an output it got
    wrong), then drive it through UnifiedLearner.repair and check it converges."""
    n = 6

    def f(X):
        X = np.asarray(X, np.uint8)
        return (X[:, 0] ^ X[:, 1] ^ X[:, 2])[:, None].astype(np.uint8)

    U = UnifiedLearner(f, n, 1, seed=0, time_limit=10).fit()
    assert U.owner[0] == "probe"
    from neural_circuits.hybrid.local_rules import Lut
    bad = Lut((), 0)
    idx = n + len(U.graph.gates)
    U.graph.gates.append(bad)
    U.graph.outputs[0] = idx  # now predicts constant 0 everywhere: wrong on half the rows

    X_all = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    assert not np.array_equal(U.predict(X_all), f(X_all))
    assert learn_exact(U, f, X_all)
    assert 0 in U.repaired


def test_z3_outputs_matches_predict():
    z3 = pytest.importorskip("z3")
    U = UnifiedLearner(alu, N_IN, W + 1, seed=0, time_limit=30,
                        joint_kw=dict(rows=2000, node_v4=10)).fit()
    assert learn_exact(U, alu, ALL)
    xs = [z3.Bool(f"x{i}") for i in range(N_IN)]
    exprs = U.z3_outputs(xs)
    for o, e in enumerate(exprs):
        assert e is not None
        for row in ALL[::37]:
            sub = [(x, z3.BoolVal(bool(b))) for x, b in zip(xs, row)]
            assert z3.is_true(z3.simplify(z3.substitute(e, *sub))) == bool(U.predict(row[None])[0, o])
