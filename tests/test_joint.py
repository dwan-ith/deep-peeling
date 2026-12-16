"""Decomp Peeling (neural_circuits/hybrid/joint.py): small exhaustive checks.

The ALU here has inputs a = x0..x3, b = x4..x7 and opcode x8 (low), x9 (high):
op 0 add (5-bit result with carry out), 1 AND, 2 OR, 3 XOR.
"""

import itertools

import numpy as np
import pytest

from neural_circuits.hybrid.joint import DecompPeeler

W = 4
N_IN = 2 * W + 2


def _word(X, lo, w):
    return (X[:, lo:lo + w].astype(np.int64) << np.arange(w)).sum(1)


def alu(X):
    X = np.asarray(X, np.uint8)
    a, b = _word(X, 0, W), _word(X, W, W)
    op = X[:, 2 * W] + 2 * X[:, 2 * W + 1]
    r = np.select([op == 0, op == 1, op == 2, op == 3], [a + b, a & b, a | b, a ^ b])
    return ((r[:, None] >> np.arange(W + 1)) & 1).astype(np.uint8)


def adder8(X):
    X = np.asarray(X, np.uint8)
    r = _word(X, 0, 8) + _word(X, 8, 8)
    return ((r[:, None] >> np.arange(9)) & 1).astype(np.uint8)


ALL = np.array(list(itertools.product([0, 1], repeat=N_IN)), np.uint8)


def test_reserved_schedule_fills_missing_sibling_without_fake_cex():
    import time
    from neural_circuits.hybrid.joint import JointNode

    J = DecompPeeler(alu, N_IN, 5, reserve_repair=True, use_v4=False, time_limit=10)
    J.root = JointNode({}, [0], 0)
    J.root.var = 8
    J.root.kids = [JointNode({8: b}, [0], 1) for b in (0, 1)]
    J.learn_until = time.time() - 1
    J._leaves(J.root)
    assert not J.covered(0) and not J.queries
    J.complete_missing(0, time.time() + 5)
    assert J.covered(0)
    assert all(not k.dec[0].cex for k in J.root.kids)
    assert np.array_equal(J.predict(ALL, 0), alu(ALL)[:, 0])


def learn_exact(J, F, X_all, rounds=200):
    """Repair against an exhaustive check (stands in for the Z3 equivalence query)."""
    Y = F(X_all)
    for _ in range(rounds):
        bad = [(o, np.nonzero(J.predict(X_all, o) != Y[:, o])[0]) for o in range(Y.shape[1])]
        bad = [(o, w) for o, w in bad if len(w)]
        if not bad:
            return True
        o, w = bad[0]
        J.repair(o, X_all[w[0]])
    return False


def make_alu(w):
    def f(X):
        X = np.asarray(X, np.uint8)
        a, b = _word(X, 0, w), _word(X, w, w)
        op = X[:, 2 * w] + 2 * X[:, 2 * w + 1]
        r = np.select([op == 0, op == 1, op == 2, op == 3], [a + b, a & b, a | b, a ^ b])
        return ((r[:, None] >> np.arange(w + 1)) & 1).astype(np.uint8)
    return f


def test_joint_beats_v4_alone_on_6bit_alu_by_splitting_on_opcode():
    """6-bit ALU, 14 inputs, checked on all 16,384 inputs. v4 alone fits only 1 of 7 outputs;
    the joint learner splits on both opcode bits and v4 then fits every branch."""
    w = 6
    F, n = make_alu(w), 2 * w + 2
    X_all = np.array(list(itertools.product([0, 1], repeat=n)), np.uint8)
    Y = F(X_all)
    kw = dict(seed=0, time_limit=60, rows=2000, node_v4=15)
    alone = DecompPeeler(F, n, w + 1, use_split=False, use_decomp=False, **kw).fit()
    assert sum((alone.predict(X_all, o) == Y[:, o]).all() for o in range(w + 1)) < w + 1
    J = DecompPeeler(F, n, w + 1, **kw).fit()
    assert {f"x{2 * w}", f"x{2 * w + 1}"} <= {line.split()[-4] for line in J.log if "split on" in line}, J.log
    assert learn_exact(J, F, X_all)
    assert J.stats()["decomp_leaves"] == 0      # every output answered by v4 on some branch


def test_joint_exact_on_4bit_alu():
    J = DecompPeeler(alu, N_IN, W + 1, seed=0, time_limit=60, rows=2000, node_v4=15).fit()
    assert learn_exact(J, alu, ALL)


def test_anchoring_v4_fits_all_siblings():
    """A lone carry bit is not learnable by v4; with its sibling sum bits as anchors it is.
    Regression for the first joint version, which fitted v4 only to the outputs still to do."""
    rng = np.random.default_rng(1)
    J = DecompPeeler(adder8, 16, 9, seed=0, time_limit=60, use_split=False, use_decomp=False, node_v4=20)
    import time
    J.learn_until = time.time() + 40
    from neural_circuits.hybrid.joint import JointNode
    node = JointNode({}, [8], 0)
    J._fit_v4(node, [8])            # only the carry-out is still to do
    assert node.solved == {8}
    X = rng.integers(0, 2, (4000, 16), dtype=np.uint8)
    assert (node.model.predict(X)[:, node.cols[8]] == adder8(X)[:, 8]).all()


def test_split_choice_prefers_select_inputs():
    J = DecompPeeler(alu, N_IN, W + 1, seed=0, time_limit=30, use_v4=False)
    J.learn_until = J.deadline = float("inf")
    assert J._pick({}, list(range(W + 1))) in (2 * W, 2 * W + 1)


@pytest.mark.parametrize("arm,flags", [("v4", (True, False, False)), ("decomp", (False, False, True))])
def test_arm_switches(arm, flags):
    v, s, d = flags
    J = DecompPeeler(alu, N_IN, W + 1, seed=0, time_limit=20, rows=2000, node_v4=8,
                     use_v4=v, use_split=s, use_decomp=d).fit()
    st = J.stats()
    assert st["splits"] == 0
    if arm == "v4":
        assert st["decomp_leaves"] == 0
    else:
        assert st["v4_answers"] == 0
        assert learn_exact(J, alu, ALL)


def test_z3_export_agrees_with_predict():
    z3 = pytest.importorskip("z3")
    J = DecompPeeler(alu, N_IN, W + 1, seed=0, time_limit=60, rows=2000, node_v4=15).fit()
    assert learn_exact(J, alu, ALL)
    xs = [z3.Bool(f"x{i}") for i in range(N_IN)]
    for o in range(W + 1):
        e = J.z3_output(o, xs)
        for row in ALL[::37]:
            sub = [(x, z3.BoolVal(bool(b))) for x, b in zip(xs, row)]
            assert z3.is_true(z3.simplify(z3.substitute(e, *sub))) == bool(J.predict(row[None], o)[0])
