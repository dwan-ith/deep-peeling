import itertools

import numpy as np
import pytest
import z3

from neural_circuits.hybrid.sparse_count import fit, sufficient_rows


@pytest.mark.parametrize("forest", [True, False])
def test_unknown_permutations_on_unseen_rows(forest):
    rng = np.random.default_rng(89)
    X = np.array(list(itertools.product([0, 1], repeat=12)), np.uint8)
    p, q = rng.permutation(12), rng.permutation(7)
    total = X[:, p] @ (1 << np.tile(np.arange(6), 2))
    Y = ((total[:, None] >> q) & 1).astype(np.uint8)
    I = rng.choice(len(X), sufficient_rows(6), replace=False)
    m = fit(X[I], Y[I], forest=forest)
    assert m.solved == 7
    assert np.array_equal(m.predict(X), Y)


def test_branching_and_unobserved_internal_carries():
    X = np.array(list(itertools.product([0, 1], repeat=6)), np.uint8)
    a, b, c, d, e, f = X.T
    parent = a & b
    Y = np.column_stack((e ^ f ^ parent, a ^ b, c ^ d ^ parent))
    m = fit(X, Y, forest=True)
    assert m.solved == 3
    assert np.array_equal(m.predict(X), Y)
    xs = z3.Bools("a b c d e f")
    h = m.z3_outputs(xs)
    solver = z3.Solver()
    solver.add(h[0] != z3.Xor(z3.Xor(xs[4], xs[5]), z3.And(xs[0], xs[1])))
    assert solver.check() == z3.unsat


def test_impossible_labels_and_invalid_data():
    X = np.zeros((8, 4), np.uint8)
    Y = np.zeros((8, 3), np.uint8)
    Y[0] = 1
    assert fit(X, Y).solved == 0
    with pytest.raises(ValueError):
        fit(X, Y + 1)
    with pytest.raises(ValueError):
        sufficient_rows(3, 0)
