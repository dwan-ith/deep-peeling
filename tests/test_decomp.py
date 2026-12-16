"""Query-based decomposition learner (neural_circuits/hybrid/decomp.py).

Every test learns a black-box function with membership queries and closes the
CEGIS loop with an exhaustive equivalence check (n <= 20), so "learned" means
exactly equal on all 2^n inputs.
"""

import numpy as np
import pytest

from neural_circuits.hybrid.decomp import DecompLearner, Node, dag_stats


def all_rows(n):
    idx = np.arange(1 << n, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.uint8)


def learn_exact(f, n, rounds=200, **kw):
    X = all_rows(n)
    y = f(X)
    L = DecompLearner(f, n, seed=0, **kw)
    L.fit()
    for r in range(rounds):
        bad = np.nonzero(L.predict(L.root, X) != y)[0]
        if not len(bad):
            return L, r
        L.repair(X[bad[0]])
    raise AssertionError("did not converge")


def AND(X, cols):
    return np.bitwise_and.reduce(X[:, cols], axis=1)


def XOR(X, cols):
    return np.bitwise_xor.reduce(X[:, cols], axis=1)


def test_read_once_or_of_blocks():
    # 20 inputs: (x0..x6 parity) OR (x7..x13 AND-ish table) OR (x14..x19 majority)
    def f(X):
        maj = (X[:, 14:20].sum(1) >= 4).astype(np.uint8)
        return XOR(X, list(range(7))) | (AND(X, [7, 8]) ^ AND(X, [9, 10, 11]) ^ X[:, 12] & X[:, 13]) | maj

    L, r = learn_exact(f, 20)
    st = dag_stats(L.root)
    assert st["ops"] >= 1 and st["max_leaf"] <= 12


def test_xor_partition_is_exact():
    # Lemma 1: XOR blocks found by mixed differences
    def f(X):
        a = (X[:, 0:7].sum(1) % 3 == 0).astype(np.uint8)
        b = (X[:, 7:14].sum(1) >= 4).astype(np.uint8)
        return a ^ b ^ X[:, 14]

    L, r = learn_exact(f, 15, T=8)
    assert L.root.kind == "op" and L.root.op == "XOR"


def test_not_all_equal_is_not_split_by_or():
    # Lemma 2: NAE passes all pairwise OR tests but has no OR decomposition; the
    # block check must reject it and the learner must still be exact.
    def f(X):
        s = X[:, :14].sum(1)
        return ((s != 0) & (s != 14)).astype(np.uint8)

    learn_exact(f, 14, T=6)


def test_low_influence_input_found_by_counterexample():
    # x0..x15 AND has influence 2^-15 per input: random flips miss it; the
    # counterexample + binary search recovers the inputs
    def f(X):
        return AND(X, list(range(16))) | (X[:, 16] & X[:, 17])

    L, r = learn_exact(f, 18, T=6)
    assert r >= 1


def test_shannon_mux():
    def f(X):
        g = (X[:, 1:9].sum(1) % 2).astype(np.uint8)
        h = (X[:, 9:17].sum(1) >= 5).astype(np.uint8)
        return np.where(X[:, 0] == 1, g, h).astype(np.uint8)

    L, r = learn_exact(f, 17, T=10)
    assert dag_stats(L.root)["mux"] >= 1


def test_query_phases_are_counted():
    L, _ = learn_exact(lambda X: XOR(X, [0, 1, 2]) | AND(X, [3, 4]), 6)
    assert sum(L.queries.values()) > 0 and "support" in L.queries


@pytest.mark.parametrize("share,localise", [(True, False), (False, True)])
def test_ablations_still_exact(share, localise):
    def f(X):
        return XOR(X, [0, 1, 2, 3]) | (AND(X, [4, 5, 6]) ^ X[:, 7]) | AND(X, list(range(8, 16)))

    learn_exact(f, 16, T=6, share=share, localise=localise)
