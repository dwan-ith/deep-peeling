"""Control splitting (neural_circuits/hybrid/split.py)."""

import numpy as np

from neural_circuits.hybrid.deep import prove
from neural_circuits.hybrid.split import SplitPeeler


def _val(B):
    return (B.astype(np.int64) << np.arange(B.shape[1])).sum(1)


def _alu(W):
    """op (2 bits) selects a+b, a&b, a|b, a^b; W+1 output bits."""
    def f(X):
        A, B = _val(X[:, :W]), _val(X[:, W:2 * W])
        op = X[:, 2 * W] + 2 * X[:, 2 * W + 1]
        r = np.select([op == 0, op == 1, op == 2, op == 3], [A + B, A & B, A | B, A ^ B])
        return ((r[:, None] >> np.arange(W + 1)) & 1).astype(np.uint8)
    return 2 * W + 2, f


def _all(n):
    idx = np.arange(1 << n, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.uint8)


def test_alu_exact_with_splits():
    n, f = _alu(4)
    X = np.random.default_rng(0).integers(0, 2, (2000, n), dtype=np.uint8)
    M = SplitPeeler(time_limit=240, node_limit=20).fit(X, f(X), oracle=f)
    Xa = _all(n)
    assert M.solved == 5
    assert (M.predict(Xa) == f(Xa)).all()
    assert M.queries > 0


def test_z3_export_proves():
    import z3

    n, f = _alu(3)
    X = np.random.default_rng(1).integers(0, 2, (2000, n), dtype=np.uint8)
    M = SplitPeeler(time_limit=240, node_limit=20).fit(X, f(X), oracle=f)
    Xa = _all(n)
    Ya = f(Xa)

    def ref(xs):  # the truth table as a z3 expression per output (small n)
        outs = []
        for j in range(Ya.shape[1]):
            terms = [z3.And([xs[i] if r[i] else z3.Not(xs[i]) for i in range(n)]) for r in Xa[Ya[:, j] == 1]]
            outs.append(z3.Or(terms) if terms else z3.BoolVal(False))
        return outs

    st = prove(M, ref, timeout_ms=60_000)
    assert all(v == "proven" for v in st.values())


def test_no_split_needed_is_plain_deep():
    W = 6
    def f(X):
        r = _val(X[:, :W]) + _val(X[:, W:])
        return ((r[:, None] >> np.arange(W + 1)) & 1).astype(np.uint8)
    X = np.random.default_rng(0).integers(0, 2, (2000, 2 * W), dtype=np.uint8)
    M = SplitPeeler(time_limit=120).fit(X, f(X), oracle=f)
    assert M.leaves() == 1 and M.solved == W + 1
