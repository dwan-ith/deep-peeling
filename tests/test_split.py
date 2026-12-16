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


def test_rest_cofactor_is_substituted_in_predictions_and_proofs():
    """A legal branch fit may use its fixed input as a constant.

    y = s AND a: rest(s=0)=s is correct on that branch. Evaluating it
    unmodified at s=1 incorrectly makes the entire gated branch constant 1.
    """
    import z3
    from neural_circuits.hybrid.deep import DeepModel, Signal
    from neural_circuits.hybrid.split import SplitModel, SplitNode

    pool = [Signal("input", (i,), f"x{i}") for i in range(2)]
    rest = SplitNode(((0, 0),), [0], model=DeepModel(2, pool, [0]), solved={0: 0})
    root = SplitNode((), [0], model=DeepModel(2, pool, [None]), var=0,
                     rest=rest, gate=DeepModel(2, pool, [1]), gated={0: 1})
    model = SplitModel(2, 1, root, [], 0)
    X = _all(2)
    original = X.copy()
    assert np.array_equal(model.predict(X)[:, 0], X[:, 0] & X[:, 1])
    assert np.array_equal(X, original)
    xs = z3.Bools("s a")
    solver = z3.Solver()
    solver.add(model.z3_outputs(xs)[0] != z3.And(*xs))
    assert solver.check() == z3.unsat


def test_rows_seen_record_actual_oracle_inputs(monkeypatch):
    """All flip queries count as observed data, including clamped queries."""
    from neural_circuits.hybrid.split import SplitNode

    calls = []
    def oracle(X):
        calls.append(X.copy())
        return X[:, :1]

    def solve(self, node, X, Y):
        self._pick(((0, 0),), [0])
        node.model = None

    monkeypatch.setattr(SplitPeeler, "_solve", solve)
    X = np.array([[1, 1, 1]], dtype=np.uint8)
    model = SplitPeeler(split_bases=8).fit(X, X[:, :1], oracle=oracle)
    expected = np.unique(np.vstack([X] + calls), axis=0)
    assert np.array_equal(model.X, expected)
    assert model.queries == sum(len(q) for q in calls)
    assert all((q[:, 0] == 0).all() for q in calls)


def test_rare_conjunction_queries_and_complement(monkeypatch):
    from neural_circuits.hybrid.deep import DeepModel, Signal

    # Isolate the new rule: v4 is deliberately unavailable in this test.
    def empty_fit(self, X, Y, path, oracle):
        return DeepModel(X.shape[1], [Signal("input", (i,), f"x{i}")
                                     for i in range(X.shape[1])], [None] * Y.shape[1])
    monkeypatch.setattr(SplitPeeler, "_fit", empty_fit)
    def f(X):
        term = np.all(X[:, :10] == np.array([0, 1] * 5), axis=1).astype(np.uint8)
        return np.column_stack([term, 1 - term, X[:, 10] ^ X[:, 11]])
    X = _all(12)
    sample = X[[682, 0, 4095]]  # one rare witness, insufficient to identify irrelevant inputs passively
    M = SplitPeeler(conjunction_rule=True, max_depth=0).fit(sample, f(sample), oracle=f)
    assert M.outputs[0] is not None and M.outputs[1] is not None
    assert M.outputs[2] is None  # parity must not be accepted as a conjunction
    assert np.array_equal(M.predict(X)[:, :2], f(X)[:, :2])
    import z3
    xs = [z3.Bool(f"x{i}") for i in range(12)]
    expr = z3.And([xs[i] if i % 2 else z3.Not(xs[i]) for i in range(10)])
    solver = z3.Solver()
    out = M.z3_outputs(xs)
    solver.add(z3.Or(out[0] != expr, out[1] != z3.Not(expr)))
    assert solver.check() == z3.unsat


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


def _gated_or(W):
    """c880-like: s0.(a+b) | s1.(a&b) | s2.d | s3.~a, each term gated by its own select."""
    def f(X):
        A, B, D = _val(X[:, :W]), _val(X[:, W:2 * W]), _val(X[:, 2 * W:3 * W])
        s = X[:, 3 * W:3 * W + 4].astype(np.int64)
        full = (1 << (W + 1)) - 1
        r = ((A + B) * s[:, 0]) | ((A & B) * s[:, 1]) | (D * s[:, 2]) | ((~A & full) * s[:, 3])
        return ((r[:, None] >> np.arange(W + 1)) & 1).astype(np.uint8)
    return 3 * W + 4, f


def test_gated_or_needs_gate_splits():
    n, f = _gated_or(4)
    X = np.random.default_rng(0).integers(0, 2, (3000, n), dtype=np.uint8)
    M = SplitPeeler(time_limit=300, node_limit=20).fit(X, f(X), oracle=f)
    Xa = _all(n)
    assert M.solved == 5
    assert (M.predict(Xa) == f(Xa)).all()
    import z3
    xs = [z3.Bool(f"x{i}") for i in range(n)]
    E = M.z3_outputs(xs)
    for row in Xa[np.random.default_rng(2).choice(len(Xa), 16, replace=False)]:
        sub = [(xs[i], z3.BoolVal(bool(row[i]))) for i in range(n)]
        got = [z3.is_true(z3.simplify(z3.substitute(e, *sub))) for e in E]
        assert got == list(f(row[None, :])[0].astype(bool))


def test_no_split_needed_is_plain_deep():
    W = 6
    def f(X):
        r = _val(X[:, :W]) + _val(X[:, W:])
        return ((r[:, None] >> np.arange(W + 1)) & 1).astype(np.uint8)
    X = np.random.default_rng(0).integers(0, 2, (2000, 2 * W), dtype=np.uint8)
    M = SplitPeeler(time_limit=120).fit(X, f(X), oracle=f)
    assert M.leaves() == 1 and M.solved == W + 1
