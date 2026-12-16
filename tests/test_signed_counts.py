"""signed_counts (v5 candidate): subtraction is learned as a borrow chain."""

import numpy as np

from neural_circuits.hybrid.deep import DeepPeeler
from neural_circuits.hybrid.families import get_family


def _fit(m, **kw):
    n, k, f, checker = get_family("sub", m)
    X = np.random.default_rng(0).integers(0, 2, (4000, n), dtype=np.uint8)
    model = DeepPeeler(seed=0, time_limit=120, **kw).fit(X, f(X), oracle=f)
    status, _ = checker.check(model)
    return model, status


def test_subtractor_uses_borrows():
    model, status = _fit(6, signed_counts=True)
    assert all(v == "proven" for v in status.values())
    used = "\n".join(model.describe(j) for j in range(len(model.outputs)))
    assert "NOT x" in used  # a borrow #(NOT a, b, borrow_in)
    # with borrows each difference bit is a XOR of three signals at most
    assert all(model.describe(j).splitlines()[-1].count("XOR") <= 2 for j in range(len(model.outputs)))


def test_default_is_unchanged():
    model, status = _fit(4)
    assert all(v == "proven" for v in status.values())
    assert "NOT x" not in "\n".join(model.describe(j) for j in range(len(model.outputs)))
