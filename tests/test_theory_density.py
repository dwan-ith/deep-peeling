"""Theorem 2 (docs/THEORY.md): minimum density of the adder pools, by exhaustive search."""

import itertools

import numpy as np
import pytest


def _pool(w, products=False, borrow=False):
    n = 2 * w
    X = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    a, b = X[:, :w], X[:, w:]
    cols = [np.ones(len(X), np.uint8)] + [X[:, i] for i in range(n)]
    if products:
        cols += [X[:, i] & X[:, j] for i, j in itertools.combinations(range(n), 2)]
    c = np.zeros(len(X), np.uint8)
    for i in range(w):
        u = (1 - a[:, i]) if borrow else a[:, i]
        c = (u & b[:, i]) | (u & c) | (b[:, i] & c)
        cols.append(c.copy())
    uniq = {col.tobytes(): col for col in cols}
    return np.array(list(uniq.values()))


def _min_density(M):
    span = np.zeros((1, M.shape[1]), np.uint8)
    for row in M:
        span = np.vstack([span, span ^ row])
    d = span.mean(axis=1)
    return d[d > 0].min()


@pytest.mark.parametrize("w", [2, 3, 4])
def test_affine_adder_pool(w):
    assert _min_density(_pool(w)) == 0.25


@pytest.mark.parametrize("w", [2, 3, 4])
def test_borrow_pool(w):
    assert _min_density(_pool(w, borrow=True)) == 0.25


def test_product_adder_pool():
    assert _min_density(_pool(2, products=True)) == 0.125
