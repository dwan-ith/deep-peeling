"""Exploratory, exhaustive 16-input comparison. No reference feedback.

Both standalone learners see the same black box, but choose different rows.
The cascade screens deep candidates on fresh examples, then calls Decomp on
unresolved outputs. A row returns all outputs. Distinct rows count the cost
with perfect cross-output caching. Raw calls include duplicates. The final
truth table is used exclusively for scoring. No timing claims.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neural_circuits.hybrid.deep import DeepPeeler
from neural_circuits.hybrid.decomp import DecompLearner, Budget


def trial(seed):
    rng = np.random.default_rng(seed)
    p = rng.permutation(16)
    tables = rng.integers(0, 2, (2, 256), dtype=np.uint8)

    def f(X):
        a, b = (X[:, cols] @ (1 << np.arange(8)) for cols in (p[:8], p[8:]))
        sums = ((a + b)[:, None] >> np.arange(9)) & 1
        return np.column_stack((sums, tables[0, a] ^ tables[1, b])).astype(np.uint8)

    def rows(n):
        return rng.integers(0, 2, (n, 16), dtype=np.uint8)

    X, V = rows(2000), rows(512)
    model = DeepPeeler(seed=seed, time_limit=5).fit(X, f(X), oracle=None)
    accept = np.array([o is not None for o in model.outputs]) & (model.predict(V) == f(V)).all(0)
    logs, models, repairs = [], [], []
    validation = f(V)
    for j in range(10):
        calls = []

        def oracle(Q):
            if sum(map(len, calls)) + len(Q) > 200000:
                raise Budget()
            calls.append(np.packbits(Q, axis=1).copy())
            return f(Q)[:, j]

        learner = DecompLearner(oracle, 16, seed=seed, r_support=256, m_pairs=48)
        count = 0
        try:
            learner.fit()
            for _ in range(20):
                bad = np.flatnonzero(learner.predict(learner.root, V) != validation[:, j])
                if not len(bad):
                    break
                learner.repair(V[bad[0]])
                count += 1
            models.append(learner.root)
        except Budget:
            models.append(None)
        repairs.append(count)
        logs.append(np.vstack(calls))

    # Decomp calls are independent per output, so the cascade reuses their
    # deterministic predictions and charges only calls for rejected outputs.
    Z = ((np.arange(65536)[:, None] >> np.arange(16)) & 1).astype(np.uint8)
    truth = f(Z)
    deep = (model.predict(Z) == truth).all(0) & [o is not None for o in model.outputs]
    dec = np.array([m is not None and np.array_equal(DecompLearner.predict(m, Z), truth[:, j])
                    for j, m in enumerate(models)])

    def score(ok, logs):
        packed = np.vstack(logs)
        return dict(add=int(ok[:9].sum()), control=int(ok[9]), calls=len(packed),
                    distinct=int(np.unique(packed.view(np.uint16)).size))

    train = [np.packbits(X, axis=1)]
    return dict(seed=seed, deep_cut=bool(model.timed_out), decomp_cuts=models.count(None),
                deep=score(deep, train), decomp=score(dec, logs + [np.packbits(V, axis=1)]),
                repairs=repairs,
                cascade=score(np.where(accept, deep, dec), train + [np.packbits(V, axis=1)] +
                              [q for j, q in enumerate(logs) if not accept[j]]),
                routed=np.flatnonzero(~accept).tolist())


if __name__ == "__main__":
    for seed in range(3):
        print(json.dumps(trial(seed)), flush=True)
