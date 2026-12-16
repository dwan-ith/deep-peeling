"""Passive recovery on random forests of full adders, including fan-out."""
import json
import sys
from pathlib import Path

import numpy as np
import z3

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neural_circuits.hybrid.sparse_count import fit, sufficient_rows


def trial(w, seed, kind):
    rng = np.random.default_rng(seed)
    pins = rng.permutation(2*w)
    if kind == "chain":
        parents = [i-1 for i in range(w)]
    elif kind == "parallel":
        parents = [-1 if i % 8 == 0 else i-1 for i in range(w)]
    elif kind == "branching":
        parents = [-1 if i == 0 or rng.random() < .1 else int(rng.integers(i)) for i in range(w)]
    else:
        raise ValueError(kind)
    tips = sorted(set(range(w)) - set(parents))
    order = rng.permutation(w + len(tips))
    # Conservative upper bound with at most 2w outputs and w possible carries.
    n = sufficient_rows(w, .005)
    X = rng.integers(0, 2, (n, 2*w), dtype=np.uint8)

    def reference(xs, symbolic):
        sums, carries = [], []
        for i, p in enumerate(parents):
            a, b = xs[pins[i]], xs[pins[w+i]]
            c = carries[p] if p >= 0 else (z3.BoolVal(False) if symbolic else 0)
            if symbolic:
                sums.append(z3.Xor(z3.Xor(a, b), c))
                carries.append(z3.Or(z3.And(a,b), z3.And(a,c), z3.And(b,c)))
            else:
                value = a + b + c
                sums.append(value % 2)
                carries.append(value // 2)
        cols = sums + [carries[t] for t in tips]
        return [cols[i] for i in order]

    Y = np.column_stack(reference(X.T, False))
    model = fit(X, Y, forest=True)
    status = "incomplete"
    if model.solved == len(order):
        assert np.array_equal(model.predict(X), Y)
        xs = z3.Bools(" ".join(f"x{i}" for i in range(2*w)))
        target = reference(xs, True)
        solver = z3.Solver()
        solver.set(timeout=10000)
        solver.add(z3.Or([a != b for a,b in zip(model.z3_outputs(xs), target, strict=True)]))
        r = solver.check()
        status = "proven" if r == z3.unsat else "refuted" if r == z3.sat else "unknown"
    return dict(kind=kind, stages=w, seed=seed, examples=n, outputs=len(order),
                roots=parents.count(-1), fitted=model.solved, status=status)


if __name__ == "__main__":
    for kind in ("chain", "parallel", "branching"):
        for w in (32, 128, 512):
            for seed in (0, 1, 2):
                print(json.dumps(trial(w, seed, kind)), flush=True)
