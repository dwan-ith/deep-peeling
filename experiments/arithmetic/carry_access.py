"""Scalar carry only. Passive vs adaptive access, identical correlation rule."""
import json
import numpy as np


def identify(width, ask, rng, batch, active):
    remaining = list(range(2*width))
    pairs = []
    spent = 0
    while len(remaining) > 2:
        if active or not pairs:
            X = rng.integers(0, 2, (batch, 2*width), dtype=np.uint8)
            for i,j in pairs:
                X[:,j] = 1 - X[:,i]
            y = ask(X)
            spent += len(X)
        if not len(X):
            return None, spent
        distance = np.sum(X[:,remaining] ^ y[:,None], axis=0)
        i,j = sorted(remaining[k] for k in np.argsort(distance)[:2])
        pairs.append((i,j))
        remaining.remove(i)
        remaining.remove(j)
        if not active:
            keep = X[:,i] != X[:,j]
            X, y = X[keep], y[keep]
    return pairs + [tuple(remaining)], spent


def trial(width, seed, active, batch=256):
    rng = np.random.default_rng(seed)
    pin = rng.permutation(2*width)

    def ask(X):
        a,b = X[:,pin].reshape(len(X),2,width).transpose(1,0,2)
        weights = 1 << np.arange(width, dtype=np.int64)
        return ((a+b) @ weights >= 2**width).astype(np.uint8)

    found, spent = identify(width, ask, rng, batch if active else batch*(width-1), active)
    # Equal ordered pair lists are necessary and sufficient by the influence lemma.
    ref = [tuple(sorted(t)) for t in zip(pin[:width][::-1], pin[width:][::-1])]
    return dict(width=width, seed=seed, active=active, rows=spent, exact=ref == found)


if __name__ == "__main__":
    for width in (8,16,32):
        for seed in range(30):
            for active in (False, True):
                print(json.dumps(trial(width, seed, active)))
