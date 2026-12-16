"""Bottom-up signed count decoder with a per-output Hamming budget."""
from itertools import combinations, product
import numpy as np
from .anchored import Chain, Switched


def _chain(X, Y, ids, t):
    n = len(X)
    if n <= 2*t:
        return None
    full = (1 << n) - 1

    def pack(A):
        return [int.from_bytes(row.tobytes(), "little") for row in
                np.packbits(A.T, axis=1, bitorder="little")]

    x, y = pack(X), pack(Y)
    constants = {j: v.bit_count() > t for j, v in enumerate(y)
                 if min(v.bit_count(), n - v.bit_count()) <= t}
    cols = set(range(len(y))) - constants.keys()
    if len(cols) != len(ids)//2 + 1:
        return None
    # With <= t corruptions at least one of t+1 disjoint chunks is clean.
    indexes = []
    for r in range(t+1):
        lo, hi = n*r//(t+1), n*(r+1)//(t+1)
        mask = (1 << (hi-lo)) - 1
        table = {}
        for i, j in combinations(ids, 2):
            key = ((x[i] ^ x[j]) >> lo) & mask
            table.setdefault(key, []).append((i, j))
        indexes.append((lo, mask, table))

    active = set(ids)

    def match(carry, triple):
        for col in sorted(cols):
            for flip in (False, True):
                residual = y[col] ^ carry ^ (full if flip else 0)
                for k in (sorted(active) if triple else (None,)):
                    key = residual ^ (0 if k is None else x[k])
                    for lo, mask, table in indexes:
                        for i, j in table.get((key >> lo) & mask, ()):
                            if i not in active or j not in active or (triple and k <= j):
                                continue
                            if (key ^ x[i] ^ x[j]).bit_count() <= t:
                                return (i,j,k) if triple else (i,j), col, flip
        return None

    stages = []
    carry = 0
    found = match(carry, len(ids) % 2)
    while found:
        group, col, raw_flip = found
        active.difference_update(group)
        cols.remove(col)
        # The current parity cannot tell which literals are complemented.
        # Resolve that choice with the next sum or the terminal carry.
        for signs in product((False, True), repeat=len(group)):
            a, b, *extra = [x[i] ^ (full if s else 0) for i, s in zip(group, signs)]
            nxt = (a & b) | ((a ^ b) & (extra[0] if extra else carry))
            if active:
                candidate = match(nxt, False)
                if candidate is None:
                    continue
            else:
                final, = cols
                dist = (y[final] ^ nxt).bit_count()
                if min(dist, n-dist) > t:
                    continue
            stages.append((list(zip(group, signs)), col, raw_flip ^ bool(sum(signs)%2)))
            if not active:
                return Chain(final, stages[::-1], False, constants, dist > t)
            carry, found = nxt, candidate
            break
        else:
            return None
    return None


def fit(X, Y, *, errors=1, search_switch=False):
    """All sums and final carry required. errors counts flips per output per branch."""
    X, Y = np.asarray(X), np.asarray(Y)
    if (X.ndim != 2 or Y.ndim != 2 or not len(X) or len(X) != len(Y)
            or X.shape[1] < 2 or not Y.shape[1] or not isinstance(errors, int)
            or errors < 0 or not np.isin(X, [0,1]).all() or not np.isin(Y, [0,1]).all()):
        raise ValueError("expected binary matrices and a nonnegative integer error budget")
    X, Y = X.astype(np.uint8), Y.astype(np.uint8)
    ids = list(range(X.shape[1]))
    model = _chain(X, Y, ids, errors)
    if model is None and search_switch and len(ids) >= 3:
        for i in ids:
            rest = [j for j in ids if j != i]
            high = X[:, i].astype(bool)
            low_model = _chain(X[~high], Y[~high], rest, errors)
            if low_model is not None:
                high_model = _chain(X[high], Y[high], rest, errors)
                if high_model is not None:
                    return Switched(i, low_model, high_model)
    return model
