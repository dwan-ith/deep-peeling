"""Passive signed ripple-chain recovery. Final carry required, sums optional."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Chain:
    final: int
    stages: list  # high to low: oriented pins, optional sum column, sum inversion
    initial: int
    constants: dict
    invert_final: bool = False

    def _evaluate(self, x, zero):
        y = dict(self.constants)
        carry = zero ^ self.initial
        for pins, col, flip in reversed(self.stages):
            a, b, *extra = [x[i] ^ inv for i, inv in pins]
            if extra:
                carry = extra[0]
            if col is not None:
                y[col] = a ^ b ^ carry ^ flip
            carry = (a & b) | ((a ^ b) & carry)
        y[self.final] = carry ^ self.invert_final
        return [zero ^ y[j] for j in range(len(y))]

    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8)
        return np.stack(self._evaluate(X.T, np.zeros(len(X), np.uint8)), axis=1)

    def z3_outputs(self, xs):
        import z3
        return self._evaluate(xs, z3.BoolVal(False))


@dataclass
class Switched:
    pin: int
    low: Chain
    high: Chain

    def predict(self, X):
        return np.where(X[:, self.pin, None], self.high.predict(X), self.low.predict(X))

    def z3_outputs(self, xs):
        import z3
        return [z3.If(xs[self.pin], b, a) for a, b in
                zip(self.low.z3_outputs(xs), self.high.z3_outputs(xs), strict=True)]


def _decode(x, y, mask):
    branch_mask = mask
    active = set(x)
    cols = set(y)
    n = mask.bit_count()
    if n < 4:
        return None
    constants = {}
    for j in list(cols):
        ones = (y[j] & mask).bit_count()
        if min(ones, n - ones) < n / 8:
            constants[j] = bool(2 * ones > n)
            cols.remove(j)
    if not cols or len(cols) > len(x) // 2 + 1:
        return None

    # Carry is the only nonconstant output with first-order dependence.
    def strength(j):
        return max(abs(n - 2 * ((y[j] ^ v) & mask).bit_count()) for v in x.values())

    final = max(cols, key=strength)
    cols.remove(final)
    proxy = y[final]
    stages = []
    initial = False
    while active:
        n = mask.bit_count()
        if not n:
            return None
        scores = {i: n - 2 * ((proxy ^ x[i]) & mask).bit_count() for i in active}
        k = 3 if len(active) == 3 else 2
        top = sorted(active, key=lambda i: -abs(scores[i]))[:k]
        pins = [(i, scores[i] < 0) for i in top]
        active.difference_update(top)
        a, b, *extra = [x[i] ^ (-int(inv)) for i, inv in pins]
        prop = mask & (a ^ b)
        if not active:
            if extra:
                parity = a ^ b ^ extra[0]
            else:
                initial = 2 * (proxy & prop).bit_count() > prop.bit_count()
                parity = a ^ b ^ (-int(initial))
            check = mask
        else:
            # Only unequal literals pass through the preceding carry.
            parity = proxy ^ a ^ b
            check = prop
        size = check.bit_count()
        col, flip, best = None, False, size + 1
        for j in cols:
            d = ((parity ^ y[j]) & check).bit_count()
            if min(d, size - d) < best:
                col, flip, best = j, 2 * d > size, min(d, size - d)
        if 8 * best < size:
            cols.remove(col)
            proxy = y[col] ^ a ^ b ^ (-int(flip))
            # A sum refreshes the full set of rows in this branch.
            mask = branch_mask
        else:
            col = None
            mask = prop
        stages.append((pins, col, flip))
    return None if cols else Chain(final, stages, initial, constants)


def fit(X, Y, *, search_switch=False):
    """Return a hypothesis or None. One optional selector, no unused inputs.

    All pins are shuffled. Input/output polarities, presence of a third root
    pin, observed sum subset and constants are inferred. Validation on training
    rows is a rejection heuristic. Independent verification is required.
    """
    X, Y = np.asarray(X), np.asarray(Y)
    if (X.ndim != 2 or Y.ndim != 2 or not len(X) or len(X) != len(Y)
            or X.shape[1] < 2 or not Y.shape[1]
            or not np.isin(X, [0, 1]).all() or not np.isin(Y, [0, 1]).all()):
        raise ValueError("expected nonempty aligned binary matrices")
    X, Y = X.astype(np.uint8), Y.astype(np.uint8)

    def pack(A):
        return {i: int.from_bytes(row.tobytes(), "little") for i, row in
                enumerate(np.packbits(A.T, axis=1, bitorder="little"))}

    x, y = pack(X), pack(Y)
    full = (1 << len(X)) - 1

    def attempt(inputs, mask):
        model = _decode(inputs, y, mask)
        if model is None:
            return None
        pred = pack(model.predict(X))
        if all(8 * ((pred[j] ^ y[j]) & mask).bit_count() < mask.bit_count() for j in y):
            return model
        return None

    model = attempt(x, full)
    if model is None and search_switch and len(x) >= 3:
        for pin, high in x.items():
            rest = {i: v for i, v in x.items() if i != pin}
            low_model = attempt(rest, full ^ high)
            if low_model is not None:
                high_model = attempt(rest, high)
                if high_model is not None:
                    return Switched(pin, low_model, high_model)
    return model
