"""
And-inverter graphs (AIGs): the gate-level form the IWLS 2020 contest scored.

An AIG has only two-input AND gates and inverted edges; its size is the
number of AND gates.  This module compiles learned circuits (threshold,
modular and formula nodes) and decision trees into an AIG, simulates it,
counts its gates, and writes the standard ASCII AIGER format (``.aag``) that
ABC and the contest tools read.

Literals: ``2*node + complemented``; node 0 is the constant, so literal 0 is
FALSE and literal 1 is TRUE.  Inputs are nodes 1..n.  AND gates are hashed
structurally and trivially simplified, so identical sub-circuits are shared.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .circuit import And, Const, HybridCircuit, ModUnit, Not, Or, ThrUnit, Var, Xor

FALSE, TRUE = 0, 1


def _neg(a: int) -> int:
    return a ^ 1


class AIG:
    def __init__(self, n_inputs: int):
        self.n = int(n_inputs)
        self.ands: List[Tuple[int, int]] = []  # node n+1+k = AND(ands[k])
        self._hash: Dict[Tuple[int, int], int] = {}
        self.outputs: List[int] = []

    # -- construction ------------------------------------------------------- #
    def input(self, i: int) -> int:
        return 2 * (i + 1)

    def AND(self, a: int, b: int) -> int:
        if a > b:
            a, b = b, a
        if a == FALSE or a == _neg(b):
            return FALSE
        if a == TRUE or a == b:
            return b
        key = (a, b)
        hit = self._hash.get(key)
        if hit is not None:
            return hit
        lit = 2 * (self.n + 1 + len(self.ands))
        self.ands.append(key)
        self._hash[key] = lit
        return lit

    def OR(self, a: int, b: int) -> int:
        return _neg(self.AND(_neg(a), _neg(b)))

    def XOR(self, a: int, b: int) -> int:
        return self.OR(self.AND(a, _neg(b)), self.AND(_neg(a), b))

    def MUX(self, s: int, t: int, e: int) -> int:
        """s ? t : e"""
        return self.OR(self.AND(s, t), self.AND(_neg(s), e))

    def AND_all(self, lits: Sequence[int]) -> int:
        lits = list(lits)
        if not lits:
            return TRUE
        while len(lits) > 1:  # balanced tree
            nxt = [self.AND(lits[i], lits[i + 1]) for i in range(0, len(lits) - 1, 2)]
            if len(lits) % 2:
                nxt.append(lits[-1])
            lits = nxt
        return lits[0]

    def OR_all(self, lits: Sequence[int]) -> int:
        return _neg(self.AND_all([_neg(l) for l in lits]))

    def XOR_all(self, lits: Sequence[int]) -> int:
        lits = list(lits)
        if not lits:
            return FALSE
        while len(lits) > 1:
            nxt = [self.XOR(lits[i], lits[i + 1]) for i in range(0, len(lits) - 1, 2)]
            if len(lits) % 2:
                nxt.append(lits[-1])
            lits = nxt
        return lits[0]

    # -- inspection --------------------------------------------------------- #
    @property
    def size(self) -> int:
        """Number of AND gates reachable from the outputs (the contest metric)."""
        seen = set()
        stack = [o >> 1 for o in self.outputs]
        while stack:
            v = stack.pop()
            if v <= self.n or v in seen:
                continue
            seen.add(v)
            a, b = self.ands[v - self.n - 1]
            stack += [a >> 1, b >> 1]
        return len(seen)

    def simulate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate every output on the rows of X; returns (rows, outputs) uint8."""
        X = np.asarray(X, dtype=bool)
        val = np.zeros((self.n + 1 + len(self.ands), X.shape[0]), dtype=bool)
        val[1 : self.n + 1] = X.T
        for k, (a, b) in enumerate(self.ands):
            va = val[a >> 1] ^ bool(a & 1)
            vb = val[b >> 1] ^ bool(b & 1)
            val[self.n + 1 + k] = va & vb
        out = [val[o >> 1] ^ bool(o & 1) for o in self.outputs]
        return np.stack(out, axis=1).astype(np.uint8)

    def to_aag(self) -> str:
        """ASCII AIGER, keeping only gates that reach an output, renumbered."""
        keep = set()
        stack = [o >> 1 for o in self.outputs]
        while stack:
            v = stack.pop()
            if v <= self.n or v in keep:
                continue
            keep.add(v)
            a, b = self.ands[v - self.n - 1]
            stack += [a >> 1, b >> 1]
        order = sorted(keep)
        remap = {v: v for v in range(self.n + 1)}
        for j, v in enumerate(order):
            remap[v] = self.n + 1 + j

        def m(l):
            return 2 * remap[l >> 1] + (l & 1)

        M = self.n + len(order)
        lines = [f"aag {M} {self.n} 0 {len(self.outputs)} {len(order)}"]
        lines += [str(2 * (i + 1)) for i in range(self.n)]
        lines += [str(m(o)) for o in self.outputs]
        for v in order:
            a, b = self.ands[v - self.n - 1]
            lines.append(f"{2 * remap[v]} {m(a)} {m(b)}")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# compiling units
# --------------------------------------------------------------------------- #
def _csd(w: int) -> List[Tuple[int, int]]:
    """Canonical signed-digit form: w = sum d * 2^k with d in {-1, +1}, fewest digits."""
    out, k = [], 0
    while w:
        if w & 1:
            d = 2 - (w & 3)  # +1 if w = 1 (mod 4), -1 if w = 3 (mod 4)
            out.append((k, d))
            w -= d
        w >>= 1
        k += 1
    return out


def compile_threshold(g: AIG, unit: ThrUnit) -> int:
    """``sum w_i x_i >= theta`` as an adder tree of signed digits plus a comparator.

    A digit  -2^k * x  is rewritten  2^k * (NOT x) - 2^k,  so every term is a
    positive bit and the constants move into the threshold.
    """
    theta = unit.theta
    columns: Dict[int, List[int]] = {}
    for i, w in unit.weights:
        lit = g.input(i)
        for k, d in _csd(w):
            if d > 0:
                columns.setdefault(k, []).append(lit)
            else:
                columns.setdefault(k, []).append(_neg(lit))
                theta += 1 << k
    total = sum(len(v) << k for k, v in columns.items())
    if theta <= 0:
        return TRUE
    if theta > total:
        return FALSE
    # carry-save reduction: full adders until every column has one bit
    k = 0
    while k <= max(columns):
        col = columns.get(k, [])
        while len(col) >= 2:
            if len(col) >= 3:
                a, b, c = col.pop(), col.pop(), col.pop()
                ab = g.XOR(a, b)
                s = g.XOR(ab, c)
                carry = g.OR(g.AND(a, b), g.AND(c, ab))
            else:
                a, b = col.pop(), col.pop()
                s, carry = g.XOR(a, b), g.AND(a, b)
            col.insert(0, s)
            columns.setdefault(k + 1, []).append(carry)
            if len(col) == 1:
                break
        columns[k] = col
        k += 1
    width = max(max(columns) + 1, theta.bit_length())
    bits = [columns.get(j, [FALSE])[0] if columns.get(j) else FALSE for j in range(width)]
    # S >= T for a constant T, scanning from the least significant bit
    ge = TRUE
    for j in range(width):
        if (theta >> j) & 1:
            ge = g.AND(bits[j], ge)
        else:
            ge = g.OR(bits[j], ge)
    return ge


def compile_mod(g: AIG, unit: ModUnit) -> int:
    """``sum a_i x_i + b == 0 (mod p)``: XOR tree for p = 2, one-hot residues otherwise."""
    p = unit.p
    if p == 2:
        par = g.XOR_all([g.input(i) for i, _ in unit.coeffs])
        return _neg(par) if unit.b == 0 else par
    state = [TRUE if r == unit.b % p else FALSE for r in range(p)]
    for i, a in unit.coeffs:
        x = g.input(i)
        state = [g.MUX(x, state[(r - a) % p], state[r]) for r in range(p)]
    return state[0]


def compile_circuit(g: AIG, c: HybridCircuit) -> int:
    lits = []
    for u in c.units:
        if isinstance(u, ThrUnit):
            lits.append(compile_threshold(g, u))
        elif isinstance(u, ModUnit):
            lits.append(compile_mod(g, u))
        else:
            raise NotImplementedError(f"AIG compilation of {type(u).__name__}")

    def node(f):
        if isinstance(f, Var):
            return lits[f.unit]
        if isinstance(f, Const):
            return TRUE if f.value else FALSE
        if isinstance(f, Not):
            return _neg(node(f.child))
        if isinstance(f, And):
            return g.AND_all([node(x) for x in f.children])
        if isinstance(f, Or):
            return g.OR_all([node(x) for x in f.children])
        if isinstance(f, Xor):
            return g.XOR_all([node(x) for x in f.children])
        raise TypeError(f)

    return node(c.formula)


def compile_tree(g: AIG, tree, feature_offset: Optional[Sequence[int]] = None) -> int:
    """A fitted sklearn DecisionTreeClassifier on 0/1 features, as a mux tree."""
    t = tree.tree_
    classes = tree.classes_

    def rec(v):
        if t.children_left[v] == -1:
            return TRUE if classes[int(np.argmax(t.value[v][0]))] == 1 else FALSE
        f = int(t.feature[v])
        x = g.input(f if feature_offset is None else feature_offset[f])
        # sklearn sends x <= 0.5 (i.e. x = 0) left
        return g.MUX(x, rec(t.children_right[v]), rec(t.children_left[v]))

    return rec(0)


def quantise(c: HybridCircuit, shift: int) -> HybridCircuit:
    """Divide every threshold unit's weights by 2^shift (rounded): fewer gates,
    slightly different function.  Used only to meet a gate budget."""
    if shift <= 0:
        return c
    units = []
    for u in c.units:
        if isinstance(u, ThrUnit):
            s = float(1 << shift)
            w = tuple((i, int(round(v / s))) for i, v in u.weights)
            units.append(ThrUnit(w, int(np.ceil(u.theta / s - 1e-9))))
        else:
            units.append(u)
    return HybridCircuit(c.n_inputs, tuple(units), c.formula, c.names)


def circuit_aig(c: HybridCircuit) -> AIG:
    g = AIG(c.n_inputs)
    g.outputs.append(compile_circuit(g, c))
    return g
