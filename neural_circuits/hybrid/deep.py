"""
Deep peeling: learn a multi-output circuit layer by layer from random examples.

The single-output learner fits each output as a *shallow* threshold-modular
circuit over the raw inputs.  Arithmetic circuits are deep: the top bit of an
adder depends on a carry chain whose weights grow like 2^i, which no learner
can pin down from random examples (docs/HYBRID.md section 4c).  Deep peeling
instead grows a **pool of signals** and learns each output over the pool, so
each new layer is small.

Pool signals are of four kinds, all built from generic rules (no circuit
templates):

  input      x_i
  product    x_i AND x_j            (added only when the learner is stuck)
  learned    an output (or one unit of an output's circuit), once learned exactly
  count bit  bit k >= 1 of  sum_{s in S} s,  for every set S that an output was
             found to be the parity of.  The parity is bit 0 of that count; the
             higher bits are the natural candidate hidden signals (in arithmetic
             they are carries).  Bit k of a count is a modular-threshold neuron:
             [ (sum_S s) mod 2^(k+1) >= 2^k ].

Each round tries every unsolved output, in this order, and accepts the first
exact fit (consistent with every training example, and over-determined by at
least ``slack`` extra rows):

  1. the output equals a pool signal (or its complement);
  2. the output is an affine GF(2) function (a parity) of pool signals,
     found by Gaussian elimination;
  3. the output is a small threshold-modular circuit over the pool, found by the
     single-output learner (``PeelLearner``), when the pool is small enough.

Every learned signal has an exact symbolic definition, so the whole network
can be evaluated on new inputs and proved equal to a reference with Z3.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .zp import solve_mod_p

# --------------------------------------------------------------------------- #
# signals
# --------------------------------------------------------------------------- #
@dataclass
class Signal:
    kind: str                  # input | product | parity | count | circuit | const
    args: Tuple                # kind-specific (indices into the pool, etc.)
    name: str
    depth: int = 0

    def compute(self, cols: List[np.ndarray]) -> np.ndarray:
        k, a = self.kind, self.args
        if k == "const":
            return np.full(len(cols[0]), a[0], dtype=np.uint8)
        if k == "product":
            return cols[a[0]] & cols[a[1]]
        if k == "parity":
            S, b = a
            out = np.full(len(cols[0]), b, dtype=np.uint8)
            for s in S:
                out ^= cols[s]
            return out
        if k == "count":
            S, bit = a
            tot = np.zeros(len(cols[0]), dtype=np.int64)
            for s in S:
                tot += cols[s]
            return ((tot >> bit) & 1).astype(np.uint8)
        if k == "circuit":
            S, circ = a  # circuit over the pool signals S (local indices)
            return circ.evaluate(np.stack([cols[s] for s in S], axis=1))
        raise ValueError(k)

    def z3(self, ex: List):
        import z3

        k, a = self.kind, self.args
        if k == "const":
            return z3.BoolVal(bool(a[0]))
        if k == "product":
            return z3.And(ex[a[0]], ex[a[1]])
        if k == "parity":
            S, b = a
            acc = z3.BoolVal(bool(b))
            for s in S:
                acc = z3.Xor(acc, ex[s])
            return acc
        if k == "count":
            # binary count as a Boolean incrementer chain (pure propositional
            # logic: far easier for the solver than integer division)
            S, bit = a
            bits = []
            for s in S:
                carry = ex[s]
                for i in range(len(bits)):
                    bits[i], carry = z3.Xor(bits[i], carry), z3.And(bits[i], carry)
                bits.append(carry)
            return bits[bit] if bit < len(bits) else z3.BoolVal(False)
        if k == "circuit":
            S, circ = a
            return circ.to_z3([ex[s] for s in S])
        raise ValueError(k)


@dataclass
class DeepModel:
    n_inputs: int
    pool: List[Signal]
    outputs: List[Optional[int]]          # pool index of each output, None = unsolved
    log: List[Dict] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def solved(self) -> int:
        return sum(o is not None for o in self.outputs)

    def _columns(self, X: np.ndarray) -> List[np.ndarray]:
        X = np.asarray(X, dtype=np.uint8)
        cols: List[np.ndarray] = []
        for s in self.pool:
            cols.append(X[:, s.args[0]].copy() if s.kind == "input" else s.compute(cols))
        return cols

    def predict(self, X: np.ndarray) -> np.ndarray:
        cols = self._columns(X)
        out = np.zeros((len(X), len(self.outputs)), dtype=np.uint8)
        for j, o in enumerate(self.outputs):
            if o is not None:
                out[:, j] = cols[o]
        return out

    def z3_outputs(self, xs: Sequence) -> List:
        ex: List = []
        for s in self.pool:
            ex.append(xs[s.args[0]] if s.kind == "input" else s.z3(ex))
        return [ex[o] if o is not None else None for o in self.outputs]

    def describe(self, j: int) -> str:
        """The definition chain of output j, depth-first."""
        seen, lines = set(), []

        def rec(i):
            if i in seen or self.pool[i].kind == "input":
                return
            seen.add(i)
            s = self.pool[i]
            deps = list(s.args[0]) if s.kind in ("parity", "count", "circuit") else (
                list(s.args) if s.kind == "product" else [])
            for d in deps:
                rec(d)
            lines.append(f"{s.name} := {self._def(s)}")

        rec(self.outputs[j])
        return "\n".join(lines)

    def _def(self, s: Signal) -> str:
        nm = lambda i: self.pool[i].name
        if s.kind == "product":
            return f"{nm(s.args[0])} AND {nm(s.args[1])}"
        if s.kind == "parity":
            S, b = s.args
            return " XOR ".join([nm(i) for i in S] + (["1"] if b else [])) or "0"
        if s.kind == "count":
            S, bit = s.args
            return f"bit {bit} of #({', '.join(nm(i) for i in S)})"
        if s.kind == "circuit":
            S, circ = s.args
            return circ.describe() + "  over (" + ", ".join(f"x{k}={nm(i)}" for k, i in enumerate(S)) + ")"
        return s.kind

    def depth(self) -> int:
        return max((self.pool[o].depth for o in self.outputs if o is not None), default=0)


# --------------------------------------------------------------------------- #
# the learner
# --------------------------------------------------------------------------- #
class DeepPeeler:
    """Layer-by-layer exact learner for multi-output Boolean functions.

    slack        : rows beyond the number of unknowns required before an
                   affine fit is accepted (evidence, as in PeelLearner).
    max_rounds   : rounds of "try every unsolved output".
    products     : allow pairwise-AND features of the inputs when stuck.
    shallow_pool : run the single-output threshold-modular learner on the pool
                   only while the pool has at most this many signals.
    count_rule   : propose count bits of discovered parity sets (the algebraic
                   source of hidden signals).  Off = hidden signals must come
                   from ``candidates`` (e.g. a trained network's neurons).
    snap_tol     : a candidate is snapped to the single threshold neuron over
                   the pool that disagrees with it on at most this fraction of
                   training rows; the *snapped* (exact) function enters the pool.
    """

    def __init__(self, slack: int = 32, max_rounds: int = 200, products: bool = True,
                 shallow_pool: int = 300, max_count_set: int = 64, seed: int = 0, verbose: bool = False,
                 count_rule: bool = True, snap_tol: float = 0.02):
        self.count_rule = count_rule
        self.snap_tol = snap_tol
        self.slack = slack
        self.max_rounds = max_rounds
        self.products = products
        self.shallow_pool = shallow_pool
        self.max_count_set = max_count_set
        self.seed = seed
        self.verbose = verbose

    # -- pool maintenance ---------------------------------------------------- #
    def _add(self, sig: Signal, col: np.ndarray) -> int:
        key = col.tobytes()
        if key in self._index:          # an identical signal already exists
            return self._index[key]
        if len(self._cols) and (col.min() == col.max()):
            pass  # constants are allowed (they can be outputs) but not indexed twice
        self.pool.append(sig)
        self._cols.append(col)
        self._index[key] = len(self.pool) - 1
        return len(self.pool) - 1

    def _depth(self, idx: Sequence[int]) -> int:
        return 1 + max((self.pool[i].depth for i in idx), default=0)

    def _propose_counts(self, S: Sequence[int], b: int):
        """Higher binary digits of the count of a discovered parity set."""
        if not self.count_rule:
            return
        S = list(S)
        if b:  # parity(S) XOR 1 = parity(S + {1}); include the constant one
            S = S + [self._one]
        if len(S) < 2 or len(S) > self.max_count_set:
            return
        d = self._depth(S)
        for bit in range(1, int(np.floor(np.log2(len(S)))) + 1):
            sig = Signal("count", (tuple(S), bit), f"c{len(self.pool)}", d)
            self._add(sig, sig.compute(self._cols))

    # -- fitting one output -------------------------------------------------- #
    def _fit_affine(self, y: np.ndarray):
        """y = b XOR parity(S) over the pool, by Gaussian elimination over GF(2)."""
        P = np.stack(self._cols, axis=1)
        k = P.shape[1]
        rows = min(len(y), k + 1 + 4 * self.slack)
        if len(y) < k + 1 + self.slack:
            return None
        idx = self._rng.choice(len(y), rows, replace=False) if rows < len(y) else np.arange(len(y))
        A = np.hstack([P[idx], np.ones((len(idx), 1), dtype=np.uint8)])
        sol = solve_mod_p(A, y[idx], 2)
        if sol is None:
            return None
        x0, _ = sol
        S = tuple(int(i) for i in np.nonzero(x0[:k])[0])
        b = int(x0[k])
        pred = np.full(len(y), b, dtype=np.uint8)
        for s in S:
            pred ^= self._cols[s]
        if (pred != y).any():
            return None
        return S, b

    def _fit_shallow(self, y: np.ndarray):
        from .learner import PeelLearner

        P = np.stack(self._cols, axis=1)
        m = PeelLearner(fallback="none", seed=self.seed).fit(P, y)
        if not m.exact:
            return None
        used = sorted({i for u in m.circuit.units for i in u.support})
        remap = {i: k for k, i in enumerate(used)}
        from .circuit import HybridCircuit, ModUnit, ThrUnit

        units = []
        for u in m.circuit.units:
            if isinstance(u, ThrUnit):
                units.append(ThrUnit(tuple((remap[i], w) for i, w in u.weights), u.theta))
            elif isinstance(u, ModUnit):
                units.append(ModUnit(u.p, tuple((remap[i], a) for i, a in u.coeffs), u.b))
            else:
                return None
        circ = HybridCircuit(len(used), tuple(units), m.circuit.formula)
        # Occam guard: a circuit must be much smaller than the data
        if sum(len(u.support) for u in units) * 8 > len(y):
            return None
        return tuple(used), circ

    def _snap(self, c: np.ndarray):
        """Snap a candidate column to one exact threshold neuron over the pool."""
        from .circuit import HybridCircuit, ThrUnit, Var
        from .learner import fit_halfspace_soft

        P = np.stack(self._cols, axis=1)
        # cheap screen: a least-squares linear separator on a subsample must
        # already come close, otherwise skip the exact LP
        idx = self._rng.choice(len(c), min(len(c), 1500), replace=False)
        A = np.hstack([2.0 * P[idx] - 1.0, np.ones((len(idx), 1))])
        w = np.linalg.lstsq(A, 2.0 * c[idx] - 1.0, rcond=None)[0]
        if float(((A @ w > 0).astype(np.uint8) != c[idx]).mean()) > 5 * self.snap_tol + 0.02:
            return None
        u = fit_halfspace_soft(P, c, rng=self._rng)
        if u is None or not u.weights:
            return None
        col = u.evaluate(P)
        if col.min() == col.max() or float((col != c).mean()) > self.snap_tol:
            return None
        if len(u.weights) * 8 > len(c):  # Occam guard
            return None
        used = [i for i, _ in u.weights]
        local = ThrUnit(tuple((k, w) for k, (_, w) in enumerate(u.weights)), u.theta)
        return tuple(used), HybridCircuit(len(used), (local,), Var(0)), col

    # -- main loop ----------------------------------------------------------- #
    def fit(self, X: np.ndarray, Y: np.ndarray, candidates: Optional[np.ndarray] = None) -> DeepModel:
        """``candidates``: optional (rows x C) 0/1 columns, e.g. binarised hidden
        neurons of a trained network, offered as hidden-signal proposals."""
        t0 = time.time()
        X = np.asarray(X, dtype=np.uint8)
        Y = np.asarray(Y, dtype=np.uint8)
        if Y.ndim == 1:
            Y = Y[:, None]
        n, m = X.shape[1], Y.shape[1]
        self._rng = np.random.default_rng(self.seed)
        self.pool, self._cols, self._index = [], [], {}
        for i in range(n):
            self._add(Signal("input", (i,), f"x{i}", 0), X[:, i].copy())
        one = Signal("const", (1,), "1", 0)
        self._one = self._add(one, one.compute(self._cols))
        outputs: List[Optional[int]] = [None] * m
        log: List[Dict] = []
        products_added = False
        pending = [] if candidates is None else list(range(np.asarray(candidates).shape[1]))
        cand = None if candidates is None else np.asarray(candidates, dtype=np.uint8)
        # pool size at the last expensive attempt for each output / candidate:
        # a fit that failed cannot succeed until the pool has grown
        last_try: Dict[Tuple[str, int], int] = {}

        for rnd in range(self.max_rounds):
            progress = False
            for c in list(pending):
                col = cand[:, c]
                if col.min() == col.max() or col.tobytes() in self._index or                         (1 - col).astype(np.uint8).tobytes() in self._index:
                    pending.remove(c)
                    continue
                if last_try.get(("cand", c)) == len(self.pool):
                    continue
                last_try[("cand", c)] = len(self.pool)
                sn = self._snap(col)
                if sn is not None:
                    S, circ, exact_col = sn
                    self._add(Signal("circuit", (S, circ), f"n{c}", self._depth(S)), exact_col)
                    pending.remove(c)
                    log.append({"round": rnd, "how": f"snapped network neuron {c} to a threshold over {len(S)} pool signals"})
                    progress = True
            for j in range(m):
                if outputs[j] is not None:
                    continue
                y = Y[:, j]
                hit = self._index.get(y.tobytes())
                if hit is not None:
                    outputs[j] = hit
                    log.append({"round": rnd, "output": j, "how": "pool signal"})
                    progress = True
                    continue
                comp = self._index.get((1 - y).astype(np.uint8).tobytes())
                if comp is not None:
                    sig = Signal("parity", ((comp,), 1), f"y{j}", self._depth([comp]))
                    outputs[j] = self._add(sig, y.copy())
                    log.append({"round": rnd, "output": j, "how": "complement of pool signal"})
                    progress = True
                    continue
                if last_try.get(("out", j)) == len(self.pool):
                    continue
                last_try[("out", j)] = len(self.pool)
                aff = self._fit_affine(y)
                if aff is not None:
                    S, b = aff
                    sig = Signal("parity", (S, b), f"y{j}", self._depth(S))
                    outputs[j] = self._add(sig, y.copy())
                    self._propose_counts(S, b)
                    log.append({"round": rnd, "output": j, "how": f"parity of {len(S)} pool signals"})
                    progress = True
                    continue
                if len(self.pool) <= self.shallow_pool:
                    sh = self._fit_shallow(y)
                    if sh is not None:
                        S, circ = sh
                        sig = Signal("circuit", (S, circ), f"y{j}", self._depth(S))
                        outputs[j] = self._add(sig, y.copy())
                        log.append({"round": rnd, "output": j, "how": "threshold-modular circuit over pool"})
                        progress = True
            if self.verbose:
                print(f"[deep] round {rnd}: {sum(o is not None for o in outputs)}/{m} outputs, pool {len(self.pool)}")
            if all(o is not None for o in outputs):
                break
            if not progress:
                if self.products and not products_added and self.count_rule:
                    for i in range(n):
                        for k in range(i + 1, n):
                            sig = Signal("product", (i, k), f"x{i}x{k}", 1)
                            self._add(sig, sig.compute(self._cols))
                    products_added = True
                    log.append({"round": rnd, "how": f"added pairwise products; pool {len(self.pool)}"})
                    continue
                break
        return DeepModel(n, list(self.pool), outputs, log, time.time() - t0)


# --------------------------------------------------------------------------- #
# reference multi-output arithmetic functions (for experiments and proofs)
# --------------------------------------------------------------------------- #
def _bits_to_int(B: np.ndarray) -> np.ndarray:
    return (B.astype(object) * (1 << np.arange(B.shape[1], dtype=object))).sum(axis=1)


def _int_to_bits(v: np.ndarray, width: int) -> np.ndarray:
    return np.array([[(int(x) >> k) & 1 for k in range(width)] for x in v], dtype=np.uint8)


def arithmetic(name: str, m: int) -> Tuple[int, int, Callable, Callable]:
    """(n_inputs, n_outputs, f(X) -> Y, z3 reference builder) for an m-bit op.

    Inputs: a = x0..x(m-1), b = x(m)..x(2m-1), least significant bit first.
    """
    if name == "add":
        n, k = 2 * m, m + 1
        op = lambda a, b: a + b
    elif name == "mul":
        n, k = 2 * m, 2 * m
        op = lambda a, b: a * b
    elif name == "max":
        n, k = 2 * m, m
        op = lambda a, b: np.where(a >= b, a, b)
    elif name == "sub":
        n, k = 2 * m, m + 1
        op = lambda a, b: (a - b) % (1 << (m + 1))
    else:
        raise KeyError(name)

    def f(X):
        a, b = _bits_to_int(X[:, :m]), _bits_to_int(X[:, m:2 * m])
        return _int_to_bits(op(a, b), k)

    def z3ref(xs):
        import z3

        W = k + m
        A = z3.Concat(*[z3.If(xs[i], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for i in reversed(range(m))])
        B = z3.Concat(*[z3.If(xs[m + i], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for i in reversed(range(m))])
        A, B = z3.ZeroExt(W - m, A), z3.ZeroExt(W - m, B)
        if name == "add":
            R = A + B
        elif name == "mul":
            R = A * B
        elif name == "max":
            R = z3.If(z3.UGE(A, B), A, B)
        else:
            R = (A - B) & ((1 << (m + 1)) - 1)
        return [z3.Extract(j, j, R) == 1 for j in range(k)]

    return n, k, f, z3ref


def prove(model: DeepModel, z3ref: Callable, timeout_ms: int = 600_000, counterexamples: bool = False):
    """Z3: is every learned output equal to the reference on all 2^n inputs?

    Returns {output: "proven" | "counterexample" | "timeout" | "unsolved"},
    and with ``counterexamples=True`` also a list of distinguishing inputs.
    """
    import z3

    xs = [z3.Bool(f"x{i}") for i in range(model.n_inputs)]
    mine, ref = model.z3_outputs(xs), z3ref(xs)
    out, cex = {}, []
    for j, (a, b) in enumerate(zip(mine, ref)):
        if a is None:
            out[j] = "unsolved"
            continue
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        s.add(a != b)
        r = s.check()
        out[j] = "proven" if r == z3.unsat else ("counterexample" if r == z3.sat else "timeout")
        if r == z3.sat and counterexamples:
            md = s.model()
            cex.append(np.array([1 if z3.is_true(md.eval(x, model_completion=True)) else 0 for x in xs], dtype=np.uint8))
    return (out, cex) if counterexamples else out


def certify_deep(learner: "DeepPeeler", X: np.ndarray, f: Callable, z3ref: Callable,
                 max_rounds: int = 20, timeout_ms: int = 600_000) -> Dict:
    """Fit, prove, and add Z3 counterexamples (labelled by the reference) until
    every output is proven or the round budget runs out.

    Counterexamples are oracle access (equivalence queries); their number is
    reported.  They matter for signals that random examples almost never
    exercise, e.g. the carry out of an all-ones column of a multiplier.
    """
    X = np.asarray(X, dtype=np.uint8)
    history = []
    t0 = time.time()
    for rnd in range(max_rounds + 1):
        model = learner.fit(X, f(X))
        if hasattr(z3ref, "check"):  # a checker object (families.Z3Checker / ExhaustiveChecker)
            status, cex = z3ref.check(model)
        else:
            status, cex = prove(model, z3ref, timeout_ms, counterexamples=True)
        history.append({"round": rnd, "rows": len(X), "proven": sum(v == "proven" for v in status.values()),
                        "outputs": len(status)})
        if all(v == "proven" for v in status.values()) or not cex or rnd == max_rounds:
            break
        X = np.vstack([X] + [c[None, :] for c in cex])
    return {"model": model, "status": status, "proven": all(v == "proven" for v in status.values()),
            "queries": history[-1]["rows"] - history[0]["rows"],
            "rounds": len(history) - 1, "history": history, "seconds": time.time() - t0}
