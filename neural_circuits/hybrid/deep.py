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
def _count_args(a):
    """(S, bit) or (S, bit, neg): neg holds the positions in S that are counted inverted."""
    return (a[0], a[1], frozenset(a[2]) if len(a) > 2 else frozenset())


@dataclass
class Signal:
    kind: str                  # input | product | and | parity | count | circuit | const
    args: Tuple                # kind-specific (indices into the pool, etc.)
    name: str
    depth: int = 0

    def compute(self, cols: List[np.ndarray]) -> np.ndarray:
        k, a = self.kind, self.args
        if k == "const":
            return np.full(len(cols[0]), a[0], dtype=np.uint8)
        if k == "product":
            return cols[a[0]] & cols[a[1]]
        if k == "and":
            out = np.ones(len(cols[0]), dtype=np.uint8)
            for i, pol in a[0]:
                out &= cols[i] if pol else (1 - cols[i]).astype(np.uint8)
            return out
        if k == "parity":
            S, b = a
            out = np.full(len(cols[0]), b, dtype=np.uint8)
            for s in S:
                out ^= cols[s]
            return out
        if k == "count":
            S, bit, neg = _count_args(a)
            tot = np.zeros(len(cols[0]), dtype=np.int64)
            for t, s in enumerate(S):
                tot += (1 - cols[s]) if t in neg else cols[s]
            return ((tot >> bit) & 1).astype(np.uint8)
        if k == "circuit":
            S, circ = a  # circuit over the pool signals S (local indices)
            return circ.evaluate(np.stack([cols[s] for s in S], axis=1))
        if k == "dlist":
            # decision list: the first rule whose term fires gives the value
            n = len(cols[0])
            out = np.zeros(n, dtype=np.uint8)
            free = np.ones(n, dtype=bool)
            for term, leaf in a[0]:
                fire = free.copy()
                for i, pol in term:
                    fire &= (cols[i] == pol)
                out[fire] = _leaf_np(leaf, cols)[fire]
                free &= ~fire
            return out
        raise ValueError(k)

    def z3(self, ex: List):
        import z3

        k, a = self.kind, self.args
        if k == "const":
            return z3.BoolVal(bool(a[0]))
        if k == "product":
            return z3.And(ex[a[0]], ex[a[1]])
        if k == "and":
            return z3.And([ex[i] if pol else z3.Not(ex[i]) for i, pol in a[0]] or [z3.BoolVal(True)])
        if k == "parity":
            S, b = a
            acc = z3.BoolVal(bool(b))
            for s in S:
                acc = z3.Xor(acc, ex[s])
            return acc
        if k == "count":
            # binary count as a Boolean incrementer chain (pure propositional
            # logic: far easier for the solver than integer division)
            S, bit, neg = _count_args(a)
            bits = []
            for t, s in enumerate(S):
                carry = z3.Not(ex[s]) if t in neg else ex[s]
                for i in range(len(bits)):
                    bits[i], carry = z3.Xor(bits[i], carry), z3.And(bits[i], carry)
                bits.append(carry)
            return bits[bit] if bit < len(bits) else z3.BoolVal(False)
        if k == "circuit":
            S, circ = a
            return circ.to_z3([ex[s] for s in S])
        if k == "dlist":
            acc = z3.BoolVal(False)
            for term, leaf in reversed(a[0]):
                cond = z3.And([ex[i] if pol else z3.Not(ex[i]) for i, pol in term] or [z3.BoolVal(True)])
                val = z3.BoolVal(bool(leaf[1])) if leaf[0] == "c" else (
                    ex[leaf[1]] if leaf[2] else z3.Not(ex[leaf[1]]))
                acc = z3.If(cond, val, acc)
            return acc
        raise ValueError(k)


def _leaf_np(leaf, cols):
    if leaf[0] == "c":
        return np.full(len(cols[0]), leaf[1], dtype=np.uint8)
    return cols[leaf[1]] if leaf[2] else (1 - cols[leaf[1]]).astype(np.uint8)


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
                list(s.args) if s.kind == "product" else
                ([i for i, _ in s.args[0]] if s.kind == "and" else
                 ([i for t, lf in s.args[0] for i, _ in t] + [lf[1] for t, lf in s.args[0] if lf[0] == "l"]
                  if s.kind == "dlist" else [])))
            for d in deps:
                rec(d)
            lines.append(f"{s.name} := {self._def(s)}")

        rec(self.outputs[j])
        return "\n".join(lines)

    def _def(self, s: Signal) -> str:
        nm = lambda i: self.pool[i].name
        if s.kind == "product":
            return f"{nm(s.args[0])} AND {nm(s.args[1])}"
        if s.kind == "and":
            return " AND ".join((nm(i) if pol else f"NOT {nm(i)}") for i, pol in s.args[0])
        if s.kind == "parity":
            S, b = s.args
            return " XOR ".join([nm(i) for i in S] + (["1"] if b else [])) or "0"
        if s.kind == "count":
            S, bit, neg = _count_args(s.args)
            return f"bit {bit} of #({', '.join(('NOT ' if t in neg else '') + nm(i) for t, i in enumerate(S))})"
        if s.kind == "circuit":
            S, circ = s.args
            return circ.describe() + "  over (" + ", ".join(f"x{k}={nm(i)}" for k, i in enumerate(S)) + ")"
        if s.kind == "dlist":
            lit = lambda i, pol: nm(i) if pol else f"NOT {nm(i)}"
            parts = []
            for term, leaf in s.args[0]:
                cond = " AND ".join(lit(i, p) for i, p in term) or "otherwise"
                val = str(leaf[1]) if leaf[0] == "c" else lit(leaf[1], leaf[2])
                parts.append(f"if {cond}: {val}")
            return "; ".join(parts)
        return s.kind

    def depth(self) -> int:
        return max((self.pool[o].depth for o in self.outputs if o is not None), default=0)


# --------------------------------------------------------------------------- #
# the learner
# --------------------------------------------------------------------------- #
class DeepPeeler:
    """Layer-by-layer exact learner for multi-output Boolean functions.

    slack          : rows beyond the number of unknowns required before an
                     affine fit is accepted (evidence, as in PeelLearner).
    max_rounds     : rounds of "try every unsolved output".
    products       : allow pairwise-AND features of the inputs when stuck.
    shallow_pool   : run the single-neuron fallback only while the pool has at
                     most this many signals.
    signed_counts  : (v5 candidate, off in v4) also propose counts with one
                     member inverted, e.g. a borrow #(NOT a, b, borrow_in) >= 2,
                     for parity sets of at most 8 signals.
    count_rule     : propose count bits of discovered parity sets (the algebraic
                     source of hidden signals).  Off = hidden signals must come
                     from ``candidates`` (e.g. a trained network's neurons).
    snap_tol       : a candidate is snapped to the single threshold neuron over
                     the pool that disagrees with it on at most this fraction of
                     training rows; the *snapped* (exact) function enters the pool.
    max_weight     : a single-neuron fit is "small" if its total |weight| is at
                     most this.  Larger ("wide") fits are accepted only as a last
                     resort, and flagged: a wide threshold that fits the sample
                     (e.g. 2^i carry weights) usually does not generalise.  This
                     is the fix for the shallow-bias problem.
    solver_check   : when a new signal coincides with an existing one (or a
                     constant) on the data, ask Z3 whether the *definitions*
                     really are equal.  Equal: drop it.  Different: keep it as a
                     rare signal, and (with an oracle) query inputs that tell
                     them apart.
    query_budget   : maximum number of membership queries (inputs we choose and
                     label by running the black box) per fit.
    cofactor_rule  : the control-logic source of hidden signals (spectral
                     cofactoring, see ``_cofactor``).  Off = ablation.
    dlist_rule     : lexicographic (priority / comparison) logic: fit an output
                     as a decision list of <= dlist_k-literal terms (Rivest's
                     greedy algorithm), see ``_fit_dlist``.  A 1-decision list is
                     a threshold neuron with doubling weights; learning it as a
                     list is exact where the weight-capped LP is not.  Tried
                     only when stuck, before any wide fit.  Off = ablation.
    support_rule   : (v4) with an oracle, find which inputs each output depends
                     on by flipping one input at a time on a few base inputs
                     (``support_bases``; a classical query test).  Each output
                     is then fitted only over pool signals built from its own
                     inputs, and pairwise products are added only among them.
                     Without it, wide circuits (100+ inputs) swamp every fit.
    product_support: products are added only for outputs whose detected
                     support has at most this many inputs.
    time_limit     : stop fitting after this many seconds and return what has
                     been learned (unsolved outputs stay None).
    """

    def __init__(self, slack: int = 32, max_rounds: int = 200, products: bool = True,
                 shallow_pool: int = 300, max_count_set: int = 64, seed: int = 0, verbose: bool = False,
                 count_rule: bool = True, signed_counts: bool = False, snap_tol: float = 0.02, max_weight: int = 64,
                 solver_check: bool = True, query_budget: int = 4000, queries_per_signal: int = 8,
                 rare_rate: float = 0.002, z3_timeout_ms: int = 3000,
                 cofactor_rule: bool = True, cofactor_depth: int = 12, cofactor_leaves: int = 512,
                 cofactor_min_rows: int = 48, dlist_rule: bool = True, dlist_k: int = 2,
                 dlist_literals: int = 96, dlist_max_rules: int = 64, dlist_region: int = 32, dlist_min_cover: int = 24,
                 support_rule: bool = True, support_bases: int = 8, product_support: int = 40,
                 time_limit: Optional[float] = None, complete_table: bool = False):
        self.slack, self.max_rounds, self.products = slack, max_rounds, products
        # the data are the whole truth table: no product cap and no Occam guards (nothing to overfit to)
        self.complete_table = complete_table
        self.shallow_pool, self.max_count_set, self.seed, self.verbose = shallow_pool, max_count_set, seed, verbose
        self.count_rule, self.snap_tol, self.max_weight = count_rule, snap_tol, max_weight
        self.signed_counts = signed_counts
        self.solver_check, self.query_budget = solver_check, query_budget
        self.queries_per_signal, self.rare_rate, self.z3_timeout_ms = queries_per_signal, rare_rate, z3_timeout_ms
        self.cofactor_rule, self.cofactor_depth = cofactor_rule, cofactor_depth
        self.cofactor_leaves, self.cofactor_min_rows = cofactor_leaves, cofactor_min_rows
        self.dlist_rule, self.dlist_k = dlist_rule, dlist_k
        self.dlist_literals, self.dlist_max_rules, self.dlist_region = dlist_literals, dlist_max_rules, dlist_region
        self.dlist_min_cover = dlist_min_cover
        self.support_rule, self.support_bases = support_rule, support_bases
        self.product_support, self.time_limit = product_support, time_limit
        # optional observer (the live studio): on_step(kind, info) with kind in
        # "round" | "try" | "solved"; it only reads state and never changes the result
        self.on_step: Optional[Callable] = None

    def _notify(self, kind: str, **info):
        if self.on_step is not None:
            self.on_step(kind, info)

    # -- z3 view of the pool ------------------------------------------------- #
    def _z3_of(self, i: int):
        while len(self._z3) <= i:
            s = self.pool[len(self._z3)]
            self._z3.append(self._xs[s.args[0]] if s.kind == "input" else s.z3(self._z3))
        return self._z3[i]

    def _witnesses(self, expr, k: int) -> List[np.ndarray]:
        """Up to k diverse inputs satisfying ``expr`` (random partial assignments)."""
        import z3

        out, seen = [], set()
        n = len(self._xs)
        for t in range(3 * k):
            if len(out) >= k:
                break
            s = z3.Solver()
            s.set("timeout", self.z3_timeout_ms)
            s.add(expr)
            frac = 0.5 if t < k else (0.2 if t < 2 * k else 0.0)
            fix = np.nonzero(self._rng.random(n) < frac)[0]
            assume = [self._xs[i] if self._rng.random() < 0.5 else z3.Not(self._xs[i]) for i in fix]
            r = s.check(*assume)
            for _ in range(6):  # drop only the assumptions that conflict (unsat core)
                if r != z3.unsat or not assume:
                    break
                core = {str(c) for c in s.unsat_core()}
                assume = [a for a in assume if str(a) not in core]
                r = s.check(*assume)
            if r != z3.sat:
                if r == z3.unsat and not assume:
                    break
                continue
            md = s.model()
            x = np.array([1 if z3.is_true(md.eval(v, model_completion=True)) else 0 for v in self._xs],
                         dtype=np.uint8)
            key = x.tobytes()
            if key not in seen:
                seen.add(key)
                out.append(x)
        return out

    # -- pool maintenance ---------------------------------------------------- #
    def _add(self, sig: Signal, col: np.ndarray) -> int:
        key = col.tobytes()
        other = self._index.get(key)
        constant = col.min() == col.max()
        if other is None and not constant:
            return self._append(sig, col, key)
        if not self.solver_check or sig.kind in ("input", "const"):
            return other if other is not None else self._append(sig, col, key)
        # the data cannot tell this signal from `other` (or a constant): ask the solver
        import z3

        self.pool.append(sig)  # temporarily, so that its z3 expression can be built
        e_new = self._z3_of(len(self.pool) - 1)
        self.pool.pop()
        self._z3.pop()
        e_old = self._z3_of(other) if other is not None else z3.BoolVal(bool(col[0]))
        s = z3.Solver()
        s.set("timeout", self.z3_timeout_ms)
        s.add(e_new != e_old)
        if s.check() != z3.sat:  # provably equal (unsat) or unknown: a duplicate
            return other if other is not None else self._append(sig, col, key)
        idx = self._append(sig, col, key + b"#" + str(len(self.pool)).encode())
        self._rare.add(idx)
        if self._oracle is not None:
            self._queue += self._witnesses(e_new != e_old, self.queries_per_signal)
        return idx

    def _sig_support(self, sig: Signal) -> frozenset:
        k, a = sig.kind, sig.args
        if k == "input":
            return frozenset((a[0],))
        if k == "const":
            return frozenset()
        if k == "product":
            deps = [a[0], a[1]]
        elif k == "and":
            deps = [i for i, _ in a[0]]
        elif k in ("parity", "count", "circuit"):
            deps = list(a[0])
        elif k == "dlist":
            deps = [i for t, lf in a[0] for i, _ in t] + [lf[1] for t, lf in a[0] if lf[0] == "l"]
        else:
            deps = []
        out = frozenset()
        for d in deps:
            out |= self._supp[d]
        return out

    def _relevant(self, j: int) -> List[int]:
        """Pool signals built only from the inputs output j depends on."""
        S = self._osupp.get(j)
        if S is None:
            return list(range(len(self.pool)))
        return [i for i, sp in enumerate(self._supp) if sp <= S]

    def _detect_support(self, m: int, log):
        """Flip each input on a few base rows and see which outputs change."""
        n = self._X.shape[1]
        B = min(len(self._X), max(2, min(self.support_bases, 16384 // max(n, 1))))  # fewer rows than bases: use all
        base = self._X[self._rng.choice(len(self._X), B, replace=False)]
        flips = np.repeat(base, n, axis=0)
        flips[np.arange(B * n), np.tile(np.arange(n), B)] ^= 1
        Yb = np.asarray(self._oracle(base), dtype=np.uint8).reshape(B, -1)
        Yf = np.asarray(self._oracle(flips), dtype=np.uint8).reshape(B, n, -1)
        changed = (Yf != Yb[:, None, :]).any(0)  # n x m
        self._support_queries = B * (n + 1)
        self._X = np.vstack([self._X, base, flips])
        self._Y = np.vstack([self._Y, Yb, Yf.reshape(B * n, -1)])
        for j in range(m):
            S = frozenset(int(i) for i in np.nonzero(changed[:, j])[0])
            self._osupp[j] = S if S else None  # never seen to change: unknown
        sizes = sorted(len(S) for S in self._osupp.values() if S is not None)
        log.append({"round": 0, "how": f"support detection: {B * (n + 1)} queries; output supports "
                    f"{sizes[:1] + sizes[-1:] if sizes else []} (min, max); unknown "
                    f"{sum(S is None for S in self._osupp.values())}"})

    def _append(self, sig: Signal, col: np.ndarray, key: bytes) -> int:
        self.pool.append(sig)
        self._supp.append(self._sig_support(sig))
        self._cols.append(col)
        idx = len(self.pool) - 1
        self._index.setdefault(key, idx)
        # a signal that fires (or stays silent) on almost no rows is starved of
        # evidence: with an oracle, ask for inputs that exercise it
        if self._oracle is not None and sig.kind not in ("input", "const") and len(col):
            rate = float(col.mean())
            if 0 < rate < self.rare_rate or 1 - self.rare_rate < rate < 1:
                import z3

                e = self._z3_of(idx)
                self._queue += self._witnesses(e if rate < 0.5 else z3.Not(e), self.queries_per_signal)
        return idx

    def _over(self) -> bool:
        """True once the fit's time limit has passed (checked inside long stages too)."""
        return self._deadline is not None and time.time() > self._deadline

    def _depth(self, idx: Sequence[int]) -> int:
        return 1 + max((self.pool[i].depth for i in idx), default=0)

    def _shorten(self, S: Sequence[int]) -> Tuple[int, ...]:
        """Replace two or three members whose XOR is already a pool signal by that signal.

        A GF(2) fit can return any of several equivalent parity sets (e.g.
        x8 XOR c18 for a borrow already in the pool); the count rule needs the
        short one, whose members are the true inputs of the next carry."""
        from itertools import combinations

        S = list(S)
        while len(S) > 2:
            hit = None
            for r in (2, 3):
                for grp in combinations(range(len(S)), r):
                    col = self._cols[S[grp[0]]].copy()
                    for t in grp[1:]:
                        col ^= self._cols[S[t]]
                    k = self._index.get(col.tobytes())
                    if k is not None and k not in S:
                        hit = (grp, k)
                        break
                if hit or len(S) > 40:
                    break
            if hit is None:
                break
            grp, k = hit
            S = [s for t, s in enumerate(S) if t not in grp] + [k]
        return tuple(sorted(S))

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
        if self.signed_counts and len(S) <= 8:
            for t in range(len(S)):
                if S[t] == self._one:
                    continue
                for bit in range(1, int(np.floor(np.log2(len(S)))) + 1):
                    sig = Signal("count", (tuple(S), bit, (t,)), f"c{len(self.pool)}", d)
                    self._add(sig, sig.compute(self._cols))

    def _recompute(self):
        """Recompute every pool column on the (grown) data and rebuild the index."""
        cols: List[np.ndarray] = []
        for s in self.pool:
            cols.append(self._X[:, s.args[0]].copy() if s.kind == "input" else s.compute(cols))
        self._cols, self._index = cols, {}
        for i, c in enumerate(cols):
            key = c.tobytes()
            if key in self._index:
                key += b"#" + str(i).encode()
            self._index.setdefault(key, i)
        self._rare = {i for i in self._rare if cols[i].min() == cols[i].max()
                      or self._index.get(cols[i].tobytes()) != i}

    def _run_queries(self, outputs, log, rnd) -> bool:
        """Label the queued inputs with the black box; revoke outputs they refute."""
        if not self._queue or self._oracle is None:
            return False
        have = {x.tobytes() for x in self._X} if len(self._X) < 200_000 else set()
        new, seen = [], set()
        for x in self._queue:
            k = x.tobytes()
            if k not in have and k not in seen:
                seen.add(k)
                new.append(x)
        self._queue = []
        new = new[:max(0, self.query_budget - self._queries)]
        if not new:
            return False
        Xq = np.stack(new)
        Yq = np.asarray(self._oracle(Xq), dtype=np.uint8).reshape(len(Xq), -1)
        self._queries += len(Xq)
        self._X = np.vstack([self._X, Xq])
        self._Y = np.vstack([self._Y, Yq])
        self._recompute()
        revoked = 0
        for j, o in enumerate(outputs):
            if o is not None and (self._cols[o] != self._Y[:, j]).any():
                outputs[j] = None
                revoked += 1
        log.append({"round": rnd, "how": f"{len(Xq)} membership queries; revoked {revoked} output(s)"})
        return True

    # -- control logic: spectral cofactoring --------------------------------- #
    @staticmethod
    def _energy(Ys: np.ndarray, F: np.ndarray) -> float:
        """Sum over outputs of the degree-<=1 Fourier energy w.r.t. features F
        (both in +-1): E = E[y]^2 + sum_j E[y f_j]^2.  It is 1 exactly when y
        is constant or equal to one feature (or its complement)."""
        if len(Ys) == 0:
            return 0.0
        mean = Ys.mean(0)
        corr = (F.T @ Ys) / len(Ys)
        return float((mean ** 2).sum() + (corr ** 2).sum())

    def _cofactor(self, unsolved: List[int], log, rnd) -> int:
        """Propose hidden *select* signals for control logic.

        Split the rows on the pool signal with the largest conditional
        spectral gain  dE(p) = sum_i [ E(y_i | p=1)/2 + E(y_i | p=0)/2 - E(y_i) ],
        recursively, until in every branch each unsolved output equals a pool
        signal, its complement, or a constant.  This is Shannon (cofactor)
        expansion, guided by the gain.  For a multiplexer the gain is exactly 0
        on data bits and positive on select bits, so the splits find the
        select lines.

        Proposals: each branch's condition  sel = AND(path literals), and the
        products  sel AND q  for the signal q an output equals in that branch.
        Every output is then the XOR over branches of such products, which the
        affine (GF(2)) step solves exactly.  Branches with too few rows ask the
        oracle for inputs that reach them (membership queries).
        Returns the number of new pool signals.
        """
        P = np.stack(self._cols, axis=1)
        cand = [i for i, sg in enumerate(self.pool) if sg.kind != "const" and P[:, i].min() != P[:, i].max()]
        cand = cand[:400]
        F = 2.0 * P[:, cand].astype(np.float64) - 1.0
        Ys = 2.0 * self._Y[:, unsolved].astype(np.float64) - 1.0
        leaves: List[Tuple[Tuple, Dict[int, Tuple[int, int]]]] = []
        starved = 0

        def explain(rows) -> Optional[Dict[int, Tuple[int, int]]]:
            ex = {}
            for j in unsolved:
                y = self._Y[rows, j]
                if y.min() == y.max():
                    ex[j] = (-1, int(y[0]))  # constant in this branch
                    continue
                Pr = P[rows][:, cand]
                eq = (Pr == y[:, None]).all(0)
                ne = (Pr != y[:, None]).all(0)
                if eq.any():
                    ex[j] = (cand[int(np.argmax(eq))], 1)
                elif ne.any():
                    ex[j] = (cand[int(np.argmax(ne))], 0)
                else:
                    return None
            return ex

        def grow(rows, path, depth):
            nonlocal starved
            if len(leaves) >= self.cofactor_leaves or self._over():
                return
            if len(rows) < self.cofactor_min_rows:
                if self._oracle is not None and starved < 32 and getattr(self, "_cof_ask", True):  # ask for inputs reaching this branch
                    self._queue += self._branch_inputs(path, 2 * self.cofactor_min_rows)
                starved += 1
                return
            ex = explain(rows)
            if ex is not None:
                leaves.append((path, ex))
                return
            if depth >= self.cofactor_depth:
                return
            Fr, Yr = F[rows], Ys[rows]
            base = self._energy(Yr, Fr)
            used = {i for i, _ in path}
            best, best_gain = None, 1e-3 * len(unsolved)
            for k, i in enumerate(cand):
                if i in used:
                    continue
                on = Fr[:, k] > 0
                if on.all() or not on.any():
                    continue
                g = 0.5 * (self._energy(Yr[on], Fr[on]) + self._energy(Yr[~on], Fr[~on])) - base
                if g > best_gain:
                    best, best_gain = k, g
            if best is None:
                return
            i = cand[best]
            on = self._cols[i][rows] == 1
            grow(rows[on], path + ((i, 1),), depth + 1)
            grow(rows[~on], path + ((i, 0),), depth + 1)

        grow(np.arange(len(self._X)), (), 0)
        before = len(self.pool)
        for path, ex in leaves:
            if not path:
                continue
            d = self._depth([i for i, _ in path])
            sel_sig = Signal("and", (tuple(path),), f"sel{len(self.pool)}", d)
            sel = self._add(sel_sig, sel_sig.compute(self._cols))
            for j, (i, pol) in ex.items():
                if i < 0:
                    continue
                lits = tuple(path) + ((i, pol),)
                sig = Signal("and", (lits,), f"s{len(self.pool)}", self._depth([sel, i]))
                self._add(sig, sig.compute(self._cols))
        added = len(self.pool) - before
        log.append({"round": rnd, "how": f"spectral cofactoring: {len(leaves)} branches, "
                                         f"{added} select signals, {starved} starved branches"})
        return added

    def _branch_inputs(self, path, k) -> List[np.ndarray]:
        """Random inputs whose pool signals satisfy the branch literals.

        Literals on raw inputs are simply fixed (no solver needed); other
        literals are handed to z3, with fewer witnesses because each costs a
        solver call."""
        n = len(self._xs)
        if all(self.pool[i].kind == "input" for i, _ in path):
            X = self._rng.integers(0, 2, (k, n), dtype=np.uint8)
            for i, pol in path:
                X[:, self.pool[i].args[0]] = pol
            return list(X)
        import z3

        cond = z3.And([self._z3_of(i) if pol else z3.Not(self._z3_of(i)) for i, pol in path]
                      or [z3.BoolVal(True)])
        return self._witnesses(cond, min(k, 12))

    # -- fitting one output -------------------------------------------------- #
    def _fit_affine(self, y: np.ndarray, idx_cols: Optional[List[int]] = None):
        """y = b XOR parity(S) over the pool (or the columns idx_cols), by
        Gaussian elimination over GF(2)."""
        gidx = list(range(len(self._cols))) if idx_cols is None else list(idx_cols)
        P = np.stack([self._cols[i] for i in gidx], axis=1)
        k = P.shape[1]
        if len(y) < k + 1 + self.slack:
            return None
        rows = min(len(y), k + 1 + 4 * self.slack)
        idx = self._rng.choice(len(y), rows, replace=False) if rows < len(y) else np.arange(len(y))
        loc = {g: t for t, g in enumerate(gidx)}
        rare = [loc[i] for i in self._rare if i in loc]
        if rare:  # rows where rare signals vary carry the evidence about them
            r = sorted(rare)
            act = np.nonzero(np.any(P[:, r] != P[0, r], axis=1))[0]
            idx = np.union1d(idx, act[:4 * self.slack])
        # a random sample can miss the few rows where rare signals (high count
        # bits) are set, and then picks a wrong solution; add the rows it gets
        # wrong and solve again (exact: stops only on a fit or a contradiction)
        for _ in range(16):
            A = np.hstack([P[idx], np.ones((len(idx), 1), dtype=np.uint8)])
            sol = solve_mod_p(A, y[idx], 2)
            if sol is None:
                return None
            x0, _ = sol
            S = tuple(gidx[int(i)] for i in np.nonzero(x0[:k])[0])
            b = int(x0[k])
            pred = np.full(len(y), b, dtype=np.uint8)
            for s in S:
                pred ^= self._cols[s]
            bad = np.nonzero(pred != y)[0]
            if not len(bad):
                return S, b
            idx = np.union1d(idx, bad[:4 * self.slack + 1])
        return None

    def _fit_shallow(self, y: np.ndarray, idx_cols: Optional[List[int]] = None):
        """One threshold-modular circuit over the pool (or idx_cols): (S, circuit, is_wide)."""
        from .circuit import HybridCircuit, ModUnit, ThrUnit
        from .learner import PeelLearner

        gidx = list(range(len(self._cols))) if idx_cols is None else list(idx_cols)
        P = np.stack([self._cols[i] for i in gidx], axis=1)
        m = PeelLearner(fallback="none", xor_support=0, seed=self.seed).fit(P, y)
        if not m.exact:
            return None
        used = sorted({i for u in m.circuit.units for i in u.support})
        remap = {i: k for k, i in enumerate(used)}
        units, weight = [], 0
        for u in m.circuit.units:
            if isinstance(u, ThrUnit):
                units.append(ThrUnit(tuple((remap[i], w) for i, w in u.weights), u.theta))
                weight += sum(abs(w) for _, w in u.weights)
            elif isinstance(u, ModUnit):
                units.append(ModUnit(u.p, tuple((remap[i], a) for i, a in u.coeffs), u.b))
                weight += len(u.coeffs)
            else:
                return None
        if sum(len(u.support) for u in units) * 8 > len(y) and not self.complete_table:  # Occam guard
            return None
        circ = HybridCircuit(len(used), tuple(units), m.circuit.formula)
        return tuple(gidx[i] for i in used), circ, weight > self.max_weight

    def _fit_dlist(self, j: int, outputs, log, rnd):
        """Output j as a decision list (see ``_dlist_greedy``).

        With an oracle, the list is learned *actively*: whenever fewer than
        ``dlist_region`` rows reach the next rule (the inputs no earlier rule
        covers -- e.g. a == b for a comparator, which random data almost never
        hits), we query inputs from that region before choosing the rule, so
        no rule is chosen from a handful of examples."""
        import z3

        # the output's own signals first, then the rest (detected supports can
        # miss low-influence inputs, e.g. the low bits of a comparison)
        rel = self._relevant(j)
        dep = lambda i: (self.pool[i].depth, i)
        order = sorted(rel, key=dep) + sorted(set(range(len(self.pool))) - set(rel), key=dep)
        n_in = self._X.shape[1]
        # the data already holds every possible input (e.g. 10 inputs, 8000
        # rows): there is nothing to query, and every consistent list is exact
        complete = n_in <= 20 and len(np.unique(np.packbits(self._X, axis=1), axis=0)) == 2 ** n_in
        enriched: Dict[Tuple, int] = {}
        for _ in range(4 * self.dlist_max_rules):  # up to 3 enrichments per rule; the query budget bounds it too
            if self._over():
                return None
            res = self._dlist_greedy(self._Y[:, j], enriched, order)
            if res is None or res[0] != "need":
                return res
            prefix = res[1]
            enriched[prefix] = enriched.get(prefix, 0) + 1
            if self._oracle is None or self._queries >= self.query_budget or complete:
                enriched[prefix] = 3  # nothing more to ask: decide with the rows we have
                continue
            ex = [self._z3_of(i) for i in range(len(self.pool))]
            cond = z3.And([z3.Not(z3.And([ex[i] if pol else z3.Not(ex[i]) for i, pol in t] or [z3.BoolVal(True)]))
                           for t in prefix] or [z3.BoolVal(True)])
            self._queue += self._witnesses(cond, 24)
            self._run_queries(outputs, log, rnd)
        return None

    def _dlist_greedy(self, y: np.ndarray, enriched=None, idx_cols: Optional[List[int]] = None):
        """y as a decision list of <= dlist_k-literal terms over the pool.

        Rivest's greedy algorithm (1987): repeatedly take the term that covers
        the most remaining rows on which y is constant -- or equal to one pool
        literal -- emit that rule, and drop the rows.  It succeeds whenever a
        consistent list exists.  Comparators ("a > b"), priority encoders and
        max/min selections are short lists, though as single threshold neurons
        they need weights 1, 2, 4, ... (exponentially small margin).
        Returns (rules, used pool indices) or None."""
        n = len(y)
        cand = range(len(self.pool)) if idx_cols is None else idx_cols
        sigs = [i for i in cand if self.pool[i].kind != "const"
                and self._cols[i].min() != self._cols[i].max()]
        if idx_cols is None:
            sigs = sorted(sigs, key=lambda i: (self.pool[i].depth, i))
        sigs = sigs[:self.dlist_literals]  # idx_cols arrive in priority order
        lits = [(i, pol) for i in sigs for pol in (1, 0)]
        input_lits = [a for a, (i, _) in enumerate(lits) if self.pool[i].kind == "input"][:32]
        pk = lambda b: np.packbits(b.astype(bool))
        L = np.stack([pk(self._cols[i] == pol) for i, pol in lits])
        terms = [()] + [(a,) for a in range(len(lits))]
        T = [pk(np.ones(n, dtype=bool))[None], L]
        if self.dlist_k >= 2:
            for a in range(len(lits)):
                b0 = a + 2 if a % 2 == 0 else a + 1  # skip x AND NOT x
                if b0 < len(lits):
                    terms += [(a, b) for b in range(b0, len(lits))]
                    T.append(L[a] & L[b0:])
        T = np.concatenate(T)
        tid = np.arange(len(T))  # T row -> index into terms
        Yp = pk(y == 1)
        D = L ^ Yp  # leaf literal l agrees with y exactly where D_l is 0
        R = pk(np.ones(n, dtype=bool))
        pop = lambda A: np.bitwise_count(A).sum(-1, dtype=np.int64)
        rules = []
        while pop(R) > 0:
            if len(rules) >= self.dlist_max_rules:
                self._dl_why = ("too many rules", len(rules))
                return None
            prefix = tuple(r[0] for r in rules)
            tries = (enriched or {}).get(prefix, 0)
            rem = int(pop(R))
            if rem < self.dlist_region and tries == 0:
                return "need", prefix
            # exact compaction: drop byte columns with no remaining rows and
            # terms covering none of them (covers only shrink; order is kept,
            # so ties break exactly as before)
            nzb = np.nonzero(R)[0]
            if len(nzb) < R.shape[-1]:
                T, D, Yp, R = T[:, nzb], D[:, nzb], Yp[nzb], R[nzb]
            C = T & R
            cnt = pop(C)
            live = np.nonzero(cnt > 0)[0]
            if len(live) < len(cnt):
                T, C, cnt, tid = T[live], C[live], cnt[live], tid[live]
            pos = pop(C & Yp)
            pure0, pure1 = (cnt > 0) & (pos == 0), (cnt > 0) & (pos == cnt)
            best, best_cnt = None, 0
            for v, pure in ((0, pure0), (1, pure1)):
                if pure.any():
                    t = int(np.argmax(np.where(pure, cnt, -1)))
                    if cnt[t] > best_cnt:
                        best, best_cnt = (t, ("c", v)), int(cnt[t])
            # literal leaves (y equals a pool literal on the cover): check every
            # term against the input literals (the output's own inputs first)
            # and the literals that agree best with y on the remaining rows.
            # (v3 checked only the 256 widest terms, which can miss the right
            # rule among thousands of equally wide ones; agreement alone misses
            # e.g. "a0" for max(a, b), which agrees with y on only half the
            # rows left after the first rules.)
            agree = rem - pop(D & R)
            leaves = list(dict.fromkeys(input_lits + [int(l) for l in np.argsort(-agree)[:8]]))
            # exact pruning: only terms wider than the best so far can win, and a
            # leaf agreeing with y on <= best_cnt rows cannot back a wider term
            # all violation counts (covered rows where y != leaf) at once, as
            # one matrix product per chunk of terms (float32 counts are exact)
            cand = np.nonzero(cnt > best_cnt)[0]
            ls = [l for l in leaves if agree[l] > best_cnt]
            if len(cand) and ls:
                Vu = np.unpackbits(D[ls] & R, axis=1).astype(np.float32).T
                viol = np.concatenate([np.unpackbits(C[cand[s0:s0 + 2048]], axis=1).astype(np.float32) @ Vu
                                       for s0 in range(0, len(cand), 2048)])
                cc = cnt[cand]
                for q, l in enumerate(ls):  # same order and tie-breaking as one-by-one
                    ok = (viol[:, q] == 0) & (cc > best_cnt)
                    if ok.any():
                        u = int(np.argmax(np.where(ok, cc, -1)))
                        t = int(cand[u])
                        best, best_cnt = (t, ("l", lits[l][0], lits[l][1])), int(cnt[t])
            # a rule backed by few rows may be pure by chance (thousands of
            # candidate terms): ask for more rows from this region first
            if best is not None and best_cnt < min(rem, self.dlist_min_cover) and tries < 3:
                return "need", prefix
            if best is None:
                if tries < 3 and enriched is not None:
                    return "need", prefix
                self._dl_why = ("no pure term", len(rules), rem, rules[-3:])
                return None
            t, leaf = best
            rules.append((tuple(lits[a] for a in terms[int(tid[t])]), leaf))
            R = R & ~T[t]
        if len(rules) * (self.dlist_k + 1) * 8 > n and not self.complete_table:  # Occam guard
            self._dl_why = ("occam", len(rules))
            return None
        used = sorted({i for term, lf in rules for i, _ in term} | {lf[1] for _, lf in rules if lf[0] == "l"})
        return tuple(rules), used

    def _snap(self, c: np.ndarray):
        """Snap a candidate column to one exact threshold neuron over the pool."""
        from .circuit import HybridCircuit, ThrUnit, Var
        from .learner import fit_halfspace_soft

        P = np.stack(self._cols, axis=1)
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
    def fit(self, X: np.ndarray, Y: np.ndarray, candidates: Optional[np.ndarray] = None,
            oracle: Optional[Callable] = None, candidate_fn: Optional[Callable] = None) -> DeepModel:
        """Learn every output column of Y.

        candidates   : optional (rows x C) 0/1 hidden-signal proposals (e.g.
                       binarised neurons of a trained network).
        candidate_fn : the same as a function of X; needed when membership
                       queries add rows.
        oracle       : optional black box X -> Y.  Enables membership queries
                       (we choose inputs and run the box).  It is never used as
                       a reference circuit or for equivalence checking.
        """
        import z3

        t0 = time.time()
        self._deadline = None if self.time_limit is None else t0 + self.time_limit
        self._X = np.asarray(X, dtype=np.uint8)
        self._Y = np.asarray(Y, dtype=np.uint8)
        if self._Y.ndim == 1:
            self._Y = self._Y[:, None]
        n, m = self._X.shape[1], self._Y.shape[1]
        self._rng = np.random.default_rng(self.seed)
        self._oracle, self._queue, self._queries, self._rare = oracle, [], 0, set()
        self._xs = [z3.Bool(f"x{i}") for i in range(n)]
        self._z3 = []
        self.pool, self._cols, self._index, self._supp, self._osupp = [], [], {}, [], {}
        self._support_queries = 0
        for i in range(n):
            self._add(Signal("input", (i,), f"x{i}", 0), self._X[:, i].copy())
        self._one = self._add(Signal("const", (1,), "1", 0), np.ones(len(self._X), dtype=np.uint8))
        outputs: List[Optional[int]] = [None] * m
        self._live_outputs = outputs  # read by on_step observers
        wide_outputs: set = set()
        log: List[Dict] = []
        products_added = False
        allow_wide = False
        # a stuck-phase stage is re-run only when the pool has grown since its
        # last run, or the data has grown and its last run made progress (v4:
        # without this, a stage that finds nothing keeps buying queries)
        stage_last: Dict[str, Tuple[int, int, int]] = {}
        fruitless: Dict[str, int] = {}  # consecutive runs that added nothing

        def stage_due(name: str) -> bool:
            # more data can rescue a stage (queries fill sparse regions), so a
            # fruitless stage may re-run on grown data -- but at most 3 times in
            # a row, which bounds the v3 runaway loop
            last = stage_last.get(name)
            if last is None or len(self.pool) > last[0]:
                return True
            return len(self._X) > last[1] and (last[2] > 0 or fruitless.get(name, 0) < 3)

        def stage_done(name: str, p0: int, added: int):
            stage_last[name] = (p0, len(self._X), added)
            fruitless[name] = 0 if added else fruitless.get(name, 0) + 1

        support_done = False
        timed_out = False
        cand = None if candidates is None else np.asarray(candidates, dtype=np.uint8)
        pending = [] if cand is None else list(range(cand.shape[1]))
        # state at the last expensive attempt for each output / candidate: a fit
        # that failed cannot succeed until the pool or the data has changed
        last_try: Dict[Tuple[str, int], Tuple[int, int, bool]] = {}

        for rnd in range(self.max_rounds):
            self._notify("round", round=rnd)
            if self.time_limit is not None and time.time() - t0 > self.time_limit:
                timed_out = True
                log.append({"round": rnd, "how": f"time limit ({self.time_limit:.0f} s): stopped"})
                break
            progress = False
            if cand is not None and len(cand) != len(self._X):  # rows added by queries
                cand = np.asarray(candidate_fn(self._X), dtype=np.uint8) if candidate_fn else None
                if cand is None:
                    pending = []
            for c in list(pending):
                col = cand[:, c]
                if col.min() == col.max() or col.tobytes() in self._index or \
                        (1 - col).astype(np.uint8).tobytes() in self._index:
                    pending.remove(c)
                    continue
                state = (len(self._X), allow_wide)
                if last_try.get(("cand", c)) == state:
                    continue
                last_try[("cand", c)] = state
                sn = self._snap(col)
                if sn is not None:
                    S, circ, exact_col = sn
                    self._add(Signal("circuit", (S, circ), f"n{c}", self._depth(S)), exact_col)
                    pending.remove(c)
                    log.append({"round": rnd,
                                "how": f"snapped network neuron {c} to a threshold over {len(S)} pool signals"})
                    progress = True
            for j in range(m):
                if self._over():
                    break
                if outputs[j] is not None:
                    continue
                y = self._Y[:, j]
                hit = self._index.get(y.tobytes())
                if hit is not None:
                    outputs[j] = hit
                    log.append({"round": rnd, "output": j, "how": "pool signal"})
                    self._notify("solved", out=j)
                    progress = True
                    continue
                comp = self._index.get((1 - y).astype(np.uint8).tobytes())
                if comp is not None:
                    sig = Signal("parity", ((comp,), 1), f"y{j}", self._depth([comp]))
                    outputs[j] = self._append(sig, y.copy(), y.tobytes())
                    log.append({"round": rnd, "output": j, "how": "complement of pool signal"})
                    self._notify("solved", out=j)
                    progress = True
                    continue
                state = (len(self.pool), len(self._X), allow_wide)
                if last_try.get(("out", j)) == state:
                    continue
                last_try[("out", j)] = state
                # the output's own signals are a scaling device: used only
                # when the whole pool is too large to fit (a GF(2) fit over a
                # subset can pick a different but equivalent parity set, and
                # the count rule then proposes less useful carries)
                rel = self._relevant(j)
                self._notify("try", out=j, cands=list(rel))
                if len(y) >= len(self.pool) + 1 + self.slack:
                    aff = self._fit_affine(y)
                else:
                    aff = self._fit_affine(y, rel)
                if aff is not None:
                    S, b = aff
                    if self.signed_counts:
                        S = self._shorten(S)
                    sig = Signal("parity", (S, b), f"y{j}", self._depth(S))
                    outputs[j] = self._append(sig, y.copy(), y.tobytes())
                    self._propose_counts(S, b)
                    log.append({"round": rnd, "output": j, "how": f"parity of {len(S)} pool signals"})
                    self._notify("solved", out=j)
                    progress = True
                    continue
                sh = None
                if len(self.pool) <= self.shallow_pool:
                    sh = self._fit_shallow(y)
                elif len(rel) <= self.shallow_pool:
                    sh = self._fit_shallow(y, rel)
                if True:
                    if sh is not None and (not sh[2] or allow_wide):
                        S, circ, wide = sh
                        sig = Signal("circuit", (S, circ), f"y{j}", self._depth(S))
                        outputs[j] = self._append(sig, y.copy(), y.tobytes())
                        if wide:
                            wide_outputs.add(j)
                        log.append({"round": rnd, "output": j,
                                    "how": "WIDE threshold-modular circuit over pool (last resort)" if wide
                                    else "threshold-modular circuit over pool"})
                        self._notify("solved", out=j)
                        progress = True
            if self._run_queries(outputs, log, rnd):
                progress = True
            wide_outputs = {j for j in wide_outputs if outputs[j] is not None}
            if self.verbose:
                print(f"[deep] round {rnd}: {sum(o is not None for o in outputs)}/{m} outputs, "
                      f"pool {len(self.pool)}, rows {len(self._X)}, queries {self._queries}")
            if all(o is not None for o in outputs):
                break
            if not progress:
                # first time stuck: find each output's inputs (lazy, so circuits
                # solved from random examples alone use no queries for it)
                n_pairs = n * (n - 1) // 2
                small = len(self.pool) + n_pairs <= len(self._X) // 2  # v3's all-pairs step fits the data
                if self._oracle is not None and self.support_rule and not support_done and not small:
                    support_done = True
                    self._detect_support(m, log)
                    self._recompute()  # candidate proposals are recomputed in the loop (rows changed)
                    for j, o in enumerate(outputs):
                        if o is not None and (self._cols[o] != self._Y[:, j]).any():
                            outputs[j] = None
                    continue
                if self.products and not products_added and self.count_rule:
                    pairs = set()
                    unsolved = [j for j in range(m) if outputs[j] is None]
                    if small or all(self._osupp.get(j) is None for j in unsolved):
                        groups = [list(range(n))]  # all pairs, as in v3, when the data supports them
                    else:
                        groups = sorted((sorted(self._osupp[j]) for j in unsolved
                                         if self._osupp.get(j) is not None
                                         and len(self._osupp[j]) <= self.product_support), key=len)
                    cap = max(0, len(self._X) // 2 - len(self.pool)) if not self.complete_table else 1 << 30
                    # (the cap keeps GF(2) fits feasible on samples; a complete table needs none)
                    for g in groups:
                        new = {(g[a], g[b]) for a in range(len(g)) for b in range(a + 1, len(g))} - pairs
                        if len(pairs) + len(new) > cap:
                            break
                        pairs |= new
                    for i, k in sorted(pairs):
                        sig = Signal("product", (i, k), f"x{i}x{k}", 1)
                        self._add(sig, sig.compute(self._cols))
                    products_added = True
                    log.append({"round": rnd, "how": f"added {len(pairs)} pairwise products; pool {len(self.pool)}"})
                    self._run_queries(outputs, log, rnd)
                    continue
                if self.cofactor_rule and stage_due("cofactor"):
                    unsolved = [j for j in range(m) if outputs[j] is None]
                    q0, p0 = self._queries, len(self.pool)
                    # after a cofactoring run that found nothing, stop asking for its starved branches
                    self._cof_ask = fruitless.get("cofactor", 0) < 1
                    added = self._cofactor(unsolved, log, rnd)
                    stage_done("cofactor", p0, added)
                    self._run_queries(outputs, log, rnd)
                    if added or self._queries > q0:
                        continue
                if self.dlist_rule and stage_due("dlist"):
                    p0 = len(self.pool)
                    added = 0
                    for j in range(m):
                        if self._over():
                            break
                        if outputs[j] is not None:
                            continue
                        self._notify("try", out=j, cands=list(self._relevant(j)))
                        dl = self._fit_dlist(j, outputs, log, rnd)
                        if dl is None:
                            continue
                        rules, used = dl
                        y = self._Y[:, j]
                        sig = Signal("dlist", (rules,), f"y{j}", self._depth(used))
                        outputs[j] = self._append(sig, y.copy(), y.tobytes())
                        added += 1
                        log.append({"round": rnd, "output": j, "how": f"decision list of {len(rules)} rules"})
                        self._notify("solved", out=j)
                        if self._oracle is not None:  # exercise every rule on inputs we choose
                            import z3

                            ex = [self._z3_of(i) for i in range(len(self.pool))]
                            earlier = []
                            for term, _ in rules:
                                cond = z3.And([ex[i] if pol else z3.Not(ex[i]) for i, pol in term]
                                              or [z3.BoolVal(True)])
                                self._queue += self._witnesses(z3.And([cond] + [z3.Not(e) for e in earlier]),
                                                               max(2, self.queries_per_signal // 2))
                                earlier.append(cond)
                    stage_done("dlist", p0, added)
                    self._run_queries(outputs, log, rnd)
                    if added:
                        continue
                if not allow_wide:
                    allow_wide = True
                    log.append({"round": rnd, "how": "no small explanation left: allowing wide single-neuron fits"})
                    continue
                break
        self._notify("round", round=-1)  # final state
        model = DeepModel(n, list(self.pool), outputs, log, time.time() - t0)
        model.queries = self._queries + self._support_queries
        model.support_queries = self._support_queries
        # a long stage that stops at the deadline ends the loop without the
        # round-start check firing, so the deadline itself is checked here too
        model.timed_out = timed_out or self._over()
        model.rows = len(self._X)
        model.wide = sorted(wide_outputs)
        model.X, model.Y = self._X, self._Y
        return model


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


def prove(model: DeepModel, z3ref: Callable, timeout_ms: int = 600_000, counterexamples: bool = False,
          deadline: Optional[float] = None):
    """Z3: is every learned output equal to the reference on all 2^n inputs?

    Returns {output: "proven" | "counterexample" | "timeout" | "unsolved"},
    and with ``counterexamples=True`` also a list of distinguishing inputs.
    ``deadline`` (a time.time() value) bounds the whole proof: each solver
    call gets at most the time left, and outputs reached after it are "timeout".
    """
    import z3

    xs = [z3.Bool(f"x{i}") for i in range(model.n_inputs)]
    mine, ref = model.z3_outputs(xs), z3ref(xs)
    out, cex = {}, []
    for j, (a, b) in enumerate(zip(mine, ref)):
        if a is None:
            out[j] = "unsolved"
            continue
        left_ms = timeout_ms if deadline is None else int((deadline - time.time()) * 1000)
        if left_ms <= 0:
            out[j] = "timeout"
            continue
        s = z3.Solver()
        s.set("timeout", min(timeout_ms, left_ms))
        s.add(a != b)
        r = s.check()
        out[j] = "proven" if r == z3.unsat else ("counterexample" if r == z3.sat else "timeout")
        if r == z3.sat and counterexamples:
            md = s.model()
            cex.append(np.array([1 if z3.is_true(md.eval(x, model_completion=True)) else 0 for x in xs], dtype=np.uint8))
    return (out, cex) if counterexamples else out


def certify_deep(learner: "DeepPeeler", X: np.ndarray, f: Callable, z3ref: Callable,
                 max_rounds: int = 20, timeout_ms: int = 600_000, membership: bool = False) -> Dict:
    """Fit, prove, and add Z3 counterexamples (labelled by the reference) until
    every output is proven or the round budget runs out.

    Counterexamples are oracle access (equivalence queries); their number is
    reported.  They matter for signals that random examples almost never
    exercise, e.g. the carry out of an all-ones column of a multiplier.

    ``membership=True`` also lets the learner run the black box f on inputs it
    chooses (membership queries, counted separately).  The aim is to need
    **zero** equivalence-query counterexamples, so that the reference is used
    only for the final proof.
    """
    X = np.asarray(X, dtype=np.uint8)
    history = []
    t0 = time.time()
    mq = 0
    for rnd in range(max_rounds + 1):
        model = learner.fit(X, f(X), oracle=f if membership else None)
        mq += getattr(model, "queries", 0)
        X = getattr(model, "X", X)
        if hasattr(z3ref, "check"):  # a checker object (families.Z3Checker / ExhaustiveChecker)
            status, cex = z3ref.check(model)
        else:
            status, cex = prove(model, z3ref, timeout_ms, counterexamples=True)
        done = all(v == "proven" for v in status.values()) or not cex or rnd == max_rounds
        history.append({"round": rnd, "rows": len(X), "proven": sum(v == "proven" for v in status.values()),
                        "outputs": len(status), "cex": 0 if done else len(cex)})
        if done:
            break
        X = np.vstack([X] + [c[None, :] for c in cex])
    return {"model": model, "status": status, "proven": all(v == "proven" for v in status.values()),
            "queries": sum(h["cex"] for h in history), "membership_queries": mq,
            "wide_outputs": list(getattr(model, "wide", [])),
            "rounds": len(history) - 1, "history": history, "seconds": time.time() - t0}
