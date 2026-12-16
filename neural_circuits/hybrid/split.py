"""
Control splitting (v5 candidate): decompose outputs on control inputs, with
deep peeling inside every part.

Why: v4 cannot learn an output that *switches* between different operations,
one of them arithmetic (an ALU result bit).  Its carries are found only after
a sum bit is fitted as a parity, but the sum bit is a parity only where the
"add" operation is selected, and v4's cofactoring accepts a branch only when
each output there *equals* one pool signal.  On a synthetic 8-bit ALU (op bits
choose add / AND / OR / XOR) v4 gets 4/9 outputs in 300 s.

Two decompositions, chosen per node from membership queries:

* **Gate split** (OR / AND).  If an output y is monotone in a select s, that
  is, setting s to p never moves y away from a value v (v = 1: OR-like,
  v = 0: AND-like), then

        y = rest            where s != p,    rest = y restricted to s != p
        y = v               where s == p and rest == v
        y = g               where s == p and rest != v.

  ``rest`` is learned first (recursively, as a node on the branch s != p).
  ``g`` only matters where rest != v, so it is learned from examples drawn
  inside s == p and *filtered by the learned rest model* (no extra queries
  for the filtering).  For an output that is an OR of k separately gated
  terms (ISCAS c880: x49.x26 OR x50.sum OR x51.(..) ...), this takes k + 1
  parts instead of the 2^k branches of a Shannon split, and each g is a
  single term, such as a sum bit, which v4 learns.  All outputs share the
  filtered examples, so the algebra still sees every bit (one sum bit alone
  is not reliably learnable: its carries come from the lower bits).
* **Shannon split** for outputs that are not monotone in s: both branches
  are learned as nodes.

The split input is picked with flip queries: on random base inputs in the
branch, flip each input and record which inputs each unsolved output is
sensitive to.  A control input changes that *set*; the rule scores each
candidate by the sensitive-set sizes of its two cofactors ("min": the smaller
one, which favours AND-OR selects; "sum": both).  All black-box calls (flip
tests, examples inside branches, deep peeling's own queries) are counted as
membership queries.

The model is a tree with a deep-peeling model in every part; Z3 export gives
a proof like any DeepModel.  No learning guarantee is claimed for the split
rule: it is a heuristic, evaluated by experiment.

Results (10 December 2026, 30-minute protocol-v2 jobs, seed 0):

* synthetic 8-bit op-coded ALU: 9/9 exact (v4: 4/9);
* synthetic c880-like gated OR (s0.(a+b) | s1.(a&b) | s2.d | s3.~a):
  9/9 exact in 98 s; Shannon splits only: 0/9; v4: 3/9;
* ISCAS c880: 17/26, ISCAS c3540: 4/22 -- both unchanged from v4.  The
  runs hit the time limit after 42-45 parts and 340k-360k queries without
  solving any wide output.  Why the real netlists resist is not yet known.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .deep import DeepModel, DeepPeeler, Signal


@dataclass
class SplitNode:
    path: Tuple[Tuple[int, int], ...]
    todo: List[int]                       # outputs (global indices) this node had to learn
    model: Optional[DeepModel] = None     # fitted on the node's branch, over all outputs
    solved: Dict[int, int] = field(default_factory=dict)  # global output -> column in model
    var: Optional[int] = None             # split input
    pol: int = 1                          # its value on the "gated" side
    rest: Optional["SplitNode"] = None    # branch var != pol (all of todo minus solved)
    other: Optional["SplitNode"] = None   # branch var == pol, Shannon part (outputs not gated)
    gate: Optional[DeepModel] = None      # g, fitted where var == pol and rest != v
    gated: Dict[int, int] = field(default_factory=dict)   # output -> dominant value v (solved by gate)


class SplitModel:
    def __init__(self, n_inputs: int, m: int, root: SplitNode, log: List[Dict], seconds: float):
        self.n_inputs, self.m, self.root, self.log, self.seconds = n_inputs, m, root, log, seconds
        self.outputs: List[Optional[int]] = [0 if _covered(root, j) else None for j in range(m)]
        self.wide: List[int] = []
        self.queries = 0
        self.support_queries = 0
        self.timed_out = False
        self.X = self.Y = None

    @property
    def solved(self) -> int:
        return sum(o is not None for o in self.outputs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.uint8)
        want = [j for j in range(self.m) if self.outputs[j] is not None]
        out = np.zeros((len(X), self.m), dtype=np.uint8)
        if want:
            out[:, want] = _predict(self.root, X, want)
        return out

    def z3_outputs(self, xs: Sequence) -> List:
        cache: Dict[int, List] = {}
        return [_z3(self.root, j, xs, cache) if self.outputs[j] is not None else None for j in range(self.m)]

    def depth(self) -> int:
        def rec(node):
            if node is None:
                return 0
            d = max(node.model.depth() if node.model is not None else 0,
                    node.gate.depth() if node.gate is not None else 0)
            return max(d, 1 + rec(node.rest), 1 + rec(node.other))
        return rec(self.root)

    def leaves(self) -> int:
        """Number of fitted parts (node models and gate models)."""
        def rec(node):
            if node is None or node.model is None:
                return 0
            return 1 + (node.gate is not None) + rec(node.rest) + rec(node.other)
        return rec(self.root)


def _covered(node: Optional[SplitNode], j: int) -> bool:
    if node is None or node.model is None:
        return False
    if j in node.solved:
        return True
    if node.var is None or not _covered(node.rest, j):
        return False
    return j in node.gated or _covered(node.other, j)


def _predict(node: SplitNode, X: np.ndarray, want: List[int]) -> np.ndarray:
    """Values of outputs `want` (all covered by node) on rows X."""
    # A rest cofactor is evaluated on the opposite branch too. Its fitted
    # representation may reference fixed inputs (e.g. use s as constant 0).
    # Extend the cofactor by substitution, never by extrapolating that fit.
    if node.path:
        X = X.copy()
        for i, v in node.path:
            X[:, i] = v
    res = np.zeros((len(X), len(want)), dtype=np.uint8)
    if not len(X):
        return res
    pos = {j: k for k, j in enumerate(want)}
    here = [j for j in want if j in node.solved]
    if here:
        P = node.model.predict(X)
        for j in here:
            res[:, pos[j]] = P[:, node.solved[j]]
    rest = [j for j in want if j not in node.solved]
    if not rest:
        return res
    on = X[:, node.var] == node.pol
    R = _predict(node.rest, X, rest)          # rest is defined on every row (as a function)
    for k, j in enumerate(rest):
        res[~on, pos[j]] = R[~on, k]
    gated = [j for j in rest if j in node.gated]
    if gated and on.any():
        G = node.gate.predict(X[on])
        for j in gated:
            k = rest.index(j)
            v = node.gated[j]
            r = R[on, k]
            res[on, pos[j]] = np.where(r == v, v, G[:, j]).astype(np.uint8)
    plain = [j for j in rest if j not in node.gated]
    if plain and on.any():
        O = _predict(node.other, X[on], plain)
        for k, j in enumerate(plain):
            res[on, pos[j]] = O[:, k]
    return res


def _z3(node: SplitNode, j: int, xs, cache):
    import z3

    def exprs(key, model, path):
        if key not in cache:
            local = list(xs)
            for i, v in path:
                local[i] = z3.BoolVal(bool(v))
            cache[key] = model.z3_outputs(local)
        return cache[key]

    if j in node.solved:
        return exprs(("m", id(node)), node.model, node.path)[node.solved[j]]
    s = xs[node.var] if node.pol == 1 else z3.Not(xs[node.var])
    r = _z3(node.rest, j, xs, cache)
    if j in node.gated:
        v = z3.BoolVal(bool(node.gated[j]))
        g = exprs(("g", id(node)), node.gate, node.path + ((node.var, node.pol),))[j]
        return z3.If(s, z3.If(r == v, v, g), r)
    return z3.If(s, _z3(node.other, j, xs, cache), r)


def _monotone(at0: np.ndarray, at1: np.ndarray, outs: List[int], p: int, min_changes: int) -> Dict[int, int]:
    """Outputs that are gated by s = p: on every base, setting s to p never
    moves the output away from a value v it has with s != p (and it changes
    on at least min_changes bases, so the test has evidence).  {output: v}."""
    yp, yq = (at1, at0) if p == 1 else (at0, at1)
    g = {}
    for k, j in enumerate(outs):
        if int((yp[:, k] != yq[:, k]).sum()) < min_changes:
            continue
        for v in (1, 0):
            if not ((yq[:, k] == v) & (yp[:, k] != v)).any():
                g[j] = v
                break
    return g


class SplitPeeler:
    """Deep peeling with control splitting.  Same fit() interface as DeepPeeler.

    max_depth   : most split inputs on a path.
    node_limit  : seconds of deep peeling per part.
    time_limit  : seconds for the whole fit.
    node_rows   : examples drawn for each part (membership queries).
    split_bases : base inputs for the flip test that picks a split.
    split_rule  : "min" or "sum" (see the module docstring).
    gate_split  : allow gate (OR / AND) splits; False = Shannon splits only.
    min_changes : bases on which an output must change with s before a gate
                  test on it counts (evidence against chance monotonicity).
    min_accept  : smallest fraction of candidate rows a gate filter may keep
                  (outputs whose rest is rarely != v are left to Shannon).
    deep_kw     : arguments for every DeepPeeler.
    """

    def __init__(self, max_depth: int = 6, node_limit: float = 30.0, time_limit: Optional[float] = None,
                 node_rows: int = 4000, split_bases: int = 128, split_rule: str = "min", gate_split: bool = True,
                 min_accept: float = 0.002, min_changes: int = 3, seed: int = 0, verbose: bool = False,
                 conjunction_rule: bool = False,
                 **deep_kw):
        self.max_depth, self.node_limit, self.time_limit = max_depth, node_limit, time_limit
        self.node_rows, self.split_bases, self.split_rule = node_rows, split_bases, split_rule
        self.gate_split, self.min_accept, self.min_changes = gate_split, min_accept, min_changes
        self.seed, self.verbose, self.deep_kw = seed, verbose, deep_kw
        self.conjunction_rule = conjunction_rule

    # -- helpers ----------------------------------------------------------------
    def _left(self) -> float:
        return float("inf") if self._deadline is None else self._deadline - time.time()

    def _ask(self, X: np.ndarray) -> np.ndarray:
        self._queries += len(X)
        self._rows.append(np.array(X, dtype=np.uint8, copy=True))
        return np.asarray(self._oracle(X), dtype=np.uint8).reshape(len(X), -1)

    def _say(self, path, msg):
        self._log.append({"path": [list(p) for p in path], "msg": msg})
        if self.verbose:
            print(f"[split] {'  ' * len(path)}{list(path)}: {msg} (queries {self._queries})", flush=True)

    def _branch_rows(self, path, k) -> np.ndarray:
        X = self._rng.integers(0, 2, (k, self._n), dtype=np.uint8)
        for i, v in path:
            X[:, i] = v
        return X

    def _fit(self, X, Y, path, oracle: bool) -> DeepModel:
        orc = None
        if oracle and self._oracle is not None:
            def orc(Xq, path=tuple(path)):
                Xq = np.array(Xq, dtype=np.uint8)
                for i, v in path:
                    Xq[:, i] = v
                return self._ask(Xq)
        lim = min(self.node_limit, max(1.0, self._left()))
        M = DeepPeeler(seed=self.seed, time_limit=lim, **self.deep_kw).fit(X, Y, oracle=orc)
        self._timed |= bool(getattr(M, "timed_out", False))
        return M

    def _pick(self, path, outs: List[int]):
        """Split input by the flip test; also returns, for it, the outputs at
        s = 0 and s = 1 on every base (for the monotonicity test)."""
        n, B = self._n, self.split_bases
        X = self._branch_rows(path, B)
        F = np.repeat(X, n, axis=0)
        F[np.arange(B * n), np.tile(np.arange(n), B)] ^= 1
        fixed = [i for i, _ in path]
        F.reshape(B, n, n)[:, fixed, :] = X[:, None, :]  # flipping a path input would leave the branch
        Y0 = self._ask(X)[:, outs]
        Y1 = self._ask(F)[:, outs].reshape(B, n, len(outs))
        CH = Y1 != Y0[:, None, :]
        CH[:, fixed, :] = False
        best = None
        for i in range(n):
            if i in fixed:
                continue
            on = X[:, i] == 1
            if on.all() or not on.any():
                continue
            parts = []
            for part in (on, ~on):
                ch = CH[part].any(0)
                ch[i] = False
                parts.append(int(ch.sum()))
            score = (min(parts) if self.split_rule == "min" else sum(parts), sum(parts))
            if self.gate_split:
                # a gate split costs k + 1 parts for k gated terms, a Shannon split
                # doubles everything below it: prefer inputs that gate many outputs
                a0 = np.where((X[:, i] == 0)[:, None], Y0, Y1[:, i, :])
                a1 = np.where((X[:, i] == 1)[:, None], Y0, Y1[:, i, :])
                score = (-max(len(_monotone(a0, a1, outs, p, self.min_changes)) for p in (0, 1)),) + score
            if best is None or score < best[0]:
                best = (score, i)
        if best is None:
            return None, None, None
        i = best[1]
        at0 = np.where((X[:, i] == 0)[:, None], Y0, Y1[:, i, :])   # outputs with s = 0
        at1 = np.where((X[:, i] == 1)[:, None], Y0, Y1[:, i, :])   # outputs with s = 1
        return i, at0, at1

    # -- the decomposition -------------------------------------------------------
    def _conjunctions(self, node, X, Y):
        """Classical positive-witness conjunction learning, optional v5 rule.

        For a conjunction, flipping each coordinate of one positive witness
        identifies exactly its literals. Consistency plus fresh queries screens
        other functions, but only the final equivalence check proves a result.
        No positive witness means no proposal. Constants are not proposed.
        """
        if self._oracle is None:
            return
        fixed = {i for i, _ in node.path}
        free = [i for i in range(self._n) if i not in fixed]
        inputs = {s.args[0]: i for i, s in enumerate(node.model.pool) if s.kind == "input"}
        for j in node.todo:
            if node.model.outputs[j] is not None or self._left() <= 0:
                continue
            for target in (1, 0):
                pos = np.flatnonzero(Y[:, j] == target)
                if not len(pos) or len(pos) == len(Y):
                    continue
                witness = X[pos[0]]
                Q = np.repeat(witness[None, :], len(free), axis=0)
                Q[np.arange(len(free)), free] ^= 1
                Z = self._ask(Q)
                literals = [(i, int(witness[i])) for k, i in enumerate(free) if Z[k, j] != target]
                if not literals:
                    continue
                def predict(A):
                    v = np.ones(len(A), dtype=np.uint8)
                    for i, p in literals:
                        v &= A[:, i] == p
                    return v if target else 1 - v
                if (predict(X) != Y[:, j]).any() or (predict(Q) != Z[:, j]).any():
                    continue
                V = self._branch_rows(node.path, 256)
                if (predict(V) != self._ask(V)[:, j]).any():
                    continue
                idx = len(node.model.pool)
                node.model.pool.append(Signal("and", (tuple((inputs[i], p) for i, p in literals),),
                                              f"query_term_y{j}", 1))
                if not target:
                    node.model.pool.append(Signal("parity", ((idx,), 1), f"not_query_term_y{j}", 2))
                    idx += 1
                node.model.outputs[j] = idx
                self._say(node.path, f"witness conjunction: y{j}, {len(literals)} literals, target {target}")
                break

    def _solve(self, node: SplitNode, X: np.ndarray, Y: np.ndarray):
        path = node.path
        # every part fits *all* outputs: outputs solved elsewhere are cheap again
        # and seed the algebra (sum bit 0's parity proposes the first carry)
        M = self._fit(X, Y, path, oracle=True)
        node.model = M
        if self.conjunction_rule:
            self._conjunctions(node, X, Y)
        node.solved = {j: j for j in node.todo if M.outputs[j] is not None}
        todo = [j for j in node.todo if j not in node.solved]
        self._say(path, f"solved {len(node.solved)}/{len(node.todo)}")
        if not todo or len(path) >= self.max_depth or self._oracle is None or self._left() <= 0:
            return
        var, at0, at1 = self._pick(path, todo)
        if var is None:
            return
        # monotone outputs: with s = p, y never leaves the value v it has with s != p
        best_p, best_g = 1, {}
        if self.gate_split:
            for p in (1, 0):
                g = _monotone(at0, at1, todo, p, self.min_changes)
                if len(g) > len(best_g):
                    best_p, best_g = p, g
        node.var, node.pol = var, best_p
        self._say(path, f"split on x{var}={best_p}: {len(best_g)} gated, {len(todo) - len(best_g)} Shannon")
        # 1. rest: the branch var != pol, for every output still to do
        p_rest = tuple(path) + ((var, 1 - best_p),)
        node.rest = SplitNode(p_rest, list(todo))
        Xr = self._branch_rows(p_rest, self.node_rows)
        self._solve(node.rest, Xr, self._ask(Xr))
        # 2. gate: g where var == pol and rest != v, for the gated outputs whose rest is learned
        p_on = tuple(path) + ((var, best_p),)
        gated = {j: v for j, v in best_g.items() if _covered(node.rest, j)}
        if gated and self._left() > 0:
            gated = self._fit_gate(node, p_on, gated)
        node.gated = gated
        # 3. other: Shannon branch var == pol for the outputs not gated
        plain = [j for j in todo if j not in gated]
        if plain and self._left() > 0:
            node.other = SplitNode(p_on, plain)
            Xo = self._branch_rows(p_on, self.node_rows)
            self._solve(node.other, Xo, self._ask(Xo))

    def _fit_gate(self, node: SplitNode, p_on, gated: Dict[int, int]) -> Dict[int, int]:
        """Fit g on rows of the branch var == pol where every gated output's
        rest is != v (filtered by the learned rest model: no queries)."""
        outs = list(gated)

        def passing(cand, outs):
            R = _predict(node.rest, cand, outs)
            return R != np.array([gated[j] for j in outs], dtype=np.uint8)[None, :]

        cand = self._branch_rows(p_on, 20_000)  # batches: rest models compute their whole pool per row
        free = passing(cand, outs)
        # drop outputs (rarest first) until enough rows pass the joint filter
        while outs and free.all(1).mean() < self.min_accept:
            worst = int(np.argmin(free.mean(0)))
            outs.pop(worst)
            free = np.delete(free, worst, axis=1)
        if not outs:
            return {}
        keep = [cand[free.all(1)]]
        for _ in range(20):
            if sum(len(k) for k in keep) >= self.node_rows or self._left() <= 0:
                break
            cand = self._branch_rows(p_on, 20_000)
            keep.append(cand[passing(cand, outs).all(1)])
        rows = np.vstack(keep)[: self.node_rows]
        if not len(rows) or self._left() <= 0:
            return {}
        # no oracle inside: its own queries could land where rest == v, where g is not defined
        G = self._fit(rows, self._ask(rows), p_on, oracle=False)
        node.gate = G
        ok = {j: gated[j] for j in outs if G.outputs[j] is not None}
        self._say(p_on, f"gate part: {len(rows)} filtered rows, solved {len(ok)}/{len(gated)} gated outputs")
        return ok

    def fit(self, X: np.ndarray, Y: np.ndarray, oracle: Optional[Callable] = None, **_) -> SplitModel:
        t0 = time.time()
        X, Y = np.asarray(X, dtype=np.uint8), np.asarray(Y, dtype=np.uint8)
        if Y.ndim == 1:
            Y = Y[:, None]
        self._n, self._m = X.shape[1], Y.shape[1]
        self._deadline = None if self.time_limit is None else t0 + self.time_limit
        self._rng = np.random.default_rng(self.seed)
        self._oracle, self._queries, self._timed, self._log, self._rows = oracle, 0, False, [], []
        self._rows.append(X.copy())
        root = SplitNode((), list(range(self._m)))
        self._solve(root, X, Y)
        model = SplitModel(self._n, self._m, root, self._log, time.time() - t0)
        model.queries = self._queries
        model.timed_out = self._timed or self._left() <= 0
        model.X = np.unique(np.vstack(self._rows), axis=0) if self._rows else X
        return model
