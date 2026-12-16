"""Decomp Peeling: joint multi-output learning with algebraic and decomposition leaves.

Experimental; frozen v4 (deep.py) and the decomposition learner (decomp.py) are
used unchanged as components and remain the baselines.

A group of outputs of a black box F: {0,1}^n -> {0,1}^k is learned *together*:

1. **Algebraic step.** Frozen v4 deep peeling is fitted on the current branch
   to every remaining output at once. Arithmetic needs its sibling outputs:
   carries are found from the lower sum bits ("anchoring"; THEORY.md). Outputs
   it fits exactly (checked on fresh rows of the branch) are done here.
2. **Joint split.** For the outputs left, one input v is chosen that most
   shrinks their supports *jointly* (flip queries; the same sample serves every
   output and every candidate). Both branches v = 0 and v = 1 recurse with all
   remaining outputs, so a branch that is pure arithmetic (an ALU's "add"
   opcode) reaches v4 with all of its anchors.
3. **Decomposition leaves.** An output still unsolved when splitting stops is
   learned by the query-based decomposition learner on its branch.

Counterexamples (from Z3, outside this module) are routed down the split tree
to the leaf that produced the wrong value. A v4 leaf that is wrong is replaced,
for that output only, by a decomposition learner seeded with the counterexample.
A decomposition leaf repairs itself locally (decomp.py).

Switches give the comparison arms with one implementation:
    use_v4, use_split, use_decomp = (True, False, False)  -> v4 alone
                                    (False, False, True)  -> decomposition alone
                                    (True, False, True)   -> sequential (v4, then decomposition)
                                    (True, True, True)    -> Decomp Peeling (joint)
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Callable, Dict, List, Optional

import numpy as np

from .decomp import Budget, DecompLearner, _apply, to_z3 as dag_z3


class JointNode:
    def __init__(self, fix: Dict[int, int], outs: List[int], depth: int):
        self.fix, self.outs, self.depth = fix, list(outs), depth
        self.model = None                       # DeepModel fitted on this branch
        self.cols: Dict[int, int] = {}          # output -> column of model
        self.solved: set = set()                # outputs answered by the model here
        self.var: Optional[int] = None
        self.kids: Optional[List["JointNode"]] = None
        self.dec: Dict[int, DecompLearner] = {}  # output -> decomposition leaf


class DecompPeeler:
    def __init__(self, F: Callable[[np.ndarray], np.ndarray], n: int, k: int, *,
                 f_single: Optional[Callable[[int], Callable]] = None, seed: int = 0,
                 time_limit: float = 600.0, learn_share: float = 0.6, node_v4: float = 60.0,
                 rows: int = 4000, max_depth: int = 5, r_flip: int = 64, min_gain: float = 0.1,
                 max_split_cands: int = 64, use_v4: bool = True, use_split: bool = True,
                 use_decomp: bool = True, decomp_kw: Optional[dict] = None,
                 reserve_repair: bool = False):
        """F: rows (m x n) -> outputs (m x k). f_single(j): fast single-output black box (optional)."""
        self.F, self.n, self.k = F, n, k
        self.f_single = f_single
        self.seed, self.rng = seed, np.random.default_rng(seed)
        self.time_limit, self.learn_share, self.node_v4 = time_limit, learn_share, node_v4
        self.n_rows, self.max_depth, self.r_flip = rows, max_depth, r_flip
        self.min_gain, self.max_split_cands = min_gain, max_split_cands
        self.use_v4, self.use_split, self.use_decomp = use_v4, use_split, use_decomp
        self.reserve_repair = reserve_repair
        self.decomp_kw = dict(r_support=256, m_pairs=48, keep_memo=True, max_nodes=10 ** 6)
        self.decomp_kw.update(decomp_kw or {})
        self.queries: Counter = Counter()       # input vectors sent to the black box, by phase
        self.root: Optional[JointNode] = None
        self.log: List[str] = []

    # ------------------------------------------------------------------ #
    def ask(self, X: np.ndarray, phase: str) -> np.ndarray:
        self.queries[phase] += len(X)
        return self.F(X)

    def _left(self, until: float) -> float:
        return until - time.time()

    def _rows(self, m: int, fix: Dict[int, int]) -> np.ndarray:
        return _apply(fix, self.rng.integers(0, 2, (m, self.n), dtype=np.uint8))

    # ------------------------------------------------------------------ #
    def fit(self) -> "DecompPeeler":
        self.t0 = time.time()
        self.deadline = self.t0 + self.time_limit
        self.learn_until = self.t0 + self.learn_share * self.time_limit
        self.tree_until = self.learn_until
        if self.reserve_repair and self.use_decomp:
            self.learn_until = min(self.learn_until, self.t0 + 0.4 * self.time_limit)
            self.tree_until = min(self.learn_until, self.t0 + 0.2 * self.time_limit)
        self.root = self._node({}, list(range(self.k)), 0)
        self._leaves(self.root)
        return self

    def _node(self, fix, outs, depth) -> JointNode:
        node = JointNode(fix, outs, depth)
        todo = list(outs)
        if self.use_v4 and todo and self._left(self.tree_until) > 2:
            self._fit_v4(node, todo)
            todo = [o for o in todo if o not in node.solved]
        node.outs = list(todo)
        if (self.use_split and todo and depth < self.max_depth and self._left(self.tree_until) > 5):
            v = self._pick(fix, todo)
            if v is not None:
                node.var = v
                self.log.append(f"depth {depth}: split on x{v} for {len(todo)} outputs")
                node.kids = [self._node({**fix, v: b}, todo, depth + 1) for b in (0, 1)]
        return node

    def _fit_v4(self, node: JointNode, todo: List[int]) -> None:
        """Fit v4 to *every* output of the group on this branch (anchors), keep the ones still to do.
        Arithmetic needs its sibling bits even when they are already solved elsewhere: the carries
        are built from the lower sum bits."""
        from .deep import DeepPeeler

        outs = list(range(self.k))
        budget = min(self.node_v4, 0.5 * self._left(getattr(self, "tree_until", self.learn_until)))
        if budget < 2:
            return
        fix = node.fix
        X = self._rows(self.n_rows, fix)
        Y = self.ask(X, "v4")[:, outs]
        oracle = lambda Q: self.ask(_apply(fix, np.asarray(Q, np.uint8)), "v4")[:, outs]
        try:
            model = DeepPeeler(seed=self.seed, time_limit=budget).fit(X, Y, oracle=oracle)
        except Exception as e:  # pragma: no cover - v4 failures are reported, not fatal
            self.log.append(f"v4 error {type(e).__name__}: {e}")
            return
        V = self._rows(2048, fix)
        P, T = model.predict(V), self.ask(V, "v4-check")[:, outs]
        node.model = model
        for c, o in enumerate(outs):
            if o in todo and model.outputs[c] is not None and (P[:, c] == T[:, c]).all():
                node.cols[o] = c
                node.solved.add(o)
        self.log.append(f"depth {node.depth}: v4 solved {len(node.solved)}/{len(todo)} in {budget:.0f} s budget")

    def _pick(self, fix, outs) -> Optional[int]:
        """Joint split input: minimise the summed cofactor supports (both branches) over the outputs.
        (Minimising the larger branch prefers data inputs: a select keeps its selected branch whole.)"""
        free = [i for i in range(self.n) if i not in fix]
        X = self._rows(self.r_flip, fix)
        Y = self.ask(X, "split")[:, outs]
        sens = np.zeros((len(free), self.r_flip, len(outs)), bool)
        step = max(1, 50_000 // self.r_flip)
        for s in range(0, len(free), step):
            ch = np.array(free[s:s + step])
            Z = np.repeat(X[None], len(ch), 0)
            Z[np.arange(len(ch)), :, ch] ^= 1
            sens[s:s + len(ch)] = self.ask(Z.reshape(-1, self.n), "split")[:, outs].reshape(len(ch), self.r_flip, -1) != Y
        supp = sens.any(1)                     # free x outs
        total = int(supp.sum())
        if total == 0:
            return None
        cands = np.argsort(-supp.sum(1))[: self.max_split_cands]
        cands = [int(c) for c in cands if supp[c].any()]
        best, best_score = None, None
        for c in cands:
            side = X[:, free[c]].astype(bool)
            if side.all() or (~side).all():
                continue
            s0 = sens[:, ~side, :].any(1)
            s1 = sens[:, side, :].any(1)
            s0[c], s1[c] = False, False
            score = int((s0.sum(0) + s1.sum(0)).sum())  # both branches: a select leaves one branch small
            if best_score is None or score < best_score:
                best, best_score = free[c], score
        if best is None or best_score > 2 * (1 - self.min_gain) * total:
            return None
        return best

    def _leaves(self, node: JointNode) -> None:
        if node.kids:
            for c in node.kids:
                self._leaves(c)
            return
        if not self.use_decomp:
            return
        todo = [o for o in node.outs if o not in node.solved]
        for i, o in enumerate(todo):
            if self.reserve_repair and time.time() >= self.learn_until:
                break
            share = self._left(self.learn_until) / max(1, len(todo) - i)
            until = time.time() + max(share, 1.0)
            node.dec[o] = self._decomp(node.fix, o, min(until, self.learn_until) if self.reserve_repair else until)

    def complete_missing(self, o, until):
        """Fill uncovered branches without treating a random point as a counterexample."""
        def visit(nd):
            if o in nd.solved or time.time() >= until:
                return
            if nd.kids:
                for child in nd.kids:
                    visit(child)
            elif o not in nd.dec or nd.dec[o].root is None:
                nd.dec[o] = self._decomp(nd.fix, o, until)
        if self.use_decomp:
            visit(self.root)

    def _decomp(self, fix, o, until) -> DecompLearner:
        base = self.f_single(o) if self.f_single else (lambda X, o=o: self.F(X)[:, o])

        def f(X, base=base, fix=fix):
            self.queries["decomp"] += len(X)
            return base(_apply(fix, X))

        L = DecompLearner(f, self.n, seed=self.seed + 1 + o, deadline=until, **self.decomp_kw)
        try:
            L.fit()
        except Budget:
            L.root = None
        return L

    # ------------------------------------------------------------------ #
    # prediction, proof export, counterexamples
    # ------------------------------------------------------------------ #
    def _leaf(self, o: int, x: np.ndarray) -> JointNode:
        node = self.root
        while node.kids and o not in node.solved:
            node = node.kids[int(x[node.var])]
        return node

    def covered(self, o: int) -> bool:
        def rec(node):
            if o in node.solved:
                return True
            if node.kids:
                return rec(node.kids[0]) and rec(node.kids[1])
            L = node.dec.get(o)
            return L is not None and L.root is not None
        return rec(self.root)

    def predict(self, X: np.ndarray, o: int) -> np.ndarray:
        def rec(node, X):
            if o in node.solved:
                return node.model.predict(X)[:, node.cols[o]].astype(np.uint8)
            if node.kids:
                out = np.zeros(len(X), np.uint8)
                sel = X[:, node.var].astype(bool)
                if (~sel).any():
                    out[~sel] = rec(node.kids[0], X[~sel])
                if sel.any():
                    out[sel] = rec(node.kids[1], X[sel])
                return out
            L = node.dec.get(o)
            if L is None or L.root is None:
                return np.zeros(len(X), np.uint8)
            return L.predict(L.root, X)
        return rec(self.root, X)

    def z3_output(self, o: int, xs):
        import z3

        def rec(node):
            if o in node.solved:
                return node.model.z3_outputs(xs)[node.cols[o]]
            if node.kids:
                return z3.If(xs[node.var], rec(node.kids[1]), rec(node.kids[0]))
            L = node.dec.get(o)
            if L is None or L.root is None:
                return z3.BoolVal(False)
            return dag_z3(L.root, xs)
        return rec(self.root)

    def repair(self, o: int, x: np.ndarray) -> str:
        """Route a counterexample for output o to its leaf and repair there. Returns what was done."""
        node = self._leaf(o, x)
        until = self.deadline
        if o in node.solved:
            # a v4 leaf is wrong for o: o is learned by decomposition on this branch instead
            node.solved.discard(o)
            if node.kids:  # o goes down the existing split for its branches
                self._push_down(node.kids, o, until)
                return "v4->split"
            if not self.use_decomp:
                return "v4-refuted"
            L = self._decomp(node.fix, o, until)
            node.dec[o] = L
            if L.root is not None:
                L.deadline = until
                try:
                    L.repair(np.asarray(x, np.uint8))
                except Budget:
                    pass
            return "v4->decomp"
        L = node.dec.get(o)
        if L is None:
            if not self.use_decomp:
                return "no-leaf"
            node.dec[o] = L = self._decomp(node.fix, o, until)
            return "decomp-new"
        L.deadline = until
        if L.root is None:
            L.cex.append(np.asarray(x, np.uint8))
            try:
                L.fit()
            except Budget:
                L.root = None
            return "decomp-refit"
        try:
            L.repair(np.asarray(x, np.uint8))
        except Budget:
            pass
        return "decomp-repair"

    def _push_down(self, kids, o, until):
        for kid in kids:
            if o in kid.solved:
                continue
            if kid.kids:
                self._push_down(kid.kids, o, until)
            elif self.use_decomp and o not in kid.dec:
                kid.dec[o] = self._decomp(kid.fix, o, until)

    def stats(self) -> dict:
        nodes = splits = v4_leaves = dec_leaves = 0
        stack = [self.root]
        while stack:
            nd = stack.pop()
            nodes += 1
            splits += nd.kids is not None
            v4_leaves += len(nd.solved)
            dec_leaves += sum(1 for L in nd.dec.values() if L.root is not None)
            if nd.kids:
                stack += nd.kids
        return {"nodes": nodes, "splits": splits, "v4_answers": v4_leaves, "decomp_leaves": dec_leaves,
                "queries": int(sum(self.queries.values())), "query_phases": dict(self.queries)}
