"""
Control splitting (v5 candidate): Shannon decomposition on control inputs,
with deep peeling inside every branch.

Why: v4 cannot learn an output that *switches* between different operations,
one of them arithmetic (an ALU result bit: add / AND / OR / XOR chosen by op
bits; ISCAS c880, c3540).  Its carries are found only after a sum bit is
fitted as a parity, but the sum bit is a parity only in the "add" branch, and
v4's cofactoring accepts a branch only when each output there *equals* one
pool signal.  On a synthetic 8-bit ALU, v4 gets 4/9 outputs in 300 s; split
on the two op bits and run v4 per branch, it gets 9/9 in 6 s.

How:

1. Fit v4 on the current branch.  Outputs it solves are taken from it.
2. For the outputs still unsolved, pick a split input with membership
   queries: on random base inputs inside the branch, flip each input and see
   which inputs each unsolved output is sensitive to.  A control input is one
   whose value changes that *set*: fixing a select to 0 removes the whole
   cone it gates.  The rule scores each candidate by the sensitive-input
   counts of its two cofactors ("sum": both branches; "min": the smaller
   one, which favours AND-OR selects).
3. Recurse on both values of the split input, with fresh random examples
   inside each branch (labelled by the black box: these are membership
   queries and are counted as such).

The model is an if-then-else tree over the split inputs with a deep-peeling
model in every node; Z3 export gives a proof like any DeepModel.  No claim of
optimality or a learning guarantee is made for the split rule: it is a
heuristic, evaluated by experiment.

Status (9 December 2026): synthetic op-coded ALU 9/9 exact (v4: 4/9);
ISCAS c880 unchanged at 17/26.  c880's result bits are ORs of five
independently gated terms (x49.x26 OR x50.sum OR x51.(..) ...), so Shannon
splitting needs about 2^5 branches, each still an OR of several functions;
43 branches and 700k queries in 22 minutes solved none of them.  An OR
decomposition with don't-cares (y = rest OR sel.g, with g learned only where
rest = 0) is the next thing to try.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .deep import DeepModel, DeepPeeler


@dataclass
class SplitNode:
    path: Tuple[Tuple[int, int], ...]
    todo: List[int]                       # outputs (global indices) this node had to learn
    model: Optional[DeepModel] = None     # fitted on the node's branch, over all outputs
    solved: Dict[int, int] = field(default_factory=dict)  # global output -> column in model
    var: Optional[int] = None
    children: Dict[int, "SplitNode"] = field(default_factory=dict)


class SplitModel:
    def __init__(self, n_inputs: int, m: int, root: SplitNode, log: List[Dict], seconds: float):
        self.n_inputs, self.m, self.root, self.log, self.seconds = n_inputs, m, root, log, seconds
        self.outputs: List[Optional[int]] = [0 if self._covered(root, j) else None for j in range(m)]
        self.wide: List[int] = []
        self.queries = 0
        self.support_queries = 0
        self.timed_out = False
        self.X = self.Y = None

    def _covered(self, node: SplitNode, j: int) -> bool:
        if j in node.solved:
            return True
        if node.var is None or len(node.children) < 2:
            return False
        return all(self._covered(ch, j) for ch in node.children.values())

    @property
    def solved(self) -> int:
        return sum(o is not None for o in self.outputs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.uint8)
        out = np.zeros((len(X), self.m), dtype=np.uint8)

        def rec(node: SplitNode, rows: np.ndarray, want: List[int]):
            if not len(rows) or not want:
                return
            here = [j for j in want if j in node.solved]
            if here:
                P = node.model.predict(X[rows])
                for j in here:
                    out[rows, j] = P[:, node.solved[j]]
            rest = [j for j in want if j not in node.solved]
            if rest and node.var is not None:
                for v, ch in node.children.items():
                    if ch.model is None:
                        continue
                    rec(ch, rows[X[rows, node.var] == v], rest)

        rec(self.root, np.arange(len(X)), [j for j in range(self.m) if self.outputs[j] is not None])
        return out

    def z3_outputs(self, xs: Sequence) -> List:
        import z3

        cache: Dict[int, List] = {}

        def node_exprs(node: SplitNode):
            if id(node) not in cache:
                cache[id(node)] = node.model.z3_outputs(xs) if node.model is not None else []
            return cache[id(node)]

        def rec(node: SplitNode, j: int):
            if j in node.solved:
                return node_exprs(node)[node.solved[j]]
            a, b = rec(node.children[1], j), rec(node.children[0], j)
            return z3.If(xs[node.var], a, b)

        return [rec(self.root, j) if self.outputs[j] is not None else None for j in range(self.m)]

    def depth(self) -> int:
        def rec(node):
            d = node.model.depth() if node.model is not None else 0
            return max([d] + [1 + rec(c) for c in node.children.values()])
        return rec(self.root)

    def leaves(self) -> int:
        def rec(node):
            return 1 if not node.children else sum(rec(c) for c in node.children.values())
        return rec(self.root)

    def describe(self, j: int) -> str:
        lines = []

        def rec(node, ind):
            if j in node.solved:
                lines.append(ind + node.model.describe(node.solved[j]).replace("\n", "\n" + ind))
                return
            for v in (1, 0):
                lines.append(f"{ind}if x{node.var} == {v}:")
                rec(node.children[v], ind + "  ")
        if self.outputs[j] is not None:
            rec(self.root, "")
        return "\n".join(lines)


class SplitPeeler:
    """Deep peeling with control splitting.  Same fit() interface as DeepPeeler.

    max_depth   : most split inputs on a path.
    node_limit  : seconds of deep peeling per node.
    time_limit  : seconds for the whole fit.
    node_rows   : random examples drawn inside a branch (membership queries).
    split_bases : base inputs for the flip test that picks a split.
    split_rule  : "sum" or "min" (see the module docstring).
    deep_kw     : arguments for every DeepPeeler.
    """

    def __init__(self, max_depth: int = 6, node_limit: float = 60.0, time_limit: Optional[float] = None,
                 node_rows: int = 4000, split_bases: int = 128, split_rule: str = "min", seed: int = 0,
                 verbose: bool = False, **deep_kw):
        self.max_depth, self.node_limit, self.time_limit = max_depth, node_limit, time_limit
        self.node_rows, self.split_bases, self.split_rule = node_rows, split_bases, split_rule
        self.seed, self.verbose, self.deep_kw = seed, verbose, deep_kw

    def _left(self) -> float:
        return float("inf") if self._deadline is None else self._deadline - time.time()

    def _ask(self, X: np.ndarray) -> np.ndarray:
        self._queries += len(X)
        return np.asarray(self._oracle(X), dtype=np.uint8).reshape(len(X), -1)

    def _pick(self, path, outs: List[int]) -> Optional[int]:
        n, B = self._n, self.split_bases
        X = self._rng.integers(0, 2, (B, n), dtype=np.uint8)
        for i, v in path:
            X[:, i] = v
        F = np.repeat(X, n, axis=0)
        F[np.arange(B * n), np.tile(np.arange(n), B)] ^= 1
        fixed = [i for i, _ in path]
        F.reshape(B, n, n)[:, fixed, :] = X[:, None, :]  # flipping a path input would leave the branch
        Y0, Y1 = self._ask(X)[:, outs], self._ask(F)[:, outs].reshape(B, n, len(outs))
        self._rows.append(X)
        CH = Y1 != Y0[:, None, :]                        # base x flipped input x output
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
            score = min(parts) if self.split_rule == "min" else sum(parts)
            score = (score, sum(parts))  # ties: the smaller total
            if best is None or score < best[0]:
                best = (score, i)
        return None if best is None else best[1]

    def _fit_node(self, node: SplitNode, X: np.ndarray, Y: np.ndarray) -> List[int]:
        """Fit deep peeling on the node's branch; return the outputs still unsolved."""
        path, todo = node.path, node.todo
        lim = min(self.node_limit, max(1.0, self._left()))
        orc = None
        if self._oracle is not None:
            def orc(Xq, path=path):
                Xq = np.array(Xq, dtype=np.uint8)
                for i, v in path:
                    Xq[:, i] = v
                return self._ask(Xq)
        # every node fits *all* outputs: outputs solved higher up are cheap
        # again here and seed the algebra (sum bit 0's parity proposes the
        # first carry); only the outputs still missing are taken from it
        M = DeepPeeler(seed=self.seed, time_limit=lim, **self.deep_kw).fit(X, Y, oracle=orc)
        self._timed |= bool(getattr(M, "timed_out", False))
        self._rows.append(np.asarray(M.X, dtype=np.uint8))
        node.model = M
        node.solved = {j: j for j in todo if M.outputs[j] is not None}
        rest = [j for j in todo if j not in node.solved]
        self._log.append({"path": list(path), "todo": len(todo), "solved": len(node.solved), "rest": len(rest)})
        if self.verbose:
            print(f"[split] {'  ' * len(path)}path {list(path)}: solved {len(node.solved)}/{len(todo)} "
                  f"(queries so far {self._queries})", flush=True)
        return rest

    def _grow(self, root: SplitNode, X: np.ndarray, Y: np.ndarray):
        """Breadth first: every branch at one depth is tried before any deeper
        one, so running out of time keeps a balanced, partial tree."""
        queue = [(root, X, Y)]
        while queue and self._left() > 0:
            node, Xn, Yn = queue.pop(0)
            rest = self._fit_node(node, Xn, Yn)
            if not rest or len(node.path) >= self.max_depth or self._oracle is None or self._left() <= 0:
                continue  # (without queries a branch has too few rows to learn from)
            var = self._pick(node.path, rest)
            if var is None:
                continue
            node.var = var
            for v in (0, 1):
                p2 = tuple(node.path) + ((var, v),)
                Xc = self._rng.integers(0, 2, (self.node_rows, self._n), dtype=np.uint8)
                for i, val in p2:
                    Xc[:, i] = val
                Yc = self._ask(Xc)
                child = SplitNode(p2, list(rest))
                node.children[v] = child
                queue.append((child, Xc, Yc))

    def fit(self, X: np.ndarray, Y: np.ndarray, oracle: Optional[Callable] = None, **_) -> SplitModel:
        t0 = time.time()
        X, Y = np.asarray(X, dtype=np.uint8), np.asarray(Y, dtype=np.uint8)
        if Y.ndim == 1:
            Y = Y[:, None]
        self._n, self._m = X.shape[1], Y.shape[1]
        self._deadline = None if self.time_limit is None else t0 + self.time_limit
        self._rng = np.random.default_rng(self.seed)
        self._oracle, self._queries, self._timed, self._log, self._rows = oracle, 0, False, [], []
        root = SplitNode((), list(range(self._m)))
        self._grow(root, X, Y)
        model = SplitModel(self._n, self._m, root, self._log, time.time() - t0)
        model.queries = self._queries
        model.timed_out = self._timed or self._left() <= 0
        model.X = np.unique(np.vstack(self._rows), axis=0) if self._rows else X
        model.Y = None
        return model
