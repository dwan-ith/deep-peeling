"""Query-based decomposition learner (experimental; separate from frozen v4).

Learns one Boolean output f: {0,1}^n -> {0,1} from a black box with membership
queries, and returns a decomposition DAG whose nodes are

* ``const`` / ``table`` leaves (a full truth table over at most T inputs),
* ``op`` nodes: f = g1(X1) op ... op gm(Xm) on disjoint blocks, op in {OR, AND, XOR},
* ``mux`` nodes: Shannon split f = v ? f1 : f0.

Every node is learned for a *slot*: the black box with some inputs held fixed
(``fix``). A child of an op node is the black box with the other blocks held
at a base point z; a child of a mux node fixes the split input.

Equivalence queries (a proof, or random validation) return counterexamples.
A counterexample is *localised*: it is pushed down the DAG to the deepest
slot whose prediction is wrong while all of its children are right, and only
that slot is relearned. A wrong table leaf means a relevant input was missed;
one is recovered by binary search between the counterexample and the table's
background point (Blum, Hellerstein and Littlestone 1995), in O(log n) queries.

Identical sub-functions are shared: a slot's signature is its support plus
its values on a fixed set of probe points.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Callable, Dict, List, Optional

import numpy as np


class Budget(Exception):
    """Learning ran out of its time or node budget."""


class Node:
    __slots__ = ("kind", "S", "bits", "w", "op", "z0", "var", "kids", "kfix", "model")

    def __init__(self, kind, **kw):
        self.kind = kind
        self.S, self.bits, self.w = kw.get("S", []), kw.get("bits"), kw.get("w")
        self.op, self.z0, self.var = kw.get("op"), kw.get("z0", 0), kw.get("var")
        self.kids: List["Node"] = kw.get("kids", [])
        self.kfix: List[Dict[int, int]] = kw.get("kfix", [])
        self.model = kw.get("model")


def _apply(fix: Dict[int, int], X: np.ndarray) -> np.ndarray:
    X = X.copy()
    if fix:
        idx = np.fromiter(fix.keys(), dtype=np.int64, count=len(fix))
        X[..., idx] = np.fromiter(fix.values(), dtype=np.uint8, count=len(fix))
    return X


class DecompLearner:
    def __init__(self, f: Callable[[np.ndarray], np.ndarray], n: int, *, T: int = 12, seed: int = 0,
                 deadline: Optional[float] = None, max_nodes: int = 5000, r_support: int = 128,
                 m_pairs: int = 12, n_probe: int = 64, v_check: int = 512, max_pairs_rows: int = 400_000,
                 share: bool = True, localise: bool = True, keep_memo: bool = False,
                 peel_leaves: float = 0.0, peel_min: int = 16, peel_rows: int = 4000):
        self._f, self.n, self.T = f, n, T
        self.rng = np.random.default_rng(seed)
        self.deadline, self.max_nodes = deadline, max_nodes
        self.r_support, self.m_pairs, self.v_check = r_support, m_pairs, v_check
        self.max_pairs_rows, self.share, self.localise = max_pairs_rows, share, localise
        # v2.1 options (off by default = v2 as frozen for the EPFL held-out run):
        # keep_memo   - on a repair, forget only the replaced slot instead of every shared sub-function;
        # peel_leaves - seconds for an arithmetic leaf: at a slot with >= peel_min inputs that has no
        #               disjoint decomposition, try frozen v4 deep peeling before a Shannon split.
        self.keep_memo, self.peel_leaves, self.peel_min, self.peel_rows = keep_memo, peel_leaves, peel_min, peel_rows
        self.peel_tries = Counter()
        self.P = self.rng.integers(0, 2, (n_probe, n), dtype=np.uint8)
        self.cex: List[np.ndarray] = []
        self.memo: Dict[tuple, Node] = {}
        self.queries: Counter = Counter()
        self.nodes_built = 0
        self.root: Optional[Node] = None
        self.known: set = set()

    # ------------------------------------------------------------------ #
    # black box
    # ------------------------------------------------------------------ #
    def f(self, X: np.ndarray, phase: str) -> np.ndarray:
        self.queries[phase] += len(X)
        return self._f(X)

    def _time(self):
        if self.deadline is not None and time.time() > self.deadline:
            raise Budget()

    def rows(self, m: int, fix: Dict[int, int], with_cex: bool = True, all_cex: bool = False) -> np.ndarray:
        X = self.rng.integers(0, 2, (m, self.n), dtype=np.uint8)
        if with_cex and self.cex:
            if all_cex:  # every counterexample (most recent 1024) in addition to the random rows
                X = np.concatenate([X, np.array(self.cex[-1024:], dtype=np.uint8)])
            else:
                k = min(len(self.cex), m // 4)
                if k:
                    X[:k] = np.array(self.cex[-k:], dtype=np.uint8)
        return _apply(fix, X)

    # ------------------------------------------------------------------ #
    # support, by flips at random points (and at counterexamples)
    # ------------------------------------------------------------------ #
    def support(self, fix, cand) -> List[int]:
        cand = [i for i in cand if i not in fix]
        if not cand:
            return []
        X = self.rows(self.r_support, fix, all_cex=True)
        y = self.f(X, "support")
        out = []
        step = max(1, 50_000 // len(X))
        for s in range(0, len(cand), step):
            ch = np.array(cand[s:s + step])
            Z = np.repeat(X[None], len(ch), 0)
            Z[np.arange(len(ch)), :, ch] ^= 1
            diff = (self.f(Z.reshape(-1, self.n), "support").reshape(len(ch), -1) != y).any(1)
            out += [int(i) for i in ch[diff]]
            self._time()
        return out

    # ------------------------------------------------------------------ #
    # learning a slot
    # ------------------------------------------------------------------ #
    def learn(self, fix, cand, forced=()) -> Node:
        self.nodes_built += 1
        if self.nodes_built > self.max_nodes:
            raise Budget()
        self._time()
        S = sorted(set(self.support(fix, cand)) | {i for i in forced if i not in fix})
        key = None
        if self.share:
            key = (tuple(S), self.f(_apply(fix, self.P), "probe").tobytes())
            if key in self.memo:
                self.queries["shared"] += 1
                return self.memo[key]
        node = self._learn(fix, S)
        if key is not None:
            self.memo[key] = node
        return node

    def _learn(self, fix, S) -> Node:
        if not S:
            return Node("const", z0=int(self.f(self.rows(1, fix, False), "table")[0]))
        if len(S) <= self.T:
            return self._table(fix, S)
        res = self.decompose(fix, S)
        if res[0] is not None:
            op, z, blocks = res[0]
            z0 = int(self.f(z[None], "check")[0])
            kfix = [{**fix, **{i: int(z[i]) for i in S if i not in B}} for B in blocks]
            kids = [self.learn(kf, B) for kf, B in zip(kfix, blocks)]
            return Node("op", S=S, op=op, z0=z0, kids=kids, kfix=kfix)
        if self.peel_leaves > 0 and len(S) >= self.peel_min:
            node = self._peel(fix, S)
            if node is not None:
                return node
        v = res[1]
        rest = [i for i in S if i != v]
        kfix = [{**fix, v: 0}, {**fix, v: 1}]
        kids = [self.learn(kfix[0], rest), self.learn(kfix[1], rest)]
        return Node("mux", S=S, var=v, kids=kids, kfix=kfix)

    def _table(self, fix, S) -> Node:
        k = len(S)
        w = self.rows(1, fix, False)[0]
        X = np.repeat(w[None], 1 << k, 0)
        idx = np.arange(1 << k)
        for t, i in enumerate(S):
            X[:, i] = (idx >> t) & 1
        return Node("table", S=list(S), bits=self.f(X, "table"), w=w)

    def _peel(self, fix, S) -> Optional[Node]:
        """An arithmetic leaf: frozen v4 deep peeling on the slot, restricted to its support."""
        from .deep import DeepPeeler

        left = None if self.deadline is None else self.deadline - time.time()
        budget = self.peel_leaves if left is None else min(self.peel_leaves, left - 1.0)
        if budget < 1.0:
            return None
        w = self.rows(1, fix, False)[0]
        Sa = np.array(S)

        def lift(R):
            X = np.repeat(w[None], len(R), 0)
            X[:, Sa] = R
            return X

        oracle = lambda R: self.f(lift(np.asarray(R, np.uint8)), "peel")[:, None]
        R = self.rng.integers(0, 2, (self.peel_rows, len(S)), dtype=np.uint8)
        self.peel_tries["tried"] += 1
        try:
            model = DeepPeeler(seed=int(self.rng.integers(1 << 30)), time_limit=budget).fit(R, oracle(R), oracle=oracle)
        except Exception:
            return None
        if model.outputs[0] is None:
            return None
        V = self.rng.integers(0, 2, (1024, len(S)), dtype=np.uint8)
        if self.cex:
            V = np.concatenate([V, _apply(fix, np.array(self.cex[-1024:], np.uint8))[:, Sa]])
        if not (model.predict(V)[:, 0] == oracle(V)[:, 0]).all():
            self.peel_tries["rejected"] += 1
            return None
        self.peel_tries["accepted"] += 1
        return Node("peel", S=list(S), w=w, model=model)

    # ------------------------------------------------------------------ #
    # disjoint decomposition by four-corner pair tests
    # ------------------------------------------------------------------ #
    def decompose(self, fix, S):
        k = len(S)
        A, B = np.triu_indices(k, 1)
        m = int(max(4, min(self.m_pairs, self.max_pairs_rows // (4 * len(A)))))
        X = self.rows(m, fix)
        Sa = np.array(S)
        ia_all, ib_all = Sa[A], Sa[B]
        F = [[], [], [], []]
        step = max(1, 50_000 // m)
        for s in range(0, len(A), step):
            ia, ib = ia_all[s:s + step], ib_all[s:s + step]
            big = np.repeat(X[None], len(ia), 0)
            r = np.arange(len(ia))
            for q, (va, vb) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                Z = big.copy()
                Z[r, :, ia] = va
                Z[r, :, ib] = vb
                F[q].append(self.f(Z.reshape(-1, self.n), "pairs").reshape(len(ia), m))
            self._time()
        f00, f01, f10, f11 = (np.concatenate(x).astype(np.uint8) for x in F)
        d = f00 ^ f01 ^ f10 ^ f11
        ones = f00.astype(np.int16) + f01 + f10 + f11
        xorp = (f00 ^ f01) & (f00 ^ f10) & (1 - (f00 ^ f11))
        andp, orp = d & (ones == 1), d & (ones == 3)
        conflict = {"OR": (andp | xorp).any(1), "AND": (orp | xorp).any(1), "XOR": d.any(1)}

        # split hint from the same data: how many inputs stay sensitive when v is fixed to 0 / 1
        D0 = np.zeros((k, k), bool)
        D1 = np.zeros((k, k), bool)
        D0[A, B] = (f00 ^ f01).any(1)  # b sensitive with a = 0
        D1[A, B] = (f10 ^ f11).any(1)  # b sensitive with a = 1
        D0[B, A] = (f00 ^ f10).any(1)  # a sensitive with b = 0
        D1[B, A] = (f01 ^ f11).any(1)  # a sensitive with b = 1
        s0, s1 = D0.sum(1), D1.sum(1)
        score = np.maximum(s0, s1) * (k + 1) + (s0 + s1)
        hint = S[int(np.argmin(score))]

        for op in sorted(conflict, key=lambda o: int(conflict[o].sum())):
            comps = self._components(k, A, B, conflict[op])
            if len(comps) < 2:
                continue
            blocks = [[S[t] for t in c] for c in comps]
            trials = [blocks] + [[b, sorted(i for c in blocks if c is not b for i in c)]
                                 for b in sorted(blocks, key=len)[:6]]
            for bl in trials:
                zs = self._bases(op, fix)
                if zs and all(self._check(op, z, bl, fix, S) for z in zs):
                    return (op, zs[0], bl), hint
        return None, hint

    @staticmethod
    def _components(k, A, B, conf):
        parent = list(range(k))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a, b in zip(A[conf], B[conf]):
            parent[find(a)] = find(b)
        groups: Dict[int, List[int]] = {}
        for a in range(k):
            groups.setdefault(find(a), []).append(a)
        return list(groups.values())

    def _bases(self, op, fix):
        """Base points for the block functions: one random, plus up to two counterexamples.
        A true decomposition holds for every base point; a spurious one usually fails at
        a base point taken from a counterexample."""
        want = {"OR": 0, "AND": 1, "XOR": None}[op]
        X = self.rows(128, fix, False)
        if self.cex:
            X = np.concatenate([_apply(fix, np.array(self.cex[-64:], dtype=np.uint8))[::-1], X])
        y = self.f(X, "check")
        ok = np.nonzero(y == want)[0] if want is not None else np.arange(len(y))
        if not len(ok):
            return []
        n_cex = min(len(self.cex), 64)
        picks = [int(ok[-1])] + [int(i) for i in ok[ok < n_cex][:2]]
        return [X[i].copy() for i in dict.fromkeys(picks)]

    def _check(self, op, z, blocks, fix, S):
        # staged: a cheap screen on 32 rows, then the full check
        return self._check_rows(op, z, blocks, fix, S, 32) and self._check_rows(op, z, blocks, fix, S, self.v_check)

    def _check_rows(self, op, z, blocks, fix, S, m):
        X = self.rows(m, fix, all_cex=True)  # every counterexample so far is part of the check
        y = self.f(X, "check")
        z0 = int(self.f(z[None], "check")[0])
        acc = None
        for Bk in blocks:
            others = np.array([i for i in S if i not in Bk])
            Z = X.copy()
            Z[:, others] = z[others]
            g = self.f(Z, "check")
            if op == "XOR":
                g = g ^ z0
            acc = g if acc is None else (acc | g if op == "OR" else acc & g if op == "AND" else acc ^ g)
        if op == "XOR":
            acc = acc ^ z0
        return bool((acc == y).all())

    # ------------------------------------------------------------------ #
    # prediction
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict(node: Node, X: np.ndarray) -> np.ndarray:
        k = node.kind
        if k == "const":
            return np.full(len(X), node.z0, np.uint8)
        if k == "table":
            idx = np.zeros(len(X), np.int64)
            for t, i in enumerate(node.S):
                idx |= X[:, i].astype(np.int64) << t
            return node.bits[idx]
        if k == "peel":
            return node.model.predict(X[:, node.S])[:, 0].astype(np.uint8)
        if k == "mux":
            out = np.empty(len(X), np.uint8)
            sel = X[:, node.var].astype(bool)
            if (~sel).any():
                out[~sel] = DecompLearner.predict(node.kids[0], X[~sel])
            if sel.any():
                out[sel] = DecompLearner.predict(node.kids[1], X[sel])
            return out
        gs = [DecompLearner.predict(c, X) for c in node.kids]
        if node.op == "OR":
            return np.bitwise_or.reduce(gs)
        if node.op == "AND":
            return np.bitwise_and.reduce(gs)
        acc = np.full(len(X), node.z0, np.uint8)
        for g in gs:
            acc ^= g ^ node.z0
        return acc

    # ------------------------------------------------------------------ #
    # counterexample handling
    # ------------------------------------------------------------------ #
    def fit(self) -> Node:
        self.root = self.learn({}, list(range(self.n)))
        return self.root

    def repair(self, x: np.ndarray) -> None:
        """x: a full input row on which the DAG is wrong."""
        self.cex.append(np.asarray(x, np.uint8))
        if not self.localise:
            self.memo.clear()
            self.root = self.learn({}, list(range(self.n)))
            return
        holder = Node("mux", kids=[self.root], kfix=[{}])
        path = [(holder, 0)]  # slots from the root down to the culprit
        while True:
            parent, slot = path[-1]
            node = parent.kids[slot]
            if node.kind in ("const", "table", "peel"):
                break
            if node.kind == "mux":
                path.append((node, int(x[node.var])))
                continue
            bad = None
            for i, (c, kf) in enumerate(zip(node.kids, node.kfix)):
                xi = _apply(kf, x[None])
                if self.predict(c, xi)[0] != self.f(xi, "localise")[0]:
                    bad = i
                    break
            if bad is None:
                break  # the decomposition itself is wrong at x
            path.append((node, bad))
        parent, slot = path[-1]
        node, fix = parent.kids[slot], parent.kfix[slot]
        forced = list(node.S)
        if node.kind in ("const", "table", "peel"):
            v = self._missing(node, fix, x)
            if v is not None:
                # blame the highest slot on the path that left v out of its support:
                # every slot below it lacks v as a candidate too
                self.known.add(v)
                for t, (p, sl) in enumerate(path):
                    nd = p.kids[sl]
                    if v not in nd.S and v not in p.kfix[sl]:
                        parent, slot = p, sl
                        node, fix = nd, p.kfix[sl]
                        forced = list(nd.S) + [v]
                        break
        if self.keep_memo:
            self._drop(node)
        else:
            self.memo.clear()  # sub-functions learned before this counterexample may share its error
        cand = sorted(set(forced) | set(self._cand_of(parent, slot)))
        parent.kids[slot] = self.learn(fix, cand, forced=forced)
        self.root = holder.kids[0]

    def _cand_of(self, parent: Node, slot: int) -> List[int]:
        # inputs the slot may depend on: its parent's support minus what the slot fixes
        if not parent.S:
            return list(range(self.n))
        return [i for i in parent.S if i not in parent.kfix[slot]]

    def _drop(self, node: Node) -> None:
        for k in [k for k, v in self.memo.items() if v is node]:
            del self.memo[k]

    def _missing(self, node: Node, fix, x) -> Optional[int]:
        """Binary search for an input outside node.S on which the slot depends."""
        xa = _apply(fix, x[None])[0]
        a = self.f(xa[None], "localise")[0]
        for attempt in range(8):
            w = node.w if (attempt == 0 and node.w is not None) else self.rows(1, fix, False)[0]
            yb = w.copy()
            yb[node.S] = xa[node.S]
            yb = _apply(fix, yb[None])[0]
            if self.f(yb[None], "localise")[0] == a:
                continue
            diff = [i for i in range(self.n) if xa[i] != yb[i]]
            lo, hi = xa.copy(), yb.copy()  # f(lo) = a != f(hi)
            while len(diff) > 1:
                half = diff[: len(diff) // 2]
                mid = lo.copy()
                mid[half] = hi[half]
                if self.f(mid[None], "localise")[0] == a:
                    lo, diff = mid, diff[len(diff) // 2:]
                else:
                    hi, diff = mid, half
            return diff[0]
        return None


# ---------------------------------------------------------------------- #
# compiling and statistics
# ---------------------------------------------------------------------- #
def to_z3(root: Node, xs):
    import z3

    memo: Dict[int, object] = {}

    def go(node: Node):
        if id(node) in memo:
            return memo[id(node)]
        k = node.kind
        if k == "const":
            e = z3.BoolVal(bool(node.z0))
        elif k == "table":
            e = _table_z3(node, xs)
        elif k == "peel":
            e = node.model.z3_outputs([xs[i] for i in node.S])[0]
        elif k == "mux":
            e = z3.If(xs[node.var], go(node.kids[1]), go(node.kids[0]))
        else:
            es = [go(c) for c in node.kids]
            if node.op == "OR":
                e = z3.Or(*es)
            elif node.op == "AND":
                e = z3.And(*es)
            else:
                e = z3.BoolVal(bool(node.z0))
                for g in es:
                    e = z3.Xor(e, g if not node.z0 else z3.Not(g))
        memo[id(node)] = e
        return e

    return go(root)


def _table_z3(node: Node, xs):
    import z3

    S, bits = node.S, node.bits
    memo = {}

    def bdd(lo, hi, t):
        seg = bits[lo:hi]
        if seg.all():
            return z3.BoolVal(True)
        if not seg.any():
            return z3.BoolVal(False)
        key = (seg.tobytes(), t)
        if key not in memo:
            mid = (lo + hi) // 2
            memo[key] = z3.If(xs[S[t - 1]], bdd(mid, hi, t - 1), bdd(lo, mid, t - 1))
        return memo[key]

    return bdd(0, len(bits), len(S))


def dag_stats(root: Node) -> dict:
    seen, st = set(), Counter()
    depth = 0
    stack = [(root, 0)]
    while stack:
        node, d = stack.pop()
        depth = max(depth, d)
        if id(node) in seen:
            continue
        seen.add(id(node))
        st[node.kind] += 1
        if node.kind == "table":
            st["max_leaf"] = max(st["max_leaf"], len(node.S))
        if node.kind == "peel":
            st["max_peel"] = max(st["max_peel"], len(node.S))
        stack += [(c, d + 1) for c in node.kids]
    return {"nodes": len(seen), "tables": st["table"], "consts": st["const"], "mux": st["mux"], "ops": st["op"],
            "max_leaf": st["max_leaf"], "depth": depth, "peel": st["peel"], "max_peel": st["max_peel"]}
