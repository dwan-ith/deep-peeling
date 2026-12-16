"""Black-box decomposition learning (experimental; not part of frozen v4).

Learns one output of a black box with membership queries, plus equivalence
queries (Z3 counterexamples fed back):

1. support by flip queries at random points (plus counterexample points);
2. if the support has at most T inputs: read the whole table (2^|S| queries);
3. else look for a disjoint decomposition f = g1(X1) op ... op gm(Xm), op in
   {OR, AND, XOR}. Pair tests on the four corners (xi, xj) at random points
   rule out pairs that cannot sit in different blocks (an OR across blocks only
   ever shows the "one 0" pattern, an AND the "one 1" pattern, XOR never a
   second difference). Blocks = connected components; each block's function
   is the black box with the other blocks held at a base point. Checked on
   random points before use;
4. else Shannon-split on the input that most shrinks the cofactors;
5. recurse. The tree is compiled to Z3 and proved equal to the output's cone.
   A counterexample is added to every support test and learning reruns.

The netlist is used only for the final proof (as in every other experiment)
and to evaluate the black box quickly.

    python experiments/decomposition/decomp_learn.py --workers=2      # the 170 ceiling targets
    python experiments/decomposition/decomp_learn.py --report-only
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments.decomposition.control_ceiling import Cone, circuit, cone_z3, targets  # noqa: E402

OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "decomp_learn.jsonl")
T, R_SUP, M_PAIR, V_CHECK, LEARN_S, PROOF_S, MAX_NODES, ROUNDS = 12, 256, 48, 1024, 120.0, 120.0, 3000, 40


class Budget(Exception):
    pass


class BlackBox:
    """Evaluates one output on many rows at once (bit-packed over rows)."""

    def __init__(self, c, j):
        self.cone, self.n, self.queries = Cone(c, j), c.n_inputs, 0

    def __call__(self, X):
        m = X.shape[0]
        self.queries += m
        P = np.packbits(X[:, self.cone.inputs].astype(bool).T, axis=1)
        val = {0: np.zeros(P.shape[1], np.uint8)}
        for t, i in enumerate(self.cone.inputs):
            val[i + 1] = P[t]
        L = lambda l: ~val[l >> 1] if l & 1 else val[l >> 1]
        for v, a, b in self.cone.gates:
            val[v] = L(a) & L(b)
        return np.unpackbits(L(self.cone.out))[:m]


class Learner:
    def __init__(self, f, n, seed=0, deadline=None):
        self.f, self.n, self.rng = f, n, np.random.default_rng(seed)
        self.cex, self.nodes, self.deadline = [], 0, deadline
        self.max_leaf = 0

    def _tick_time(self):
        if self.deadline and time.time() > self.deadline:
            raise Budget()

    def _tick(self):
        self.nodes += 1
        if self.nodes > MAX_NODES or (self.deadline and time.time() > self.deadline):
            raise Budget()

    def rows(self, m, fix):
        X = self.rng.integers(0, 2, (m, self.n), dtype=np.uint8)
        if self.cex:
            k = min(len(self.cex), m // 4)
            if k:
                X[:k] = np.array(self.cex[-k:], dtype=np.uint8)
        for i, v in fix.items():
            X[:, i] = v
        return X

    def support(self, fix, cand):
        X = self.rows(R_SUP, fix)
        y = self.f(X)
        out, cand = [], list(cand)
        step = max(1, 50_000 // len(X))
        for s in range(0, len(cand), step):
            ch = np.array(cand[s:s + step])
            Z = np.repeat(X[None], len(ch), 0)
            Z[np.arange(len(ch)), :, ch] ^= 1
            diff = (self.f(Z.reshape(-1, self.n)).reshape(len(ch), -1) != y).any(1)
            out += [int(i) for i in ch[diff]]
            self._tick_time()
        return out

    # ------------------------------------------------------------------ #
    def learn(self, fix, cand):
        self._tick()
        S = self.support(fix, cand)
        if not S:
            return ("const", int(self.f(self.rows(1, fix))[0]))
        if len(S) <= T:
            self.max_leaf = max(self.max_leaf, len(S))
            k = len(S)
            X = self.rows(1 << k, fix)
            idx = np.arange(1 << k)
            for t, i in enumerate(S):
                X[:, i] = (idx >> t) & 1
            return ("table", S, self.f(X))
        dec = self.decompose(fix, S)
        if dec is not None:
            op, z, blocks = dec
            kids = [self.learn({**fix, **{i: z[i] for i in S if i not in B}}, B) for B in blocks]
            return ("op", op, kids, int(self.f(z[None])[0]))
        v, s0, s1 = self.split(fix, S)
        return ("mux", v, self.learn({**fix, v: 0}, s0), self.learn({**fix, v: 1}, s1))

    def decompose(self, fix, S):
        k = len(S)
        pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
        m = max(8, min(M_PAIR, 400_000 // (4 * len(pairs))))
        X = self.rows(m, fix)
        ia_all = np.array([S[a] for a, _ in pairs])
        ib_all = np.array([S[b] for _, b in pairs])
        F = [[], [], [], []]
        step = max(1, 50_000 // m)  # bounded memory: at most ~50k rows per evaluation
        for s in range(0, len(pairs), step):
            ia, ib = ia_all[s:s + step], ib_all[s:s + step]
            big = np.repeat(X[None], len(ia), 0)  # pairs x m x n
            for q, (va, vb) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                Z = big.copy()
                Z[np.arange(len(ia)), :, ia] = va
                Z[np.arange(len(ia)), :, ib] = vb
                F[q].append(self.f(Z.reshape(-1, self.n)).reshape(len(ia), m))
            self._tick_time()
        f00, f01, f10, f11 = (np.concatenate(x) for x in F)
        d = f00 ^ f01 ^ f10 ^ f11
        ones = f00.astype(int) + f01 + f10 + f11
        xorp = (f00 ^ f01) & (f00 ^ f10) & (1 - (f00 ^ f11))
        andp, orp = d & (ones == 1), d & (ones == 3)
        conflict = {"OR": (andp | xorp).any(1), "AND": (orp | xorp).any(1), "XOR": d.any(1)}
        order = sorted(conflict, key=lambda o: conflict[o].sum())
        for op in order:
            comps = self._components(k, pairs, conflict[op])
            if len(comps) < 2:
                continue
            blocks = [[S[t] for t in c] for c in comps]
            trials = [blocks] + [[b, [i for c in blocks if c is not b for i in c]]
                                 for b in sorted(blocks, key=len)[:6]]
            for bl in trials:
                z = self._base(op, fix)
                if z is not None and self._check(op, z, bl, fix, S):
                    return op, z, bl
        return None

    @staticmethod
    def _components(k, pairs, conf):
        parent = list(range(k))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for (a, b), c in zip(pairs, conf):
            if c:
                parent[find(a)] = find(b)
        groups = {}
        for a in range(k):
            groups.setdefault(find(a), []).append(a)
        return list(groups.values())

    def _base(self, op, fix):
        X = self.rows(256, fix)
        y = self.f(X)
        want = {"OR": 0, "AND": 1, "XOR": None}[op]
        hit = np.nonzero(y == want)[0] if want is not None else np.arange(len(y))
        return X[hit[0]].copy() if len(hit) else None

    def _check(self, op, z, blocks, fix, S):
        X = self.rows(V_CHECK, fix)
        y = self.f(X)
        acc = None
        z0 = int(self.f(z[None])[0])
        for B in blocks:
            Z = X.copy()
            others = [i for i in S if i not in B]
            Z[:, others] = z[others]
            g = self.f(Z)
            if op == "XOR":
                g = g ^ z0
            acc = g if acc is None else (acc | g if op == "OR" else acc & g if op == "AND" else acc ^ g)
        if op == "XOR":
            acc = acc ^ z0
        return bool((acc == y).all())

    def split(self, fix, S):
        cand = S if len(S) <= 32 else list(self.rng.choice(S, 32, replace=False))
        best = None
        for v in cand:
            rest = [i for i in S if i != v]
            s0 = self.support({**fix, v: 0}, rest)
            s1 = self.support({**fix, v: 1}, rest)
            key = (max(len(s0), len(s1)), len(s0) + len(s1))
            if best is None or key < best[0]:
                best = (key, v, s0, s1)
        return best[1], best[2], best[3]


# ---------------------------------------------------------------------- #
def to_z3(node, xs):
    import z3

    kind = node[0]
    if kind == "const":
        return z3.BoolVal(bool(node[1]))
    if kind == "table":
        S, bits = node[1], node[2]
        memo = {}

        def bdd(lo, hi, t):  # bits[lo:hi] over S[0..t-1] (S[t-1] is the most significant here)
            seg = bits[lo:hi]
            if seg.all():
                return z3.BoolVal(True)
            if not seg.any():
                return z3.BoolVal(False)
            key = seg.tobytes()
            if (key, t) in memo:
                return memo[key, t]
            mid = (lo + hi) // 2
            e = z3.If(xs[S[t - 1]], bdd(mid, hi, t - 1), bdd(lo, mid, t - 1))
            memo[key, t] = e
            return e

        # index = sum bit_t << t; the top variable splits the array in halves
        return bdd(0, len(bits), len(S))
    if kind == "mux":
        return z3.If(xs[node[1]], to_z3(node[3], xs), to_z3(node[2], xs))
    op, kids, z0 = node[1], node[2], node[3]
    es = [to_z3(k, xs) for k in kids]
    if op == "OR":
        return z3.Or(*es)
    if op == "AND":
        return z3.And(*es)
    acc = z3.BoolVal(bool(z0))
    for e in es:
        acc = z3.Xor(acc, z3.Xor(e, z3.BoolVal(bool(z0))))
    return acc


def stats(node, d=0):
    k = node[0]
    if k in ("const", "table"):
        return {"leaves": 1, "depth": d, "mux": 0, "ops": 0}
    kids = node[2] if k == "op" else [node[2], node[3]]
    ss = [stats(c, d + 1) for c in kids]
    return {"leaves": sum(s["leaves"] for s in ss), "depth": max(s["depth"] for s in ss),
            "mux": sum(s["mux"] for s in ss) + (k == "mux"), "ops": sum(s["ops"] for s in ss) + (k == "op")}


def job(bench, name, j, seed=0):
    import z3

    c = circuit(bench, name)
    f = BlackBox(c, j)
    row = {"bench": bench, "circuit": name, "output": j, "support": len(f.cone.inputs)}
    t0 = time.time()
    L = Learner(f, c.n_inputs, seed=seed, deadline=t0 + LEARN_S)
    xs = [z3.Bool(f"x{i}") for i in range(c.n_inputs)]
    ref = cone_z3(c, f.cone, xs)
    status = "unsolved"
    for rnd in range(ROUNDS):
        try:
            tree = L.learn({}, list(range(c.n_inputs)))
        except Budget:
            status = "budget"
            break
        s = z3.Solver()
        s.set("timeout", int(PROOF_S * 1000))
        s.add(to_z3(tree, xs) != ref)
        r = s.check()
        if r == z3.unsat:
            status = "proven"
            row.update(stats(tree))
            break
        if r != z3.sat:
            status = "proof-timeout"
            break
        m = s.model()
        L.cex.append([int(z3.is_true(m.eval(x, model_completion=True))) for x in xs])
        status = "refuted"
    row.update(status=status, rounds=rnd + 1, queries=f.queries, max_leaf=L.max_leaf, nodes=L.nodes,
               seconds=round(time.time() - t0, 1))
    return row


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    ceil = {(r["bench"], r["circuit"], r["output"]): r
            for r in map(json.loads, open(os.path.join(OUT, "control_ceiling.jsonl")))}
    ok = lambda st: all(s in ("proven", "table") for s in st)
    L = ["# Black-box decomposition learning (experimental, not frozen v4)", "",
         f"Same {len(rows)} targets as the control ceiling: outputs frozen v4 left unproven (seed 0, protocol "
         f"v2.1), up to 8 per circuit. Membership queries plus equivalence queries (every Z3 counterexample is fed back into learning, CEGIS); tables at most {T} inputs; disjoint OR/AND/XOR "
         f"decomposition and Shannon splits; {LEARN_S:.0f} s learning, proof by Z3 against the cone. "
         f"*Beyond table*: output support above {T}.", "",
         "| circuit | outputs | support > 12 | ceiling split: proven | decomp: proven | decomp: proven, support > 12 |"
         " median queries (proven, > 12) |", "|---|---:|---:|---:|---:|---:|---:|"]
    tot = np.zeros(5, dtype=int)
    for key in dict.fromkeys((r["bench"], r["circuit"]) for r in rows):
        g = [r for r in rows if (r["bench"], r["circuit"]) == key and "error" not in r]
        big = [r for r in g if r["support"] > T]
        cs = [r for r in g if ok(ceil[r["bench"], r["circuit"], r["output"]]["split"]["status"])]
        p = [r for r in g if r["status"] == "proven"]
        pb = [r for r in p if r["support"] > T]
        q = int(np.median([r["queries"] for r in pb])) if pb else "-"
        v = [len(g), len(big), len(cs), len(p), len(pb)]
        tot += v
        L.append(f"| {key[1]} | " + " | ".join(map(str, v)) + f" | {q} |")
    L.append("| **total** | " + " | ".join(f"**{x}**" for x in tot) + " | |")
    with open(os.path.join(OUT, "DECOMP_LEARN.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--report-only" not in sys.argv:
        done = set()
        if os.path.exists(JSONL):
            done = {(r["bench"], r["circuit"], r["output"]) for r in map(json.loads, filter(str.strip, open(JSONL)))}
        todo = [t for t in targets() if t not in done]
        only = [a for a in sys.argv[1:] if not a.startswith("--")]
        if only:
            todo = [t for t in todo if t[1] in only]
        print(f"{len(todo)} outputs to run", flush=True)
        workers = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--workers=")), 2))
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(job, *t): t for t in todo}
            for fu in as_completed(futs):
                b, n, j = futs[fu]
                try:
                    row = fu.result()
                except Exception as e:
                    row = {"bench": b, "circuit": n, "output": j, "error": f"{type(e).__name__}: {e}"}
                print(json.dumps(row), flush=True)
                with open(JSONL, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
    report()
