"""Ground truth for the decomposition learner (white-box diagnostic, not a learning result).

For an output's cone, decide *exactly* (with Z3) whether a disjoint OR / AND / XOR
decomposition exists at the root. By Lemma 1 (docs/DECOMP_THEORY.md), a true
decomposition has no conflict edge across blocks, so if the exact conflict graph
of an operator is connected, no decomposition with that operator exists. For XOR
the converse also holds (Lemma 3); for OR/AND a disconnected graph is necessary,
not sufficient, so the candidate blocks are then checked exactly as well.

Exact conflict test for a pair (i, j) and operator op: is there an input point
whose four corners over (x_i, x_j) show a pattern op cannot produce across blocks?

    python experiments/decomposition/decomp_groundtruth.py [--max-support=45] [--limit=12]
"""

from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments.decomposition.control_ceiling import Cone, circuit  # noqa: E402

OUT = os.path.join(ROOT, "results", "hybrid")


def cone_fn(c, cone):
    import z3

    def f(assign):
        ex = {0: z3.BoolVal(False)}
        for i in cone.inputs:
            ex[i + 1] = assign[i]
        L = lambda l: z3.Not(ex[l >> 1]) if l & 1 else ex[l >> 1]
        for v, a, b in cone.gates:
            ex[v] = z3.And(L(a), L(b))
        return L(cone.out)

    return f


def conflict_graphs(c, cone, timeout_ms=20000):
    import z3

    f = cone_fn(c, cone)
    S = cone.inputs
    xs = {i: z3.Bool(f"x{i}") for i in S}
    edges = {"OR": set(), "AND": set(), "XOR": set()}
    unknown = 0
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            i, j = S[a], S[b]
            F = {}
            for vi in (0, 1):
                for vj in (0, 1):
                    F[vi, vj] = f({**xs, i: z3.BoolVal(bool(vi)), j: z3.BoolVal(bool(vj))})
            f00, f01, f10, f11 = F[0, 0], F[0, 1], F[1, 0], F[1, 1]
            d = z3.Xor(z3.Xor(f00, f01), z3.Xor(f10, f11))
            ones = z3.Sum([z3.If(t, 1, 0) for t in (f00, f01, f10, f11)])
            xorp = z3.And(z3.Xor(f00, f01), z3.Xor(f00, f10), f00 == f11)
            pats = {"XOR": d, "OR": z3.Or(z3.And(d, ones == 1), xorp), "AND": z3.Or(z3.And(d, ones == 3), xorp)}
            for op, p in pats.items():
                s = z3.Solver()
                s.set("timeout", timeout_ms)
                s.add(p)
                r = s.check()
                if r == z3.sat:
                    edges[op].add((a, b))
                elif r != z3.unsat:
                    unknown += 1
                    edges[op].add((a, b))  # conservative: treat as conflict
    return edges, unknown


def components(k, E):
    parent = list(range(k))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in E:
        parent[find(a)] = find(b)
    return len({find(a) for a in range(k)})


if __name__ == "__main__":
    max_sup = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--max-support=")), 45))
    limit = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--limit=")), 12))
    rows = [json.loads(l) for l in open(os.path.join(OUT, "decomp_v2_ceiling_r_support256_m_pairs48.jsonl"))]
    picks = [r for r in rows if r["status"] != "proven" and 12 < r["support"] <= max_sup][:limit]
    picks += [r for r in rows if r["status"] == "proven" and 12 < r["support"] <= max_sup][:4]  # sanity
    out = os.path.join(OUT, "decomp_groundtruth.jsonl")
    for r in picks:
        c = circuit(r["bench"], r["circuit"])
        cone = Cone(c, r["output"])
        t = time.time()
        E, unk = conflict_graphs(c, cone)
        row = {"circuit": r["circuit"], "output": r["output"], "support": r["support"], "learner": r["status"],
               "learner_root": None, "components": {op: components(len(cone.inputs), E[op]) for op in E},
               "edges": {op: len(E[op]) for op in E}, "pairs": len(cone.inputs) * (len(cone.inputs) - 1) // 2,
               "unknown": unk, "seconds": round(time.time() - t, 1)}
        print(json.dumps(row), flush=True)
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
