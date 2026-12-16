"""Ceiling of control/datapath separation (reference-assisted; NOT a learning result).

Question: if a learner knew the right control inputs of an output, how many of
the outputs that frozen v4 cannot learn would become learnable?

For every non-trivial output that v4 left unproven (protocol v2.1, seed 0), on
ISCAS-85 and ITC'99:

1. **Oracle control choice, from the netlist** (a real learner does not have
   it). Greedily pick up to K inputs whose fixing, in all 2^k combinations,
   most shrinks the output's cone by ternary constant propagation.
2. **Learn each branch** with frozen v4 (DeepPeeler, 8,000 random rows with
   the controls fixed, membership queries through the black box), then prove
   it with Z3 against the cone with the controls substituted.
3. The output counts as proven if every branch is proven.

The same pipeline with k = 0 (one branch, the output on its own) is the
baseline, so the gain is not an artefact of learning outputs one at a time.
Each output gets the same total budget in both arms.

Branch supports are recorded: a branch whose support is at most 12 inputs is
essentially covered in full by 8,000 random rows, so proving it is table
lookup, not generalisation. Both counts are reported.

    python experiments/decomposition/control_ceiling.py               # runs what is missing, then reports
    python experiments/decomposition/control_ceiling.py --report-only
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
OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "control_ceiling.jsonl")
K_MAX, BUDGET_S, BRANCH_S, N, PER_CIRCUIT, FULL = 5, 60.0, 20.0, 8000, 8, 12
BENCHES = {
    "iscas85": ["c432", "c499", "c880", "c1355", "c1908", "c2670", "c3540", "c5315", "c6288", "c7552"],
    "itc99": ["b03_C", "b04_C", "b05_C", "b07_C", "b08_C", "b09_C", "b10_C", "b11_C", "b12_C", "b13_C",
              "b14_C", "b15_C", "b20_C", "b22_C"],
}
_CACHE = {}


def circuit(bench, name):
    if (bench, name) not in _CACHE:
        from neural_circuits.hybrid.iscas import read_bench
        _CACHE[bench, name] = read_bench(os.path.join(ROOT, "data", "external", bench, name + ".bench"))
    return _CACHE[bench, name]


# --------------------------------------------------------------------------- #
# cones and ternary constant propagation (vectorised over many assignments)
# --------------------------------------------------------------------------- #
class Cone:
    def __init__(self, c, j):
        self.n = c.n_inputs
        defs = {lhs >> 1: (a, b) for lhs, a, b in c.ands}
        self.out = c.outputs[j]
        seen, stack = set(), [self.out >> 1]
        while stack:
            v = stack.pop()
            if v in seen or v == 0:
                continue
            seen.add(v)
            if v in defs:
                stack += [defs[v][0] >> 1, defs[v][1] >> 1]
        self.inputs = sorted(v - 1 for v in seen if 1 <= v <= self.n)
        self.gates = [(v, *defs[v]) for v in sorted(seen) if v in defs]  # AIGER order is topological
        self.pos = {0: 0}
        for t, i in enumerate(self.inputs):
            self.pos[i + 1] = 1 + t
        for t, (v, _, _) in enumerate(self.gates):
            self.pos[v] = 1 + len(self.inputs) + t

    def shrink(self, fixed_list):
        """For each assignment {input: value}: (live AND gates, live inputs) after propagation."""
        B = len(fixed_list)
        V = np.full((1 + len(self.inputs) + len(self.gates), B), 2, dtype=np.int8)  # 0, 1, 2 = unknown
        V[0] = 0
        for b, fx in enumerate(fixed_list):
            for i, val in fx.items():
                if i + 1 in self.pos:
                    V[self.pos[i + 1], b] = val
        NEG = np.array([1, 0, 2], dtype=np.int8)
        AND = np.array([0, 0, 0, 0, 1, 2, 0, 2, 2], dtype=np.int8)
        lit = lambda l: NEG[V[self.pos[l >> 1]]] if l & 1 else V[self.pos[l >> 1]]
        for v, a, b in self.gates:
            V[self.pos[v]] = AND[3 * lit(a) + lit(b)]
        live = np.zeros_like(V, dtype=bool)
        live[self.pos[self.out >> 1]] = V[self.pos[self.out >> 1]] == 2
        for v, a, b in reversed(self.gates):
            p = self.pos[v]
            for l in (a, b):
                q = self.pos[l >> 1]
                live[q] |= live[p] & (V[q] == 2)
        g0 = 1 + len(self.inputs)
        return live[g0:].sum(0), [[self.inputs[t] for t in np.nonzero(live[1:g0, b])[0]] for b in range(B)]

    def choose_controls(self, k_max=K_MAX):
        """Greedy oracle choice of control inputs: minimise the mean live cone over the branches.
        (Minimising the largest branch picks nothing: an enable leaves its "on" branch whole.)"""
        chosen, branches = [], [{}]
        base = self.shrink([{}])[0][0]
        best_mean = float(base)
        for _ in range(k_max):
            cands = [i for i in self.inputs if i not in chosen]
            if not cands:
                break
            trial = [{**br, i: v} for i in cands for v in (0, 1) for br in branches]
            sizes = self.shrink(trial)[0].reshape(len(cands), 2 * len(branches)).mean(1)
            t = int(np.argmin(sizes))
            if sizes[t] > 0.8 * best_mean:  # a control must cut the largest branch by at least a fifth
                break
            chosen.append(cands[t])
            best_mean = float(sizes[t])
            branches = [{**br, cands[t]: v} for br in branches for v in (0, 1)]
        return chosen, branches


# --------------------------------------------------------------------------- #
# learning and proving one branch
# --------------------------------------------------------------------------- #
def cone_z3(c, cone, xs):
    import z3

    ex = {0: z3.BoolVal(False)}
    for i in cone.inputs:
        ex[i + 1] = xs[i]
    L = lambda l: z3.Not(ex[l >> 1]) if l & 1 else ex[l >> 1]
    for v, a, b in cone.gates:
        ex[v] = z3.And(L(a), L(b))
    return L(cone.out)


def branch(c, cone, j, fixed, budget, seed=0):
    import z3

    from neural_circuits.hybrid.deep import DeepPeeler

    def fix(X):
        X = X.copy()
        for i, v in fixed.items():
            X[:, i] = v
        return X

    oracle = lambda Q: c.simulate(fix(Q))[:, [j]]
    X = fix(np.random.default_rng(seed).integers(0, 2, (N, c.n_inputs), dtype=np.uint8))
    t0 = time.time()
    model = DeepPeeler(seed=seed, time_limit=budget * 0.75).fit(X, c.simulate(X)[:, [j]], oracle=oracle)
    if model.outputs[0] is None:
        return "unsolved", time.time() - t0
    xs = [z3.Bool(f"x{i}") for i in range(c.n_inputs)]
    local = [z3.BoolVal(bool(fixed[i])) if i in fixed else x for i, x in enumerate(xs)]
    s = z3.Solver()
    s.set("timeout", int(max(5.0, budget - (time.time() - t0)) * 1000))
    s.add(model.z3_outputs(local)[0] != cone_z3(c, cone, local))
    r = s.check()
    return ("proven" if r == z3.unsat else "refuted" if r == z3.sat else "timeout"), time.time() - t0


def job(bench, name, j):
    c = circuit(bench, name)
    cone = Cone(c, j)
    t = time.time()
    chosen, branches = cone.choose_controls()
    choose_s = time.time() - t
    sizes, supports = cone.shrink(branches)
    row = {"bench": bench, "circuit": name, "output": j, "support": len(cone.inputs), "cone_ands": len(cone.gates),
           "controls": chosen, "branch_ands": [int(s) for s in sizes],
           "branch_support": [len(s) for s in supports], "choose_seconds": round(choose_s, 1)}
    # a branch of at most FULL inputs is learned exactly by enumerating it with
    # membership queries (at most 2^FULL); counted as "table", not generalisation
    st, sec = ("table", 0.0) if len(cone.inputs) <= FULL else branch(c, cone, j, {}, BUDGET_S)
    row["alone"] = {"status": st, "seconds": round(sec, 1)}
    if chosen:
        res, spent = [], 0.0
        for fx, sup in zip(branches, supports):
            if len(sup) <= FULL:
                res.append(("table", 0.0))
            elif spent >= BUDGET_S:
                res.append(("budget", 0.0))
            else:
                r = branch(c, cone, j, fx, min(BRANCH_S, BUDGET_S - spent))
                spent += r[1]
                res.append(r)
        row["split"] = {"status": [r[0] for r in res], "seconds": round(sum(r[1] for r in res), 1)}
    else:
        row["split"] = {"status": [st], "seconds": round(sec, 1)}
    return row


def targets():
    out = []
    rng = np.random.default_rng(0)
    for bench, names in BENCHES.items():
        rows = {r["circuit"]: r for r in map(json.loads, filter(str.strip, open(os.path.join(OUT, f"{bench}_v2_1.jsonl"))))
                if r.get("variant") == "deep" and r.get("seed") == 0 and r.get("status")}
        for name in names:
            r = rows.get(name)
            if r is None:
                continue
            todo = [j for j, (s, tr) in enumerate(zip(r["status"], r["trivial"])) if not tr and s != "proven"]
            if len(todo) > PER_CIRCUIT:
                todo = sorted(rng.choice(todo, PER_CIRCUIT, replace=False).tolist())
            out += [(bench, name, int(j)) for j in todo]
    return out


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    ok = lambda st: all(s in ("proven", "table") for s in st)
    L = ["# Ceiling of control/datapath separation (reference-assisted, not a learning result)", "",
         f"Outputs that frozen v4 left unproven (seed 0, protocol v2.1), up to {PER_CIRCUIT} per circuit. "
         f"Controls chosen from the netlist (up to {K_MAX}, greedily minimising the mean branch; each must "
         f"cut it by a fifth). Branches of at most {FULL} inputs count as solved by enumeration with membership "
         f"queries (*table*). Larger branches are learned by frozen v4 ({BRANCH_S:.0f} s each) and proved by Z3; "
         f"{BUDGET_S:.0f} s of learning per output in both arms. *Beyond table*: at least one branch of more than "
         f"{FULL} inputs was learned and proved.", "",
         "| circuit | outputs | with controls | alone: proven | alone: beyond table | split: proven | "
         "split: beyond table |", "|---|---:|---:|---:|---:|---:|---:|"]
    tot = np.zeros(6, dtype=int)
    for key in dict.fromkeys((r["bench"], r["circuit"]) for r in rows):
        g = [r for r in rows if (r["bench"], r["circuit"]) == key and "error" not in r]
        a = [r for r in g if r["alone"]["status"] in ("proven", "table")]
        a_b = [r for r in a if r["alone"]["status"] == "proven"]
        s = [r for r in g if ok(r["split"]["status"])]
        s_b = [r for r in s if "proven" in r["split"]["status"]]
        v = [len(g), sum(bool(r["controls"]) for r in g), len(a), len(a_b), len(s), len(s_b)]
        tot += v
        L.append(f"| {key[1]} | " + " | ".join(map(str, v)) + " |")
    L.append("| **total** | " + " | ".join(f"**{x}**" for x in tot) + " |")
    with open(os.path.join(OUT, "CONTROL_CEILING.md"), "w", encoding="utf-8") as fh:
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
            for f in as_completed(futs):
                b, n, j = futs[f]
                try:
                    row = f.result()
                except Exception as e:
                    row = {"bench": b, "circuit": n, "output": j, "error": f"{type(e).__name__}: {e}"}
                print(json.dumps(row), flush=True)
                with open(JSONL, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
    report()
