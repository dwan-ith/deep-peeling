"""Oracle-guided synthesis baseline (cvc5 SyGuS + CEGIS), the classical alternative.

For each output bit separately, the loop of Jha, Gulwani, Seshia and Tiwari
(ICSE 2010):

1. ask cvc5 for a Boolean formula (grammar: inputs, constants, NOT, AND, OR,
   XOR) consistent with the examples so far;
2. check it against the reference with Z3 (an equivalence query);
3. if Z3 finds a difference, label the counterexample with the black box,
   add it to the examples and repeat.

cvc5 1.5 is used with its default SyGuS settings (its example-driven
unification does not return the smallest formula; checked through both the
Python API and the SyGuS-IF text format). This baseline gets stronger oracle access than deep peeling (equivalence
queries at every step, and each output on its own). It starts from 8 random
examples. A 10-minute budget per circuit, shared by all outputs in order
(deep peeling proves every circuit here in less). Once a width fails, larger
widths of the same family are recorded as not run.

    python experiments/baselines/sygus_baseline.py               # runs what is missing, then reports
    python experiments/baselines/sygus_baseline.py --report-only
"""

from __future__ import annotations

import functools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "sygus_baseline.jsonl")
JOBS = [("add", 2), ("add", 4), ("add", 8), ("add", 16), ("add", 32), ("sub", 4), ("sub", 8), ("mul", 2),
        ("mul", 4), ("mul", 6), ("max", 4), ("max", 8)]
LIMIT_S, START = 600, 8


def _cvc5():
    import cvc5

    tm = cvc5.TermManager() if hasattr(cvc5, "TermManager") else None
    s = cvc5.Solver(tm) if tm is not None else cvc5.Solver()
    return cvc5, (tm if tm is not None else s), s


def synthesize(n: int, X: np.ndarray, y: np.ndarray, budget_s: float):
    """One SyGuS call: a formula over x0..x{n-1} matching rows X -> y, or None."""
    cvc5, tm, s = _cvc5()
    K = cvc5.Kind
    s.setOption("sygus", "true")
    s.setOption("tlimit", str(max(1000, int(budget_s * 1000))))
    s.setLogic("ALL")
    B = tm.getBooleanSort()
    xs = [tm.mkVar(B, f"x{i}") for i in range(n)]
    start = tm.mkVar(B, "Start")
    g = (tm if hasattr(tm, "mkGrammar") else s).mkGrammar(xs, [start])
    g.addRules(start, xs + [tm.mkBoolean(False), tm.mkBoolean(True), tm.mkTerm(K.NOT, start),
                            tm.mkTerm(K.AND, start, start), tm.mkTerm(K.OR, start, start),
                            tm.mkTerm(K.XOR, start, start)])
    f = s.synthFun("f", xs, B, g)
    for row, v in zip(X, y):
        app = tm.mkTerm(K.APPLY_UF, f, *[tm.mkBoolean(bool(b)) for b in row])
        s.addSygusConstraint(tm.mkTerm(K.EQUAL, app, tm.mkBoolean(bool(v))))
    r = s.checkSynth()
    if not r.hasSolution():
        return None
    sol = s.getSynthSolution(f)
    body = sol[1] if sol.getKind() == K.LAMBDA else sol
    names = {f"x{i}": i for i in range(n)}
    return _tree(body, K, names)


def _child(conn, n, X, y, budget_s):
    try:
        conn.send(("ok", synthesize(n, X, y, budget_s)))
    except Exception as e:  # report, do not hang the parent
        conn.send(("err", f"{type(e).__name__}: {e}"))


def synthesize_hard(n: int, X: np.ndarray, y: np.ndarray, budget_s: float):
    """synthesize() in a child process that is killed at the budget (cvc5's own
    time limit is not enforced reliably during SyGuS)."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child, args=(b, n, X, y, budget_s), daemon=True)
    p.start()
    got = a.poll(max(1.0, budget_s))
    res = a.recv() if got else None
    if p.is_alive():
        p.kill()
    p.join(5)
    if res is None or res[0] != "ok":
        return None
    return res[1]


def exact_synth(n: int, X: np.ndarray, y: np.ndarray, budget_s: float, max_gates: int = 64):
    """SAT-based exact synthesis: the fewest 2-input gates (any of the 16
    functions) consistent with the rows X -> y, increasing the gate count
    until Z3 finds one. Returns ("circ", n, gates) or None at the budget."""
    import z3

    deadline = time.time() + budget_s
    y = np.asarray(y, dtype=np.uint8)
    if (y == y[0]).all():
        return ("c", bool(y[0]))
    for i in range(n):
        if (X[:, i] == y).all():
            return ("x", i)
        if (X[:, i] != y).all():
            return ("not", ("x", i))
    for r in range(1, max_gates + 1):
        left = deadline - time.time()
        if left <= 0:
            return None
        sol = z3.Solver()
        sol.set("timeout", max(1, int(left * 1000)))
        s1 = [z3.Int(f"a{g}") for g in range(r)]
        s2 = [z3.Int(f"b{g}") for g in range(r)]
        tt = [[z3.Bool(f"t{g}_{q}") for q in range(4)] for g in range(r)]
        for g in range(r):
            sol.add(0 <= s1[g], s1[g] < s2[g], s2[g] < n + g)
        for row, out in zip(X, y):
            vals = [z3.BoolVal(bool(b)) for b in row]
            for g in range(r):
                def pick(sel):
                    e = vals[0]
                    for i in range(1, n + g):
                        e = z3.If(sel == i, vals[i], e)
                    return e
                A, B = pick(s1[g]), pick(s2[g])
                vals.append(z3.If(A, z3.If(B, tt[g][3], tt[g][2]), z3.If(B, tt[g][1], tt[g][0])))
            sol.add(vals[-1] == bool(out))
        res = sol.check()
        if res == z3.sat:
            md = sol.model()
            gates = [(md.eval(s1[g]).as_long(), md.eval(s2[g]).as_long(),
                      tuple(bool(z3.is_true(md.eval(tt[g][q], model_completion=True))) for q in range(4)))
                     for g in range(r)]
            return ("circ", n, tuple(gates))
        if res != z3.unsat:
            return None
    return None


def _tree(t, K, names):
    k = t.getKind()
    if t.isBooleanValue():
        return ("c", bool(t.getBooleanValue()))
    if k == K.VARIABLE:
        return ("x", names[str(t)])
    op = {K.NOT: "not", K.AND: "and", K.OR: "or", K.XOR: "xor", K.EQUAL: "eq", K.ITE: "ite"}[k]
    return (op,) + tuple(_tree(c, K, names) for c in t)


def _np(e, X):
    if e[0] == "circ":
        v = [X[:, i].astype(np.uint8) for i in range(e[1])]
        for a, b, t in e[2]:
            tab = np.array(t, dtype=np.uint8)
            v.append(tab[2 * v[a] + v[b]])
        return v[-1]
    if e[0] == "c":
        return np.full(len(X), int(e[1]), dtype=np.uint8)
    if e[0] == "x":
        return X[:, e[1]].astype(np.uint8)
    a = [_np(c, X) for c in e[1:]]
    if e[0] == "not":
        return 1 - a[0]
    if e[0] == "and":
        return np.bitwise_and.reduce(a)
    if e[0] == "or":
        return np.bitwise_or.reduce(a)
    if e[0] == "xor":
        return np.bitwise_xor.reduce(a)
    if e[0] == "eq":
        return (a[0] == a[1]).astype(np.uint8)
    return np.where(a[0] == 1, a[1], a[2]).astype(np.uint8)


def _z3(e, xs):
    import z3

    if e[0] == "circ":
        v = list(xs[:e[1]])
        for a, b, t in e[2]:
            v.append(z3.If(v[a], z3.If(v[b], t[3], t[2]), z3.If(v[b], t[1], t[0])))
        return v[-1]
    if e[0] == "c":
        return z3.BoolVal(e[1])
    if e[0] == "x":
        return xs[e[1]]
    a = [_z3(c, xs) for c in e[1:]]
    return {"not": lambda: z3.Not(a[0]), "and": lambda: z3.And(a), "or": lambda: z3.Or(a),
            "xor": lambda: functools.reduce(z3.Xor, a),
            "eq": lambda: a[0] == a[1], "ite": lambda: z3.If(a[0], a[1], a[2])}[e[0]]()


def _size(e):
    if e[0] == "circ":
        return len(e[2])
    return 0 if e[0] in ("c", "x") else 1 + sum(_size(c) for c in e[1:])


def run_deep(fam: str, m: int, seed: int = 0) -> dict:
    """Deep peeling (frozen v4) on the same circuit: 8,000 random examples (the
    whole truth table when there are at most 13 inputs), membership queries,
    Z3 proof; no equivalence queries."""
    from neural_circuits.hybrid.deep import DeepPeeler
    from neural_circuits.hybrid.families import get_family

    n, k, f, checker = get_family(fam, m, max_cex=32)
    X = np.random.default_rng(seed).integers(0, 2, (8000, n), dtype=np.uint8)
    t0 = time.time()
    model = DeepPeeler(seed=seed, time_limit=LIMIT_S).fit(X, f(X), oracle=f)
    status, _ = checker.check(model)
    return {"family": fam, "m": m, "method": "deep", "n": n, "outputs": k,
            "proven": sum(v == "proven" for v in status.values()), "equivalence_queries": 0,
            "seconds": round(time.time() - t0, 1)}


def run(fam: str, m: int, seed: int = 0, method: str = "sygus") -> dict:
    if method == "deep":
        return run_deep(fam, m, seed)
    import z3

    from neural_circuits.hybrid.deep import arithmetic

    n, k, f, z3ref = arithmetic(fam, m)
    xs = [z3.Bool(f"x{i}") for i in range(n)]
    ref = z3ref(xs)
    rng = np.random.default_rng(seed)
    X0 = rng.integers(0, 2, (START, n), dtype=np.uint8)
    t0, deadline = time.time(), time.time() + LIMIT_S
    proven, queries, sizes, status = 0, 0, [], []
    for j in range(k):
        X = X0.copy()
        st = "timeout"
        mine = time.time() + (deadline - time.time()) / (k - j)  # an equal share of what is left
        while time.time() < mine:
            e = (synthesize_hard if method == "sygus" else exact_synth)(n, X, f(X)[:, j], mine - time.time())
            if e is None:
                st = "timeout"
                break
            s = z3.Solver()
            s.set("timeout", max(1000, int((mine - time.time()) * 1000)))
            s.add(_z3(e, xs) != ref[j])
            r = s.check()
            queries += 1
            if r == z3.unsat:
                st, proven = "proven", proven + 1
                sizes.append(_size(e))
                break
            if r != z3.sat:
                break
            md = s.model()
            cex = np.array([[int(z3.is_true(md.eval(x, model_completion=True))) for x in xs]], dtype=np.uint8)
            X = np.vstack([X, cex])
        status.append(st)
        if time.time() >= deadline:
            status += ["timeout"] * (k - j - 1)
            break
    return {"family": fam, "m": m, "method": method, "n": n, "outputs": k, "proven": proven, "equivalence_queries": queries,
            "seconds": round(time.time() - t0, 1), "status": status, "formula_gates": sizes}


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    deep = {}
    p = os.path.join(OUT, "scaling.jsonl")
    if os.path.exists(p):
        for r in map(json.loads, filter(str.strip, open(p))):
            if "error" not in r:
                deep[(r["family"], r["m"])] = f"{r['proven']}/{r['outputs']} in {r['fit_seconds'] + r['proof_seconds']:.0f} s"
    cell = {}
    for r in rows:
        key, meth = (r["family"], r["m"]), r.get("method", "sygus")
        if "skipped" in r:
            cell[key, meth] = "not run (smaller width failed)"
        elif "error" in r:
            cell[key, meth] = "error: " + r["error"][:50]
        else:
            cell[key, meth] = f"{r['proven']}/{r['outputs']} ({r['seconds']:.0f} s, {r['equivalence_queries']} eq. queries)"
    L = ["# Classical synthesis baselines", "",
         "Both get each output on its own, equivalence queries at every step (Z3 checks every candidate against "
         f"the reference and returns a counterexample), {START} random starting examples, and a "
         f"{LIMIT_S // 60}-minute budget per circuit split evenly over the outputs still to do.", "",
         "- **SyGuS**: cvc5 1.5, default settings, grammar NOT/AND/OR/XOR over the inputs (oracle-guided "
         "synthesis, Jha et al. 2010). cvc5's example-driven unification returns large formulas that overfit "
         "the examples, so the loop needs many counterexamples.",
         "- **Exact**: SAT-based exact synthesis with Z3: the fewest 2-input gates consistent with the examples, "
         "growing the gate count until one exists.",
         "- **Deep peeling**: frozen v4, 8,000 random examples (the whole truth table when there are at most "
         "13 inputs), membership queries, no equivalence queries. Larger widths: `SCALING.md`.", "",
         "| circuit | SyGuS (cvc5) | exact synthesis (Z3) | deep peeling |", "|---|---|---|---|"]
    for key in dict.fromkeys((r["family"], r["m"]) for r in rows):
        d = cell.get((key, "deep"), deep.get(key, "—")).replace(", 0 eq. queries", "")
        L.append(f"| {key[0]} {key[1]}-bit | {cell.get((key, 'sygus'), '—')} | {cell.get((key, 'exact'), '—')} | {d} |")
    with open(os.path.join(OUT, "SYGUS_BASELINE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--report-only" not in sys.argv:
        methods = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--method=")] or ["exact", "sygus", "deep"]
        only = [a for a in sys.argv[1:] if not a.startswith("--")]
        for method in methods:
            for fam, m in JOBS:
                rows = ([json.loads(l) for l in open(JSONL) if l.strip()] if os.path.exists(JSONL) else [])
                mine = [r for r in rows if r.get("method", "sygus") == method]
                if any((r["family"], r["m"]) == (fam, m) for r in mine) or (only and f"{fam}{m}" not in only):
                    continue
                if any(r["family"] == fam and r["m"] < m and ("skipped" in r or r.get("proven", 0) < r.get("outputs", 1))
                       for r in mine):
                    row = {"family": fam, "m": m, "method": method, "skipped": "a smaller width already failed"}
                else:
                    try:
                        row = run(fam, m, method=method)
                    except Exception as e:
                        row = {"family": fam, "m": m, "method": method, "error": f"{type(e).__name__}: {e}"}
                print(json.dumps(row), flush=True)
                with open(JSONL, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
    report()
