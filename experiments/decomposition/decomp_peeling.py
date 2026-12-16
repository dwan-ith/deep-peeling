"""Four-way comparison: v4 alone, decomposition alone, sequential, and joint Decomp Peeling.

All four arms are the same implementation (neural_circuits/hybrid/joint.py) with
parts switched off, so they share the black box, the row sampler, the time
limit and the proof loop. Each arm gets the same wall-clock budget per group of
outputs (learning plus counterexample repairs).

Groups: up to G consecutive outputs of a circuit whose cones have at least 2
inputs (consecutive, so that the bits of one word stay together: arithmetic
needs its sibling outputs). Up to two groups per circuit, drawn with
default_rng(0).

Per output we record:
* proven: Z3 proves the learned output equal to the cone;
* proven with no Z3 counterexample: learning used membership queries and random
  validation only; Z3 served as the final certificate (the "MQ-only" result);
* Z3 counterexamples used, validation counterexamples used.
Queries are input vectors sent to the multi-output black box.

    python experiments/decomposition/decomp_peeling.py --workers=2 [--budget=300] [names...]
    python experiments/decomposition/decomp_peeling.py --report-only
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "results", "hybrid")
ARGS = sys.argv[1:]
BUDGET = float(next((a.split("=")[1] for a in ARGS if a.startswith("--budget=")), 300))
G, GROUPS = 48, 2
JSONL = os.path.join(OUT, f"decomp_peeling_{int(BUDGET)}.jsonl")
RESERVE = "--reserve-repair" in ARGS
SEED = int(next((a.split("=")[1] for a in ARGS if a.startswith("--seed=")), 0))
TAG = ("_reserve" if RESERVE else "") + (f"_s{SEED}" if SEED else "")
if TAG:
    JSONL = os.path.join(OUT, f"decomp_peeling_{BUDGET:g}{TAG}.jsonl")
ARMS = {"v4": (True, False, False), "decomp": (False, False, True),
        "sequential": (True, False, True), "joint": (True, True, True)}
CIRCUITS = [("iscas85", n) for n in ["c880", "c2670", "c3540", "c5315", "c7552"]] + \
           [("itc99", n) for n in ["b04_C", "b05_C", "b07_C", "b11_C", "b12_C", "b14_C", "b20_C", "b22_C"]] + \
           [("synthetic", n) for n in ["alu8", "gated8", "alu32", "gated32"]]


def load(bench, name):
    import experiments.decomposition.control_ceiling as cc
    if (bench, name) in cc._CACHE:
        return cc._CACHE[bench, name]
    if bench == "synthetic":
        c = synthetic(name)
        cc._CACHE[bench, name] = c
        return c
    return cc.circuit(bench, name)


def synthetic(name):
    """Small AIGs built with yosys-free helpers: op-coded ALU and a c880-like gated OR."""
    from neural_circuits.hybrid.aiger import AigerCircuit

    kind = "alu" if name.startswith("alu") else "gated"
    W = int(name[len(kind):])
    ands, nxt = [], [0]
    n_in = 2 * W + (2 if kind == "alu" else 4)
    nxt[0] = n_in + 1

    def AND(a, b):
        if a == 0 or b == 0:
            return 0
        if a == 1:
            return b
        if b == 1:
            return a
        v = nxt[0]
        nxt[0] += 1
        ands.append((2 * v, a, b))
        return 2 * v

    NOT = lambda a: a ^ 1
    OR = lambda a, b: NOT(AND(NOT(a), NOT(b)))
    XOR = lambda a, b: OR(AND(a, NOT(b)), AND(NOT(a), b))
    MUX = lambda s, t, e: OR(AND(s, t), AND(NOT(s), e))
    lit = lambda i: 2 * (i + 1)
    A = [lit(i) for i in range(W)]
    B = [lit(W + i) for i in range(W)]
    s = [lit(2 * W + i) for i in range(n_in - 2 * W)]
    c, add = 0, []
    for i in range(W):
        add.append(XOR(XOR(A[i], B[i]), c))
        c = OR(AND(A[i], B[i]), AND(c, XOR(A[i], B[i])))
    add.append(c)
    outs = []
    for i in range(W + 1):
        ai = A[i] if i < W else 0
        bi = B[i] if i < W else 0
        if kind == "alu":  # op = s1 s0: 00 add, 01 and, 10 or, 11 xor
            lo = MUX(s[0], AND(ai, bi), add[i])
            hi = MUX(s[0], XOR(ai, bi), OR(ai, bi))
            outs.append(MUX(s[1], hi, lo))
        else:  # gated OR: s0.(a+b) | s1.(a&b) | s2.b | s3.~a
            t = OR(OR(AND(s[0], add[i]), AND(s[1], AND(ai, bi))), OR(AND(s[2], bi), AND(s[3], NOT(ai) if i < W else 0)))
            outs.append(t)
    return AigerCircuit(n_in, outs, ands, name=name)


def groups():
    from experiments.decomposition.control_ceiling import Cone

    out = []
    rng = np.random.default_rng(0)
    for bench, name in CIRCUITS:
        c = load(bench, name)
        ok = [j for j in range(len(c.outputs)) if len(Cone(c, j).inputs) >= 2]
        chunks = [ok[i:i + G] for i in range(0, len(ok), G)]
        pick = sorted(rng.choice(len(chunks), min(GROUPS, len(chunks)), replace=False).tolist()) if chunks else []
        out += [(bench, name, chunks[p]) for p in pick]
    return out


def run_arm(bench, name, outs, arm, seed=0):
    import z3

    from experiments.decomposition.control_ceiling import Cone, cone_z3
    from experiments.decomposition.decomp_learn import BlackBox

    from neural_circuits.hybrid.joint import DecompPeeler

    c = load(bench, name)
    F = lambda X: c.simulate(X)[:, outs]
    boxes = {}

    def f_single(o):
        if o not in boxes:
            boxes[o] = BlackBox(c, outs[o])
        return boxes[o]

    v, s, d = ARMS[arm]
    t0 = time.time()
    J = DecompPeeler(F, c.n_inputs, len(outs), f_single=f_single, seed=seed, time_limit=BUDGET,
                     use_v4=v, use_split=s, use_decomp=d, reserve_repair=RESERVE).fit()
    learn_s = time.time() - t0
    xs = [z3.Bool(f"x{i}") for i in range(c.n_inputs)]
    refs = {o: cone_z3(c, Cone(c, outs[o]), xs) for o in range(len(outs))}
    rng = np.random.default_rng(seed + 7)
    status = {o: "unsolved" for o in range(len(outs))}
    z3_cex = {o: 0 for o in range(len(outs))}
    val_cex = {o: 0 for o in range(len(outs))}
    open_ = set(range(len(outs)))
    while open_ and time.time() < J.deadline:
        progress = False
        for o in sorted(open_):
            if time.time() >= J.deadline:
                break
            if not J.covered(o):
                if J.use_decomp:
                    if RESERVE:
                        if time.time() >= J.t0 + .8 * BUDGET:
                            continue
                        J.complete_missing(o, min(J.t0 + .8 * BUDGET,
                                                  time.time() + (J.deadline-time.time()) / len(open_)))
                    else:
                        J.repair(o, rng.integers(0, 2, c.n_inputs, dtype=np.uint8))
                    progress = True
                continue
            X = rng.integers(0, 2, (2048, c.n_inputs), dtype=np.uint8)
            y = F(X)[:, o]
            J.queries["validate"] += len(X)
            bad = np.nonzero(J.predict(X, o) != y)[0]
            if len(bad):
                val_cex[o] += 1
                J.repair(o, X[bad[0]])
                progress = True
                continue
            sol = z3.Solver()
            sol.set("timeout", int(max(5.0, min(120.0, J.deadline - time.time())) * 1000))
            sol.add(J.z3_output(o, xs) != refs[o])
            if RESERVE:
                remaining = int(1000 * (J.deadline - time.time()))
                if remaining <= 0:
                    break
                sol.set("timeout", min(120000, remaining))
            r = sol.check()
            if r == z3.unsat:
                status[o] = "proven"
                open_.discard(o)
                progress = True
            elif r == z3.sat:
                m = sol.model()
                z3_cex[o] += 1
                status[o] = "refuted"
                J.repair(o, np.array([int(z3.is_true(m.eval(x, model_completion=True))) for x in xs], np.uint8))
                progress = True
            else:
                status[o] = "proof-timeout"
        if not progress:
            break
    st = J.stats()
    return {"bench": bench, "circuit": name, "outputs": outs, "arm": arm, "budget": BUDGET,
            "seed": seed, "reserve_repair": RESERVE,
            "support": [len(Cone(c, outs[o]).inputs) for o in range(len(outs))],
            "status": [status[o] for o in range(len(outs))],
            "z3_cex": [z3_cex[o] for o in range(len(outs))], "val_cex": [val_cex[o] for o in range(len(outs))],
            "learn_seconds": round(learn_s, 1), "seconds": round(time.time() - t0, 1), "log": J.log[:20],
            **{k: v for k, v in st.items()}}


def report():
    rows = [r for r in map(json.loads, filter(str.strip, open(JSONL))) if "error" not in r]
    L = [f"# Decomp Peeling: four-way comparison ({int(BUDGET)} s per group and arm)", "",
         "Same implementation for every arm (`neural_circuits/hybrid/joint.py`), same black box, same budget per "
         f"group of up to {G} consecutive outputs. *Proven*: Z3 proves the output equal to its cone. *No Z3 cex*: "
         "proven without any Z3 counterexample (membership queries and random validation only; Z3 used only as "
         "the final certificate). *Wide*: output cone has more than 12 inputs. Queries are input vectors sent "
         "to the multi-output black box (median per group). ISCAS-85 and ITC'99 are development data; the "
         "synthetic circuits were built for this test.", "",
         "| circuit | group | outputs (wide) | v4 | decomp | sequential | **joint** | joint, no Z3 cex | joint wide |"
         " median queries v4 / decomp / seq / joint |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    keys = list(dict.fromkeys((r["bench"], r["circuit"], tuple(r["outputs"])) for r in rows))
    tot = {a: [0, 0] for a in ARMS}
    for key in keys:
        g = {r["arm"]: r for r in rows if (r["bench"], r["circuit"], tuple(r["outputs"])) == key}
        anyr = next(iter(g.values()))
        wide = [s > 12 for s in anyr["support"]]
        cells, qs = [], []
        for a in ARMS:
            r = g.get(a)
            if r is None:
                cells.append("-")
                qs.append("-")
                continue
            p = [s == "proven" for s in r["status"]]
            tot[a][0] += sum(p)
            tot[a][1] += sum(pi and w for pi, w in zip(p, wide))
            cells.append(f"{sum(p)}")
            qs.append(f"{r['queries'] / 1e6:.1f}M")
        j = g.get("joint")
        nz = sum(s == "proven" and z == 0 for s, z in zip(j["status"], j["z3_cex"])) if j else "-"
        jw = sum(s == "proven" and w for s, w in zip(j["status"], wide)) if j else "-"
        L.append(f"| {key[1]} | {key[2][0]}-{key[2][-1]} | {len(wide)} ({sum(wide)}) | " + " | ".join(cells) +
                 f" | {nz} | {jw} | {' / '.join(qs)} |")
    L += ["", "| arm | proven | proven, wide |", "|---|---:|---:|"] + [f"| {a} | {t[0]} | {t[1]} |" for a, t in tot.items()]
    with open(os.path.join(OUT, f"DECOMP_PEELING_{BUDGET:g}{TAG}.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--report-only" not in ARGS:
        done = set()
        if os.path.exists(JSONL):
            done = {(r["bench"], r["circuit"], tuple(r["outputs"]), r["arm"])
                    for r in map(json.loads, filter(str.strip, open(JSONL))) if "error" not in r}
        only = [a for a in ARGS if not a.startswith("--")]
        todo = [(b, n, o, a) for b, n, o in groups() for a in ARMS
                if (b, n, tuple(o), a) not in done and (not only or n in only)]
        print(f"{len(todo)} runs to do ({BUDGET:.0f} s each)", flush=True)
        workers = int(next((a.split("=")[1] for a in ARGS if a.startswith("--workers=")), 2))
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(run_arm, *t, seed=SEED): t for t in todo}
            for fu in as_completed(futs):
                b, n, o, a = futs[fu]
                try:
                    row = fu.result()
                except BrokenProcessPool:  # a killed worker (e.g. session teardown) is not a method failure
                    print("process pool broken; stopping (rerun to resume)", flush=True)
                    sys.exit(1)
                except Exception as e:
                    row = {"bench": b, "circuit": n, "outputs": o, "arm": a, "error": f"{type(e).__name__}: {e}"}
                print(json.dumps({k: v for k, v in row.items() if k not in ("log", "query_phases")}), flush=True)
                with open(JSONL, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
    report()
