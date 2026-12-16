"""Decomposition learner v2 (neural_circuits/hybrid/decomp.py) on unproven outputs.

Changes from experiments/decomposition/decomp_learn.py (v1), all aimed at the query count:
* counterexamples are localised and only one slot is relearned (v1 relearned everything);
* a missed input is found by binary search (O(log n) queries);
* identical sub-functions are shared (probe signatures);
* the Shannon variable is chosen from the pair-test data (v1 re-ran support detection for 32 candidates);
* cheap random validation before each Z3 call.

    python experiments/decomposition/decomp_v2.py --workers=2                    # the 170 ceiling targets
    python experiments/decomposition/decomp_v2.py --workers=2 --set=all          # every unproven non-trivial output
    python experiments/decomposition/decomp_v2.py --report-only [--set=...]
Ablations: --no-share, --no-localise (written to a separate file).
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
from experiments.decomposition.control_ceiling import BENCHES, circuit, cone_z3, targets  # noqa: E402
from experiments.decomposition.decomp_learn import BlackBox  # noqa: E402

from neural_circuits.hybrid.decomp import Budget, DecompLearner, dag_stats, to_z3  # noqa: E402

OUT = os.path.join(ROOT, "results", "hybrid")
LEARN_S, PROOF_S, ROUNDS, VALIDATE = 120.0, 120.0, 400, 4096
ARGS = sys.argv[1:]
SET = next((a.split("=")[1] for a in ARGS if a.startswith("--set=")), "ceiling")
FLAGS = {"share": "--no-share" not in ARGS, "localise": "--no-localise" not in ARGS}
PARAMS = {k: int(v) for k, v in (a[2:].split("=") for a in ARGS if a.startswith(("--r_support=", "--m_pairs=", "--v_check=")))}
TAG = SET + "".join(f"_no{k}" for k, v in FLAGS.items() if not v) + "".join(f"_{k}{v}" for k, v in PARAMS.items())
JSONL = os.path.join(OUT, f"decomp_v2_{TAG}.jsonl")


def all_targets():
    out = []
    for bench, names in BENCHES.items():
        rows = {r["circuit"]: r for r in map(json.loads, filter(str.strip, open(os.path.join(OUT, f"{bench}_v2_1.jsonl"))))
                if r.get("variant") == "deep" and r.get("seed") == 0 and r.get("status")}
        for name in names:
            r = rows.get(name)
            if r is not None:
                out += [(bench, name, j) for j, (s, tr) in enumerate(zip(r["status"], r["trivial"]))
                        if not tr and s != "proven"]
    return out


def job(bench, name, j, seed=0, flags=FLAGS):
    import z3

    c = circuit(bench, name)
    f = BlackBox(c, j)
    row = {"bench": bench, "circuit": name, "output": j, "support": len(f.cone.inputs), **{k: v for k, v in flags.items()}}
    t0 = time.time()
    L = DecompLearner(f, c.n_inputs, seed=seed, deadline=t0 + LEARN_S, **flags, **PARAMS)
    xs = [z3.Bool(f"x{i}") for i in range(c.n_inputs)]
    ref = cone_z3(c, f.cone, xs)
    rng = np.random.default_rng(seed + 1)
    status, rnd, proof_s, z3_calls = "unsolved", 0, 0.0, 0
    try:
        L.fit()
        for rnd in range(1, ROUNDS + 1):
            X = rng.integers(0, 2, (VALIDATE, c.n_inputs), dtype=np.uint8)
            y = f(X)
            L.queries["validate"] += VALIDATE
            bad = np.nonzero(L.predict(L.root, X) != y)[0]
            if len(bad):
                L.repair(X[bad[0]])
                continue
            s = z3.Solver()
            s.set("timeout", int(PROOF_S * 1000))
            s.add(to_z3(L.root, xs) != ref)
            tp = time.time()
            r = s.check()
            proof_s += time.time() - tp
            z3_calls += 1
            if r == z3.unsat:
                status = "proven"
                break
            if r != z3.sat:
                status = "proof-timeout"
                break
            m = s.model()
            L.repair(np.array([int(z3.is_true(m.eval(x, model_completion=True))) for x in xs], np.uint8))
            status = "refuted"
    except Budget:
        status = "budget"
    if L.root is not None:
        row.update(dag_stats(L.root))
    row.update(status=status, rounds=rnd, z3_calls=z3_calls, proof_seconds=round(proof_s, 1),
               queries=int(sum(L.queries.values())), query_phases=dict(L.queries),
               seconds=round(time.time() - t0, 1))
    return row


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    T = 12
    L = [f"# Decomposition learner v2 ({TAG})", "",
         f"{len(rows)} outputs that frozen v4 left unproven (seed 0, protocol v2.1). Membership queries plus equivalence queries (every Z3 counterexample is fed back into learning, CEGIS); "
         f"tables of at most {T} inputs; {LEARN_S:.0f} s learning; proof by Z3 against the output's cone. "
         "ITC'99 was seen before this method was designed (development data, not held out).", "",
         "| circuit | outputs | support > 12 | proven | proven, support > 12 | median queries (proven > 12) |"
         " median queries / 2^support |", "|---|---:|---:|---:|---:|---:|---:|"]
    tot = np.zeros(4, dtype=int)
    for key in dict.fromkeys((r["bench"], r["circuit"]) for r in rows):
        g = [r for r in rows if (r["bench"], r["circuit"]) == key and "error" not in r]
        big = [r for r in g if r["support"] > T]
        p = [r for r in g if r["status"] == "proven"]
        pb = [r for r in p if r["support"] > T]
        q = f"{int(np.median([r['queries'] for r in pb])):,}" if pb else "-"
        ratio = f"{np.median([r['queries'] / 2 ** r['support'] for r in pb]):.2g}" if pb else "-"
        v = [len(g), len(big), len(p), len(pb)]
        tot += v
        L.append(f"| {key[1]} | " + " | ".join(map(str, v)) + f" | {q} | {ratio} |")
    L.append("| **total** | " + " | ".join(f"**{x}**" for x in tot) + " | | |")
    by = [(13, 20), (21, 40), (41, 100), (101, 10 ** 9)]
    L += ["", "| support | outputs | proven | proven with fewer queries than 2^support |", "|---|---:|---:|---:|"]
    for lo, hi in by:
        g = [r for r in rows if lo <= r["support"] <= hi and "error" not in r]
        p = [r for r in g if r["status"] == "proven"]
        cheap = [r for r in p if r["queries"] < 2 ** r["support"]]
        L.append(f"| {lo}-{hi if hi < 10**9 else ''} | {len(g)} | {len(p)} | {len(cheap)} |")
    with open(os.path.join(OUT, f"DECOMP_V2_{TAG.upper()}.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--report-only" not in ARGS:
        done = set()
        if os.path.exists(JSONL):
            done = {(r["bench"], r["circuit"], r["output"]) for r in map(json.loads, filter(str.strip, open(JSONL)))
                    if "error" not in r}
        todo = targets() if SET == "ceiling" else all_targets()
        todo = [t for t in todo if t not in done]
        only = [a for a in ARGS if not a.startswith("--")]
        if only:
            todo = [t for t in todo if t[1] in only]
        print(f"{len(todo)} outputs to run -> {JSONL}", flush=True)
        workers = int(next((a.split("=")[1] for a in ARGS if a.startswith("--workers=")), 2))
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
