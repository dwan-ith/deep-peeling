"""Held-out run of the frozen decomposition learner v2 on the EPFL random/control suite.

The decomposition learner was designed on ISCAS-85 and ITC'99 only; it never saw
EPFL. (Frozen v4 deep peeling did run on EPFL earlier; its per-circuit counts are
in results/hybrid/epfl_v4.jsonl.) Protocol, fixed before the run (see GOAL.md):

* circuits: arbiter, cavlc, ctrl, dec, i2c, int2float, mem_ctrl, priority, router, voter;
* targets: every output whose cone has at least 2 inputs, up to 16 per circuit,
  drawn with numpy default_rng(0) in output order;
* learner: neural_circuits/hybrid/decomp.py as committed, experiments/decomp_v2.job
  with r_support=256, m_pairs=48, 120 s learning, 120 s per Z3 call, seed 0;
* every output is reported, proven or not.

    python experiments/decomposition/decomp_heldout.py --workers=2
    python experiments/decomposition/decomp_heldout.py --report-only
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

CIRCUITS = ["arbiter", "cavlc", "ctrl", "dec", "i2c", "int2float", "mem_ctrl", "priority", "router", "voter"]
PER_CIRCUIT, T = 16, 12
OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "decomp_heldout_epfl.jsonl")
PARAMS = {"r_support": 256, "m_pairs": 48}


def load(name):
    import experiments.decomposition.control_ceiling as cc
    from neural_circuits.hybrid.aiger import read_aiger

    if ("epfl", name) not in cc._CACHE:
        cc._CACHE["epfl", name] = read_aiger(os.path.join(ROOT, "data", "external", "epfl", name + ".aig"))
    return cc._CACHE["epfl", name]


def targets():
    from experiments.decomposition.control_ceiling import Cone

    out = []
    for name in CIRCUITS:
        c = load(name)
        ok = [j for j in range(len(c.outputs)) if len(Cone(c, j).inputs) >= 2]
        if len(ok) > PER_CIRCUIT:
            ok = sorted(np.random.default_rng(0).choice(ok, PER_CIRCUIT, replace=False).tolist())
        out += [("epfl", name, int(j)) for j in ok]
    return out


def job(bench, name, j):
    import experiments.decomposition.decomp_v2 as decomp_v2
    load(name)
    decomp_v2.PARAMS.clear()
    decomp_v2.PARAMS.update(PARAMS)
    return decomp_v2.job(bench, name, j)


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    v4 = {}
    for l in open(os.path.join(OUT, "epfl_v4.jsonl")):
        r = json.loads(l)
        if r.get("variant") == "deep" and r["circuit"] in CIRCUITS:
            v4[r["circuit"]] = f"{r['proven']}/{r['n_outputs']}"
    L = ["# Held-out: decomposition learner v2 on EPFL random/control", "",
         f"Frozen learner (r_support={PARAMS['r_support']}, m_pairs={PARAMS['m_pairs']}, 120 s learning, seed 0). "
         f"Up to {PER_CIRCUIT} outputs per circuit with at least 2 inputs, drawn before the run. Proof by Z3 against "
         "the output's cone. The v4 column is frozen v4 deep peeling over *all* outputs of the circuit "
         "(including trivial ones), from an earlier run, for context only.", "",
         "| circuit | outputs tried | support > 12 | proven | proven, support > 12 | largest proven support |"
         " median queries (proven > 12) | v4: proven / all outputs |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    tot = np.zeros(4, dtype=int)
    for name in CIRCUITS:
        g = [r for r in rows if r["circuit"] == name and "error" not in r]
        if not g:
            continue
        big = [r for r in g if r["support"] > T]
        p = [r for r in g if r["status"] == "proven"]
        pb = [r for r in p if r["support"] > T]
        q = f"{int(np.median([r['queries'] for r in pb])):,}" if pb else "-"
        mx = max((r["support"] for r in p), default="-")
        v = [len(g), len(big), len(p), len(pb)]
        tot += v
        L.append(f"| {name} | " + " | ".join(map(str, v)) + f" | {mx} | {q} | {v4.get(name, '-')} |")
    L.append("| **total** | " + " | ".join(f"**{x}**" for x in tot) + " | | | |")
    with open(os.path.join(OUT, "DECOMP_HELDOUT_EPFL.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--report-only" not in sys.argv:
        done = set()
        if os.path.exists(JSONL):
            done = {(r["bench"], r["circuit"], r["output"]) for r in map(json.loads, filter(str.strip, open(JSONL)))
                    if "error" not in r}
        todo = [t for t in targets() if t not in done]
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
