"""
Unseen real circuits: the EPFL combinational benchmark suite (lsils/benchmarks).

The method is frozen *before* this runs (git commit recorded in GOAL.md); no
parameter was tuned on these circuits.  Per circuit:

* 8,000 uniformly random input/output examples, and **membership queries**:
  the learner may run the circuit on inputs it chooses.
* The circuit file is used as a reference **only once**, for the final proof
  (Z3, or exhaustive simulation for <= 20 inputs).  There are no
  counterexample rounds.
* Baseline: the same learner restricted to a single layer (no hidden
  signals), on the same data.
* Each circuit runs in its own process with a time limit; a timeout is
  reported as such.

    python -u experiments/benchmarks/epfl.py            # all circuits
    python -u experiments/benchmarks/epfl.py --report-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data", "external", "epfl")
OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "epfl_v4.jsonl")
ARITH = ["adder", "bar", "div", "hyp", "log2", "max", "multiplier", "sin", "sqrt", "square"]
CONTROL = ["arbiter", "cavlc", "ctrl", "dec", "i2c", "int2float", "mem_ctrl", "priority", "router", "voter"]
LIMIT_S = 1800
N = 8000


def one(name: str, variant: str) -> dict:
    from neural_circuits.hybrid.aiger import read_aiger
    from neural_circuits.hybrid.deep import DeepPeeler, certify_deep
    from neural_circuits.hybrid.families import ExhaustiveChecker, Z3Checker

    c = read_aiger(os.path.join(DATA, f"{name}.aig"))
    n, k = c.n_inputs, c.n_outputs
    f = c.simulate
    checker = ExhaustiveChecker(f, n, max_cex=1) if n <= 20 else Z3Checker(c.z3, timeout_ms=60_000)
    kw = {} if variant == "deep" else {"count_rule": False, "cofactor_rule": False, "products": False,
                                             "dlist_rule": False}
    X = np.random.default_rng(0).integers(0, 2, (N, n), dtype=np.uint8)
    t0 = time.time()
    # v4: the fit stops at 80% of the job limit and keeps what it learned, so a
    # slow circuit reports its proven outputs instead of a bare timeout
    r = certify_deep(DeepPeeler(seed=0, time_limit=LIMIT_S * 0.8, **kw), X, f, checker, max_rounds=0, membership=(variant == "deep"))
    M = r["model"]
    Xt = np.random.default_rng(1).integers(0, 2, (20000, n), dtype=np.uint8)
    acc = (M.predict(Xt) == f(Xt)).mean(0)
    st = r["status"]
    return {"circuit": name, "suite": "arithmetic" if name in ARITH else "control", "variant": variant,
            "n_inputs": n, "n_outputs": k, "gates": len(c.ands), "N": N,
            "solved": M.solved, "proven": sum(v == "proven" for v in st.values()),
            "refuted": sum(v == "counterexample" for v in st.values()),
            "proof_timeouts": sum(v == "timeout" for v in st.values()),
            "membership_queries": r["membership_queries"], "wide": len(r["wide_outputs"]),
            "outputs_exact_on_test": int((acc == 1.0).sum()), "mean_test_acc": float(acc.mean()),
            "depth": M.depth(), "seconds": round(time.time() - t0, 1),
            "fit_time_limit_hit": bool(getattr(M, "timed_out", False)),
            "support_queries": int(getattr(M, "support_queries", 0))}


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    by = {(r["circuit"], r["variant"]): r for r in rows}
    L = ["# Unseen real circuits: EPFL combinational benchmarks", "",
         f"Method frozen before the run. {N:,} random examples + membership queries (the learner runs the circuit "
         "on inputs it chooses). The circuit file is used once, for the final proof (Z3 per output, 60 s limit; "
         f"exhaustive for <= 20 inputs). No counterexample rounds. {LIMIT_S // 60}-minute limit per circuit.", "",
         "| circuit | suite | inputs | outputs | gates | **deep: proven** | deep: refuted | deep: proof timeouts | "
         "deep: exact on 20k test | single layer: proven | membership queries | seconds |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ARITH + CONTROL:
        d, s = by.get((name, "deep")), by.get((name, "single"))
        if d is None:
            continue
        if d.get("error"):
            L.append(f"| {name} | — | | | | {d['error']} | | | | | | |")
            continue
        sp = f"{s['proven']}/{s['n_outputs']}" if s and not s.get("error") else (s.get("error", "—") if s else "—")
        L.append(f"| {name} | {d['suite']} | {d['n_inputs']} | {d['n_outputs']} | {d['gates']:,} | "
                 f"**{d['proven']}/{d['n_outputs']}** | {d['refuted']} | {d['proof_timeouts']} | "
                 f"{d['outputs_exact_on_test']}/{d['n_outputs']} | {sp} | {d['membership_queries']} | {d['seconds']} |")
    with open(os.path.join(OUT, "EPFL_V4.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=2, metavar=("CIRCUIT", "VARIANT"))
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=3, help="circuits run at the same time")
    a = ap.parse_args()
    if a.one:
        print(json.dumps(one(*a.one)))
        sys.exit(0)
    if not a.report_only:
        os.makedirs(OUT, exist_ok=True)
        done = set()
        if os.path.exists(JSONL):
            done = {(r["circuit"], r["variant"]) for r in map(json.loads, filter(str.strip, open(JSONL)))}
        names = a.only.split(",") if a.only else ARITH + CONTROL
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from experiments._resources import is_oom, wait_for_memory

        lock = threading.Lock()
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")

        def job(name, variant):
            t0 = time.time()
            for attempt in (1, 2):  # retry once after an out-of-memory crash
                with lock:  # one launch at a time, after checking headroom
                    wait_for_memory(4.0, log=lambda s: print(s, flush=True))
                    p = subprocess.Popen([sys.executable, "-W", "ignore", os.path.abspath(__file__), "--one", name,
                                          variant], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                         cwd=ROOT, env=env)
                    time.sleep(10)  # let it allocate before the next headroom check
                try:
                    out, err = p.communicate(timeout=LIMIT_S)
                    lines = [l for l in out.splitlines() if l.startswith("{")]
                    row = json.loads(lines[-1]) if lines else {"circuit": name, "variant": variant,
                                                               "error": "crashed: " + err[-300:]}
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.communicate()
                    row = {"circuit": name, "variant": variant, "error": f"timeout ({LIMIT_S // 60} min)"}
                if not is_oom(row.get("error", "")):
                    break
                row["resource_failure"] = True  # machine out of memory: not a method result
            with lock:
                with open(JSONL, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"[epfl] {name} {variant}: {row.get('proven')}/{row.get('n_outputs')} proven "
                      f"{row.get('error', '')} ({time.time() - t0:.0f}s)", flush=True)

        todo = []
        for name in names:
            if not os.path.exists(os.path.join(DATA, f"{name}.aig")):
                print(f"[epfl] {name}: file missing", flush=True)
                continue
            todo += [(name, v) for v in ("deep", "single") if (name, v) not in done]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for fut in [ex.submit(job, nm, v) for nm, v in todo]:
                fut.result()
    report()
