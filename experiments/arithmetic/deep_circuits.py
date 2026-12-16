"""
Deep peeling on multi-output circuits (GOAL.md, success criteria 1 and 4).

    python -u experiments/arithmetic/deep_circuits.py --suite arith
    python -u experiments/arithmetic/deep_circuits.py --suite nonarith
    python -u experiments/arithmetic/deep_circuits.py --report-only

Each task: sample N random input/output examples, learn with DeepPeeler
(rules unchanged across tasks), then certify (Z3 or exhaustive check) with
counterexample rounds, which are counted and reported.  One JSON line per
task in results/hybrid/deep.jsonl, written as soon as the task finishes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "deep.jsonl")

SUITES = {
    # (family, width parameter, training examples)
    "arith": [("add", 8, 2000), ("add", 32, 4000), ("add", 64, 6000),
              ("mul", 4, 2000), ("mul", 6, 4000), ("mul", 8, 8000),
              ("sub", 8, 4000), ("max", 4, 2000), ("max", 8, 4000)],
    "nonarith": [],  # filled in by neural_circuits.hybrid.families
    # after the Boolean count-bit encoding (proof fix): wide adders
    "proofs": [("add", 64, 6000, 0), ("add", 128, 8000, 0)],
    # 8-bit multiplier with more counterexamples per round, three seeds
    "mul8": [("mul", 8, 8000, 0, 32), ("mul", 8, 8000, 1, 32), ("mul", 8, 8000, 2, 32)],
}


def run_task(family, m, N, seed=0, max_cex=4, max_rounds=30):
    from neural_circuits.hybrid.deep import DeepPeeler, certify_deep
    from neural_circuits.hybrid.families import get_family

    n, k, f, checker = get_family(family, m, max_cex=max_cex)
    X = np.random.default_rng(seed).integers(0, 2, (N, n), dtype=np.uint8)
    r = certify_deep(DeepPeeler(seed=seed), X, f, checker, max_rounds=max_rounds)
    M = r["model"]
    Xt = np.random.default_rng(seed + 1).integers(0, 2, (20000, n), dtype=np.uint8)
    acc = (M.predict(Xt) == f(Xt)).mean(0)
    return {
        "family": family, "m": m, "n_inputs": n, "n_outputs": k, "N": N, "seed": seed, "max_cex": max_cex,
        "outputs_solved": M.solved, "outputs_proven": sum(v == "proven" for v in r["status"].values()),
        "proven_all": r["proven"], "counterexamples": r["queries"], "rounds": r["rounds"],
        "depth": M.depth(), "pool": len(M.pool), "min_test_acc": float(acc.min()),
        "seconds": round(r["seconds"], 1), "how": [e.get("how") for e in M.log if "output" in e],
    }


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    L = ["# Deep peeling on multi-output circuits", "",
         "Random training examples; certification by Z3 (or exhaustive simulation for small inputs) with "
         "counterexample rounds. Rules identical for every task.", "",
         "| family | width | seed | inputs | outputs | train N | solved | **proven** | counterexamples | depth | seconds |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r.get("error"):
            continue
        L.append(f"| {r['family']} | {r['m']} | {r.get('seed', 0)} | {r['n_inputs']} | {r['n_outputs']} | {r['N']:,} | "
                 f"{r['outputs_solved']}/{r['n_outputs']} | {r['outputs_proven']}/{r['n_outputs']} | "
                 f"{r['counterexamples']} | {r['depth']} | {r['seconds']} |")
    with open(os.path.join(OUT, "DEEP.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="arith")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        from neural_circuits.hybrid.families import NONARITH

        SUITES["nonarith"] = NONARITH
        os.makedirs(OUT, exist_ok=True)
        done = set()
        if os.path.exists(JSONL):
            done = {(r["family"], r["m"], r["N"], r.get("seed", 0), r.get("max_cex", 4), r.get("encoding", "int"))
                    for r in map(json.loads, filter(str.strip, open(JSONL)))}
        for spec in SUITES[a.suite]:
            fam, m, N = spec[:3]
            seed = spec[3] if len(spec) > 3 else 0
            max_cex = spec[4] if len(spec) > 4 else 4
            if (fam, m, N, seed, max_cex, "bool") in done:
                continue
            t0 = time.time()
            try:
                row = run_task(fam, m, N, seed=seed, max_cex=max_cex)
                row["encoding"] = "bool"  # Boolean count-bit encoding for Z3
            except Exception as e:
                row = {"family": fam, "m": m, "N": N, "seed": seed, "error": f"{type(e).__name__}: {e}"}
            with open(JSONL, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[deep] {fam} m={m}: {row.get('outputs_proven')}/{row.get('n_outputs')} proven, "
                  f"{row.get('counterexamples')} cex, {time.time() - t0:.0f}s {row.get('error', '')}", flush=True)
    report()
