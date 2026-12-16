"""How cost grows with width: frozen v4 on adders (8 to 512 bits) and multipliers (4 to 12 bits).

For each width: fit seconds, proof seconds, membership queries, Z3
counterexamples, hidden signals and outputs proven. The examples are fixed at
8,000 random rows for every width, so growth in cost is the method's, not the
data's. One seed; a 30-minute fit limit per job.

    python experiments/arithmetic/scaling.py              # runs what is missing, then reports
    python experiments/arithmetic/scaling.py --report-only
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "scaling.jsonl")
JOBS = [("add", w) for w in (8, 16, 32, 64, 128, 256, 512)] + [("mul", w) for w in (4, 6, 8, 10, 12)]
N, LIMIT_S = 8000, 1800


def run(fam: str, m: int, seed: int = 0) -> dict:
    from neural_circuits.hybrid.deep import DeepPeeler
    from neural_circuits.hybrid.families import get_family

    n, k, f, checker = get_family(fam, m, max_cex=32)
    X = np.random.default_rng(seed).integers(0, 2, (N, n), dtype=np.uint8)
    fit_s = proof_s = 0.0
    cex_total, rounds = 0, 0
    for rounds in range(1, 10):  # counterexample loop, as in certify_deep
        t = time.time()
        model = DeepPeeler(seed=seed, time_limit=LIMIT_S).fit(X, f(X), oracle=f)
        fit_s += time.time() - t
        t = time.time()
        status, cex = checker.check(model)
        proof_s += time.time() - t
        if all(v == "proven" for v in status.values()) or not cex:
            break
        cex_total += len(cex)
        X = np.vstack([getattr(model, "X", X)] + [c[None, :] for c in cex])
    hidden = sum(1 for s in model.pool if s.kind not in ("input", "const"))
    return {"family": fam, "m": m, "n": n, "outputs": k, "seed": seed, "N": N,
            "proven": sum(v == "proven" for v in status.values()), "fit_seconds": round(fit_s, 1),
            "proof_seconds": round(proof_s, 1), "membership_queries": int(getattr(model, "queries", 0)),
            "counterexamples": cex_total, "rounds": rounds, "pool_hidden": hidden,
            "fit_time_limit_hit": bool(getattr(model, "timed_out", False))}


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    L = ["# Scaling with width (frozen v4)", "",
         f"One seed, {N:,} random examples at every width, membership queries allowed, "
         "Z3 proof of every output. Seconds are wall-clock on a laptop.", "",
         "| circuit | inputs | outputs proven | fit s | proof s | queries | Z3 counterexamples | hidden signals |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if "error" in r:
            L.append(f"| {r['family']} {r['m']}-bit | | error: {r['error'][:60]} | | | | | |")
            continue
        L.append(f"| {r['family']} {r['m']}-bit | {r['n']} | {r['proven']}/{r['outputs']} | {r['fit_seconds']} | "
                 f"{r['proof_seconds']} | {r['membership_queries']} | {r['counterexamples']} | {r['pool_hidden']} |")
    for fam in ("add", "mul"):
        pts = [(r["m"], r["fit_seconds"] + r["proof_seconds"]) for r in rows
               if r.get("family") == fam and "error" not in r and r["proven"] == r["outputs"]]
        if len(pts) >= 3:
            w, t = np.log([p[0] for p in pts]), np.log([max(p[1], 0.1) for p in pts])
            slope = np.polyfit(w, t, 1)[0]
            L += ["", f"{fam}: total time grows roughly as width^{slope:.1f} (log-log fit over fully proven widths)."]
    with open(os.path.join(OUT, "SCALING.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for fam, mk in (("add", "o"), ("mul", "s")):
            pts = [(r["m"], r["fit_seconds"] + r["proof_seconds"]) for r in rows
                   if r.get("family") == fam and "error" not in r and r["proven"] == r["outputs"]]
            if pts:
                ax.loglog(*zip(*pts), mk + "-", label={"add": "adder", "mul": "multiplier"}[fam])
        ax.set_xlabel("operand width (bits)")
        ax.set_ylabel("learn + prove time (s)")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_width_scaling.png"), dpi=160)
    except Exception as e:  # the table is the result; the figure is optional
        print("figure skipped:", e)


if __name__ == "__main__":
    if "--report-only" not in sys.argv:
        done = set()
        if os.path.exists(JSONL):
            done = {(r["family"], r["m"]) for r in map(json.loads, filter(str.strip, open(JSONL)))}
        for fam, m in JOBS:
            if (fam, m) in done:
                continue
            try:
                row = run(fam, m)
            except Exception as e:
                row = {"family": fam, "m": m, "error": f"{type(e).__name__}: {e}"}
            print(json.dumps(row), flush=True)
            with open(JSONL, "a") as fh:
                fh.write(json.dumps(row) + "\n")
    report()
