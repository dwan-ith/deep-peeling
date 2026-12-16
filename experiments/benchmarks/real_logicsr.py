"""
LogicSR-Core v1 check (github.com/deepsymbol/LogicSR, MIT licence).

LogicSR's functions are built from AND / OR / NOT only, so they contain no
modular structure by construction.  This experiment answers one question:
does adding peel-and-learn *hurt* on ordinary logic?

Protocol: for every output of every instance (2,556 outputs), a random 50%
of the 2^n truth-table rows is the training set and the other 50% the test
set (seed 0).  Noisy instances are scored against their given (noisy) labels.

    python experiments/benchmarks/real_logicsr.py --workers 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "real_logicsr.jsonl")
METHODS = ["peel_front", "peel", "peel_front_noxor", "tree", "gboost", "logistic"]


def _init():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


def run_file(rel: str, methods=None) -> list:
    import re
    import warnings

    warnings.filterwarnings("ignore")
    from neural_circuits.hybrid.baselines import METHODS as FIT
    from neural_circuits.hybrid.realdata import DEFAULT_LOGICSR, load_truth

    n = int(re.search(r"in(\d+)_out", rel).group(1))
    X, Y = load_truth(os.path.join(DEFAULT_LOGICSR, rel), n)
    noise = "noise_0.05" in rel or "noise_05" in rel
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    tr, te = perm[: len(X) // 2], perm[len(X) // 2 :]
    out = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        for m in methods or METHODS:
            r = {"file": rel, "suite": rel.split("/")[0], "noisy": noise, "n": n, "output": j, "method": m}
            try:
                pred = FIT[m](X[tr], y[tr], seed=0)
                r["test_acc"] = float((pred(X[te]) == y[te]).mean())
                model = getattr(pred, "model", None)
                r["exact"] = bool(model is not None and model.exact)
                r["branch"] = getattr(pred, "branch", None)
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {e}"
            out.append(r)
    return out


def run(workers):
    from neural_circuits.hybrid.realdata import DEFAULT_LOGICSR

    with open(os.path.join(DEFAULT_LOGICSR, "logicsr_core_v1.txt")) as f:
        files = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    done = set()
    if os.path.exists(JSONL):
        with open(JSONL) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["file"], r["method"]))
                except Exception:
                    pass
    todo = [(p, [m for m in METHODS if (p, m) not in done]) for p in files]
    todo = [(p, ms) for p, ms in todo if ms]
    print(f"[logicsr] {len(todo)} files to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool, open(JSONL, "a") as f:
        futs = [pool.submit(run_file, p, ms) for p, ms in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            for r in fut.result():
                f.write(json.dumps(r) + "\n")
            f.flush()
            if k % 25 == 0:
                print(f"[logicsr] {k}/{len(todo)} files, {time.time() - t0:.0f}s", flush=True)


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    rows = [r for r in rows if r.get("test_acc") is not None]
    acc = defaultdict(list)
    exact = defaultdict(list)
    for r in rows:
        key = (r["suite"], "noisy" if r["noisy"] else "clean")
        acc[(key, r["method"])].append(r["test_acc"])
        acc[(("ALL", ""), r["method"])].append(r["test_acc"])
        if r["method"] == "peel":
            exact[key].append(r["exact"])
    keys = sorted({k for k, _ in acc if k[0] != "ALL"}) + [("ALL", "")]
    L = ["# LogicSR-Core v1: does peeling hurt on ordinary (AND/OR/NOT) logic?", "",
         "Per output: random 50% of truth-table rows train, 50% test. Mean test accuracy (%).", "",
         "| suite | labels | outputs | " + " | ".join(METHODS) + " | peel exact |", "|---|---|---:|" + "---:|" * (len(METHODS) + 1)]
    for k in keys:
        cnt = len(acc[(k, METHODS[0])])
        cells = [f"{100 * np.mean(acc[(k, m)]):.2f}" if acc.get((k, m)) else "—" for m in METHODS]
        ex = exact.get(k)
        exs = f"{sum(ex)}/{len(ex)}" if ex else (f"{sum(sum(v) for v in exact.values())}/{sum(len(v) for v in exact.values())}" if k[0] == "ALL" else "—")
        L.append(f"| {k[0]} | {k[1]} | {cnt} | " + " | ".join(cells) + f" | {exs} |")
    with open(os.path.join(OUT, "REAL_LOGICSR.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        run(a.workers)
    report()
