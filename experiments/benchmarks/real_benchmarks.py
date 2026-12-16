"""
Real-benchmark test: the IWLS 2020 learning-from-examples contest.

    python experiments/benchmarks/real_benchmarks.py --workers 10
    python experiments/benchmarks/real_benchmarks.py --report-only

Protocol (matches the contest): fit on the train + validation minterms
(12,800 rows), report accuracy on the 6,400 held-out test minterms.  No
ground-truth circuit is available here, so "exact" means: the method returned
a threshold-modular circuit that is consistent with every training row, and we
additionally report its test accuracy (100% would mean it generalised exactly).

Output: results/hybrid/real_iwls.jsonl and results/hybrid/REAL_REPORT.md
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
JSONL = os.path.join(OUT, "real_iwls.jsonl")
METHODS = ["peel", "peel_select", "peel_front", "peel_mlp", "peel_front_noxor", "tree", "gboost", "logistic", "mlp", "dlgn"]
LABEL = {
    "peel": "peel-and-learn (tree fallback)",
    "peel_front": "peel front-end + boosting",
    "peel_mlp": "peel front-end + MLP (neural hybrid)",
    "peel_select": "peel, residual learner chosen on validation (pre-specified)",
    "peel_noxor": "peel, no XOR peeling (ablation)",
    "peel_front_noxor": "peel front-end, no XOR peeling (ablation)",
    "tree": "decision tree",
    "gboost": "gradient boosting",
    "logistic": "logistic regression",
    "mlp": "MLP",
    "dlgn": "logic-gate net",
}


def _init():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


def run_one(index: int, method: str) -> dict:
    from neural_circuits.hybrid.baselines import METHODS as FIT
    from neural_circuits.hybrid.bench import BUDGETS, DLGN_KW
    from neural_circuits.hybrid.realdata import load_iwls

    b = load_iwls(index)
    X = np.vstack([b.X_train, b.X_valid])
    y = np.concatenate([b.y_train, b.y_valid])
    kw = {}
    if method in BUDGETS:
        kw["budget"] = BUDGETS[method]
    if method == "dlgn":
        kw.update(DLGN_KW)
    t0 = time.time()
    out = {"index": index, "name": b.name, "category": b.category, "n": b.n, "method": method}
    try:
        if method == "peel_select":
            # pre-specified method: choose the residual learner (boosting or MLP)
            # on the *validation* set only, then refit on train + validation;
            # the test set is touched once, at the end
            accs = {}
            for cand in ("peel_front", "peel_mlp"):
                ckw = {"budget": BUDGETS[cand]} if cand in BUDGETS else {}
                p_tr = FIT[cand](b.X_train, b.y_train, seed=0, **ckw)
                accs[cand] = float((p_tr(b.X_valid) == b.y_valid).mean())
            chosen = max(accs, key=lambda c: (accs[c], c == "peel_front"))
            ckw = {"budget": BUDGETS[chosen]} if chosen in BUDGETS else {}
            pred = FIT[chosen](X, y, seed=0, **ckw)
            out.update(selected=chosen, valid_acc=accs)
        else:
            pred = FIT[method](X, y, seed=0, **kw)
    except Exception as e:
        out.update(error=f"{type(e).__name__}: {e}", test_acc=None)
        return out
    out["fit_seconds"] = round(time.time() - t0, 2)
    out["train_acc"] = float((pred(X) == y).mean())
    out["test_acc"] = float((pred(b.X_test) == b.y_test).mean())
    model = getattr(pred, "model", None)
    out["exact"] = bool(model is not None and model.exact)
    if out["exact"]:
        out["circuit"] = model.describe()
        out["size"] = model.circuit.size()
    if model is not None:
        out["chosen"] = model.info.get("chosen")
        peeled = []
        for entry in model.info.get("log", []):
            for p in entry.get("peel", []):
                if p.get("reason") == "accepted":
                    peeled.append({"polarity": entry["polarity"], "p": p["p"], "dim": p.get("dim")})
        out["peeled"] = peeled
    if hasattr(pred, "branch"):
        out["branch"] = pred.branch
        if hasattr(pred, "factors"):
            out["factors"] = pred.factors
    return out


def _trivial_note(r) -> str:
    """Flag peels that are only 'input i is constant inside this class'.

    Such congruences (x_i = c) are real but trivial: a literal conjunction,
    not modular structure.  Reported separately so they are not over-claimed.
    """
    from neural_circuits.hybrid.realdata import load_iwls

    b = load_iwls(r["index"])
    X = np.vstack([b.X_train, b.X_valid])
    y = np.concatenate([b.y_train, b.y_valid])
    notes = []
    for pol in sorted({p["polarity"] for p in r["peeled"]}):
        P = X[y == pol]
        const = int(((P == 0).all(0) | (P == 1).all(0)).sum())
        dims = {p["dim"] for p in r["peeled"] if p["polarity"] == pol}
        if dims == {const}:
            notes.append(f"class {pol}: {const} constant inputs only")
    return ("[TRIVIAL " + "; ".join(notes) + "] ") if notes else ""


def run(workers: int):
    os.makedirs(OUT, exist_ok=True)
    done = set()
    if os.path.exists(JSONL):
        with open(JSONL) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if not r.get("error"):
                        done.add((r["index"], r["method"]))
                except json.JSONDecodeError:
                    pass
    jobs = [(i, m) for i in range(100) for m in METHODS if (i, m) not in done]
    print(f"[iwls] {len(jobs)} jobs ({len(done)} already done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool, open(JSONL, "a") as f:
        futs = {pool.submit(run_one, i, m): (i, m) for i, m in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as e:
                i, m = futs[fut]
                print(f"[iwls] ex{i:02d} {m} crashed: {e}", flush=True)
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            if k % 20 == 0:
                print(f"[iwls] {k}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)


def report():
    rows = []
    with open(JSONL) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("test_acc") is not None:
                rows.append(r)
    best = {}
    for r in rows:
        best[(r["index"], r["method"])] = r
    rows = list(best.values())
    cats = []
    for r in sorted(rows, key=lambda r: r["index"]):
        if r["category"] not in cats:
            cats.append(r["category"])
    acc = defaultdict(list)
    for r in rows:
        acc[(r["category"], r["method"])].append(r["test_acc"])
        acc[("ALL", r["method"])].append(r["test_acc"])

    L = ["# Real-benchmark test: IWLS 2020 learning-from-examples contest", "",
         "100 functions; fit on train + validation (12,800 minterms), mean test accuracy on 6,400 held-out minterms.",
         f"Gradient budgets as in REPORT.md. Data: github.com/iwls2020-lsml-contest/iwls2020-lsml-contest.", "",
         "| category | " + " | ".join(LABEL[m] for m in METHODS) + " |",
         "|---|" + "---:|" * len(METHODS)]
    for c in cats + ["ALL"]:
        cells = []
        for m in METHODS:
            v = acc.get((c, m))
            cells.append(f"{100 * np.mean(v):.2f}" if v else "—")
        bestv = max((np.mean(acc[(c, m)]) for m in METHODS if acc.get((c, m))), default=None)
        top = f"{100 * bestv:.2f}" if bestv is not None else None
        cells = [f"**{x}**" if x == top else x for x in cells]
        L.append(f"| {'**all 100**' if c == 'ALL' else c} | " + " | ".join(cells) + " |")
    L.append("")

    peel_rows = {r["index"]: r for r in rows if r["method"] == "peel"}
    front_rows = {r["index"]: r for r in rows if r["method"] == "peel_front"}
    exact = [r for r in peel_rows.values() if r.get("exact")]
    struct = [r for r in peel_rows.values() if r.get("peeled")]
    L += ["## Where peel-and-learn found structure", "",
          f"* exact threshold-modular circuit consistent with all 12,800 training rows: **{len(exact)} / {len(peel_rows)}** functions",
          f"* at least one congruence peeled (from either class): **{len(struct)} / {len(peel_rows)}** functions", ""]
    if exact or struct:
        L += ["| function | category | n | exact | test acc (peel) | test acc (front-end) | best other | structure found |",
              "|---|---|---:|:---:|---:|---:|---:|---|"]
        for r in sorted({x["index"]: x for x in exact + struct}.values(), key=lambda r: r["index"]):
            others = [x["test_acc"] for x in rows if x["index"] == r["index"] and not x["method"].startswith("peel")]
            fr = front_rows.get(r["index"])
            desc = r.get("circuit") or "; ".join(f"mod {p['p']} dim {p['dim']} (class {p['polarity']})" for p in r["peeled"])
            if not r.get("exact") and r.get("peeled"):
                desc = _trivial_note(r) + desc
            if len(desc) > 140:
                desc = desc[:137] + "..."
            L.append(f"| {r['name']} | {r['category']} | {r['n']} | {'yes' if r.get('exact') else 'no'} | "
                     f"{100 * r['test_acc']:.2f} | {100 * fr['test_acc']:.2f} | {100 * max(others):.2f} | `{desc}` |"
                     if fr and others else f"| {r['name']} | {r['category']} | {r['n']} | - | - | - | - | `{desc}` |")
        L.append("")
    with open(os.path.join(OUT, "REAL_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        run(a.workers)
    report()
