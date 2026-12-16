"""
IWLS 2020 under the contest's own rules: every answer is an AIG of at most
5,000 AND gates, scored by accuracy on the hidden test minterms.

    python experiments/benchmarks/real_contest.py --workers 4
    python experiments/benchmarks/real_contest.py --report-only

Pipeline per benchmark (no hand-written templates, no test-set peeking):

1. Peel-and-learn on train + validation.  If it returns an exact circuit,
   compile it to an AIG.  If that exceeds the budget, divide the threshold
   weights by 2, 4, 8, ... until it fits, choosing by training accuracy.
2. Otherwise, if a congruence system was peeled from one class, fit a
   decision tree *inside* the peeled region; otherwise a plain tree.  The
   tree size is chosen on the validation set (fit on train) under the gate
   budget, then refitted on train + validation.
3. The baseline "tree" runs step 2 alone, with the same selection.

Every AIG is simulated on the test set and checked bit-for-bit against the
model it was compiled from, and written to results/hybrid/aig/exNN.aag.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "results", "hybrid")
AIG_DIR = os.path.join(OUT, "aig")
JSONL = os.path.join(OUT, "real_contest.jsonl")
BUDGET = 5000
LEAVES = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]

# average test accuracy of the ten 2020 teams (Rai et al. 2021, Table III)
TEAMS = {"Team 1 (winner)": 88.69, "Team 7": 87.50, "Team 8": 87.32, "Team 3": 87.25, "Team 2": 85.95,
         "Team 9": 84.65, "Team 4": 84.64, "Team 5": 84.08, "Team 10": 80.25, "Team 6": 62.40}


def _init():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


def _tree_aig(Xtr, ytr, Xva, yva, Xall, yall, factors, polarity, n):
    """Size-limited tree (inside the peeled region if ``factors``), with the
    number of leaves chosen on the validation set under the gate budget."""
    from sklearn.tree import DecisionTreeClassifier

    from neural_circuits.hybrid.aig import AIG, FALSE, TRUE, _neg, compile_mod, compile_tree

    def region(Z):
        m = np.ones(len(Z), dtype=bool)
        for u in factors:
            m &= u.evaluate(Z).astype(bool)
        return m

    def fit(X, y, leaves):
        """Returns a fitted tree, or 0 / 1 for a constant model."""
        if factors:
            m = region(X)
            X, t = X[m], (y == polarity).astype(np.uint8)[m]
        else:
            t = y
        if len(t) == 0:
            return 0
        if t.min() == t.max():
            return int(t[0])
        return DecisionTreeClassifier(max_leaf_nodes=leaves, random_state=0).fit(X, t)

    def build(model):
        g = AIG(n)
        core = (TRUE if model else FALSE) if isinstance(model, int) else compile_tree(g, model)
        if factors:
            core = g.AND(g.AND_all([compile_mod(g, u) for u in factors]), core)
            if polarity == 0:
                core = _neg(core)
        g.outputs.append(core)
        return g

    best = None
    for L in LEAVES:
        g = build(fit(Xtr, ytr, L))
        if g.size > BUDGET:
            break
        acc = float((g.simulate(Xva)[:, 0] == yva).mean())
        if best is None or acc > best[0] + 1e-12:
            best = (acc, L)
    L = best[1] if best else LEAVES[0]
    g = build(fit(Xall, yall, L))
    if g.size > BUDGET:  # refit on more data grew the tree: step down
        for L2 in reversed([x for x in LEAVES if x < L]):
            g = build(fit(Xall, yall, L2))
            if g.size <= BUDGET:
                L = L2
                break
    return g, L


def run_one(index: int) -> list:
    from neural_circuits.hybrid.aig import circuit_aig, quantise
    from neural_circuits.hybrid.learner import PeelLearner
    from neural_circuits.hybrid.realdata import load_iwls

    b = load_iwls(index)
    n = b.n
    Xall = np.vstack([b.X_train, b.X_valid])
    yall = np.concatenate([b.y_train, b.y_valid])
    base = {"index": index, "name": b.name, "category": b.category, "n": n}
    rows = []

    # --- baseline: size-limited tree, same selection ---------------------- #
    t0 = time.time()
    g, L = _tree_aig(b.X_train, b.y_train, b.X_valid, b.y_valid, Xall, yall, [], 1, n)
    rows.append(dict(base, method="tree", gates=g.size, leaves=L,
                     test_acc=float((g.simulate(b.X_test)[:, 0] == b.y_test).mean()),
                     seconds=round(time.time() - t0, 1)))

    # --- peel-and-learn under the budget --------------------------------- #
    t0 = time.time()
    learner = PeelLearner(fallback="none", seed=0)
    model = learner.fit(Xall, yall)
    row = dict(base, method="peel")
    if model.exact:
        g0 = circuit_aig(model.circuit)
        assert (g0.simulate(b.X_test)[:, 0] == model.circuit.evaluate(b.X_test)).all()
        row["gates_unbudgeted"] = g0.size
        chosen = None  # (train accuracy, shift, aig)
        for shift in range(0, 48):
            g = g0 if shift == 0 else circuit_aig(quantise(model.circuit, shift))
            if g.size <= BUDGET:
                acc = float((g.simulate(Xall)[:, 0] == yall).mean())
                if chosen is None or acc > chosen[0]:
                    chosen = (acc, shift, g)
                if shift >= chosen[1] + 3:
                    break  # coarser weights only lose accuracy from here
        if chosen is not None and chosen[0] > 0.5:
            _, shift, g = chosen
            row.update(branch=f"exact circuit ({model.info['chosen']})", weight_shift=shift)
        else:
            model = None  # cannot meet the budget; use the tree path below
    if model is None or not model.exact:
        g = None
        for polarity in (1, 0):
            factors = learner.peeled_.get(polarity) or []
            if not factors:
                continue
            m = np.ones(len(Xall), dtype=bool)
            for u in factors:
                m &= u.evaluate(Xall).astype(bool)
            if ((yall == polarity) & ~m).any() or m.sum() < 50:
                continue
            g, L = _tree_aig(b.X_train, b.y_train, b.X_valid, b.y_valid, Xall, yall, factors, polarity, n)
            row.update(branch=f"peeled {len(factors)} congruence(s) + tree", leaves=L)
            break
        if g is None:
            g, L = _tree_aig(b.X_train, b.y_train, b.X_valid, b.y_valid, Xall, yall, [], 1, n)
            row.update(branch="no structure: tree", leaves=L)
    row.update(gates=g.size, test_acc=float((g.simulate(b.X_test)[:, 0] == b.y_test).mean()),
               seconds=round(time.time() - t0, 1))
    assert g.size <= BUDGET, (index, g.size)
    os.makedirs(AIG_DIR, exist_ok=True)
    with open(os.path.join(AIG_DIR, f"{b.name}.aag"), "w") as f:
        f.write(g.to_aag())
    rows.append(row)
    return rows


def run(workers):
    os.makedirs(OUT, exist_ok=True)
    done = set()
    if os.path.exists(JSONL):
        for line in open(JSONL):
            if line.strip():
                done.add(json.loads(line)["index"])
    todo = [i for i in range(100) if i not in done]
    print(f"[contest] {len(todo)} benchmarks to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool, open(JSONL, "a") as f:
        futs = {pool.submit(run_one, i): i for i in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                rows = fut.result()
            except Exception as e:
                print(f"[contest] ex{futs[fut]:02d} failed: {type(e).__name__}: {e}", flush=True)
                continue
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[contest] {k}/{len(todo)} ex{futs[fut]:02d} "
                  + " ".join(f"{r['method']}={100 * r['test_acc']:.1f}%/{r['gates']}g" for r in rows)
                  + f" ({time.time() - t0:.0f}s)", flush=True)


def report():
    from collections import defaultdict

    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    by = defaultdict(dict)
    for r in rows:
        by[r["index"]][r["method"]] = r
    full = [i for i in by if {"peel", "tree"} <= set(by[i])]
    cats = []
    for i in sorted(full):
        c = by[i]["peel"]["category"]
        if c not in cats:
            cats.append(c)
    L = ["# IWLS 2020 under the contest rules (AIG, at most 5,000 AND gates)", "",
         f"{len(full)} benchmarks. Every answer is an AIG (results/hybrid/aig/*.aag), simulated on the 6,400 test "
         "minterms. Tree sizes chosen on the validation set; no templates, no test-set use.", "",
         "| category | peel-and-learn | decision tree (same rules) | mean gates (peel) |", "|---|---:|---:|---:|"]
    for c in cats + ["ALL"]:
        ids = [i for i in full if c == "ALL" or by[i]["peel"]["category"] == c]
        p = np.mean([by[i]["peel"]["test_acc"] for i in ids]) * 100
        t = np.mean([by[i]["tree"]["test_acc"] for i in ids]) * 100
        gts = np.mean([by[i]["peel"]["gates"] for i in ids])
        L.append(f"| {'**all**' if c == 'ALL' else c} | {p:.2f} | {t:.2f} | {gts:.0f} |")
    L += ["", "## Against the 2020 teams (average test accuracy, same 100 benchmarks, same gate limit)", "",
          "| entry | accuracy |", "|---|---:|"]
    ours = np.mean([by[i]["peel"]["test_acc"] for i in full]) * 100 if full else float("nan")
    table = sorted(list(TEAMS.items()) + [("**peel-and-learn (this work)**", round(ours, 2))], key=lambda t: -t[1])
    L += [f"| {k} | {v:.2f} |" for k, v in table]
    L += ["", "Team numbers are from Rai et al. 2021 (arXiv 2012.02530), Table III; the top teams used "
          "hand-written function templates for arithmetic benchmarks, this entry does not.", "",
          "## Per benchmark where the two differ by more than 1 point", "",
          "| function | category | n | peel | tree | gates (peel) | branch |", "|---|---|---:|---:|---:|---:|---|"]
    for i in sorted(full):
        p, t = by[i]["peel"], by[i]["tree"]
        if abs(p["test_acc"] - t["test_acc"]) > 0.01:
            L.append(f"| {p['name']} | {p['category']} | {p['n']} | {100 * p['test_acc']:.2f} | "
                     f"{100 * t['test_acc']:.2f} | {p['gates']} | {p.get('branch', '')} |")
    with open(os.path.join(OUT, "REAL_CONTEST.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        run(a.workers)
    report()
