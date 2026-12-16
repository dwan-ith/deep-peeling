"""
Run the threshold-modular ("peel-and-learn") experiment suite.

    python experiments/arithmetic/hybrid_paper.py --exp all --workers 10
    python experiments/reporting/hybrid_report.py          # tables + figures

Experiments
-----------
A  scaling       samples needed vs input width n, all methods
A2 scaling-big   the hybrid alone at n = 256 .. 1024 (baselines too slow there)
B  families      every family at n = 64, two sample sizes, all methods
C  noise         label noise on parity AND threshold, n = 64
D  degree        parity size k = 1..8 under a threshold, n = 64
F  ablation      perceptron vs LP for the residual threshold
E  certify       counterexample-guided proof from very few examples
G  polynomial    degree-2/4 peeling on families linear peeling cannot learn
H  xor           XOR peeling: parity-of-2 XOR threshold, adder sum bit
I  neural hybrid peeling + MLP (or boosting) residual on parity AND (thr OR thr)

Results are appended to results/hybrid/<exp>.jsonl; reruns skip finished runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from neural_circuits.hybrid.bench import Run, run_all  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "hybrid")
N_GRID = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
SEEDS = [0, 1, 2]
ALL_METHODS = ["peel", "mlp", "dlgn", "logistic", "tree", "gboost", "gauss"]
SCALING_FAMILIES = ["par_and_thr", "mod3_and_thr", "code_and_weight", "par_only", "thr_only", "par_xor_thr"]
ALL_FAMILIES = [
    "par_and_thr", "mod3_and_thr", "mod5_and_thr", "code_and_weight", "mixed_primes",
    "par_or_thr", "par_xor_thr", "mod3_or_thr", "thr_only", "par_only",
]


def exp_A():
    # The logic-gate network is ~10x slower than the other baselines on CPU,
    # so it is run on the narrower part of the grid only (stated in REPORT.md).
    return [
        Run(m, f, n, N, s)
        for m in ALL_METHODS
        for f in SCALING_FAMILIES
        for n in (16, 32, 64, 128)
        for N in N_GRID
        for s in SEEDS
        if m != "dlgn" or (n <= 64 and N <= 16384)
    ]


def exp_A2():
    return [
        Run("peel", f, n, N, s)
        for f in SCALING_FAMILIES
        for n in (256, 512, 1024)
        for N in N_GRID
        for s in SEEDS
        if N >= n  # fewer examples than inputs cannot identify anything
    ]


def exp_B():
    return [
        Run(m, f, 64, N, s)
        for m in ALL_METHODS
        for f in ALL_FAMILIES
        for N in (2048, 16384)
        for s in SEEDS
    ]


def exp_C():
    runs = []
    for eta in (0.0, 0.001, 0.005, 0.02, 0.05):
        for s in SEEDS:
            runs.append(Run("peel", "par_and_thr", 64, 16384, s, noise=eta))
            runs.append(Run("peel", "par_and_thr", 64, 16384, s, noise=eta, method_kw={"noise": max(eta, 0.001)}))
            for m in ("mlp", "gboost", "tree"):
                runs.append(Run(m, "par_and_thr", 64, 16384, s, noise=eta))
    return runs


def exp_D():
    return [
        Run(m, "par_and_thr", 64, N, s, params={"k_mod": k})
        for m in ("peel", "mlp", "gboost", "tree", "logistic")
        for k in (1, 2, 3, 4, 5, 6, 8)
        for N in N_GRID
        for s in SEEDS
    ]


def exp_F():
    return [
        Run("peel", f, 64, N, s, method_kw={"residual": r})
        for r in ("lp", "perceptron")
        for f in ("par_and_thr", "mod3_and_thr", "thr_only", "code_and_weight")
        for N in (1024, 4096, 16384)
        for s in SEEDS
    ]


def exp_G():
    """Polynomial peeling: families that linear peeling provably cannot learn."""
    grid = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    runs = []
    for f in ("mod3_or_thr", "mod5_set_and_thr"):
        for n in (16, 24, 32, 48):
            for N in grid:
                for s in SEEDS:
                    runs.append(Run("peel", f, n, N, s, method_kw={"degree": 2, "max_features": 1300}))
                    runs.append(Run("peel", f, n, N, s))
                    runs.append(Run("mlp", f, n, N, s))
                    runs.append(Run("gboost", f, n, N, s))
    # parity XOR majority-of-7: degree 4 over GF(2) = the algebraic degree of
    # majority-of-7; feasible only for small n (C(n, <=4) features)
    for n in (12, 16):
        for N in grid:
            for s in SEEDS:
                runs.append(Run("peel", "par_xor_thr", n, N, s, method_kw={"degree": 4, "max_features": 2600, "primes": (2,)}))
                runs.append(Run("mlp", "par_xor_thr", n, N, s))
                runs.append(Run("gboost", "par_xor_thr", n, N, s))
    return runs


def exp_H():
    """XOR peeling: small parity XOR threshold, and the adder sum bit."""
    grid = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    return [
        Run(m, f, n, N, s, method_kw=({"xor_support": 0} if m == "peel_noxor" else {}))
        for f in ("par2_xor_thr", "adder_sum")
        for n in (32, 64, 128, 256)
        for N in grid
        for s in SEEDS
        for m in ("peel", "mlp", "gboost", "tree", "logistic")
        if N >= n
    ]


def exp_I():
    """Neural hybrid: peeling + a learned residual, where neither part alone works."""
    grid = [1024, 2048, 4096, 8192, 16384, 32768]
    variants = [({}, (32, 64, 128, 256)), ({"k_thr": 20, "weighted": True}, (64, 128, 256))]
    return [
        Run(m, "par_and_2thr", n, N, s, params=params)
        for params, ns in variants
        for n in ns
        for N in grid
        for s in SEEDS
        for m in ("peel", "peel_front", "peel_mlp", "mlp", "gboost")
    ]


def exp_E():
    """Counterexample-guided certification from few examples (sequential)."""
    import numpy as np

    from neural_circuits.hybrid import PeelLearner, certify, make_task

    path = os.path.join(OUT, "E.jsonl")
    os.makedirs(OUT, exist_ok=True)
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["family"], r["n"], r["N"], r["seed"]))
    with open(path, "a") as f:
        for fam in ("par_and_thr", "mod3_and_thr", "code_and_weight", "thr_only"):
            for n in (64, 256, 1024):
                for mult in (2, 4, 8, 16):
                    # at n = 1024 with N <= 4n the learner cannot peel anything and
                    # each refit costs ~minutes of LP time; the outcome (not proven)
                    # is already known from experiment A2, so skip those cells
                    if n == 1024 and mult <= 4:
                        continue
                    for s in SEEDS:
                        if (fam, n, mult * n, s) in done:
                            continue
                        task = make_task(fam, n, seed=s)
                        rng = np.random.default_rng(7 + s)
                        X, y = task.sample(mult * n, rng)
                        t0 = time.time()
                        rep = certify(PeelLearner(seed=s), X, y, task.truth, max_rounds=60)
                        row = {
                            "family": fam, "n": n, "N": mult * n, "seed": s,
                            "proven": rep.proven, "rounds": rep.rounds, "status": rep.status,
                            "seconds": round(time.time() - t0, 2),
                            "proof_seconds": round(rep.proof_seconds, 2),
                        }
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        print("[E]", row, flush=True)


EXPS = {"A": exp_A, "A2": exp_A2, "B": exp_B, "C": exp_C, "D": exp_D, "F": exp_F, "G": exp_G, "H": exp_H, "I": exp_I}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", help="comma list of A,A2,B,C,D,E,F or 'all'")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    names = ["A2", "D", "A", "B", "C", "F", "E"] if args.exp == "all" else args.exp.split(",")
    for name in names:
        t0 = time.time()
        if name == "E":
            exp_E()
        else:
            run_all(EXPS[name](), os.path.join(OUT, f"{name}.jsonl"), workers=args.workers)
        print(f"[{name}] finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
