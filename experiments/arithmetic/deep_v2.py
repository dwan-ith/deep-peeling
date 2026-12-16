"""
Deep peeling, version 2 (GOAL.md criteria 1 and 3).

Changes from v1, each answering a problem in the critical review:

* **Solver-checked identity.** Rare hidden signals are no longer merged with
  constants (the 6-bit multiplier bug).
* **Membership queries.** With ``membership=True`` the learner may run the
  black box on inputs it chooses. The reference circuit is then used *only* for
  the final proof; equivalence-query counterexamples are counted separately,
  and the target is zero.
* **No wide shallow fits unless nothing else works.** These are flagged.
* **Spectral cofactoring:** a generic source of hidden *select* signals for
  control logic (multiplexers, shifters, comparators, priority).
* **Robustness:** several seeds, shuffled input and output order, and sample
  sweeps.
* **Ablations:** each rule switched off in turn.

    python -u experiments/arithmetic/deep_v2.py --suite core
    python -u experiments/arithmetic/deep_v2.py --report-only

Rows go to results/hybrid/deep_v4.jsonl as soon as each job finishes.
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
JSONL = os.path.join(OUT, "deep_v4.jsonl")

ARITH = [("add", 8, 2000), ("add", 32, 4000), ("add", 128, 8000), ("sub", 8, 4000),
         ("mul", 4, 2000), ("mul", 6, 4000), ("mul", 8, 8000), ("max", 4, 2000), ("max", 8, 4000)]
CONTROL = [("hamming", 4, 2000), ("decoder", 4, 2000), ("vote", 5, 4000), ("popcount", 16, 4000),
           ("comparator", 8, 4000), ("priority", 16, 4000), ("shifter", 8, 4000), ("shifter", 16, 8000)]
ABLATE = [("add", 32, 4000), ("mul", 6, 4000), ("shifter", 8, 4000), ("max", 4, 2000), ("priority", 16, 4000),
          ("comparator", 8, 4000)]
ABLATIONS = {
    "full": {},
    "no count rule": {"count_rule": False},
    "no cofactoring": {"cofactor_rule": False},
    "no decision lists": {"dlist_rule": False},
    "no control rules": {"cofactor_rule": False, "dlist_rule": False},
    "no products": {"products": False},
    "no solver check": {"solver_check": False},
    "single layer only": {"count_rule": False, "cofactor_rule": False, "products": False, "dlist_rule": False},
}


def _spec(fam, m, N, seed=0, membership=True, order=None, ablation="full"):
    return {"family": fam, "m": m, "N": N, "seed": seed, "membership": membership,
            "order": order, "ablation": ablation}


SUITES = {
    # every family, 3 seeds, random examples + membership queries
    "core": [_spec(f, m, N, s) for f, m, N in ARITH + CONTROL for s in (0, 1, 2)],
    # the same without any queries: random examples only (equivalence cex allowed)
    "passive": [_spec(f, m, N, 0, membership=False) for f, m, N in ARITH + CONTROL],
    # shuffled input positions and output order
    "order": [_spec(f, m, N, 0, order=o) for f, m, N in [("add", 32, 4000), ("mul", 6, 4000),
                                                         ("shifter", 8, 4000), ("max", 4, 2000),
                                                         ("comparator", 8, 4000)]
              for o in (1, 2, 3)],
    # examples needed
    "sweep": [_spec(f, m, N, s) for f, m in [("add", 32), ("mul", 6), ("shifter", 8)]
              for N in (256, 512, 1024, 2048, 4096) for s in (0, 1, 2)],
    "ablate": [_spec(f, m, N, 0, ablation=a) for f, m, N in ABLATE for a in ABLATIONS],
}


def key(spec):
    return json.dumps(spec, sort_keys=True)


def run(spec, max_rounds=8):
    from neural_circuits.hybrid.deep import DeepPeeler, certify_deep
    from neural_circuits.hybrid.families import ExhaustiveChecker, Z3Checker, get_family
    from neural_circuits.hybrid.deep import arithmetic

    fam, m, N, seed = spec["family"], spec["m"], spec["N"], spec["seed"]
    n, k, f, checker = get_family(fam, m, max_cex=32)
    if spec["order"]:
        rng = np.random.default_rng(1000 + spec["order"])
        pin, pout = rng.permutation(n), rng.permutation(k)
        inv = np.argsort(pin)
        f0 = f
        f = lambda Z, f0=f0, inv=inv, pout=pout: f0(Z[:, inv])[:, pout]
        if isinstance(checker, ExhaustiveChecker):
            checker = ExhaustiveChecker(f, n, max_cex=32)
        else:  # permute the z3 reference the same way
            _, _, _, z3ref = arithmetic(fam, m)
            # shuffled input j is original input pin[j], so original input i is xs[inv[i]]
            def ref(xs, z3ref=z3ref, inv=inv, pout=pout):
                outs = z3ref([xs[int(inv[i])] for i in range(n)])
                return [outs[int(p)] for p in pout]

            checker = Z3Checker(ref)
    X = np.random.default_rng(seed).integers(0, 2, (N, n), dtype=np.uint8)
    tl = float(os.environ.get("NC_FIT_LIMIT", "0")) or None  # v4: stop fitting, keep what was learned
    learner = DeepPeeler(seed=seed, time_limit=tl, **ABLATIONS[spec["ablation"]])
    t0 = time.time()
    r = certify_deep(learner, X, f, checker, max_rounds=max_rounds, membership=spec["membership"])
    M = r["model"]
    Xt = np.random.default_rng(seed + 1).integers(0, 2, (20000, n), dtype=np.uint8)
    acc = (M.predict(Xt) == f(Xt)).mean(0)
    return dict(spec, n_inputs=n, n_outputs=k, solved=M.solved,
                proven=sum(v == "proven" for v in r["status"].values()), proven_all=r["proven"],
                equivalence_cex=r["queries"], membership_queries=r["membership_queries"],
                wide_outputs=r["wide_outputs"], depth=M.depth(), pool=len(M.pool),
                min_test_acc=float(acc.min()), seconds=round(time.time() - t0, 1),
                fit_time_limit_hit=bool(getattr(M, "timed_out", False)),
                how=sorted({e.get("how", "") for e in M.log if "output" in e}),
                steps=[e["how"] for e in M.log if "output" not in e][:12])


def report():
    from collections import defaultdict

    rows = []
    for l in open(JSONL):
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:  # two runners append to the same file
            pass
    rows = [r for r in rows if not r.get("error")]
    L = ["# Deep peeling v2", "",
         "Proven = exact on every input (Z3, or exhaustive check for <= 20 inputs), checked once at the end. "
         "Membership queries = inputs chosen by the learner and labelled by running the black box. "
         "Equivalence cex = counterexamples taken from the reference circuit (the goal is 0).", ""]

    def table(sel, title, cols):
        L.extend([f"## {title}", "", "| " + " | ".join(c for c, _ in cols) + " |",
                  "|" + "---|" * len(cols)])
        for r in sel:
            L.append("| " + " | ".join(str(fn(r)) for _, fn in cols) + " |")
        L.append("")

    base = [("circuit", lambda r: f"{r['family']} {r['m']}"), ("inputs", lambda r: r["n_inputs"]),
            ("outputs", lambda r: r["n_outputs"]), ("N", lambda r: r["N"])]

    core = [r for r in rows if r["ablation"] == "full" and not r["order"] and r["membership"]
            and (r["family"], r["m"], r["N"]) in {(f, m, N) for f, m, N in ARITH + CONTROL}]
    g = defaultdict(list)
    for r in core:
        g[(r["family"], r["m"], r["N"])].append(r)
    agg = []
    for (f, m, N), rs in g.items():
        agg.append({"family": f, "m": m, "N": N, "n_inputs": rs[0]["n_inputs"], "n_outputs": rs[0]["n_outputs"],
                    "seeds": len(rs), "all_proven": sum(r["proven_all"] for r in rs),
                    "proven": "/".join(str(r["proven"]) for r in rs),
                    "eq": "/".join(str(r["equivalence_cex"]) for r in rs),
                    "mq": "/".join(str(r["membership_queries"]) for r in rs),
                    "wide": sum(len(r["wide_outputs"]) for r in rs),
                    "sec": "/".join(str(r["seconds"]) for r in rs)})
    table(agg, "All circuits, 3 seeds, random examples + membership queries",
          base + [("seeds fully proven", lambda r: f"{r['all_proven']}/{r['seeds']}"),
                  ("outputs proven per seed", lambda r: r["proven"]),
                  ("equivalence cex per seed", lambda r: r["eq"]),
                  ("membership queries per seed", lambda r: r["mq"]),
                  ("wide fits", lambda r: r["wide"]), ("seconds per seed", lambda r: r["sec"])])
    passive = [r for r in rows if r["ablation"] == "full" and not r["order"] and not r["membership"]]
    table(passive, "Random examples only (no membership queries)",
          base + [("proven", lambda r: f"{r['proven']}/{r['n_outputs']}"),
                  ("equivalence cex", lambda r: r["equivalence_cex"]), ("seconds", lambda r: r["seconds"])])
    order = [r for r in rows if r["order"]]
    table(order, "Shuffled input positions and output order",
          base + [("shuffle", lambda r: r["order"]), ("proven", lambda r: f"{r['proven']}/{r['n_outputs']}"),
                  ("equivalence cex", lambda r: r["equivalence_cex"]),
                  ("membership queries", lambda r: r["membership_queries"]), ("seconds", lambda r: r["seconds"])])
    sweep = [r for r in rows if r["ablation"] == "full" and not r["order"] and r["membership"]
             and (r["family"], r["m"]) in {("add", 32), ("mul", 6), ("shifter", 8)} and r["N"] <= 4096]
    sg = defaultdict(list)
    for r in sweep:
        sg[(r["family"], r["m"], r["N"])].append(r)
    table([{"k": k, "rs": v} for k, v in sorted(sg.items())], "Examples needed (3 seeds)",
          [("circuit", lambda r: f"{r['k'][0]} {r['k'][1]}"), ("N", lambda r: r["k"][2]),
           ("seeds fully proven", lambda r: f"{sum(x['proven_all'] for x in r['rs'])}/{len(r['rs'])}"),
           ("equivalence cex", lambda r: "/".join(str(x["equivalence_cex"]) for x in r["rs"])),
           ("membership queries", lambda r: "/".join(str(x["membership_queries"]) for x in r["rs"]))])
    abl = [r for r in rows if not r["order"] and r["membership"] and r["seed"] == 0
           and (r["family"], r["m"], r["N"]) in set(ABLATE)]
    table(sorted(abl, key=lambda r: (r["family"], r["m"], list(ABLATIONS).index(r["ablation"]))),
          "Ablations (seed 0, membership queries on)",
          base[:1] + [("variant", lambda r: r["ablation"]), ("proven", lambda r: f"{r['proven']}/{r['n_outputs']}"),
                      ("equivalence cex", lambda r: r["equivalence_cex"]),
                      ("wide fits", lambda r: len(r["wide_outputs"])), ("seconds", lambda r: r["seconds"])])
    with open(os.path.join(OUT, "DEEP_V4.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="core")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--limit", type=int, default=1200, help="seconds per job")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=3, help="jobs run at the same time")
    a = ap.parse_args()
    if a.one:
        try:
            print(json.dumps(run(json.loads(a.one))))
        except Exception as e:
            import traceback

            print(json.dumps(dict(json.loads(a.one), error=f"{type(e).__name__}: {e}",
                                  trace=traceback.format_exc()[-800:])))
        sys.exit(0)
    if not a.report_only:
        os.makedirs(OUT, exist_ok=True)
        done = set()
        if os.path.exists(JSONL):
            for l in open(JSONL):
                if l.strip():
                    r = json.loads(l)
                    done.add(key({k: r.get(k) for k in ("family", "m", "N", "seed", "membership", "order", "ablation")}))
        import subprocess
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from experiments._resources import is_oom, wait_for_memory

        lock = threading.Lock()
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   NC_FIT_LIMIT=str(int(a.limit * 0.8)))

        def job(suite, spec):
            t0 = time.time()
            for attempt in (1, 2):  # retry once after an out-of-memory crash
                with lock:  # one launch at a time, after checking headroom
                    wait_for_memory(3.0, log=lambda s: print(s, flush=True))
                    p = subprocess.Popen([sys.executable, "-W", "ignore", os.path.abspath(__file__), "--one",
                                          key(spec)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                         cwd=ROOT, env=env)
                    time.sleep(5)  # let it allocate before the next headroom check
                try:  # each job in its own process with a time limit; a timeout is a result
                    out, err = p.communicate(timeout=a.limit)
                    lines = [l for l in out.splitlines() if l.startswith("{")]
                    row = json.loads(lines[-1]) if lines else dict(spec, error="crashed: " + err[-400:])
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.communicate()
                    row = dict(spec, error=f"timeout ({a.limit // 60} min)", timeout=True)
                if not is_oom(row.get("error", "") + row.get("trace", "")):
                    break
                row["resource_failure"] = True  # machine out of memory: not a method result
            with lock:
                with open(JSONL, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"[v4:{suite}] {spec['family']} {spec['m']} N={spec['N']} seed={spec['seed']} "
                      f"mem={spec['membership']} order={spec['order']} {spec['ablation']}: "
                      f"{row.get('proven')}/{row.get('n_outputs')} proven, eq-cex {row.get('equivalence_cex')}, "
                      f"mq {row.get('membership_queries')}, {time.time() - t0:.0f}s {row.get('error', '')}", flush=True)

        todo = []
        for suite in a.suite.split(","):
            for spec in SUITES[suite]:
                if key(spec) not in done:
                    done.add(key(spec))
                    todo.append((suite, spec))
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for fut in [ex.submit(job, su, sp) for su, sp in todo]:
                fut.result()
    report()
