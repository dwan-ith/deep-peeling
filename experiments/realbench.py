"""
Evaluation protocol v2 for real benchmark circuits (ISCAS-85, EPFL).

The v4 scripts (iscas85.py, epfl.py) are kept unchanged so their numbers stay
reproducible.  This script fixes the evaluation flaws found on 9 December 2026:

* **Trivial outputs are counted apart.**  An output whose logic cone has at
  most one input is a constant, a copy or a negated copy of an input (96 of
  c2670's 140 outputs).  Headline numbers are on the *non-trivial* outputs.
* **Outputs seen in full are counted apart.**  If every assignment of an
  output's cone inputs occurs in the data the learner saw, learning it is
  synthesis from a complete table, not generalisation (EPFL cavlc, int2float,
  ctrl, dec).  Reported per output.
* **Baselines are matched.**  ``norules`` is deep peeling with the hidden-signal
  rules off but *with* the same membership-query mechanism (the v4 "single"
  baseline had neither, so two things changed at once, and it still stacked
  outputs up to depth 7).  ``flat`` is a true one-layer learner: each output is
  one threshold-modular neuron over the raw inputs (PeelLearner), trained on
  exactly the rows deep peeling saw (examples + its queries), and proved the
  same way.
* **Correctness is proved, not estimated.**  The per-output status (proven /
  refuted / proof timeout / unsolved) is stored.  Test accuracy is reported
  only as "exact on 20k fresh rows", together with how many of those outputs
  the proof refuted.
* **Time is bounded honestly.**  Fit 75% and proof 15% of the per-job limit;
  the fit's time-limit flag is now set whenever the deadline passes.  Wall and
  CPU seconds are both stored.  Several seeds (examples and learner).

    python -u experiments/realbench.py --bench iscas85 --seeds 0,1,2
    python -u experiments/realbench.py --bench epfl --only adder,ctrl
    python -u experiments/realbench.py --bench iscas85 --report-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "hybrid")
ROWS = os.path.join(OUT, "rows")  # deep peeling's training rows, reused by the flat baseline
N = 8000
LIMIT_S = 1800
FIT_FRAC, PROOF_FRAC = 0.75, 0.15
VARIANTS = ("deep", "norules", "flat")  # "split" (v5 candidate) is run on request: --variants split
SPLIT_NODE_S, SPLIT_DEPTH = 30.0, 6  # flat after deep: it trains on deep's rows

BENCH = {
    "iscas85": {"dir": "iscas85", "ext": ".bench",
                "circuits": ["c17", "c432", "c499", "c880", "c1355", "c1908", "c2670", "c3540", "c5315",
                             "c6288", "c7552"]},
    "epfl": {"dir": "epfl", "ext": ".aig",
             "circuits": ["adder", "bar", "div", "hyp", "log2", "max", "multiplier", "sin", "sqrt", "square",
                          "arbiter", "cavlc", "ctrl", "dec", "i2c", "int2float", "mem_ctrl", "priority",
                          "router", "voter"]},
}


def load(bench: str, name: str):
    b = BENCH[bench]
    path = os.path.join(ROOT, "data", "external", b["dir"], name + b["ext"])
    if b["ext"] == ".bench":
        from neural_circuits.hybrid.iscas import read_bench
        return read_bench(path)
    from neural_circuits.hybrid.aiger import read_aiger
    return read_aiger(path)


def cone_supports(c) -> list:
    """Per output: the sorted input indices (0-based) its logic cone reads."""
    n = c.n_inputs
    fan = {lhs >> 1: (a >> 1, b >> 1) for lhs, a, b in c.ands}
    res = []
    for o in c.outputs:
        stack, seen, sup = [o >> 1], set(), set()
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            if 1 <= u <= n:
                sup.add(u - 1)
            elif u in fan:
                stack += fan[u]
        res.append(sorted(sup))
    return res


def seen_in_full(X: np.ndarray, sup: list) -> bool:
    """Did every assignment of the output's cone inputs occur in X?"""
    k = len(sup)
    if k > 20 or (1 << k) > len(X):
        return False
    if k == 0:
        return True
    code = (X[:, sup].astype(np.int64) << np.arange(k)).sum(1)
    return len(np.unique(code)) == (1 << k)


def _prove_flat(models, c, n, budget_s, f):
    """Status per output for per-output PeelLearner models (None = unsolved)."""
    if n <= 20:
        from neural_circuits.hybrid.families import ExhaustiveChecker  # noqa: F401  (same standard as deep)
        idx = np.arange(1 << n, dtype=np.int64)
        st = {}
        for s in range(0, 1 << n, 1 << 16):
            X = ((idx[s:s + (1 << 16), None] >> np.arange(n)) & 1).astype(np.uint8)
            Y = f(X)
            for j, m in enumerate(models):
                if m is None:
                    st[j] = "unsolved"
                elif st.get(j) != "counterexample":
                    st[j] = "counterexample" if (m.predict(X) != Y[:, j]).any() else "proven"
        return st
    import z3
    xs = [z3.Bool(f"x{i}") for i in range(n)]
    ref = c.z3(xs)
    deadline = time.time() + budget_s
    st = {}
    for j, m in enumerate(models):
        if m is None:
            st[j] = "unsolved"
            continue
        left = int((deadline - time.time()) * 1000)
        if left <= 0:
            st[j] = "timeout"
            continue
        s = z3.Solver()
        s.set("timeout", min(60_000, left))
        s.add(m.circuit.to_z3(xs) != ref[j])
        r = s.check()
        st[j] = "proven" if r == z3.unsat else ("counterexample" if r == z3.sat else "timeout")
    return st


def one(bench: str, name: str, variant: str, seed: int, limit_s: float = LIMIT_S) -> dict:
    from neural_circuits.hybrid.deep import DeepPeeler, certify_deep
    from neural_circuits.hybrid.families import ExhaustiveChecker, Z3Checker

    c = load(bench, name)
    n, k, f = c.n_inputs, c.n_outputs, c.simulate
    sups = cone_supports(c)
    t0, c0 = time.time(), time.process_time()
    rows_path = os.path.join(ROWS, f"{bench}_{name}_s{seed}.npz")
    info = {}
    if variant in ("deep", "norules", "split"):
        checker = (ExhaustiveChecker(f, n, max_cex=1) if n <= 20
                   else Z3Checker(c.z3, timeout_ms=60_000, budget_s=limit_s * PROOF_FRAC))
        kw = {} if variant == "deep" else {"count_rule": False, "cofactor_rule": False, "products": False,
                                           "dlist_rule": False}
        X = np.random.default_rng(seed).integers(0, 2, (N, n), dtype=np.uint8)
        if variant == "split":  # v5 candidate: control splitting with deep peeling in every branch
            from neural_circuits.hybrid.split import SplitPeeler
            learner = SplitPeeler(seed=seed, time_limit=limit_s * FIT_FRAC, node_limit=SPLIT_NODE_S,
                                  max_depth=SPLIT_DEPTH)
            kw = {}
        else:
            learner = DeepPeeler(seed=seed, time_limit=limit_s * FIT_FRAC, **kw)
        r = certify_deep(learner, X, f, checker, max_rounds=0, membership=True)
        M, st = r["model"], r["status"]
        Xseen = np.asarray(M.X, dtype=np.uint8)
        if variant == "deep":
            os.makedirs(ROWS, exist_ok=True)
            np.savez_compressed(rows_path, X=Xseen)
        predict = M.predict
        info = {"membership_queries": r["membership_queries"], "depth": M.depth(),
                "split_leaves": M.leaves() if hasattr(M, "leaves") else None,
                "fit_time_limit_hit": bool(getattr(M, "timed_out", False)),
                "wide": len(r["wide_outputs"])}
    else:  # flat: one PeelLearner neuron per output, on deep peeling's rows
        from neural_circuits.hybrid.learner import PeelLearner
        if os.path.exists(rows_path):
            Xseen, rows_from = np.load(rows_path)["X"], "deep peeling's rows (examples + its queries)"
        else:
            Xseen = np.random.default_rng(seed).integers(0, 2, (N, n), dtype=np.uint8)
            rows_from = "random examples only (deep rows missing)"
        Y = f(Xseen)
        fit_deadline = t0 + limit_s * FIT_FRAC
        models, fit_cut = [], False
        for j in range(k):
            if time.time() > fit_deadline:
                fit_cut = True
                models.append(None)
                continue
            m = PeelLearner(fallback="none", seed=seed).fit(Xseen, Y[:, j])
            models.append(m if m.exact else None)
        st = _prove_flat(models, c, n, limit_s * PROOF_FRAC, f)

        def predict(Xq):
            out = np.zeros((len(Xq), k), dtype=np.uint8)
            for j, m in enumerate(models):
                if m is not None:
                    out[:, j] = m.predict(Xq)
            return out
        info = {"rows_from": rows_from, "fit_time_limit_hit": fit_cut}
    Xt = np.random.default_rng(10_000 + seed).integers(0, 2, (20000, n), dtype=np.uint8)
    exact_test = (predict(Xt) == f(Xt)).all(0)
    status = [st[j] for j in range(k)]
    trivial = [len(s) <= 1 for s in sups]
    full = [seen_in_full(Xseen, s) for s in sups]
    return {"bench": bench, "circuit": name, "variant": variant, "seed": seed, "protocol": "v2",
            "n_inputs": n, "n_outputs": k, "gates": len(c.ands), "N": N, "rows_seen": int(len(Xseen)),
            "status": status, "support": [len(s) for s in sups], "trivial": trivial, "seen_in_full": full,
            "proven": status.count("proven"), "refuted": status.count("counterexample"),
            "proof_timeouts": status.count("timeout"),
            "nontrivial_outputs": k - sum(trivial),
            "proven_nontrivial": sum(s == "proven" and not t for s, t in zip(status, trivial)),
            "proven_nontrivial_not_full": sum(s == "proven" and not t and not u
                                              for s, t, u in zip(status, trivial, full)),
            "exact_on_test": int(exact_test.sum()),
            "exact_on_test_but_refuted": int(sum(e and s == "counterexample" for e, s in zip(exact_test, status))),
            "seconds": round(time.time() - t0, 1), "cpu_seconds": round(time.process_time() - c0, 1), **info}


def jsonl(bench: str) -> str:
    return os.path.join(OUT, f"{bench}_v2.jsonl")


def report(bench: str):
    p = jsonl(bench)
    rows = [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
    by = {}
    for r in rows:
        by.setdefault((r["circuit"], r["variant"]), []).append(r)

    def cell(rs, key, total_key):
        good = [r for r in rs if not r.get("error")]
        if not good:
            return (rs[0].get("error", "—") if rs else "—")
        vals = sorted(r[key] for r in good)
        tot = good[0][total_key]
        v = f"{vals[0]}" if vals[0] == vals[-1] else f"{vals[0]}–{vals[-1]}"
        return f"{v}/{tot}" + ("" if len(good) == len(rs) else f" ({len(rs) - len(good)} failed)")

    L = [f"# {bench}: evaluation protocol v2", "",
         f"{N:,} random examples per seed + membership queries. Outputs whose cone has <= 1 input "
         "(constants and copies) are *trivial* and left out of the main columns. 'not seen in full' also leaves "
         "out outputs whose every cone-input assignment occurred in the learner's rows. **deep** = deep peeling; "
         "**norules** = same learner and queries, hidden-signal rules off; **flat** = one threshold-modular "
         "neuron per output over the inputs, trained on deep's rows. 'proven' is a Z3 proof or a check of every "
         f"input. Ranges are over seeds. {LIMIT_S // 60}-minute limit per job (fit 75%, proof 15%).", "",
         "| circuit | inputs | outputs | trivial | deep: proven non-trivial | deep: not seen in full | "
         "norules: proven non-trivial | flat: proven non-trivial | deep: refuted | deep: proof timeouts | "
         "deep: fit hit limit | seeds |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in BENCH[bench]["circuits"]:
        d = by.get((name, "deep"), [])
        if not d:
            continue
        g = [r for r in d if not r.get("error")]
        base = g[0] if g else {}
        L.append(f"| {name} | {base.get('n_inputs', '')} | {base.get('n_outputs', '')} | "
                 f"{base.get('n_outputs', 0) - base.get('nontrivial_outputs', 0) if g else ''} | "
                 f"**{cell(d, 'proven_nontrivial', 'nontrivial_outputs')}** | "
                 f"{cell(d, 'proven_nontrivial_not_full', 'nontrivial_outputs')} | "
                 f"{cell(by.get((name, 'norules'), []), 'proven_nontrivial', 'nontrivial_outputs')} | "
                 f"{cell(by.get((name, 'flat'), []), 'proven_nontrivial', 'nontrivial_outputs')} | "
                 f"{sum(r['refuted'] for r in g)} | {sum(r['proof_timeouts'] for r in g)} | "
                 f"{sum(bool(r.get('fit_time_limit_hit')) for r in g)}/{len(d)} | {len(d)} |")
    with open(os.path.join(OUT, f"{bench.upper()}_V2.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=sorted(BENCH), required=True)
    ap.add_argument("--one", nargs=3, metavar=("CIRCUIT", "VARIANT", "SEED"))
    ap.add_argument("--only", default="")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--limit", type=int, default=LIMIT_S)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    LIMIT_S = a.limit
    if a.one:
        print(json.dumps(one(a.bench, a.one[0], a.one[1], int(a.one[2]), a.limit)))
        sys.exit(0)
    if not a.report_only:
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from _resources import is_oom, wait_for_memory

        os.makedirs(OUT, exist_ok=True)
        done = set()
        if os.path.exists(jsonl(a.bench)):
            done = {(r["circuit"], r["variant"], r["seed"]) for r in map(json.loads, filter(str.strip,
                                                                                           open(jsonl(a.bench))))}
        names = a.only.split(",") if a.only else BENCH[a.bench]["circuits"]
        seeds = [int(s) for s in a.seeds.split(",")]
        variants = a.variants.split(",")
        lock = threading.Lock()
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        hard = int(a.limit * 1.1) + 60  # the job enforces its own budget; this only catches hangs

        def job(name, variant, seed):
            t0 = time.time()
            for attempt in (1, 2):  # retry once after an out-of-memory crash
                with lock:
                    wait_for_memory(4.0, log=lambda s: print(s, flush=True))
                    p = subprocess.Popen([sys.executable, "-W", "ignore", os.path.abspath(__file__), "--bench",
                                          a.bench, "--limit", str(a.limit), "--one", name, variant, str(seed)],
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT, env=env)
                    time.sleep(10)
                try:
                    out, err = p.communicate(timeout=hard)
                    lines = [l for l in out.splitlines() if l.startswith("{")]
                    row = json.loads(lines[-1]) if lines else {"error": "crashed: " + err[-300:]}
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.communicate()
                    row = {"error": f"hard timeout ({hard} s)"}
                row.update({"bench": a.bench, "circuit": name, "variant": variant, "seed": seed})
                if not is_oom(row.get("error", "")):
                    break
                row["resource_failure"] = True
            with lock:
                with open(jsonl(a.bench), "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"[{a.bench}] {name} {variant} s{seed}: non-trivial proven "
                      f"{row.get('proven_nontrivial')}/{row.get('nontrivial_outputs')} {row.get('error', '')} "
                      f"({time.time() - t0:.0f}s)", flush=True)

        # deep runs first for every (circuit, seed): flat reads deep's rows
        todo = [(nm, v, s) for v in variants for s in seeds for nm in names if (nm, v, s) not in done]
        first = [t for t in todo if t[1] != "flat"]
        later = [t for t in todo if t[1] == "flat"]
        for batch in (first, later):
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                for fut in [ex.submit(job, *t) for t in batch]:
                    fut.result()
    report(a.bench)
