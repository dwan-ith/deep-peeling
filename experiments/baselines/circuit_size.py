"""How big are the learned circuits?

Every learned (and proven) deep-peeling circuit is compiled to an
and-inverter graph (AIG: two-input ANDs plus free inverters, the usual size
metric) and its AND gates are counted.  References:

- **synthesised RTL**: the plain behavioural description (``a + b``,
  ``a * b``, ...) synthesised by yosys (``synth -noabc; aigmap``), i.e. what a
  standard open-source flow makes of the human-known design.  ABC is not
  used: inside yowasp-yosys on this machine its ABC step exits silently, so
  numbers would be missing rather than optimised.
- **original netlist** (ISCAS-85): AND gates in the cone of the outputs that
  were learned, counted in the benchmark's own AIG.

Only proven outputs are compiled; a family row reports how many there are.

    python -u experiments/baselines/circuit_size.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "circuit_size.jsonl")

from neural_circuits.hybrid.aig import AIG, FALSE, TRUE, _neg, compile_circuit  # noqa: E402
from neural_circuits.hybrid.deep import _count_args  # noqa: E402

FAMILIES = [("add", 8), ("add", 32), ("add", 128), ("sub", 8), ("mul", 4), ("mul", 6), ("mul", 8),
            ("comparator", 8), ("max", 8), ("popcount", 16), ("priority", 16)]
RTL = {
    "add": lambda w: f"module t(input [{w-1}:0] a, input [{w-1}:0] b, output [{w}:0] y); assign y = a + b; endmodule",
    "sub": lambda w: f"module t(input [{w-1}:0] a, input [{w-1}:0] b, output [{w}:0] y); assign y = {{1'b0, a}} - {{1'b0, b}}; endmodule",
    "mul": lambda w: f"module t(input [{w-1}:0] a, input [{w-1}:0] b, output [{2*w-1}:0] y); assign y = a * b; endmodule",
    "comparator": lambda w: f"module t(input [{w-1}:0] a, input [{w-1}:0] b, output [1:0] y); "
                     f"assign y = {{a == b, a > b}}; endmodule",
    "max": lambda w: f"module t(input [{w-1}:0] a, input [{w-1}:0] b, output [{w-1}:0] y); "
                     f"assign y = a > b ? a : b; endmodule",
    "popcount": lambda k: "module t(input [%d:0] x, output [4:0] y); integer i; reg [4:0] c; "
                          "always @* begin c = 0; for (i = 0; i < %d; i = i + 1) c = c + x[i]; end "
                          "assign y = c; endmodule" % (k - 1, k),
}


class _Sub:
    """An AIG view whose inputs are given literals (for circuits over pool signals)."""

    def __init__(self, g: AIG, lits):
        self.g, self.lits = g, lits

    def input(self, i):
        return self.lits[i]

    def __getattr__(self, k):
        return getattr(self.g, k)


def deep_aig(model) -> AIG:
    """Compile a DeepModel (every pool signal kind) to an AIG."""
    g = AIG(model.n_inputs if hasattr(model, "n_inputs") else model.n)
    lit = []
    for s in model.pool:
        k, a = s.kind, s.args
        if k == "input":
            lit.append(g.input(a[0]))
        elif k == "const":
            lit.append(TRUE if a[0] else FALSE)
        elif k == "product":
            lit.append(g.AND(lit[a[0]], lit[a[1]]))
        elif k == "and":
            lit.append(g.AND_all([lit[i] if p else _neg(lit[i]) for i, p in a[0]]) if a[0] else TRUE)
        elif k == "parity":
            S, b = a
            x = g.XOR_all([lit[i] for i in S]) if S else FALSE
            lit.append(_neg(x) if b else x)
        elif k == "count":
            S, bit, neg = _count_args(a)
            bits = []
            for t, i in enumerate(S):
                carry = _neg(lit[i]) if t in neg else lit[i]
                for j in range(len(bits)):
                    bits[j], carry = g.XOR(bits[j], carry), g.AND(bits[j], carry)
                bits.append(carry)
            lit.append(bits[bit] if bit < len(bits) else FALSE)
        elif k == "circuit":
            S, circ = a
            lit.append(compile_circuit(_Sub(g, [lit[i] for i in S]), circ))
        elif k == "dlist":
            acc = FALSE
            for term, leaf in reversed(a[0]):
                cond = g.AND_all([lit[i] if p else _neg(lit[i]) for i, p in term]) if term else TRUE
                if leaf[0] == "c":
                    val = TRUE if leaf[1] else FALSE
                else:
                    val = lit[leaf[1]] if leaf[2] else _neg(lit[leaf[1]])
                acc = g.MUX(cond, val, acc)
            lit.append(acc)
        else:
            raise ValueError(k)
    g.outputs = [lit[o] for o in model.outputs if o is not None]
    return g


def yosys_ands(verilog: str) -> int:
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.v")
        open(p, "w").write(verilog)
        p = p.replace(os.sep, "/")
        r = subprocess.run(["yowasp-yosys", "-p", f"read_verilog {p}; synth -flatten -top t -noabc; aigmap; "
                            "opt_clean; stat"], capture_output=True, text=True, timeout=1800)
    m = re.findall(r"(\d+)\s+\$_AND_", r.stdout)
    return int(m[-1]) if m else -1


def run_family(fam, m, N=8000, seed=0, **kw):
    from neural_circuits.hybrid.deep import DeepPeeler
    from neural_circuits.hybrid.families import get_family

    n, k, f, checker = get_family(fam, m, max_cex=32)
    X = np.random.default_rng(seed).integers(0, 2, (N, n), dtype=np.uint8)
    t0 = time.time()
    for _ in range(9):  # counterexample loop, as in certify_deep
        model = DeepPeeler(seed=seed, time_limit=600, **kw).fit(X, f(X), oracle=f)
        status, cex = checker.check(model)
        if all(v == "proven" for v in status.values()) or not cex:
            break
        X = np.vstack([X] + [c[None, :] for c in cex])
    proven = [j for j in range(k) if status.get(j) == "proven"]
    keep = [model.outputs[j] if j in proven else None for j in range(k)]
    model.outputs = keep
    g = deep_aig(model)
    if n <= 20:  # sanity: the AIG computes the proven outputs
        Xa = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
        assert (g.simulate(Xa) == f(Xa)[:, proven]).all()
    row = {"family": fam, "m": m, "variant": "signed" if kw.get("signed_counts") else "v4", "n": n, "outputs": k, "proven": len(proven),
           "learned_ands": g.size, "hidden_signals": sum(s.kind not in ("input", "const") for s in model.pool),
           "fit_seconds": round(time.time() - t0, 1)}
    row["rtl_yosys_ands"] = yosys_ands(RTL[fam](m)) if fam in RTL and len(proven) == k else None
    return row


def run_iscas(name, limit=600, seed=0):
    from neural_circuits.hybrid.deep import DeepPeeler
    from neural_circuits.hybrid.families import Z3Checker
    from neural_circuits.hybrid.iscas import read_bench

    c = read_bench(os.path.join(ROOT, "data", "external", "iscas85", f"{name}.bench"))
    X = np.random.default_rng(seed).integers(0, 2, (8000, c.n_inputs), dtype=np.uint8)
    model = DeepPeeler(seed=seed, time_limit=limit).fit(X, c.simulate(X), oracle=c.simulate)
    status, _ = Z3Checker(c.z3, timeout_ms=60_000, budget_s=300).check(model)
    proven = [j for j in range(c.n_outputs) if status.get(j) == "proven"]
    model.outputs = [model.outputs[j] if j in proven else None for j in range(c.n_outputs)]
    learned = deep_aig(model).size
    # cone of the same outputs in the original AIG
    n = c.n_inputs
    defs = {lhs >> 1: (a >> 1, b >> 1) for lhs, a, b in c.ands}
    seen, stack = set(), [c.outputs[j] >> 1 for j in proven]
    while stack:
        v = stack.pop()
        if v <= n or v in seen or v not in defs:
            continue
        seen.add(v)
        stack += list(defs[v])
    return {"circuit": name, "outputs": c.n_outputs, "proven": len(proven), "learned_ands": learned,
            "original_cone_ands": len(seen)}


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    L = ["# Size of the learned circuits", "",
         "AND gates in an and-inverter graph (inverters free). *Learned*: the proven deep-peeling circuit, "
         "compiled directly (no optimisation pass). *RTL (yosys)*: the behavioural description synthesised by "
         "yosys without ABC. *Original cone*: AND gates of the ISCAS-85 netlist that feed the same outputs. "
         "One seed, 8,000 examples.", "",
         "*v5 (signed counts)*: the same learner with `signed_counts=True`, a post-held-out change (counts "
         "with one member inverted, and parity sets shortened before carries are proposed).", "",
         "## Synthetic circuits", "",
         "| circuit | proven | hidden signals | learned ANDs | RTL (yosys) ANDs | ratio | v5 learned ANDs | v5 ratio |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    v5 = {(r["family"], r["m"]): r for r in rows if r.get("variant") == "signed" and "family" in r}
    for r in rows:
        if "family" not in r or r.get("variant", "v4") != "v4":
            continue
        ref = r.get("rtl_yosys_ands")
        ratio = f"{r['learned_ands'] / ref:.2f}" if ref and ref > 0 else "—"
        s5 = v5.get((r["family"], r["m"]))
        c5 = (f"{s5['learned_ands']} | " + (f"{s5['learned_ands'] / ref:.2f}" if ref and ref > 0 else "—")
              + ("" if s5["proven"] == s5["outputs"] else f" ({s5['proven']}/{s5['outputs']} proven)")) if s5 else "— | —"
        L.append(f"| {r['family']} {r['m']}-bit | {r['proven']}/{r['outputs']} | {r['hidden_signals']} | "
                 f"{r['learned_ands']} | {ref if ref else '—'} | {ratio} | {c5} |")
    L += ["", "## ISCAS-85 (proven outputs only)", "", "| circuit | proven | learned ANDs | original cone ANDs | ratio |",
          "|---|---:|---:|---:|---:|"]
    for r in rows:
        if "circuit" not in r:
            continue
        ratio = f"{r['learned_ands'] / r['original_cone_ands']:.2f}" if r["original_cone_ands"] else "—"
        L.append(f"| {r['circuit']} | {r['proven']}/{r['outputs']} | {r['learned_ands']} | "
                 f"{r['original_cone_ands']} | {ratio} |")
    with open(os.path.join(OUT, "CIRCUIT_SIZE.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    signed = "--signed" in sys.argv
    variant = "signed" if signed else "v4"
    if "--report-only" not in sys.argv:
        done = set()
        if os.path.exists(JSONL):
            for r in map(json.loads, filter(str.strip, open(JSONL))):
                done.add((r.get("family"), r.get("m"), r.get("variant", "v4")) if "family" in r else r["circuit"])
        only = [a for a in sys.argv[1:] if not a.startswith("--")]
        jobs = [("fam", f, m) for f, m in FAMILIES]
        if not signed:
            jobs += [("iscas", c, None) for c in ("c880", "c2670", "c7552")]
        for kind, a, b in jobs:
            key = (a, b, variant) if kind == "fam" else a
            if key in done or (only and f"{a}{b or ''}" not in only and a not in only):
                continue
            try:
                row = run_family(a, b, signed_counts=True) if (kind == "fam" and signed) else (
                    run_family(a, b) if kind == "fam" else run_iscas(a))
            except Exception as e:
                row = ({"family": a, "m": b, "variant": variant} if kind == "fam" else {"circuit": a})
                row.update({"error": f"{type(e).__name__}: {e}", "outputs": 0, "proven": 0, "learned_ands": 0,
                            "hidden_signals": 0, "original_cone_ands": 0})
            print(json.dumps(row), flush=True)
            with open(JSONL, "a") as fh:
                fh.write(json.dumps(row) + "\n")
    report()
