"""Reference-only diagnosis of a seen .bench circuit; never a learner input.

Print simplified output cones and sampled flip sensitivities under fixed
controls. This is a development diagnostic, not a learning benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import z3
from z3.z3util import get_vars

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from neural_circuits.hybrid.iscas import read_bench


def diagnose(path, fixed, bases=256, seed=0):
    c = read_bench(str(path))
    xs = [z3.Bool(f"x{i}") for i in range(c.n_inputs)]
    local = [z3.BoolVal(bool(fixed[i])) if i in fixed else x for i, x in enumerate(xs)]
    expressions = [z3.simplify(e) for e in c.z3(local)]
    X = np.random.default_rng(seed).integers(0, 2, (bases, c.n_inputs), dtype=np.uint8)
    for i, v in fixed.items():
        X[:, i] = v
    Y = c.simulate(X)
    influence = np.zeros((c.n_inputs, c.n_outputs))
    for i in range(c.n_inputs):
        if i in fixed:
            continue
        Q = X.copy()
        Q[:, i] ^= 1
        influence[i] = (c.simulate(Q) != Y).mean(0)
    outputs = []
    for j, e in enumerate(expressions):
        support = sorted(int(str(v)[1:]) for v in get_vars(e))
        outputs.append({"index": j, "name": c.output_names[j],
                        "simplified_support": support,
                        "expression": e.sexpr() if len(support) <= 5 else None,
                        "influence": {str(i): float(influence[i, j]) for i in
                                      np.argsort(-influence[:, j]) if influence[i, j] > 0}})
    return {"purpose": "seen-reference diagnosis, not a learning result",
            "circuit": c.name, "seed": seed, "bases": bases,
            "fixed": fixed, "outputs": outputs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--circuit", default="c880")
    ap.add_argument("--fixed", default="49=0,50=0,51=0,52=0,53=0")
    ap.add_argument("--bases", type=int, default=256)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--probe", action="store_true", help="Short cofactor-learning check, not full-circuit evaluation")
    args = ap.parse_args()
    fixed = {int(i): int(v) for i, v in (p.split("=") for p in args.fixed.split(",") if p)}
    result = diagnose(ROOT / "data/external/iscas85" / (args.circuit + ".bench"), fixed, args.bases)
    if args.probe:
        from neural_circuits.hybrid.split import SplitPeeler
        from neural_circuits.hybrid.families import Z3Checker
        c = read_bench(str(ROOT / "data/external/iscas85" / (args.circuit + ".bench")))
        def f(X):
            Q = X.copy()
            for i, v in fixed.items():
                Q[:, i] = v
            return c.simulate(Q)
        def ref(xs):
            return c.z3([z3.BoolVal(bool(fixed[i])) if i in fixed else x for i, x in enumerate(xs)])
        X = np.random.default_rng(0).integers(0, 2, (4000, c.n_inputs), dtype=np.uint8)
        model = SplitPeeler(max_depth=0, node_limit=2, time_limit=15,
                            conjunction_rule=True).fit(X, f(X), oracle=f)
        statuses, _ = Z3Checker(ref, timeout_ms=2000, budget_s=10).check(model)
        result["cofactor_probe"] = {"status": statuses, "queries": model.queries,
                                    "log": model.log, "training_examples": len(X),
                                    "note": "Known controls fixed using seen reference; not black-box control discovery; no timing claim"}
        print("cofactor proof:", statuses)
    payload = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    for row in result["outputs"]:
        print(f"y{row['index']} ({row['name']}): support={row['simplified_support']} "
              f"expression={row['expression']}")
