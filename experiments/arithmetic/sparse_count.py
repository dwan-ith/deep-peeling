"""Shuffled adder trials. The learner only receives X and Y. One final vector miter."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import z3

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neural_circuits.hybrid.deep import arithmetic
from neural_circuits.hybrid.sparse_count import fit, sufficient_rows


def trial(w, seed, n, epfl=None, export=None):
    rng = np.random.default_rng(seed)
    pin, pout = rng.permutation(2*w), rng.permutation(w+1)
    X = rng.integers(0, 2, (n, 2*w), dtype=np.uint8)
    _, _, f, ref = arithmetic("add", w)
    if epfl is not None:
        f, ref = epfl.simulate, epfl.z3
    Y = f(X[:, pin])[:, pout]
    start = time.perf_counter()
    model = fit(X, Y, forest=epfl is not None)
    elapsed = time.perf_counter() - start
    status = "incomplete"
    if model.solved == w + 1:
        assert np.array_equal(model.predict(X), Y)
        xs = [z3.Bool(f"x{i}") for i in range(2*w)]
        target = ref([xs[i] for i in pin])
        hyp = model.z3_outputs(xs)
        solver = z3.Solver()
        solver.set(timeout=15000)
        solver.add(z3.Or([h != target[j] for h, j in zip(hyp, pout, strict=True)]))
        if export is not None:
            export.write_text(f"; width={w} seed={seed} rows={n} epfl={epfl is not None}\n"
                              "; SAT means a mismatching output exists. Expected unsat.\n"
                              + solver.to_smt2(), encoding="utf-8")
        result = solver.check()
        status = "proven" if result == z3.unsat else "refuted" if result == z3.sat else "unknown"
    return dict(width=w, seed=seed, rows=n, sufficient_99=sufficient_rows(w),
                source="epfl_adder_forest" if epfl is not None else "synthetic_chain",
                fitted=model.solved, status=status, fit_s=round(elapsed, 4),
                total_s=round(time.perf_counter()-start, 4), numpy=np.__version__, z3=z3.get_version_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="32,128,256,512")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--rows", default="bound")
    ap.add_argument("--epfl", action="store_true")
    ap.add_argument("--export", type=Path, help="Fresh SMT2 file for a single complete hypothesis")
    args = ap.parse_args()
    if args.export and (args.export.exists() or "," in args.seeds or "," in args.rows
                        or (not args.epfl and "," in args.widths)):
        ap.error("choose a new path and a single width, seed and row count")
    epfl = None
    if args.epfl:
        from neural_circuits.hybrid.aiger import read_aiger
        epfl = read_aiger(str(Path(__file__).resolve().parents[2] / "data/external/epfl/adder.aig"))
    for w in ([epfl.n_inputs // 2] if epfl else map(int, args.widths.split(","))):
        for seed in map(int, args.seeds.split(",")):
            for size in args.rows.split(","):
                print(json.dumps(trial(w, seed, sufficient_rows(w) if size == "bound" else int(size),
                                       epfl, args.export)), flush=True)
