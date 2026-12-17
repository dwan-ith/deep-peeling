"""Same shuffled black box and terminal proof as shared_suite.py, with two more
arms: the joint learner alone (v4 + control split + decomposition, no front
end) and the unified learner (shared-probe front end, joint fallback,
counterexample repair on refuted front-end answers). No arm sees solver
feedback except through its own repair loop, and every arm is charged for
every row it sends, including repeats.
"""
import json
import time
from pathlib import Path

import numpy as np
import z3

from neural_circuits.hybrid.aiger import read_aiger
from neural_circuits.hybrid.iscas import read_bench
from neural_circuits.hybrid.joint import DecompPeeler
from neural_circuits.hybrid.unified import UnifiedLearner
from .shared_suite import compare as compare_old


def _z3_outputs_joint(J, xs, k):
    return [J.z3_output(o, xs) if J.covered(o) else None for o in range(k)]


def check(z3_outputs, xs, target, timeout_ms=500):
    solver = z3.Solver()
    solver.set(timeout=timeout_ms)
    states = []
    for candidate, ref in zip(z3_outputs, target, strict=True):
        states.append("abstain" if candidate is None else str(solver.check(candidate != ref)))
    return states


def compare(n, ask, xs, target, seed, time_limit=60.0):
    k = len(target)
    yield from compare_old(n, ask, xs, target, seed)

    t0 = time.time()
    J = DecompPeeler(lambda X: ask(X), n, k, seed=seed, time_limit=time_limit)
    try:
        J.fit()
    except Exception as exc:  # a crashed arm counts as a non-result, not a crashed sweep
        yield dict(arm="joint", seed=seed, rows=0, proof="z3", states=["error"] * k,
                   error=repr(exc), exact=0, total=k, elapsed=round(time.time() - t0, 1))
    else:
        states = check(_z3_outputs_joint(J, xs, k), xs, target)
        yield dict(arm="joint", seed=seed, rows=int(sum(J.queries.values())), proof="z3", states=states,
                   exact=states.count("unsat"), total=k, elapsed=round(time.time() - t0, 1),
                   stats=J.stats())

    t0 = time.time()
    U = UnifiedLearner(ask, n, k, seed=seed, time_limit=time_limit)
    try:
        U.fit()
    except Exception as exc:
        yield dict(arm="unified", seed=seed, rows=0, proof="z3", states=["error"] * k,
                   error=repr(exc), exact=0, total=k, elapsed=round(time.time() - t0, 1))
        return
    states = check(U.z3_outputs(xs), xs, target)
    yield dict(arm="unified", seed=seed, rows=U.stats()["queries_total"], proof="z3", states=states,
               exact=states.count("unsat"), total=k, elapsed=round(time.time() - t0, 1),
               stats=U.stats())


def run(p, seed, time_limit=60.0):
    aig = (read_aiger if p.suffix == ".aig" else read_bench)(str(p))
    n = aig.n_inputs
    if n > 256 or aig.n_outputs > 256 or len(aig.ands) > 12000:
        return
    rng = np.random.default_rng([seed, 937])
    pin = rng.permutation(n)
    order = rng.permutation(aig.n_outputs)

    def ask(x):
        return aig.simulate(x[:, pin])[:, order]

    xs = [z3.Bool(f"x{i}") for i in range(n)]
    ref = aig.z3([xs[i] for i in pin])
    for row in compare(n, ask, xs, [ref[i] for i in order], seed, time_limit=time_limit):
        yield dict(circuit=p.stem, n=n, k=aig.n_outputs, **row)


if __name__ == "__main__":
    import sys

    limit = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    for folder, pattern in [("iscas85", "*.bench"), ("epfl", "*.aig"), ("itc99", "*.bench")]:
        for p in sorted((Path("data/external") / folder).glob(pattern)):
            if p.stat().st_size > 500000:
                continue
            for row in run(p, 0, time_limit=limit):
                print(json.dumps(row, default=str), flush=True)
