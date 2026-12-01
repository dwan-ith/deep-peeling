"""
Benchmark harness for the threshold-modular experiments.

One *run* = (method, family, n, N, seed): draw N training examples, fit,
measure accuracy on fresh test examples, and -- when the method returns an
exact circuit -- prove or refute equivalence with the ground truth by Z3.

Runs are executed in a process pool and appended to a JSONL file as they
finish, so a long sweep can be inspected (or resumed) at any point.

Success criterion used for "samples to success": test accuracy >= 0.99 on
20 000 fresh examples.  Exact recovery (a Z3 proof) is reported separately
and is only possible for methods that output circuits.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

SUCCESS_ACC = 0.99
TEST_N = 20_000

# Compute budgets for the gradient-trained baselines (stated in every report)
BUDGETS = {"mlp": 3000, "dlgn": 2000, "peel_mlp": 3000}
DLGN_KW = {"width": 512, "layers": 4}


@dataclass
class Run:
    method: str
    family: str
    n: int
    N: int
    seed: int
    params: Dict = field(default_factory=dict)  # family parameters (e.g. k_mod)
    noise: float = 0.0  # label noise rate on the training set
    method_kw: Dict = field(default_factory=dict)
    prove: bool = True

    def key(self) -> str:
        return json.dumps(
            [self.method, self.family, self.n, self.N, self.seed, self.params, self.noise, self.method_kw],
            sort_keys=True,
        )


def execute(run: Run) -> Dict:
    """Execute one run (top-level so it pickles into worker processes)."""
    from .baselines import METHODS
    from .circuit import check_equivalence
    from .tasks import make_task

    task = make_task(run.family, run.n, seed=run.seed, **run.params)
    rng = np.random.default_rng(1_000_003 * run.seed + run.N)
    X, y = task.sample(run.N, rng)
    if run.noise > 0:
        flip = rng.random(run.N) < run.noise
        y = (y ^ flip).astype(np.uint8)
    Xt, yt = task.sample(TEST_N, np.random.default_rng(99 + run.seed))

    kw = dict(run.method_kw)
    if run.method in BUDGETS:
        kw.setdefault("budget", BUDGETS[run.method])
    if run.method == "dlgn":
        for k, v in DLGN_KW.items():
            kw.setdefault(k, v)
    t0 = time.time()
    try:
        predict = METHODS[run.method](X, y, seed=run.seed, **kw)
        err = None
    except Exception as e:  # a crashed baseline is a failed run, not a crashed sweep
        predict, err = None, f"{type(e).__name__}: {e}"
    fit_s = time.time() - t0
    out = asdict(run)
    out.update(fit_seconds=round(fit_s, 3), error=err, prediction=task.prediction)
    if predict is None:
        out.update(test_acc=None, success=False, exact=False, proven=None)
        return out
    acc = float((predict(Xt) == yt).mean())
    out.update(test_acc=acc, success=acc >= SUCCESS_ACC)
    model = getattr(predict, "model", None)
    if model is not None:
        out["exact"] = bool(model.exact)
        out["chosen"] = model.info.get("chosen")
        if model.exact:
            out["circuit"] = model.describe()
            out["size"] = model.circuit.size()
            if run.prove:
                eq = check_equivalence(model.circuit, task.truth, timeout_ms=120_000)
                out["proven"] = eq.status == "equivalent"
                out["proof_status"] = eq.status
                out["proof_seconds"] = round(eq.seconds, 3)
            else:
                out["proven"] = None
        else:
            out["proven"] = False
    else:
        out["exact"] = False
        out["proven"] = None
    return out


def _done_keys(path: str) -> set:
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                keys.add(Run(**{k: r[k] for k in Run.__dataclass_fields__}).key())
    return keys


def _worker_init():
    # One thread per worker: libraries such as scikit-learn's gradient
    # boosting otherwise start one OpenMP thread per core in *every* worker,
    # which oversubscribes the machine and can exhaust memory.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def _feasible(run: Run) -> bool:
    """False when the task cannot exist at this width (e.g. needs more
    distinct relevant inputs than n); such runs are skipped, not failed."""
    from .tasks import make_task

    try:
        make_task(run.family, run.n, seed=run.seed, **run.params)
        return True
    except ValueError:
        return False


def run_all(runs: Sequence[Run], out_path: str, *, workers: int = 10, log_every: int = 25) -> None:
    """Execute ``runs`` in parallel, appending results to ``out_path``.

    Runs already present in the file are skipped, so a sweep can be resumed.
    If a worker process dies, the pool is rebuilt and the unfinished runs are
    retried; a crash is never written down as a result.
    """
    from concurrent.futures.process import BrokenProcessPool

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = _done_keys(out_path)
    todo = [r for r in runs if r.key() not in done and _feasible(r)]
    print(f"[bench] {len(runs)} runs, {len(runs) - len(todo)} done or infeasible, {len(todo)} to go -> {out_path}", flush=True)
    t0 = time.time()
    finished = 0
    for attempt in range(4):
        if not todo:
            return
        retry: List[Run] = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool, open(out_path, "a") as f:
            futs = {pool.submit(execute, r): r for r in todo}
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                except BrokenProcessPool:
                    retry.append(futs[fut])
                    continue
                f.write(json.dumps(res) + "\n")
                f.flush()
                finished += 1
                if finished % log_every == 0:
                    print(f"[bench] {finished} done, {time.time() - t0:.0f}s", flush=True)
        if retry:
            print(f"[bench] worker pool broke; retrying {len(retry)} runs with {max(1, workers // 2)} workers", flush=True)
            workers = max(1, workers // 2)
        todo = retry
    if todo:
        print(f"[bench] giving up on {len(todo)} runs after repeated worker crashes", flush=True)


def load(path: str) -> List[Dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
