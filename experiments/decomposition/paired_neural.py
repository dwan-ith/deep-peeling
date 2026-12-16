"""Paired passive controls. Shared random rows and held-out test masks, no EQ.

Example: python experiments/decomposition/paired_neural.py --circuits c880 --rows 12800 --seconds 300
These are empirical controls, never proofs. Compare only to runs using identical rows.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import experiments.baselines.baselines as baselines
from experiments.decomposition.decomp_peeling import groups, load


def jobs(circuits):
    if "adder" in circuits:
        from neural_circuits.hybrid.aiger import read_aiger
        c = read_aiger(str(Path(baselines.ROOT) / "data/external/epfl/adder.aig"))
        yield "adder", c, list(range(c.n_outputs))
    if circuits - {"adder"}:
        for bench, name, outs in groups():
            if name in circuits and bench != "synthetic":
                yield name, load(bench, name), outs


def run(name, c, outs, seed, n, seconds, method):
    rng = np.random.default_rng(seed)
    if name == "adder":
        pins, order = rng.permutation(c.n_inputs), rng.permutation(len(outs))
    else:
        pins, order = np.arange(c.n_inputs), outs
    def sample(generator, size):
        x = generator.integers(0, 2, (size, c.n_inputs), dtype=np.uint8)
        return x, c.simulate(x[:, pins])[:, order]
    X, Y = sample(rng, n)
    V, T = sample(np.random.default_rng(seed + 1000000), 4096)
    start = time.monotonic()
    train = {"mlp": baselines.train_mlp, "difflogic": baselines.train_difflogic}[method]
    predict, info = train(X, Y, time.time() + seconds, seed)
    elapsed = time.monotonic() - start
    wrong = (predict(V) != T).sum(0)
    return dict(circuit=name, outputs=list(map(int, order)), seed=seed, rows=n,
                rows_sha256=hashlib.sha256(X.tobytes()+Y.tobytes()).hexdigest(),
                train_limit_s=seconds, train_s=round(elapsed, 3), method=method,
                test_n=len(V), test_errors=wrong.tolist(), zero_test_errors=int(sum(wrong == 0)),
                device=str(baselines._device()), **info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuits", default="adder")
    ap.add_argument("--rows", type=int, default=86)
    ap.add_argument("--seconds", type=int, default=5)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    # Pay framework import, CUDA context and optimizer startup before timing.
    import torch
    warm = torch.nn.Parameter(torch.ones(1, device=baselines._device()))
    optimizer = torch.optim.Adam([warm])
    warm.sum().backward()
    optimizer.step()
    if warm.is_cuda:
        torch.cuda.synchronize()
    for name, c, outs in jobs(set(args.circuits.split(","))):
        for seed in map(int, args.seeds.split(",")):
            for method in ("mlp", "difflogic"):
                print(json.dumps(run(name, c, outs, seed, args.rows, args.seconds, method)), flush=True)
