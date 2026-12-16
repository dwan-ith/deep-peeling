"""Seen EPFL adder. Split simulation from final, noninteractive AIG check."""
import json
from pathlib import Path
import numpy as np
import z3
from neural_circuits.hybrid import anchored, signed_count
from neural_circuits.hybrid.aiger import read_aiger


def trial(aig, seed, n, p, method):
    rng = np.random.default_rng(seed)
    pin = rng.permutation(aig.n_inputs)
    X = rng.integers(0, 2, (n, len(pin)), dtype=np.uint8)
    Y = aig.simulate(X[:, pin])
    pout = rng.permutation(Y.shape[1])
    Y = Y[:, pout] ^ (rng.random(Y.shape) < p).astype(np.uint8)
    model = (anchored.fit(X, Y) if method == "anchor"
             else signed_count.fit(X, Y, errors=6))
    status = "abstain"
    if model:
        xs = [z3.Bool(f"x{i}") for i in range(len(pin))]
        ref = aig.z3([xs[i] for i in pin])
        s = z3.Solver()
        s.set(timeout=10000)
        s.add(z3.Or([h != ref[i] for h, i in zip(model.z3_outputs(xs), pout, strict=True)]))
        status = str(s.check())
    return dict(seed=seed, n=n, p=p, method=method, status=status)


if __name__ == "__main__":
    aig = read_aiger(str(Path(__file__).resolve().parents[2]/"data/external/epfl/adder.aig"))
    for seed in range(10, 20):
        for n, p, method in [(106,.01,"signed6"),(106,.04,"signed6"),(2048,.04,"anchor")]:
            print(json.dumps(trial(aig, seed, n, p, method)), flush=True)
