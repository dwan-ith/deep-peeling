"""Exact recovery under the positive permutation-bank promise, including unknown controls."""
import json
import numpy as np
from neural_circuits.hybrid.shared_probe import permutation_bank
from neural_circuits.hybrid.aiger import read_aiger
from .reuse_probe import verify

if __name__=="__main__":
    a=read_aiger("data/external/epfl/bar.aig")
    for seed in range(1200,1220):
        rng=np.random.default_rng(seed)
        pin=rng.permutation(a.n_inputs)
        order=rng.permutation(a.n_outputs)
        def ask(x):
            return a.simulate(x[:,pin])[:,order]
        model,count=permutation_bank(a.n_inputs,ask)
        status=verify(a,pin,order,model) if model is not None else "abstain"
        print(json.dumps(dict(seed=seed,queries=count,status=status)),flush=True)
