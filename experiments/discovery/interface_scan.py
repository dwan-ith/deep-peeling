"""Exploratory row counts for sampled contexts, not decomposition certificates."""
from pathlib import Path
import json
import numpy as np
from neural_circuits.hybrid.iscas import read_bench


if __name__=="__main__":
    for name in ["iscas85/c880.bench","iscas85/c432.bench","iscas85/c1355.bench","itc99/b11_C.bench"]:
        aig=read_bench(str(Path("data/external")/name))
        for seed in range(4):
            rng=np.random.default_rng(seed+1938)
            pins=rng.choice(aig.n_inputs,8,replace=False)
            context=rng.integers(0,2,(64,aig.n_inputs),dtype=np.uint8)
            X=np.tile(context,(256,1))
            X[:,pins]=(np.repeat(np.arange(256),64)[:,None]>>np.arange(8))&1
            Y=aig.simulate(X).reshape(256,64,aig.n_outputs)
            counts=[len(np.unique(Y[:,:,j],axis=0)) for j in range(aig.n_outputs)]
            print(json.dumps(dict(name=name,seed=seed,pins=pins.tolist(),states=counts)),flush=True)
