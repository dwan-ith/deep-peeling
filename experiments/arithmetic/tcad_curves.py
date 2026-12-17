"""Paired nested samples. Carry alone and complete observed vector scored separately."""
import json
import numpy as np
import z3
from neural_circuits.hybrid.anchored import fit


def run(w,seed):
    rng=np.random.default_rng(seed)
    pin=rng.permutation(2*w)
    order=rng.permutation(w//2+1)
    X=rng.integers(0,2,(32768,2*w),dtype=np.uint8)
    weights=1<<np.arange(w,dtype=np.int64)
    val=(X[:,pin[:w]]+X[:,pin[w:]])@weights
    Y=((val[:,None]>>np.arange(w+1))&1).astype(np.uint8)
    xs=[z3.Bool(f"x{i}") for i in range(2*w)]
    def word(p):
        return z3.Concat(z3.BitVecVal(0,1),*[z3.If(xs[i],z3.BitVecVal(1,1),
                          z3.BitVecVal(0,1)) for i in reversed(p)])
    ref=word(pin[:w])+word(pin[w:])
    solver=z3.Solver()
    solver.set(timeout=5000)
    for arm,ids in [('odd',list(range(1,w,2))),('upper',list(range(w//2,w)))]:
        visible=np.array(ids+[w])[order]
        labels=Y[:,visible]
        for k in range(7,16):
            n=1<<k
            model=fit(X[:n],labels[:n])
            carry=vector='abstain'
            if model is not None:
                diff=[h!=(z3.Extract(int(i),int(i),ref)==1)
                      for h,i in zip(model.z3_outputs(xs),visible,strict=True)]
                carry=str(solver.check(diff[list(visible).index(w)]))
                vector=str(solver.check(z3.Or(diff)))
            yield dict(w=w,seed=seed,arm=arm,n=n,carry=carry,vector=vector)


if __name__=='__main__':
    for seed in range(1600,1620):
        for w in (8,12,16,20):
            for row in run(w,seed):
                print(json.dumps(row),flush=True)
