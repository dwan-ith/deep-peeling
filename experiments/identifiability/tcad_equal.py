"""Equal scalar-label budget. Never use test inputs or labels."""
import json
from pathlib import Path
from hashlib import sha256
from math import factorial
import numpy as np
from experiments.identifiability.iwls_ambiguity import read,largest,unique_pairs


def run(i):
    w=16<<i
    name=f"ex{2*i:02}"
    base=Path("data/external/iwls2020/benchmarks")
    paths=[base/"train"/f"{name}.train.pla",base/"validation"/f"{name}.valid.pla"]
    rows=read(paths[0],w)+read(paths[1],w)
    g=largest(rows,w)
    m=factorial(2*g)//(1<<g)
    n=len(rows)//w
    for seed in [-1,*range(1900,1920)]:
        chosen=(np.arange(n) if seed==-1 else
                np.random.default_rng(seed).choice(len(rows),n,replace=False))
        sub=[rows[j] for j in chosen]
        yield dict(w=w,name=name,seed=seed,g=g,log2_floor=m.bit_length()-1,
                   scalar_rows=len(rows),sum_rows=n,unique=unique_pairs(sub,w),
                   sha256=[sha256(p.read_bytes()).hexdigest() for p in paths])


if __name__=="__main__":
    for i in range(5):
        for r in run(i):
            print(json.dumps(r),flush=True)
