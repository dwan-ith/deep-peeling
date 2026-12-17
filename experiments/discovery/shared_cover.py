"""Post hoc positive product-term search on disjoint and overlapping terms."""
import json
import numpy as np
import z3
from neural_circuits.hybrid.shared_probe import sample,fit
from .shared_suite import check


def trial(seed,overlap):
    rng=np.random.default_rng(seed)
    groups=(np.array([rng.choice(64,4,replace=False) for _ in range(24)])
            if overlap else rng.permutation(64).reshape(16,4))
    def ask(x):
        return x[:,groups].min(2).max(1)[:,None]
    xs=[z3.Bool(f"x{i}") for i in range(64)]
    ref=[z3.Or(*[z3.And(*[xs[i] for i in group]) for group in groups])]
    data=sample(64,ask,seed)
    for flag in [False,True]:
        g,methods=fit(data,use_cover=flag)
        yield dict(seed=seed,overlap=overlap,cover=flag,rows=len(data[0]),
                   method=methods[0],state=check(g,xs,ref)[0])


if __name__=="__main__":
    for seed in range(970,980):
        for overlap in (False,True):
            for row in trial(seed,overlap):
                print(json.dumps(row),flush=True)
