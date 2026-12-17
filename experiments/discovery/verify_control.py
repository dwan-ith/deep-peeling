"""Post hoc whole-circuit control. Never choose a method by circuit name."""
import json
from pathlib import Path
import numpy as np
import z3
from .verify_claims import priority,permutation_bank,read_aiger,read_bench,check


def trial(path):
    aig=(read_aiger if path.suffix=='.aig' else read_bench)(str(path))
    n=aig.n_inputs
    if n>256 or aig.n_outputs>256 or len(aig.ands)>12000: return
    rng=np.random.default_rng([0,937])
    pin=rng.permutation(n)
    order=rng.permutation(aig.n_outputs)
    def ask(x): return aig.simulate(x[:,pin])[:,order]
    if n<=11:
        x=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(np.uint8)
        table=ask(x)
        assert len(table)==1<<n
        return dict(name=path.stem,n=n,method='full table',rows=len(x),exact=True,total=aig.n_outputs)
    g,cost=permutation_bank(n,ask)
    method='permutation'
    if g is None:
        g,more=priority(n,ask)
        cost+=more
        method='priority'
    if g is None:
        return dict(name=path.stem,n=n,method='abstain',rows=cost,exact=False,total=aig.n_outputs)
    xs=[z3.Bool(f'i{i}') for i in range(n)]
    ref=aig.z3([xs[i] for i in pin])
    states=check(g,xs,[ref[j] for j in order])
    return dict(name=path.stem,n=n,method=method,rows=cost,exact=all(s=='unsat' for s in states),
                total=aig.n_outputs,states=states)


if __name__=='__main__':
    for folder,pattern in [('epfl','*.aig'),('iscas85','*.bench'),('itc99','*.bench')]:
        for path in sorted((Path('data/external')/folder).glob(pattern)):
            if path.stat().st_size<=500000:
                r=trial(path)
                if r: print(json.dumps(r),flush=True)
