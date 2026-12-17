"""Same shuffled black box, same terminal proof, no feedback to the learner."""
import json
from pathlib import Path
import numpy as np
import z3
from neural_circuits.hybrid.iscas import read_bench
from neural_circuits.hybrid.aiger import read_aiger
from neural_circuits.hybrid.blind import learn_bits
from neural_circuits.hybrid.shared_probe import sample,fit
from .reuse_probe import verify


def check(model, xs, target):
    solver=z3.Solver()
    solver.set(timeout=500)
    pred=model.z3_outputs(xs)
    stats=[]
    for candidate,ref in zip(pred,target,strict=True):
        stats.append("abstain" if candidate is None else str(solver.check(candidate!=ref)))
    return stats


def compare(n,ask,xs,target,seed,route_check=None,extra_check=None):
    old,q=learn_bits(n,ask,seed)
    data=sample(n,ask,seed)
    new,methods=fit(data)
    tables,_=fit(data,tables_only=True)
    for arm,model,cost in [('blind',old,q),('tables',tables,len(data[0])),('shared',new,len(data[0]))]:
        states=check(model,xs,target)
        proof='z3'
        if model.controls and route_check and route_check(model)=='proven':
            assert 'sat' not in states
            proof+=' + independent cofactor check'
        extra=extra_check(model) if extra_check else None
        yield dict(arm=arm,seed=seed,rows=cost,proof=proof,states=states,extra=extra,
                   methods=methods if arm=='shared' else [],exact=states.count('unsat'),total=len(states))


def run(p,seed):
    aig=(read_aiger if p.suffix=='.aig' else read_bench)(str(p))
    n=aig.n_inputs
    if n>256 or aig.n_outputs>256 or len(aig.ands)>12000: return
    rng=np.random.default_rng([seed,937])
    pin=rng.permutation(n)
    order=rng.permutation(aig.n_outputs)
    def ask(x): return aig.simulate(x[:,pin])[:,order]
    xs=[z3.Bool(f"x{i}") for i in range(n)]
    ref=aig.z3([xs[i] for i in pin])
    for row in compare(n,ask,xs,[ref[i] for i in order],seed,lambda g:verify(aig,pin,order,g)):
        yield dict(circuit=p.stem,n=n,order=order.tolist(),**row)


if __name__=='__main__':
    for folder,pattern in [('epfl','*.aig'),('iscas85','*.bench'),('itc99','*.bench')]:
        for p in sorted((Path('data/external')/folder).glob(pattern)):
            if p.stat().st_size>500000: continue
            for row in run(p,0):
                print(json.dumps(row),flush=True)
