"""Post hoc challenge of the eight reported complete successes. No solver feedback."""
from pathlib import Path
from functools import cmp_to_key
import json
import numpy as np
import z3
from neural_circuits.hybrid.aiger import read_aiger
from neural_circuits.hybrid.iscas import read_bench
from neural_circuits.hybrid.shared_probe import sample,fit,permutation_bank
from neural_circuits.hybrid.local_rules import Graph,Lut
from .shared_suite import check


def priority(n,ask):
    rows=ask(np.vstack([np.zeros(n,dtype=np.uint8),np.eye(n,dtype=np.uint8)]))
    cost=n+1
    if len({v.tobytes() for v in rows[1:]})!=n:
        return None,cost
    def compare(a,b):
        nonlocal cost
        q=np.zeros((1,n),np.uint8)
        q[0,[a,b]]=1
        cost+=1
        answer=ask(q)[0]
        if np.array_equal(answer,rows[a+1]): return 1
        if np.array_equal(answer,rows[b+1]): return -1
        raise ValueError
    try:
        order=sorted(range(n),key=cmp_to_key(compare))
    except ValueError:
        return None,cost
    model=Graph(n,[Lut((),0),Lut((),1)],[],[])
    for column in rows.T:
        root=n+int(column[0])
        for i in order:
            model.gates.append(Lut((root,n+int(column[i+1]),i),202))
            root=n+len(model.gates)-1
        model.outputs.append(root)
    return model,cost


def audit(path,seed):
    aig=(read_aiger if path.suffix=='.aig' else read_bench)(str(path))
    n=aig.n_inputs
    rng=np.random.default_rng([seed,18413])
    pin=rng.permutation(n)
    order=rng.permutation(aig.n_outputs)
    def ask(x): return aig.simulate(x[:,pin])[:,order]
    data=sample(n,ask,seed+93000)
    x,y=data[:2]
    assert np.array_equal(ask(x),y)
    g,methods=fit(data)
    if n<=11:
        all_x=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(np.uint8)
        def proven(model):
            return model.solved==aig.n_outputs and np.array_equal(model.predict(all_x),ask(all_x))
        baseline='enumeration'
        cost=1<<n
        ok=True
    else:
        xs=[z3.Bool(f"i{i}") for i in range(n)]
        ref=aig.z3([xs[i] for i in pin])
        def proven(model):
            return model is not None and all(s=='unsat' for s in check(model,xs,[ref[j] for j in order]))
        simple,cost=permutation_bank(n,ask)
        baseline='permutation'
        if simple is None:
            simple,more=priority(n,ask)
            cost+=more
            baseline='permutation then priority'
        ok=proven(simple)
    return dict(name=path.stem,seed=seed,n=n,rows=len(x),distinct=len(set(map(bytes,x))),
                exact=proven(g),method=sorted(set(methods)),control=baseline,
                control_rows=cost,control_exact=ok)


if __name__=='__main__':
    for seed in [871,872,873]:
        for name in ['iscas85/c17.bench','itc99/b01_C.bench','itc99/b02_C.bench',
                     'itc99/b06_C.bench','epfl/ctrl.aig','epfl/dec.aig','epfl/priority.aig','epfl/bar.aig']:
            print(json.dumps(audit(Path('data/external')/name,seed)),flush=True)
