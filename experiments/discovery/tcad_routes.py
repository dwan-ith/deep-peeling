"""Exact ambiguity and minimum extra query count conditional on selector pins."""
from collections import defaultdict
from math import prod
import json
import numpy as np
from neural_circuits.hybrid.aiger import read_aiger
from neural_circuits.hybrid.routing import scores, Graph, Lut
from experiments.discovery.reuse_probe import verify


def plan(X,Y,rank,k):
    data=rank[k:]
    group=X[:,rank[:k]]@(1<<np.arange(k))
    extra=[]
    count=1
    routes=[]
    for g in range(1<<k):
        rows=group==g
        buckets=defaultdict(list)
        for i,v in zip(data,X[rows][:,data].T):
            buckets[v.tobytes()].append(int(i))
        choices=[buckets[v.tobytes()] for v in Y[rows].T]
        if not all(choices):
            return None
        count*=prod(map(len,choices))
        routes.append([v[0] for v in choices])
        for b in range((max(map(len,choices))-1).bit_length()):
            x=np.zeros(X.shape[1],np.uint8)
            x[rank[:k]]=(g>>np.arange(k))&1
            for pins in buckets.values():
                x[pins]=(np.arange(len(pins))>>b)&1
            extra.append(x)
    return count,np.asarray(extra,dtype=np.uint8).reshape(-1,X.shape[1]),routes


def graph(d,controls,routes):
    m=Graph(d,[],[],[],tuple(controls))
    for path in zip(*routes):
        level=list(path)
        for s in controls:
            next_level=[]
            for a,b in zip(level[::2],level[1::2]):
                next_level.append(d+len(m.gates))
                m.gates.append(Lut((a,b,int(s)),202))
            level=next_level
        m.outputs.append(level[0])
    return m


def trial(aig,seed):
    rng=np.random.default_rng(seed)
    pin=rng.permutation(aig.n_inputs)
    order=rng.permutation(aig.n_outputs)
    def ask(X):
        return aig.simulate(X[:,pin])[:,order]
    X=rng.integers(0,2,(3072,len(pin)),dtype=np.uint8)
    Y=ask(X)
    rank=np.argsort(-scores(X,Y))
    for n in [2048,3072]:
        first=plan(X[:n],Y[:n],rank,7)
        row=dict(seed=seed,n=n)
        if first is None:
            yield dict(row,status="inconsistent")
            continue
        count,Q,_=first
        row.update(log2_floor=count.bit_length()-1,queries=len(Q))
        uniform=rng.integers(0,2,Q.shape,dtype=np.uint8)
        stratified=uniform.copy()
        stratified[:,rank[:7]]=Q[:,rank[:7]]
        for arm,extra in [('uniform',uniform),('stratified',stratified),('coded',Q)]:
            batch=np.vstack([X[:n],extra])
            labels=np.vstack([Y[:n],ask(extra)]) if len(extra) else Y[:n]
            result=plan(batch,labels,rank,7)
            if result is None:
                row[arm]='inconsistent'
            elif result[0]!=1:
                row[arm]='ambiguous'
            else:
                row[arm]=verify(aig,pin,order,graph(len(pin),rank[:7],result[2]))
        yield dict(row,status="evaluated")


if __name__=='__main__':
    aig=read_aiger("data/external/epfl/bar.aig")
    for seed in range(1800,1820):
        for result in trial(aig,seed):
            print(json.dumps(result),flush=True)
