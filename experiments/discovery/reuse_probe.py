"""Paired comparison with an exact, restricted literal cofactor checker."""
import json
import numpy as np
from neural_circuits.hybrid import routing
from neural_circuits.hybrid.aiger import read_aiger


def verify(aig,pin,order,model):
    """Cofactor each selector setting, leaving all other variables symbolic.

    Constant false is 1, true is -1. Signed ids of absolute value >=2
    represent independent input literals. Abort on an irreducible gate.
    """
    controls = model.controls
    if len(controls)>10:
        return "unknown"
    for setting in range(1<<len(controls)):
        raw = list(range(2,model.n+2))
        for k,i in enumerate(controls):
            raw[i] = -1 if (setting>>k)&1 else 1
        slots = [1]+[raw[i] for i in pin]+[None]*len(aig.ands)
        def lit(i):
            a = slots[i>>1]
            return -a if i&1 else a
        for lhs,i,j in aig.ands:
            a,b = lit(i),lit(j)
            if a==1 or b==1 or a==-b:
                r = 1
            elif a==-1 or a==b:
                r = b
            elif b==-1:
                r = a
            else:
                return "unknown"
            slots[lhs>>1] = r
        nodes = list(raw)
        for node in model.gates:
            if not node.pins and node.table in (0,1):
                nodes.append(1 if node.table==0 else -1)
            elif len(node.pins)==1 and node.table==1:
                nodes.append(-nodes[node.pins[0]])
            elif len(node.pins)==3 and node.table==0xCA:
                a,b,c = (nodes[j] for j in node.pins)
                if abs(c)!=1:
                    return "unknown"
                nodes.append(a if c==1 else b)
            else:
                return "unknown"
        if any(nodes[i]!=lit(aig.outputs[k]) for i,k in zip(model.outputs,order,strict=True)):
            return "refuted"
    return "proven"


def trial(aig,seed,n):
    rng = np.random.default_rng(seed)
    pin = rng.permutation(aig.n_inputs)
    order = rng.permutation(aig.n_outputs)
    X = rng.integers(0,2,(n,len(pin)),dtype=np.uint8)
    Y = aig.simulate(X[:,pin])[:,order]
    rank = np.argsort(-routing.scores(X,Y))
    row = dict(seed=seed,n=n)
    for reuse in (False,True):
        graph = routing.fit(X,Y,ranking=rank,reuse=reuse)
        status = "abstain" if graph is None else verify(aig,pin,order,graph)
        row["reuse" if reuse else "strict"] = status
    return row


if __name__=="__main__":
    aig = read_aiger("data/external/epfl/bar.aig")
    for seed in range(500,510):
        for n in (3072,3584,4096):
            print(json.dumps(trial(aig,seed,n)),flush=True)
