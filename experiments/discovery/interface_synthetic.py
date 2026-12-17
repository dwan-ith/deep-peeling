"""Automatic partition pilot. Neither learner receives the hidden grouping."""
import json,time
import numpy as np
import z3
from neural_circuits.hybrid.interface import InterfaceLearner
from neural_circuits.hybrid.decomp import DecompLearner,Budget,to_z3


def trial(seed):
    rng=np.random.default_rng(seed)
    n=12
    pin=rng.permutation(n)
    encode=rng.integers(0,4,64,dtype=np.uint8)
    table=rng.integers(0,2,(4,64),dtype=np.uint8)
    all_x=((np.arange(4096)[:,None]>>np.arange(n))&1).astype(np.uint8)
    def oracle(x):
        words=x[:,pin].reshape(-1,2,6)@(1<<np.arange(6))
        return table[encode[words[:,0]],words[:,1]]
    truth=oracle(all_x)
    for arm in ("baseline","interface"):
        count=0
        start=time.time()
        deadline=start+5
        def ask(x):
            nonlocal count
            if time.time()>deadline or count+len(x)>200000: raise Budget()
            count+=len(x)
            return oracle(x)
        obj=None
        status="budget"
        eq=0
        try:
            if arm=="interface":
                obj=InterfaceLearner(ask,n,seed,deadline).fit()
            else:
                obj=DecompLearner(ask,n,seed=seed,deadline=deadline,T=8,r_support=32,m_pairs=8,v_check=128)
                obj.fit()
            while time.time()<deadline:
                if arm=="interface":
                    if obj.block is None:
                        pred=obj.inner.predict(obj.inner.root,all_x)
                    else:
                        code=obj.codes[all_x[:,obj.block]@(1<<np.arange(len(obj.block)))]
                        encoded=np.column_stack([(code[:,None]>>np.arange(obj.bits))&1,all_x[:,obj.rest]])
                        pred=obj.inner.predict(obj.inner.root,encoded)
                else:
                    pred=obj.predict(obj.root,all_x)
                bad=np.flatnonzero(pred!=truth)
                eq+=1
                if not len(bad):
                    status="exact"
                    break
                obj.repair(all_x[bad[0]])
        except Budget: pass
        yield dict(seed=seed,arm=arm,result=status,queries=count,eq=eq,
                   block=list(obj.block) if arm=="interface" and obj and obj.block else None,
                   seconds=round(time.time()-start,3))


if __name__=="__main__":
    for seed in range(1610,1620):
        for row in trial(seed): print(json.dumps(row),flush=True)
