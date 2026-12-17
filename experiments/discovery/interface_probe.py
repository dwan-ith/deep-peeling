"""Exact query learning through a supplied small partition. Exhaustive EQ for testing only."""
import json
import numpy as np


def recover(ask, a, b, eq):
    cache={}
    def query(pairs):
        missing=list(dict.fromkeys(p for p in pairs if p not in cache))
        if missing:
            vals=ask(np.array(missing,dtype=int))
            cache.update(zip(missing,map(int,vals)))
        return np.array([cache[p] for p in pairs])
    contexts=[0]
    rounds=0
    while True:
        signature=query([(x,z) for x in range(1<<a) for z in contexts]).reshape(1<<a,-1)
        _, reps, codes=np.unique(signature,axis=0,return_index=True,return_inverse=True)
        rows=query([(int(x),z) for x in reps for z in range(1<<b)]).reshape(len(reps),1<<b)
        def predict(pairs):
            return rows[codes[pairs[:,0]],pairs[:,1]]
        cex=eq(predict)
        rounds+=1
        if cex is None:
            return dict(queries=len(cache),eq=rounds,classes=len(reps),bits=(len(reps)-1).bit_length())
        x,z=cex
        assert z not in contexts
        contexts.append(int(z))


def trial(seed,r=4,rare=False):
    rng=np.random.default_rng(seed)
    a=b=8
    encode=rng.integers(0,r,1<<a)
    downstream=rng.integers(0,2,(r,1<<b))
    if rare:
        downstream[:]=0
        for i in range(1,r):downstream[i,i]=1
    full=downstream[encode]
    pairs=np.array([(x,z) for x in range(1<<a) for z in range(1<<b)])
    def ask(p):
        return full[p[:,0],p[:,1]]
    def eq(predict):
        wrong=np.flatnonzero(predict(pairs)!=full.ravel())
        return None if not len(wrong) else pairs[wrong[0]]
    out=recover(ask,a,b,eq)
    assert out['classes']==len(np.unique(full,axis=0))
    out.update(seed=seed,rare=rare,truth_rows=len(pairs),rank=r)
    return out


if __name__=="__main__":
    for seed in range(30):
        for r in (2,4,8):
            for rare in (False,True):
                print(json.dumps(trial(seed,r,rare)),flush=True)
