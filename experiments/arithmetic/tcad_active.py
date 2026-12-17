"""Learn a shuffled unsigned adder using its top SUM bit only."""
import json
import numpy as np


def identify(w,ask,rng,method,budget,known=None):
    """No oracle internals. The passive reference gets the correct MSB pair for free."""
    d=2*w
    if method=="passive":
        top=known
        spent=0
    else:
        top=tuple(np.flatnonzero(ask(np.eye(d,dtype=np.uint8))).tolist())
        assert len(top)==2
        spent=d
    found=[top]
    remaining=sorted(set(range(d))-set(top))
    prefix=np.zeros(d,np.uint8)
    if method=="passive":
        X=rng.integers(0,2,(budget,d),dtype=np.uint8)
        y=ask(X)^X[:,top[0]]^X[:,top[1]]
        spent=budget
    while len(remaining)>2:
        score=np.zeros(len(remaining),dtype=np.int64)
        while True:
            if method!="passive":
                size=32 if method in ("checked","margin") else (budget-spent)//(len(remaining)//2-1)
                if spent+size+int(method=="checked")>budget:
                    return None,spent
                X=np.tile(prefix,(size,1))
                X[:,remaining]=rng.integers(0,2,(size,len(remaining)),dtype=np.uint8)
                y=ask(X)
                spent+=size
            elif not len(X):
                return None,spent
            score+=np.sum(X[:,remaining]^y[:,None],axis=0,dtype=np.int64)
            pair=tuple(sorted(remaining[i] for i in np.argsort(score)[:2]))
            if method=="margin":
                ordered=np.sort(score)
                # Preselected four-disagreement lead. No pair verification.
                if ordered[2]-ordered[1]>=4:
                    break
                continue
            if method!="checked":
                break
            test=prefix.copy()
            test[list(pair)]=1
            spent+=1
            if ask(test[None,:])[0]:
                break
        found.append(pair)
        prefix[pair[0]]=1
        remaining=[i for i in remaining if i not in pair]
        if method=="passive":
            mask=X[:,pair[0]]!=X[:,pair[1]]
            X,y=X[mask],y[mask]
    return found+[tuple(remaining)],spent


def oracle(w,pin):
    # Exact Python integer reference via packed bytes. No fixed-width overflow.
    def ask(X):
        words=np.packbits(X[:,pin].reshape(len(X),2,w),axis=2,bitorder="little")
        return np.fromiter((((int.from_bytes(a,'little')+int.from_bytes(b,'little'))>>(w-1))&1
                            for a,b in words),np.uint8,count=len(X))
    return ask


def run(w,seed,cap):
    pin=np.random.default_rng([seed,w]).permutation(2*w)
    truth=[tuple(sorted(pair)) for pair in zip(pin[:w][::-1].tolist(),pin[w:][::-1].tolist())]
    budget=2*w+cap*(w-2)
    ask=oracle(w,pin)
    for method in ("passive","fixed","checked","margin"):
        answer,spent=identify(w,ask,np.random.default_rng([seed,w,31]),method,budget,
                              truth[0] if method=="passive" else None)
        yield dict(w=w,seed=seed,cap=cap,budget=budget,method=method,queries=spent,
                   status="abstain" if answer is None else "exact" if answer==truth else "wrong")


if __name__=="__main__":
    for w in (8,16,32,64,128,256):
        for seed in range(1710,1730):
            for cap in (64,128):
                for row in run(w,seed,cap):
                    print(json.dumps(row),flush=True)
