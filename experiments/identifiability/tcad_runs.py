"""Check simultaneous single-swap witnesses, including separated hidden runs."""
import json
from itertools import product
import numpy as np


def check(w):
    z=np.arange(1<<(2*w),dtype=np.int64)
    a,b=z>>w,z% (1<<w)
    total=a+b
    changes=[total ^ ((a ^ ((((a>>i)^(a>>(i+1)))&1)*(3<<i)))+b)
             for i in range(w-1)]
    cases=joint=patterns=0
    for mask in range(1<<w):
        observed=mask|(1<<w)
        runs=[]
        start=0
        for i in range(w+1):
            if observed>>i&1:
                if i-start>=2:
                    runs.append((start,i-start))
                start=i+1
        if not runs:
            continue
        cases+=1
        joint+=int(len(runs)>1)
        event=sum(((changes[i]&observed)!=0).astype(np.int64)<<j
                  for j,(i,g) in enumerate(runs))
        counts=np.bincount(event,minlength=1<<len(runs))
        for bits in product((0,1),repeat=len(runs)):
            expected=len(z)
            for bit,(_,g) in zip(bits,runs):
                d=1<<(g+1)
                expected=expected*(1 if bit else d-1)//d
            assert counts[sum(v<<j for j,v in enumerate(bits))]==expected
            patterns+=1
    return dict(w=w,masks=cases,multiple=joint,patterns=patterns,inputs=len(z))


if __name__=="__main__":
    for w in range(2,10):
        print(json.dumps(check(w)))
