"""One-pass c880 coverage intervention. No training or claims about v4 gain."""
import json
import numpy as np
from experiments.identifiability.fault_identifiability import audit,load
from experiments.identifiability.fault_crosscheck import mutate


def replay():
    c=load("iscas85","c880")
    rng=np.random.default_rng(0)
    X=rng.integers(0,2,(8000,c.n_inputs),dtype=np.uint8)
    witnesses=[]
    initial,stats=audit(c,X,len(X),detail=True,witnesses=witnesses)
    assert not stats["unknown"]
    unique={tuple(row) for _,_,_,row in witnesses}
    patterns=np.array(sorted(unique),dtype=np.uint8)
    good=c.simulate(patterns)
    for site,bit,j,_ in witnesses:
        assert np.any(mutate(c,site,bit).simulate(patterns)[:,j]!=good[:,j])
    arms={"initial":initial}
    for label,rows in [("directed",patterns),
                       ("random",rng.integers(0,2,patterns.shape,dtype=np.uint8))]:
        flags,stats=audit(c,np.vstack([X,rows]),len(X),detail=True)
        assert not stats["unknown"]
        arms[label]=flags
    result=dict(fault_output_pairs=len(witnesses),sites_and_values=len({(s,b) for s,b,_,_ in witnesses}),
                extra=len(patterns),patterns=["".join(map(str,r)) for r in patterns])
    for name,flags in arms.items():
        result[name]={key:[j for j,f in enumerate(flags) if key in f]
                      for key in ("scalar_seen","vector_seen")}
    assert not any(result["directed"].values())
    return result


if __name__=="__main__":
    print(json.dumps(replay()))
