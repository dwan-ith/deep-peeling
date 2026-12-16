"""Independent slow reference. Rewrite a copy and call stock AIG simulation."""
from dataclasses import replace
import json
import numpy as np
import z3
from experiments.realbench import load


def mutate(c,node,bit):
    def patch(lit):
        return bit^(lit&1) if lit>>1==node else lit
    return replace(c,ands=[(lhs,patch(a),patch(b)) for lhs,a,b in c.ands],
                   outputs=[patch(o) for o in c.outputs])


def crosscheck(c,X):
    xs=[z3.Bool(f"x{i}") for i in range(c.n_inputs)]
    ref=c.z3(xs)
    Y=c.simulate(X)
    scalar=[0]*len(ref)
    vector=[0]*len(ref)
    tested=0
    for site in [*range(1,c.n_inputs+1),*[lhs>>1 for lhs,_,_ in c.ands]]:
        for bit in (0,1):
            m=mutate(c,site,bit)
            changed=np.any(Y!=m.simulate(X),axis=0)
            alt=m.z3(xs)
            for j in np.flatnonzero(~changed):
                if ref[j].eq(alt[j]):
                    continue
                solver=z3.Solver()
                solver.set(timeout=3000)
                solver.add(ref[j]!=alt[j])
                ans=solver.check()
                assert ans!=z3.unknown
                tested+=1
                if ans==z3.sat:
                    scalar[j]+=1
                    vector[j]+=int(not changed.any())
    return dict(n=len(X),circuit=c.name,scalar=scalar,vector=vector,checked=tested)


if __name__=="__main__":
    for name,n in [("c880",4096),("c880",8000),("c499",8000)]:
        c=load("iscas85",name)
        X=np.random.default_rng(0).integers(0,2,(n,c.n_inputs),dtype=np.uint8)
        print(json.dumps(crosscheck(c,X)),flush=True)
