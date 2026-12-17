"""Paired fixed-cap pilot on the nine unresolved c880 outputs."""
import time,json
import numpy as np
import z3
from neural_circuits.hybrid.iscas import read_bench
from neural_circuits.hybrid.decomp import DecompLearner,Budget,to_z3
from neural_circuits.hybrid.interface import InterfaceLearner


def run(aig,j,arm,seconds=10):
    start=time.time()
    deadline=start+seconds
    count=0
    xs=[z3.Bool(f"x{i}") for i in range(aig.n_inputs)]
    target=aig.z3(xs)[j]
    def ask(x):
        nonlocal count
        if time.time()>deadline or count+len(x)>500000:raise Budget()
        count+=len(x)
        return aig.simulate(x)[:,j]
    eq=0
    obj=None
    result="budget"
    try:
        if arm.startswith("interface"):
            obj=InterfaceLearner(ask,aig.n_inputs,0,deadline,
                                 relevant=arm in ("interface_relevant","interface_validated"),
                                 boolean_code=arm!="interface",validate=arm=="interface_validated")
            obj.fit()
        else:
            obj=DecompLearner(ask,aig.n_inputs,seed=0,deadline=deadline,T=8,
                              r_support=32,m_pairs=8,v_check=128)
            obj.fit()
        while time.time()<deadline:
            pred=obj.symbolic(xs) if arm.startswith("interface") else to_z3(obj.root,xs)
            s=z3.Solver()
            s.set(timeout=max(1,min(1000,int(1000*(deadline-time.time())))))
            s.add(pred!=target)
            status=s.check()
            eq+=1
            if str(status)=="unsat":
                result="proven"
                break
            if str(status)=="unknown":
                result="unknown"
                break
            x=np.array([int(z3.is_true(s.model().eval(v,model_completion=True))) for v in xs],np.uint8)
            obj.repair(x)
    except Budget:
        pass
    return dict(output=j,arm=arm,result=result,queries=count,eq=eq,
                seconds=round(time.time()-start,3),
                block=list(obj.block) if arm.startswith("interface") and obj and obj.block else None,
                discovery_rows=obj.discovery_rows if arm.startswith("interface") and obj else 0,
                events=obj.events if arm.startswith("interface") and obj else [])


if __name__=="__main__":
    aig=read_bench("data/external/iscas85/c880.bench")
    for j in range(17,26):
        for arm in ("baseline","interface"):
            print(json.dumps(run(aig,j,arm)),flush=True)
