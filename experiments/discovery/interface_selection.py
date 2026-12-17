"""Isolate discovery cost and validation stability from quotient learning."""
import json,time
import numpy as np
from neural_circuits.hybrid.interface import InterfaceLearner
from neural_circuits.hybrid.iscas import read_bench


class Discovery(InterfaceLearner):
    def refit(self): pass


if __name__=="__main__":
    aig=read_bench("data/external/iscas85/c880.bench")
    for j in range(17,26):
        for relevant in (False,True):
            count=[0]
            def ask(x):
                count[0]+=len(x)
                return aig.simulate(x)[:,j]
            model=Discovery(ask,60,0,time.time()+30,relevant=relevant)
            model.fit()
            record=dict(output=j,relevant=relevant,queries=count[0],block=model.block)
            if model.block:
                record["states"]=len(model.reps)
                model.contexts=np.vstack([model.contexts,np.random.default_rng(788+j).integers(0,2,(128,60),dtype=np.uint8)])
                reps,_=model.signatures(model.block)
                record["validation_states"]=len(reps)
            print(json.dumps(record),flush=True)
