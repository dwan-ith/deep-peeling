"""Artificial composition of two seen AIGs. The two blocks share 135 inputs."""
import json
from time import perf_counter
import numpy as np
import z3
from neural_circuits.hybrid.aiger import read_aiger
from neural_circuits.hybrid.local_rules import discover


def trial(seed,n=4096,reuse=False):
    rng = np.random.default_rng(seed)
    add,bar = [read_aiger("data/external/epfl/"+s+".aig") for s in ("adder","bar")]
    pins = [rng.permutation(add.n_inputs)[:a.n_inputs] for a in (add,bar)]
    X = rng.integers(0,2,(n,add.n_inputs),dtype=np.uint8)
    Y = np.column_stack([a.simulate(X[:,p]) for a,p in zip((add,bar),pins)])
    order = rng.permutation(Y.shape[1])
    start = perf_counter()
    model = discover(X,Y[:,order],reuse=reuse)
    fit_s = perf_counter()-start
    pred = model.predict(X)
    assert all(np.array_equal(pred[:,j],Y[:,order[j]]) for j,h in enumerate(model.outputs)
               if h is not None)
    xs = [z3.Bool(f"x{i}") for i in range(X.shape[1])]
    target = [v for a,p in zip((add,bar),pins) for v in a.z3([xs[i] for i in p])]
    learned = model.z3_outputs(xs)
    results = []
    for name,subset in [("adder",order<add.n_outputs),("bar",order>=add.n_outputs)]:
        miter = [learned[i]!=target[order[i]] for i in np.flatnonzero(subset)
                 if learned[i] is not None]
        s = z3.Solver()
        s.set(timeout=30000)
        s.add(z3.Or(miter))
        results.append(dict(block=name,fitted=len(miter),outputs=int(sum(subset)),
                            status=str(s.check()) if miter else "abstain"))
    return dict(seed=seed,n=n,local=len(model.contexts),controls=len(getattr(model,"controls",())),
                gates=len(model.gates),fit_s=round(fit_s,4),blocks=results)


if __name__=="__main__":
    for seed in (41,42,43):
        print(json.dumps(trial(seed)),flush=True)
