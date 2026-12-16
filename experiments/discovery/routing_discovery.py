"""Passive shuffled EPFL routing trials and random non-permutation routing."""
import json
from time import perf_counter
import numpy as np
import z3
from neural_circuits.hybrid import routing
from neural_circuits.hybrid.aiger import read_aiger


def trial(case, seed, n):
    rng = np.random.default_rng(seed)
    if case == "random":
        d = 71
        # 64 data pins, 5 selector pins, two unused pins. Nonbijective wiring.
        routes = rng.integers(0,64,(32,51))
        def simulate(x):
            return x[np.arange(len(x))[:,None], routes[x[:,64:69] @ (1<<np.arange(5))]]
        def ref(xs):
            outputs = []
            for path in routes.T:
                layer = [xs[i] for i in path]
                for selector in xs[64:69]:
                    layer = [z3.If(selector,b,a) for a,b in zip(layer[::2],layer[1::2])]
                outputs.append(layer[0])
            return outputs
    else:
        circuit = read_aiger("data/external/epfl/"+case+".aig")
        d = circuit.n_inputs
        simulate,ref = circuit.simulate,circuit.z3
    pin = rng.permutation(d)
    X = rng.integers(0,2,(n,d),dtype=np.uint8)
    Y = simulate(X[:,pin])
    order = rng.permutation(Y.shape[1])
    Y = Y[:,order]
    start = perf_counter()
    model = routing.fit(X,Y)
    elapsed = perf_counter()-start
    row = dict(case=case,seed=seed,n=n,d=d,m=len(order),fit_s=round(elapsed,4),status="abstain")
    if model:
        assert np.array_equal(model.predict(X),Y)
        xs = [z3.Bool(f"x{i}") for i in range(d)]
        target = ref([xs[i] for i in pin])
        outputs = model.z3_outputs(xs)
        s = z3.Solver()
        s.set(timeout=15000)
        s.add(z3.Or([v != target[i] for v,i in zip(outputs,order,strict=True)]))
        row.update(controls=len(model.controls), gates=len(model.gates),status=str(s.check()))
    return row


if __name__ == "__main__":
    for case in ("bar","random","ctrl","int2float","cavlc"):
        for seed in range(3):
            for n in ((4096,8192) if case=="bar" else (4096,)):
                print(json.dumps(trial(case,seed,n)),flush=True)
