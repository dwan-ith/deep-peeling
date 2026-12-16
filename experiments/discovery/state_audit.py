"""After fitting, check the hidden signal feeding each labeled child up to polarity."""
from dataclasses import replace
import json
import numpy as np
import z3
from experiments.discovery.local_discovery import mixed
from neural_circuits.hybrid.local_rules import fit, Lut


def trial(seed,kind):
    X,Y,ref,internal = mixed(seed,kind,1024,12,audit=True)
    model = fit(X,Y,factor=True)
    xs = [z3.Bool(f"x{i}") for i in range(model.n)]
    truth = internal(xs)
    signals = {j:model.n+model.gates.index(Lut(pins,t))
               for j,pins,t,_ in model.contexts if pins and j in truth}
    probe = replace(model,outputs=list(signals.values()))
    nodes = probe.z3_outputs(xs)
    def signature(v):
        return (v ^ v[0]).tobytes()
    observed = {signature(v) for v in np.column_stack([X,Y]).T}
    unseen = [i for i,v in zip(signals.values(),probe.predict(X).T)
              if signature(v) not in observed]
    solver = z3.Solver()
    solver.set(timeout=5000)
    # s XOR h must be constant. Choose polarity from the all-zero assignment.
    errors = []
    env = [(v,z3.BoolVal(False)) for v in xs]
    for j,node in zip(signals,nodes):
        mismatch = node ^ truth[j]
        at_zero = z3.simplify(z3.substitute(mismatch,*env))
        assert z3.is_false(at_zero) or z3.is_true(at_zero)
        errors.append(mismatch != at_zero)
    status = str(solver.check(z3.Or(errors))) if errors else "missing"
    return dict(seed=seed,case=kind,edges=len(truth),compared=len(errors),status=status,
                distinct_nodes=len(set(unseen)),nontrivial_edges=len(unseen))


if __name__ == "__main__":
    for seed in range(100,110):
        for kind in ("mux","general","general_branch"):
            print(json.dumps(trial(seed,kind)),flush=True)
