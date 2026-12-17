import time
import numpy as np
import z3
from neural_circuits.hybrid.interface import InterfaceLearner


def test_learn_unknown_partition_exhaustive():
    p=np.random.default_rng(21).permutation(12)
    def ask(x):
        v=x[:,p]
        a=v[:,:3].sum(1)%2
        b=v[:,3:6].sum(1)%2
        return ((a & v[:,6]) ^ (b & v[:,7]) ^ v[:,8]).astype(np.uint8)
    model=InterfaceLearner(ask,12,4,time.time()+30).fit()
    x=[z3.Bool(f'x{i}') for i in range(12)]
    v=[x[i] for i in p]
    target=z3.Xor(z3.Xor(z3.And(z3.Xor(z3.Xor(v[0],v[1]),v[2]),v[6]),
                         z3.And(z3.Xor(z3.Xor(v[3],v[4]),v[5]),v[7])),v[8])
    s=z3.Solver()
    s.add(model.symbolic(x)!=target)
    assert s.check()==z3.unsat


def test_collision_splits_interface():
    def ask(x):
        return (x[:,0] ^ (x[:,1]&x[:,4]&x[:,5])).astype(np.uint8)
    model=InterfaceLearner(ask,6,0,time.time()+30)
    model.block=(0,1,2)
    model.rest=[3,4,5]
    model.contexts=np.zeros((1,6),np.uint8)
    model.reps,model.codes=model.signatures(model.block)
    assert len(model.reps)==2
    model.refit()
    xs=[z3.Bool(f'z{i}') for i in range(6)]
    old=model.symbolic(xs)
    model.boolean_code=True
    new=model.symbolic(xs)
    solver=z3.Solver()
    solver.add(old!=new)
    assert solver.check()==z3.unsat
    model.repair(np.array([0,1,0,0,1,1],np.uint8))
    assert len(model.reps)==4
    assert model.events==["split interface"]
