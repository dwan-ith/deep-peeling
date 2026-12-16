import numpy as np
import pytest
import z3
from experiments.discovery.local_discovery import arithmetic, mixed
from neural_circuits.hybrid import local_rules, routing


def prove(model, target):
    assert model.solved == len(model.outputs)
    xs = [z3.Bool(f"x{i}") for i in range(model.n)]
    s = z3.Solver()
    s.add(z3.Or([a != b for a,b in zip(model.z3_outputs(xs),target(xs),strict=True)]))
    assert s.check() == z3.unsat


@pytest.mark.parametrize("family",["mux","general","general_branch","branch"])
def test_unknown_luts(family):
    X,Y,target = mixed(203,family,1024,8)
    m = local_rules.discover(X,Y)
    assert np.array_equal(m.predict(X),Y)
    prove(m,target)
    assert local_rules.fit(X,Y,hidden=False).solved < m.solved


@pytest.mark.parametrize("family",["add","overflow","unused","extra","truncated"])
def test_unknown_interface(family):
    X,Y,target = arithmetic(97,family,512,8)
    m = local_rules.discover(X,Y)
    assert np.array_equal(m.predict(X),Y)
    prove(m,target)


def test_routing_and_composition():
    rng = np.random.default_rng(3)
    X = rng.integers(0,2,(2048,10),dtype=np.uint8)
    addresses = X[:,8] + 2*X[:,9]
    route = (np.arange(8)[None,:]+addresses[:,None])%8
    Y = X[np.arange(len(X))[:,None],route]
    Y[:,0] ^= 1
    Y = np.column_stack((X[:,0] & X[:,1],Y))
    model = local_rules.discover(X,Y,factor_limit=0)
    assert set(model.controls)=={8,9}
    inputs = ((np.arange(1024)[:,None]>>np.arange(10))&1).astype(np.uint8)
    output = model.predict(inputs)
    for x,y in zip(inputs,output):
        expected = np.roll(x[:8],-int(x[8]+2*x[9]))
        expected[0] ^= 1
        assert y[0]==(x[0]&x[1]) and np.array_equal(y[1:],expected)


def test_tie_policy():
    assert routing._infer_by_reuse([[[0],[0],[0]],[[1],[1],[1,2]]])[-1][-1]==1
    assert routing._infer_by_reuse([[[0],[0]],[[1],[1,2]]]) is None
    assert routing._infer_by_reuse([[[0]]*5,[[1],[1],[2],[2],[1,2]]]) is None


def test_reject_invalid():
    for module in (routing,local_rules):
        with pytest.raises(ValueError):
            module.fit([[1,2]],[[1]])
