import numpy as np
import pytest
from web.expressions import learn, parse
from neural_circuits.hybrid.blind import learn_bits
from neural_circuits.hybrid.aiger import AigerCircuit
from experiments.discovery.blind_suite import certify


def test_shuffled_untyped_gates():
    def oracle(x):
        a,b,c,d = x.T
        return np.column_stack([b ^ d, (a & c) | d, a, b ^ b])
    model,_ = learn_bits(4,oracle)
    rows = (np.arange(16)[:,None] >> np.arange(4)) & 1
    assert model.solved == 4
    assert np.array_equal(model.predict(rows),oracle(rows))


def test_constant_checker_detects_rare_disagreement():
    aig=AigerCircuit(2,[0,6],[(6,2,4)])
    graph,_=learn_bits(2,lambda x:np.zeros((len(x),2),dtype=np.uint8))
    assert certify(aig,graph)=={"constant":1,"refuted":1}


@pytest.mark.parametrize("expr",["a * b","s ? b : a","(a + b) ^ (c + d)","a >> 1","popcount(a) >= 2"])
def test_wide_functions(expr):
    assert learn(expr,128,64,11)["status"]=="unsat"


def test_no_match_and_invalid_calls():
    assert learn("popcount(a ^ b)",32,64,0)["status"]=="incomplete"
    with pytest.raises(ValueError):
        parse("open(a)")
