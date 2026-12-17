import numpy as np
from neural_circuits.hybrid.shared_probe import learn
from experiments.discovery.shared_cover import trial


def test_unsigned_rank_zero_and_permuted_comparator():
    p=np.random.default_rng(77).permutation(12)
    def oracle(x):
        a,b=np.split(x[:,p],2,axis=1)
        weights=1<<np.arange(6)
        return (a@weights<b@weights).astype(np.uint8)[:,None]
    batches=[]
    def counted(x):
        batches.append(len(x))
        return oracle(x)
    g,methods,rows=learn(12,counted)
    assert rows==sum(batches) and methods==["majority"]
    x=((np.arange(4096)[:,None]>>np.arange(12))&1).astype(np.uint8)
    assert np.array_equal(g.predict(x),oracle(x))


def test_hidden_shared_routing():
    def oracle(x):
        data=x[:,2:]
        sel=x[:,0]+2*x[:,1]
        return data[np.arange(len(x))[:,None],(sel[:,None]+np.arange(8))%8]
    graph,_,_=learn(10,oracle)
    x=((np.arange(1024)[:,None]>>np.arange(10))&1).astype(np.uint8)
    assert graph.solved==8 and np.array_equal(graph.predict(x),oracle(x))


def test_cover_only_uses_same_samples():
    base,extended=trial(954,False)
    assert base['rows']==extended['rows']
    assert extended['state']=='unsat'
