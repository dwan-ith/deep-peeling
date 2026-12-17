from itertools import combinations,permutations
import numpy as np
from experiments.arithmetic.tcad_active import identify,oracle
from experiments.discovery.tcad_routes import plan
from experiments.identifiability.iwls_ambiguity import unique_pairs


def test_pair_certificate_exhaustive():
    for w in range(2,9):
        for a,b in combinations(range(2*w),2):
            assert ((1<<(a//2))+(1<<(b//2))>=1<<w)==(a//2==b//2==w-1)


def test_active_small_all_permutations():
    for p in permutations(range(6)):
        pin=np.array(p)
        truth=[tuple(sorted(t)) for t in zip(p[:3][::-1],p[3:][::-1])]
        fit,n=identify(3,oracle(3,pin),np.random.default_rng(5),"checked",2048)
        assert fit==truth and n<=2048


def test_coded_mux_and_lower_bound():
    # Four data pins, one selector, two outputs. 64 consistent maps after samples.
    X=np.array([[0,0,0,0,0],[0,1,0,1,1]],np.uint8)
    def ask(x):
        return np.where(x[:,4,None],x[:,[0,3]],x[:,[2,1]])
    rank=np.array([4,0,1,2,3])
    m,q,_=plan(X,ask(X),rank,1)
    assert m==4**2*2**2 and len(q)==3
    Z=np.vstack((X,q))
    assert plan(Z,ask(Z),rank,1)[0]==1
    for i in range(3):
        less=np.delete(Z,i+2,axis=0)
        assert plan(less,ask(less),rank,1)[0]>1


def test_all_zero_is_ambiguous():
    assert not unique_pairs([(0,0)]*50,8)
