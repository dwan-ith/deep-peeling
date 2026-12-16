import itertools
import numpy as np
from experiments.identifiability.iwls_ambiguity import invariant,limits,largest,unique_pairs
from experiments.identifiability.fault_identifiability import audit
from experiments.identifiability.fault_crosscheck import crosscheck
from neural_circuits.hybrid.aiger import AigerCircuit


def test_word_extremes():
    for g in range(2,6):
        weights = [1<<j for j in range(g)]*2
        for t in range(2*g+1):
            sums = list(map(sum,itertools.combinations(weights,t)))
            assert limits(g,t)==(min(sums),max(sums))


def test_nonconstant_probability():
    for w in range(4,8):
        rows=list(itertools.product(range(1<<w),repeat=2))
        for g in range(2,w-1):
            count=sum(not invariant(a,b,w,g) for a,b in rows)
            assert count*(1<<(w-1-g)) == ((1<<(2*g))-4*g-2)*(1<<(2*w-2*g))
        assert unique_pairs(rows,w)
        assert largest(rows,w)==1


def test_distinct_low_permutations():
    g=2
    w=4
    weights = sorted(set(itertools.permutations([1,1,2,2])))
    tables = set()
    for p in weights:
        tables.add(tuple((sum(i*j for i,j in zip(p,x))+high)>>(w-1)&1
                         for x in itertools.product(range(2),repeat=4)
                         for high in (0,4)))
    assert len(tables)==6


def test_sibling_disambiguation_and_independent_rewrite():
    # y0 = a AND b, y1 = a. a stuck high changes y0 only outside the sample.
    c=AigerCircuit(2,[6,2],[(6,2,4)],"tiny")
    X=np.array([[0,0],[1,0],[1,1]],dtype=np.uint8)
    flags,_=audit(c,X,len(X),detail=True)
    assert "scalar_base" in flags[0] and "vector_base" not in flags[0]
    other=crosscheck(c,X)
    for i,f in enumerate(flags):
        for key in ("vector","scalar"):
            assert other[key][i]==f.get(key+"_base",{}).get("count",0)
