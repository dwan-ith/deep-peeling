"""Newly generated transfers. All candidates use only raw binary membership queries."""
import json
import numpy as np
import z3
from .shared_suite import compare


def affine_check(graph, p, groups):
    """Symbolic GF(2) coefficient propagation, rejecting unsupported gates."""
    one=1<<graph.n
    vals=[1<<i for i in range(graph.n)]
    for gate in graph.gates:
        args=[vals[i] for i in gate.pins]
        out=None
        if not args: out=one*gate.table
        elif gate.table==6 and len(args)==2 and None not in args:
            out=args[0]^args[1]
        elif gate.table==202 and len(args)==3 and all(a in (0,one) for a in args[:2]) and args[2] is not None:
            out=args[0] if args[0]==args[1] else args[2]^args[0]
        vals.append(out)
    return [o is not None and vals[o]==sum(1<<int(p[i]) for i in np.flatnonzero(col))
            for o,col in zip(graph.outputs,groups.T,strict=True)]


def run(kind, seed):
    rng=np.random.default_rng(seed)
    n=64
    p=rng.permutation(n)
    xs=[z3.Bool(f"x{i}") for i in range(n)]
    z=[xs[i] for i in p]
    if kind=="compare":
        def ask(x):
            a,b=np.split(x[:,p],2,axis=1)
            w=1<<np.arange(32)
            return (a@w < b@w).astype(np.uint8)[:,None]
        def word(v):
            return z3.Concat(*[z3.If(i,z3.BitVecVal(1,1),z3.BitVecVal(0,1)) for i in reversed(v)])
        ref=[z3.ULT(word(z[:32]),word(z[32:]))]
    elif kind=="routes":
        routes=rng.integers(5,n,(32,16))
        def ask(x):
            v=x[:,p]
            return v[np.arange(len(v))[:,None],routes[v[:,:5]@(1<<np.arange(5))]]
        ref=[]
        for path in routes.T:
            level=[z[i] for i in path]
            for bit in z[:5]:
                level=[z3.If(bit,b,a) for a,b in zip(level[::2],level[1::2])]
            ref.append(level[0])
    elif kind=="parity":
        groups=rng.integers(0,2,(n,12),dtype=np.uint8)
        def ask(x): return (x[:,p]@groups)&1
        ref=[]
        for col in groups.T:
            out=z3.BoolVal(False)
            for i in np.flatnonzero(col): out=z3.Xor(out,z[i])
            ref.append(out)
    elif kind=="tribes":
        def ask(x): return x[:,p].reshape(len(x),16,4).min(2).max(1)[:,None]
        ref=[z3.Or(*[z3.And(*z[i:i+4]) for i in range(0,n,4)])]
    extra=(lambda g:affine_check(g,p,groups)) if kind=="parity" else None
    for row in compare(n,ask,xs,ref,seed,extra_check=extra):
        yield dict(circuit=kind,**row)


if __name__=="__main__":
    for seed in range(720,725):
        for kind in ("compare","routes","parity","tribes"):
            for result in run(kind,seed):
                print(json.dumps(result),flush=True)
