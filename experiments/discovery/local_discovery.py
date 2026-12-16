"""Development experiments. References never participate in candidate selection."""
from itertools import product
from time import perf_counter
import json
import sys
import numpy as np
import z3
from neural_circuits.hybrid import local_rules, sparse_count
from neural_circuits.hybrid.aiger import read_aiger


def check(X, Y, target, method):
    start = perf_counter()
    arm = method
    if method == "portfolio":
        arm, m = local_rules.portfolio(X, Y)
    elif method == "forest":
        m = sparse_count.fit(X, Y, forest=True)
    else:
        m = local_rules.fit(X, Y, hidden=method != "flat", counts_only=method == "counts",
                            factor=method == "factor")
    elapsed = perf_counter()-start
    xs = [z3.Bool(f"x{i}") for i in range(X.shape[1])]
    ref, learned = target(xs), m.z3_outputs(xs)
    pairs = [(a,b) for a,b in zip(learned,ref,strict=True) if a is not None]
    statuses = []
    if pairs:
        s = z3.Solver()
        s.set(timeout=3000)
        diffs = [a != b for a,b in pairs]
        if s.check(z3.Or(diffs)) == z3.unsat:
            statuses = ["unsat"] * len(pairs)
        else:
            statuses = [str(s.check(diff)) for diff in diffs]
        pred = m.predict(X)
        if arm not in ("signed6","backward"):
            for i,h in enumerate(learned):
                if h is not None:
                    assert np.array_equal(pred[:,i], Y[:,i])
    reuse = {}
    for _,pins,t,_ in getattr(m, "contexts", []):
        if pins:
            reuse[pins,t] = reuse.get((pins,t),0)+1
    return dict(method=method, arm=arm, outputs=len(ref), proven=statuses.count("unsat"),
                wrong=statuses.count("sat"), unknown=statuses.count("unknown"),
                missing=len(ref)-len(pairs), shared=sum(v>1 for v in reuse.values()),
                fit_s=round(elapsed,5))


def mixed(seed, kind, n=512, w=16, audit=False):
    """Unknown random LUT transitions, random binary emissions and random wiring."""
    rng = np.random.default_rng(seed)
    d = 2*w+5
    pin = rng.permutation(d)
    # Each transition depends on all pins, balanced for 3 inputs.
    def essential(t,k):
        return all(any(((t >> i) ^ (t >> (i ^ (1<<j)))) & 1
                       for i in range(1<<k)) for j in range(k))
    tables = [t for t in range(256) if t.bit_count()==4 and essential(t,3)]
    binary = [t for t in range(16) if essential(t,2)]
    cells = []
    for i in range(w):
        parent = (-1 if i == 0 else int(rng.integers(i)) if kind in ("branch","general_branch") else i-1)
        emissions = ([t for t in range(256) if essential(t,3)]
                     if i and kind.startswith("general") else binary)
        cells.append((parent,int(rng.choice(emissions)),
                      int(rng.choice(binary if i == 0 else tables))))
    order = rng.permutation(w+1)
    X = rng.integers(0,2,(n,d),dtype=np.uint8)

    def evaluate(xs, symbolic=False, internal=False):
        def gate(t, args):
            # Reference is sum of minterms, independent of the learner's mux tree.
            if symbolic:
                return z3.Or([z3.And([v if b else z3.Not(v) for v,b in zip(args,bits)])
                              for j,bits in enumerate(product((0,1),repeat=len(args)))
                              if t >> j & 1])
            idx = sum(v << j for j,v in enumerate(reversed(args)))
            return ((t >> idx) & 1).astype(np.uint8)
        states, out = [], []
        for i,(parent,f,t) in enumerate(cells):
            a,b = xs[pin[2*i]],xs[pin[2*i+1]]
            inputs = [a,b]
            v = gate(f, inputs)
            if parent >= 0:
                h = states[parent]
                if kind.startswith("general"):
                    v = gate(f, [a,b,h])
                elif kind == "mux":
                    v = z3.If(h,a,b) if symbolic else np.where(h,a,b)
                else:
                    v = v ^ h
                inputs = [a,b,h]
            states.append(gate(t,inputs))
            out.append(v)
        out.append(states[-1])
        if internal:
            # Edges driving children. A random state may coincide with an output.
            return {j:states[p] for j,i in enumerate(order) if i<w
                    for p in [cells[i][0]] if p>=0}
        return [out[i] for i in order]
    result = X, np.column_stack(evaluate(X.T)), lambda xs:evaluate(xs, True)
    if audit:
        return (*result,lambda xs:evaluate(xs,True,True))
    return result


def arithmetic(seed, kind, n=106, w=32):
    rng = np.random.default_rng(seed)
    d = {"increment":w, "three":3*w, "unused":2*w+3, "mode":2*w+1}.get(kind,2*w)
    pin = rng.permutation(d)
    X = rng.integers(0,2,(n,d),dtype=np.uint8)
    def compute(xs, symbolic, order=None):
        def word(pins):
            if symbolic:
                return z3.Concat(z3.BitVecVal(0,2), *[z3.If(v,z3.BitVecVal(1,1),
                                 z3.BitVecVal(0,1)) for v in pins[::-1]])
            return sum(v.astype(np.int64)<<i for i,v in enumerate(pins))
        x = [xs[i] for i in pin]
        a = word(x[:w])
        if kind == "increment":
            value = a+1
        else:
            b = word(x[w:2*w])
            value = a+b
            if kind == "three":
                value += word(x[2*w:])
            if kind == "mode":
                value = (z3.If if symbolic else np.where)(x[-1], a-b, value)
        out = [z3.Extract(i,i,value)==1 if symbolic else ((value>>i)&1).astype(np.uint8)
               for i in range(w+1+int(kind=="three"))]
        if kind == "overflow":
            out.append((~(x[w-1]^x[2*w-1])) & (x[w-1]^out[w-1]))
        if kind == "extra":
            out.append(x[0] & x[-1])
        if kind == "truncated":
            out.pop()
        if kind == "hidden":
            out.pop(w//2)
        return out if order is None else [out[i] for i in order]
    ys = compute(X.T,False)
    order = rng.permutation(len(ys))
    Y = np.column_stack(ys)[:,order]
    if kind == "noise":
        Y ^= (rng.random(Y.shape)<.01).astype(np.uint8)
    return X, Y, lambda xs:compute(xs,True,order)


def epfl(seed, kind):
    aig = read_aiger("data/external/epfl/"+kind+".aig")
    rng = np.random.default_rng(seed)
    X = rng.integers(0,2,(512,aig.n_inputs),dtype=np.uint8)
    pin = rng.permutation(aig.n_inputs)
    out = rng.permutation(aig.n_outputs)
    def target(xs):
        refs = aig.z3([xs[i] for i in pin])
        return [refs[i] for i in out]
    return X, aig.simulate(X[:,pin])[:,out], target


def run(suite):
    provider, cases, methods, seeds = {
        "transfer":(lambda s,c:mixed(s,c,n=1024,w=12),
                    ["mux","general","general_branch"],["local","factor"],range(100,110)),
        "random":(mixed, ["chain","branch","mux"], ["flat","counts","local"],range(20)),
        "stress":(arithmetic,["add","unused","overflow","extra","three","increment",
                             "truncated","hidden","noise","mode"],
                  ["forest","local","portfolio"],range(5)),
        "real":(epfl,["adder","int2float","ctrl","priority","bar","cavlc"],
                ["flat","local"],range(3)),
    }[suite]
    for case in cases:
        for seed in seeds:
            X,Y,ref = provider(seed,case)
            for method in methods:
                result = check(X,Y,ref,method)
                print(json.dumps(dict(case=case,seed=seed,n=len(X),**result)),flush=True)


if __name__=="__main__":
    run(sys.argv[1])
