"""The identical pin-only learner used on netlists, tested on shuffled expressions."""
import json
from collections import Counter
import numpy as np
import z3
from neural_circuits.hybrid.blind import learn_bits
from neural_circuits.hybrid.words import evaluate
from web.expressions import parse, symbolic
from .word_suite import TASKS


def trial(expr, seed=0, width=8, comparison=False):
    names, tree = parse(expr)
    n = len(names)*width
    rng = np.random.default_rng(seed)
    pins = rng.permutation(n)
    order = rng.permutation(2*width)
    def ask(X):
        words = X[:,pins].reshape(len(X),len(names),width) @ (1 << np.arange(width))
        y = np.array([evaluate(tree,dict(zip(names,row.tolist())),2*width) for row in words])
        return ((y[:,None] >> order) & 1).astype(np.uint8)
    xs = z3.Bools(" ".join(f"x{i}" for i in range(n)))
    bv = [z3.If(xs[i],z3.BitVecVal(1,1),z3.BitVecVal(0,1)) for i in pins]
    args = {name:z3.ZeroExt(width,z3.Concat(*reversed(bv[j*width:(j+1)*width]))) for j,name in enumerate(names)}
    target = symbolic(tree,args,2*width)
    if comparison:
        from .shared_suite import compare
        return compare(n,ask,xs,[z3.Extract(int(i),int(i),target)==1 for i in order],seed)
    model, queries = learn_bits(n,ask,seed)
    solver = z3.Solver()
    solver.set(timeout=500)
    counts = Counter()
    for idx,out in zip(order,model.z3_outputs(xs)):
        ref = z3.Extract(int(idx),int(idx),target)==1
        counts["abstain" if out is None else str(solver.check(out!=ref))] += 1
    return dict(expression=expr,queries=queries,seed=seed,width=width,complete=counts["unsat"]==2*width,**counts)


if __name__=="__main__":
    for expr in TASKS:
        print(json.dumps(trial(expr)),flush=True)
