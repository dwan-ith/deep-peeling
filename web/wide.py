"""Sampled, shuffled addition for the studio. The reference is verification-only."""
import time
from threading import Lock
import numpy as np
import z3
from neural_circuits.hybrid.sparse_count import fit, sufficient_rows

_lock = Lock()


def learn(width, rows, seed):
    if not (1 <= width <= 128 and 8 <= rows <= 4096 and 0 <= seed < 2**32):
        raise ValueError("Expected width 1–128, rows 8–4096 and an unsigned 32-bit seed")
    with _lock:
        return _run(width, rows, seed)


def _run(w, n, seed):
    rng = np.random.default_rng(seed)
    pin, pout = rng.permutation(2*w), rng.permutation(w+1)
    X = rng.integers(0, 2, (n, 2*w), dtype=np.uint8)
    bits = X[:,pin].T
    def word(cols):
        return sum(v.astype(object) << i for i,v in enumerate(cols))
    total = word(bits[:w])+word(bits[w:])
    Y = np.column_stack([((total >> int(i)) & 1).astype(np.uint8) for i in pout])
    start = time.perf_counter()
    m = fit(X,Y)
    result = dict(width=w,rows=n,seed=seed,method="sparse_count",fitted=m.solved,
                  fit_ms=round((time.perf_counter()-start)*1000,2),
                  sufficient_rows_99=sufficient_rows(w),status="incomplete",
                  sample_rows=[
                      dict(a=hex(int(a)), b=hex(int(b)), s=hex(int(s)))
                      for a, b, s in zip(word(bits[:w])[:16], word(bits[w:])[:16], total[:16])
                  ])
    if m.solved != w+1:
        return result
    start = time.perf_counter()
    xs = [z3.Bool(f"x{i}") for i in range(2*w)]
    def bv(ids):
        return z3.Concat(z3.BitVecVal(0,1), *[
            z3.If(xs[i],z3.BitVecVal(1,1),z3.BitVecVal(0,1)) for i in reversed(ids)])
    ref = bv(pin[:w])+bv(pin[w:])
    solver = z3.Solver()
    solver.set(timeout=10000)
    solver.add(z3.Or([h != (z3.Extract(int(i),int(i),ref)==1)
                      for h,i in zip(m.z3_outputs(xs),pout,strict=True)]))
    status = solver.check()
    result.update(status=str(status),proof_ms=round((time.perf_counter()-start)*1000,2),
                  z3=z3.get_version_string())
    if status==z3.unsat:
        inverse = np.argsort(pin)
        result["stages"] = [
            dict(inputs=[int(inverse[j]) for j in gate.args[0][:2]],
                 pins=list(gate.args[0][:2]), output=int(pout[m.outputs.index(idx)]))
            for idx,gate in enumerate(m.pool) if gate.kind=="parity"]
        result["carry_output"] = int(pout[m.outputs.index(len(m.pool)-1)])
    return result
