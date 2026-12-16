"""Synthetic development trials. Independent word-level reference, no repair."""
import json
import time
import numpy as np
import z3
from neural_circuits.hybrid.anchored import fit
from neural_circuits.hybrid.signed_count import fit as signed
from neural_circuits.hybrid.sparse_count import fit as sparse


def trial(w, seed, n, case="add", hidden=0, noise=0., method="anchor", check_carry=False):
    rng = np.random.default_rng(seed)
    d = 2*w + int(case in ("cin", "mode"))
    pin = rng.permutation(d)
    visible = (list(range(1, w, 2)) + [w] if hidden == "even"
               else list(range(hidden, w+1)))
    if case == "constants":
        visible += [w+1, w+2]
    out = rng.permutation(visible)
    flip = np.zeros(len(out), np.uint8)
    if case == "invert":
        flip[0] = 1
    X = rng.integers(0, 2, (n, d), dtype=np.uint8)
    # Independent Python integer and SMT bit-vector arithmetic.
    def target(x, symbolic):
        def word(bits):
            if symbolic:
                return z3.Concat(z3.BitVecVal(0, 1), *[
                    z3.If(v, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for v in bits[::-1]])
            return sum((v.astype(object) << i) for i, v in enumerate(bits))
        a, b = word(x[:w]), word(x[w:2*w])
        value = a+b
        if case == "cin":
            value = value + (z3.If(x[-1], z3.BitVecVal(1,w+1), z3.BitVecVal(0,w+1))
                             if symbolic else x[-1])
        elif case == "sub":
            value = a-b
        elif case == "mode":
            value = (z3.If if symbolic else np.where)(x[-1], a-b, a+b)
        if symbolic:
            bits = [z3.Extract(i,i,value) == 1 for i in range(w+1)] + [
                z3.BoolVal(False), z3.BoolVal(True)]
            return [bits[i] ^ bool(f) for i, f in zip(out, flip)]
        bits = [((value >> i) & 1).astype(np.uint8) for i in range(w+1)]
        bits += [np.zeros(n, np.uint8), np.ones(n, np.uint8)]
        return np.stack([bits[i] for i in out], axis=1) ^ flip

    Y = target(X[:, pin].T, False)
    if noise:
        Y ^= (rng.random(Y.shape) < noise).astype(np.uint8)
    if case == "one_error":
        Y[0, 0] ^= 1
    start = time.perf_counter()
    if method == "sparse":
        model = sparse(X, Y)
    else:
        decoder = {"anchor": fit, "signed": signed, "signed6": signed}[method]
        options = {"errors": 6} if method == "signed6" else {}
        model = decoder(X, Y, search_switch=case == "mode", **options)
    elapsed = time.perf_counter() - start
    status = "abstain"
    metrics = {"carry": "abstain"} if check_carry else {}
    if model is not None and (method != "sparse" or model.solved == len(out)):
        xs = [z3.Bool(f"x{i}") for i in range(d)]
        ref = target([xs[i] for i in pin], True)
        solver = z3.Solver()
        solver.set(timeout=5000)
        diffs = [a != b for a, b in zip(model.z3_outputs(xs), ref, strict=True)]
        if check_carry:
            solver.push()
            solver.add(diffs[list(out).index(w)])
            metrics["carry"] = str(solver.check())
            solver.pop()
        solver.add(z3.Or(diffs))
        status = str(solver.check())
    return dict(w=w, seed=seed, n=n, case=case, hidden=hidden, noise=noise,
                method=method, status=status, fit_s=round(elapsed, 5), **metrics)


def grid():
    for seed in range(10):
        for n in (106, 512, 2048):
            for case in ("add","cin","sub","invert","constants","one_error","mode"):
                yield trial(64, seed, n, case)
            for noise in (.01, .04):
                yield trial(64, seed, n, noise=noise)
            for case in ("add","one_error"):
                yield trial(64, seed, n, case, method="sparse")
        for hidden in (0, 2, 4, 6, 8):
            for n in (512, 2048, 8192):
                yield trial(8, seed, n, hidden=hidden)
    for seed in range(3):
        yield trial(512, seed, 2048, noise=.01)


def signed_grid():
    for seed in range(10):
        for case in ("add","cin","sub","invert","constants","one_error","mode"):
            yield trial(64, seed, 106, case, method="signed")
        yield trial(64, seed, 106, noise=.01, method="signed")
    for seed in range(3):
        yield trial(512, seed, 106, "one_error", method="signed")


if __name__ == "__main__":
    import sys
    trials = signed_grid() if "--signed" in sys.argv else grid()
    if "--noise" in sys.argv:
        trials = (trial(64, seed, 106, noise=p, method="signed6")
                  for seed in range(10) for p in (.01, .04))
    if "--placement" in sys.argv:
        trials = (trial(16, seed, 1024, hidden=h, check_carry=True)
                  for seed in range(100, 150) for h in (8, "even"))
    if "--scale" in sys.argv:
        trials = (trial(w, seed, 1024, hidden=h, check_carry=True)
                  for w in (8, 12, 16, 20, 32, 64) for seed in range(200, 220)
                  for h in (w//2, "even"))
    if "--curve" in sys.argv:
        trials = (trial(16, seed, n, hidden=h, check_carry=True)
                  for seed in range(400,420) for h in (8,"even")
                  for n in (128,256,512,1024,2048,4096,8192))
    for row in trials:
        print(json.dumps(row), flush=True)
