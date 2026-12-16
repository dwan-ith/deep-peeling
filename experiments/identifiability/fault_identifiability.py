"""Independent single-node audit. Positive flags require a replayed SAT witness."""
import hashlib
import json
from pathlib import Path
import numpy as np
import z3
from experiments.realbench import load, cone_supports


def packed(X):
    return [int.from_bytes(b.tobytes(),"little") for b in
            np.packbits(X.T.astype(np.uint8),axis=1,bitorder="little")]


def audit(c,X,base,detail=False,witnesses=None):
    n = c.n_inputs
    gates = {lhs//2:(a,b) for lhs,a,b in c.ands}
    fan = {}
    for v,(a,b) in gates.items():
        for u in (a//2,b//2):
            fan.setdefault(u,[]).append(v)
    assert all(v>max(a//2,b//2) for v,(a,b) in gates.items())
    outs = [o//2 for o in c.outputs]
    cone = {}
    for j,v in enumerate(outs):
        cone.setdefault(v,set()).add(j)
    for v,(a,b) in reversed(list(gates.items())):
        for u in (a//2,b//2):
            cone.setdefault(u,set()).update(cone.get(v,()))

    def evaluate(x,one,zero):
        values = dict(enumerate([zero,*x]))
        for v,(a,b) in gates.items():
            values[v] = ((values[a//2]^one if a%2 else values[a//2]) &
                         (values[b//2]^one if b%2 else values[b//2]))
        return values

    def inject(good,site,stuck,one,desc):
        bad = {site:stuck}
        for v in desc:
            a,b = gates[v]
            va = bad.get(a//2,good[a//2])
            vb = bad.get(b//2,good[b//2])
            bad[v] = (va^one if a%2 else va) & (vb^one if b%2 else vb)
        return bad

    full = (1<<len(X))-1
    initial = (1<<base)-1
    sim = evaluate(packed(X),full,0)
    assert packed(c.simulate(X)) == [sim[o//2] ^ (full if o%2 else 0) for o in c.outputs]
    xs = [z3.Bool(f"p{i}") for i in range(n)]
    good = evaluate(xs,z3.BoolVal(True),z3.BoolVal(False))
    flags = [dict() for _ in outs]
    uncertain = [set() for _ in outs]
    stats = dict(checks=0,unknown=0)
    for site in sorted(cone):
        if not site or not cone[site]:
            continue
        desc = set()
        todo = [site]
        while todo:
            for child in fan.get(todo.pop(),()):
                if child not in desc:
                    desc.add(child)
                    todo.append(child)
        desc = sorted(desc)
        for bit in (0,1):
            bad = inject(sim,site,full if bit else 0,full,desc)
            delta = {j:bad[outs[j]] ^ sim[outs[j]] for j in cone[site]}
            any_all = any(delta.values())
            any_base = any(v & initial for v in delta.values())
            symbolic = None
            for j,d in delta.items():
                if d & initial:
                    continue
                keys = ["scalar_base"]
                if not any_base:
                    keys.append("vector_base")
                if not d:
                    keys.append("scalar_seen")
                    if not any_all:
                        keys.append("vector_seen")
                if not detail and all(k in flags[j] for k in keys):
                    continue
                if d:
                    # The extra training rows themselves witness non-equivalence.
                    idx = (d & -d).bit_length()-1
                    witness = X[idx].tolist()
                else:
                    if symbolic is None:
                        symbolic = inject(good,site,z3.BoolVal(bool(bit)),z3.BoolVal(True),desc)
                    solver = z3.Solver()
                    solver.set(timeout=2000)
                    solver.add(symbolic[outs[j]] != good[outs[j]])
                    ans = solver.check()
                    stats["checks"] += 1
                    if ans == z3.unsat:
                        continue
                    if ans == z3.unknown:
                        stats["unknown"] += 1
                        uncertain[j].update(keys)
                        continue
                    model = solver.model()
                    witness = [int(z3.is_true(model.eval(x,model_completion=True))) for x in xs]
                ref = evaluate(witness,1,0)
                alt = inject(ref,site,bit,1,desc)
                assert ref[outs[j]] != alt[outs[j]]
                if witnesses is not None:
                    witnesses.append((site,bit,j,witness))
                for k in keys:
                    if k not in flags[j]:
                        flags[j][k] = dict(site=site,value=bit,
                            witness_hex=hex(sum(v<<i for i,v in enumerate(witness))),count=0)
                    flags[j][k]["count"] += 1
    for j,unknown in enumerate(uncertain):
        for k in unknown - flags[j].keys():
            flags[j][k] = None
    return flags,stats


def run():
    root = Path("results/hybrid")
    for bench in ("iscas85","itc99"):
        for r in map(json.loads,(root/f"{bench}_v2_1.jsonl").read_text().splitlines()):
            name = r["circuit"]
            if (r["variant"]!="deep" or r["seed"]!=0 or name=="c6288"
                    or (bench=="itc99" and int(name[1:3])>13)):
                continue
            c = load(bench,name)
            X = np.random.default_rng(0).integers(0,2,(8000,c.n_inputs),dtype=np.uint8)
            support = list(map(len,cone_supports(c)))
            matched = "rows_sha256" in r
            if matched:
                path = root/"rows"/f"v2_1_{bench}_{name}_s0_{r['limit_s']:g}_{r['source_sha256'][:12]}.npz"
                archived = np.load(path)["X"]
                assert hashlib.sha256(archived.tobytes()).hexdigest()==r["rows_sha256"]
                assert np.array_equal(archived[:8000],X) and support==r["support"]
                X = archived
            detail = name=="c880"
            flags,stats = audit(c,X,8000,detail)
            print(json.dumps(dict(name=name,rows=len(X),matched=matched,detail=detail,
                fit_timeout=r.get("fit_time_limit_hit"),support=support,flags=flags,
                status=r.get("status") if matched else None,**stats)),flush=True)


if __name__=="__main__":
    run()
