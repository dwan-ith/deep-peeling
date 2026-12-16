"""Restricted diagnosis on c880. All hypotheses known, target identity withheld."""
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import z3
from experiments.identifiability.fault_crosscheck import mutate
from experiments.identifiability.fault_identifiability import audit
from experiments.realbench import load


def signatures(models,X):
    return [m.simulate(X) for m in models]


def distinguish(models):
    """Minimum nonadaptive batch separating every pair in this version space."""
    pairs=list(combinations(range(len(models)),2))
    s=z3.Solver()
    s.set(timeout=15000)
    rows=[]
    differences={p:[] for p in pairs}
    for k in range(len(models)-1):
        xs=[z3.Bool(f"x{k}_{i}") for i in range(models[0].n_inputs)]
        rows.append(xs)
        preds=[m.z3(xs) for m in models]
        for i,j in pairs:
            differences[i,j].append(z3.Or([a!=b for a,b in zip(preds[i],preds[j],strict=True)]))
        s.push()
        s.add([z3.Or(ds) for ds in differences.values()])
        answer=s.check()
        if answer==z3.sat:
            m=s.model()
            return np.array([[z3.is_true(m.eval(x,model_completion=True)) for x in row]
                             for row in rows],dtype=np.uint8)
        if answer!=z3.unsat:
            raise RuntimeError("batch optimality unresolved")
        s.pop()
    raise ValueError("equivalent hypotheses or empty version space")


def identified(predictions,batch):
    """For each possible hidden target, keep exactly matching candidates."""
    buckets=np.zeros((len(predictions),len(predictions[0])//batch),dtype=int)
    for i,j in combinations(range(len(predictions)),2):
        equal=(predictions[i]==predictions[j]).reshape(len(buckets[i]),-1).all(axis=1)
        buckets[i]+=equal
        buckets[j]+=equal
    return buckets==0


def branch_witness(c,X):
    """Find a pin of a single AND that can be tied despite node coverage."""
    xs=[z3.Bool(f"b{i}") for i in range(c.n_inputs)]
    ref=c.z3(xs)
    Y=c.simulate(X)
    for k,(v,a,b) in enumerate(c.ands):
        for pin in (0,1):
            for bit in (0,1):
                gates=c.ands.copy()
                gates[k]=(v,bit,b) if pin==0 else (v,a,bit)
                alt=replace(c,ands=gates)
                if not np.array_equal(alt.simulate(X),Y):
                    continue
                s=z3.Solver()
                s.add(z3.Or([u!=w for u,w in zip(ref,alt.z3(xs),strict=True)]))
                if s.check()==z3.sat:
                    model=s.model()
                    row=np.array([[z3.is_true(model.eval(x,model_completion=True)) for x in xs]],dtype=np.uint8)
                    diff=np.flatnonzero((c.simulate(row)!=alt.simulate(row))[0])
                    assert len(diff)
                    return dict(gate=v//2,pin=pin,tied_literal=bit,changed_outputs=diff.tolist(),
                                witness="".join(map(str,row[0])))
    return None


def run():
    root=Path("results/hybrid")
    r=next(t for t in map(json.loads,(root/"fault_identifiability.jsonl").read_text().splitlines())
           if t["name"]=="c880")
    assert r["detail"] and not r["unknown"]
    faults=[f["vector_base"] for f in r["flags"] if "vector_base" in f]
    assert all(f["count"]==1 for f in faults)
    sites=sorted(set((f["site"],f["value"]) for f in faults))
    c=load("iscas85","c880")
    models=[c]+[mutate(c,*p) for p in sites]
    base=np.random.default_rng(0).integers(0,2,(8000,c.n_inputs),dtype=np.uint8)
    assert all(np.array_equal(c.simulate(base),m.simulate(base)) for m in models)
    chosen=distinguish(models)
    assert identified(signatures(models,chosen),len(chosen)).all()
    flags,stats=audit(c,np.vstack([base,chosen]),len(base),detail=True)
    assert not stats["unknown"]
    coverage={key:[j for j,f in enumerate(flags) if key in f]
              for key in ("scalar_base","vector_base","scalar_seen","vector_seen")}
    trials=100000
    random=np.random.default_rng(809).integers(0,2,(trials*len(chosen),c.n_inputs),dtype=np.uint8)
    ids=identified(signatures(models,random),len(chosen))
    extra=np.array([list(map(int,v)) for v in json.loads((root/"fault_replay.json").read_text())["patterns"]],
                   dtype=np.uint8)
    return dict(sites=sites,queries=len(chosen),patterns=["".join(map(str,t)) for t in chosen],**coverage,
                directed_unique=len(models),trials=trials,random_unique_by_target=ids.sum(axis=1).tolist(),
                random_batch_all=int(ids.all(axis=0).sum()),after_node_coverage=branch_witness(c,np.vstack([base,extra])))


if __name__=="__main__":
    print(json.dumps(run()))
