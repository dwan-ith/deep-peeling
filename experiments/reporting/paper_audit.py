"""Read-only audit of the existing locked and development results."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / "results/hybrid"


def read(name):
    return [json.loads(line) for line in (ROOT / (name + ".jsonl")).read_text(
        encoding="utf-8-sig").splitlines() if line.strip()]


def audit():
    arms = defaultdict(dict)
    for r in read("decomp_peeling_300"):
        if r["bench"] == "synthetic":
            continue
        k = r["bench"], r["circuit"], tuple(r["outputs"])
        assert "error" not in r and k not in arms[r["arm"]] and r["budget"] == 300
        arms[r["arm"]][k] = r
    assert set(arms) == {"v4", "decomp", "sequential", "joint"}
    assert all(set(a) == set(arms["joint"]) for a in arms.values())
    scores = {}
    for arm, groups in arms.items():
        bits = scores[arm] = {}
        wide = noeq = 0
        for key, r in groups.items():
            assert r["support"] == arms["joint"][key]["support"]
            for i, s, st, z in zip(r["outputs"], r["support"], r["status"], r["z3_cex"], strict=True):
                pin = key[:2] + (i,)
                assert pin not in bits
                bits[pin] = st == "proven"
                wide += s > 12 and bits[pin]
                noeq += bits[pin] and z == 0
        print(arm, dict(outputs=len(bits), proven=sum(bits.values()), wide_proven=wide,
                        proven_no_cex=noeq, queries=sum(r["queries"] for r in groups.values()),
                        seconds=round(sum(r["seconds"] for r in groups.values()), 1)))
    print("joint/decomp success pairs", Counter((v, scores["decomp"][k]) for k,v in scores["joint"].items()))
    ratios = [arms["decomp"][k]["queries"] / r["queries"] for k,r in arms["joint"].items()]
    print("median paired query ratio", median(ratios), "groups with savings", sum(v > 1 for v in ratios))
    rows = read("decomp_heldout_epfl")
    assert len({(r["circuit"],r["output"]) for r in rows}) == len(rows)
    wide = [r for r in rows if r["support"] > 12 and r["status"] == "proven"]
    # Historical loop checks at most once per round, exits on unknown or unsat.
    print("EPFL", dict(targets=len(rows), proven=sum(r["status"]=="proven" for r in rows),
                       wide=sum(r["support"]>12 for r in rows), wide_proven=len(wide),
                       wide_without_z3_feedback=sum(r["z3_calls"]==1 for r in wide),
                       z3_counterexamples_wide_success=sum(r["z3_calls"]-1 for r in wide),
                       below_structural_table=sum(r["queries"] < 2**r["support"] for r in wide)))
    for name in ("sparse_count", "count_forest", "sparse_epfl"):
        print(name, Counter((r.get("width",r.get("stages")), r.get("rows",r.get("examples")),
                             r["status"]) for r in read(name)))
    for r in read("paired_neural_warm"):
        assert r["epochs"] > 0
        print(r["method"], r["seed"], r["epochs"], r["zero_test_errors"])


if __name__ == "__main__":
    audit()
