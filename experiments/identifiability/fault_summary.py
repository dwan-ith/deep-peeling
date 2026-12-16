"""Tabulate proofs, support and timeouts under four observation models."""
from pathlib import Path
from collections import Counter
import json


def summarize(records):
    for label in ["scalar_base","vector_base","scalar_seen","vector_seen"]:
        totals=Counter()
        for r in records:
            for j,f in enumerate(r["flags"]):
                wide=r["support"][j]>12
                missed=label in f
                if missed and f[label] is None:
                    raise ValueError("Inconclusive output")
                if not r["matched"]:
                    if not label.endswith("seen"):
                        totals["unmatched",wide,missed]+=1
                    continue
                proven=r["status"][j]=="proven"
                totals["matched",wide,missed]+=1
                totals["proven",wide,missed]+=proven
                totals["timeout",wide,missed]+=int(r["fit_timeout"])
        print(label)
        for wide in [True,False]:
            for missed in [True,False]:
                print("wide" if wide else "small","flagged" if missed else "unflagged",
                      {k:totals[k,wide,missed] for k in ["matched","proven","timeout","unmatched"]})


if __name__=="__main__":
    records=list(map(json.loads,Path("results/hybrid/fault_identifiability.jsonl").read_text().splitlines()))
    print(len(records),"designs",sum(r["checks"] for r in records),"solver calls",
          sum(r["unknown"] for r in records),"unknown")
    summarize(records)
