"""Regenerate paper tables from JSON lines. Run from project root."""
import csv
import json
from pathlib import Path
from collections import Counter
from statistics import median
from math import comb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path("results/hybrid")


def load(name,keys,size):
    rows=list(map(json.loads,(root/f"tcad_{name}.jsonl").read_text().splitlines()))
    assert len(rows)==len({tuple(r[k] for k in keys.split()) for r in rows})==size
    return rows


def paired(a,b):
    assert a.keys()==b.keys() and len(a)==20
    wins=sum(a[k] and not b[k] for k in a)
    losses=sum(b[k] and not a[k] for k in a)
    d=wins+losses
    p=min(1,2*sum(comb(d,i) for i in range(min(wins,losses)+1))/2**d)
    return wins,losses,p


def main():
    curves=load("curves","w seed arm n",1440)
    active=load("active","w seed cap method",960)
    routes=load("routes","n seed",40)
    equal=load("equal","w seed",105)
    runs=load("runs","w",8)
    print(Counter(r["vector"] for r in curves),sum(r["carry"]!=r["vector"] for r in curves))
    print("unique",sum(r["unique"] for r in equal),"run checks",
          [sum(r[k] for r in runs) for k in ("masks","multiple","patterns")])
    fig,axes=plt.subplots(2,2,figsize=(8,5),sharex=True,sharey=True)
    with (root/"tcad_pairs.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("study width budget method control exact control_exact wins losses p_two_sided_unadjusted".split())
        for w,ax in zip([8,12,16,20],axes.flat):
            ns=[2**k for k in range(7,16)]
            lines=[[],[]]
            for n in ns:
                a,b=[{r["seed"]:r["vector"]=="unsat" for r in curves if r["w"]==w and r["n"]==n and r["arm"]==m} for m in ("odd","upper")]
                out.writerow(["placement",w,n,"odd","upper",sum(a.values()),sum(b.values()),*paired(a,b)])
                for l,x in zip(lines,(a,b)):
                    l.append(sum(x.values())/20)
            for vals,style,label,color in zip(lines,("o-","s--"),("Odd sums + carry","Upper half + carry"),("#126579","#BC4B22")):
                ax.plot(range(9),vals,style,label=label,color=color,markersize=4)
            ax.set_title(f"{w}-bit operands")
            ax.set_xticks(range(0,9,2),ns[::2])
            ax.grid(alpha=.2)
        for w in (8,16,32,64,128,256):
            for cap in (64,128):
                rows=[r for r in active if r["w"]==w and r["cap"]==cap]
                a,b,c,d=[{r["seed"]:r["status"]=="exact" for r in rows if r["method"]==m} for m in ("checked","fixed","passive","margin")]
                print(w,cap,sum(a.values()),median(r["queries"] for r in rows if r["method"]=="checked"))
                for name,x in zip(("fixed","passive","margin"),(b,c,d)):
                    out.writerow(["active",w,rows[0]["budget"],"checked",name,sum(a.values()),sum(x.values()),*paired(a,x)])
        for n in (2048,3072):
            for name in ("uniform","stratified"):
                a,b=[{r["seed"]:r.get(m)=="proven" for r in routes if r["n"]==n} for m in ("coded",name)]
                out.writerow(["bar",128,n,"coded",name,sum(a.values()),sum(b.values()),*paired(a,b)])
    fig.supylabel("Fraction proved exact (20 seeds)",fontsize=11)
    fig.supxlabel("Uniform rows (log scale)",fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(root/"tcad_placement.png",dpi=200)


if __name__=="__main__":
    main()
