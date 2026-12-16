"""
v3 vs v4 side by side: our benchmark families (3 seeds) and EPFL.

v3 rows come from the main checkout's frozen v3 run; v4 rows from this
branch.  EPFL is *unseen* for v3 and *seen* for v4 (the v4 fixes were found
by analysing the v3 EPFL failures), and the table says so.

    python experiments/arithmetic/compare_versions.py [path/to/v3/results/hybrid]
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V4 = os.path.join(ROOT, "results", "hybrid")
V3 = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(ROOT), "Neural Circuits", "results", "hybrid")


def load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def core(rows):
    out = defaultdict(dict)
    for r in rows:
        if r.get("ablation", "full") != "full" or r.get("order") or not r.get("membership", True) \
                or r.get("resource_failure"):
            continue
        key = (r["family"], r["m"])
        if r.get("error"):
            out[key][r["seed"]] = "timeout" if r.get("timeout") else "error"
        else:
            out[key][r["seed"]] = (r["proven"], r["n_outputs"], r["equivalence_cex"])
    return out


def cell(d):
    if not d:
        return "—"
    parts = []
    for s in sorted(d):
        v = d[s]
        parts.append(v if isinstance(v, str) else f"{v[0]}/{v[1]} ({v[2]})")
    return ", ".join(parts)


def epfl(rows):
    out = {}
    for r in rows:
        if r.get("resource_failure"):
            continue
        out[(r["circuit"], r["variant"])] = (r.get("error") or f"{r['proven']}/{r['n_outputs']}")
    return out


def main():
    c3, c4 = core(load(os.path.join(V3, "deep_v2.jsonl"))), core(load(os.path.join(V4, "deep_v4.jsonl")))
    e3, e4 = epfl(load(os.path.join(V3, "epfl.jsonl"))), epfl(load(os.path.join(V4, "epfl_v4.jsonl")))
    L = ["# Deep peeling v3 vs v4", "",
         "Per seed: outputs proven / outputs (reference counterexamples). Goal: all proven, 0 counterexamples.", "",
         "## Our benchmark families (3 seeds, random examples + membership queries)", "",
         "| circuit | v3 | v4 |", "|---|---|---|"]
    for key in sorted(set(c3) | set(c4), key=lambda k: (k[0], k[1])):
        L.append(f"| {key[0]} {key[1]} | {cell(c3.get(key))} | {cell(c4.get(key))} |")
    L += ["", "## EPFL (unseen for v3; **seen** for v4: its fixes came from the v3 failures)", "",
          "| circuit | v3 deep | v4 deep | v3 single layer | v4 single layer |", "|---|---|---|---|---|"]
    for name in sorted({c for c, _ in e3} | {c for c, _ in e4}):
        L.append(f"| {name} | {e3.get((name, 'deep'), '—')} | {e4.get((name, 'deep'), '—')} | "
                 f"{e3.get((name, 'single'), '—')} | {e4.get((name, 'single'), '—')} |")
    text = "\n".join(L) + "\n"
    with open(os.path.join(V4, "V3_VS_V4.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
