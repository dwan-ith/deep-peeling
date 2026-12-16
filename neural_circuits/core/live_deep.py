"""
Deep peeling for the live studio.

The learner sees a random share of the truth table (``examples_pct``) and, if
allowed, may ask for the value of inputs it chooses (membership queries).  The
learned circuit is then checked on all 2^n rows: that check is a proof for the
studio's small problems.

The result keeps the fields the studio already draws (truth table, per-output
polynomial, baselines) and adds ``deep``: the learned signal graph, every
signal's value on all 2^n rows (hex), and the peeling rounds.
"""

from __future__ import annotations

import itertools
import time
from typing import Any, Dict, List, Optional

import numpy as np

from neural_circuits.hybrid.deep import DeepPeeler

SHOW_TERMS = 48  # polynomial terms listed in the term breakdown (the drawing uses the graph)


def _full_table(D: Dict[str, Any]):
    """All 2^n rows in itertools.product order (first input most significant), with outputs."""
    n = D["n_in"]
    Xall = np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.uint8)
    X = D["X"].numpy().astype(np.uint8)
    Y = D["Y"].numpy().astype(np.uint8)
    if Y.ndim == 1:
        Y = Y[:, None]
    look = {tuple(r): y for r, y in zip(X.tolist(), Y)}
    Yall = np.stack([look[tuple(r)] for r in Xall.tolist()])
    return Xall, Yall


def _hex(bits: np.ndarray) -> str:
    """0/1 vector -> hex string, 4 rows per digit, row 0 = most significant bit of digit 0."""
    b = np.asarray(bits, dtype=np.uint8)
    pad = (-len(b)) % 4
    if pad:
        b = np.concatenate([b, np.zeros(pad, dtype=np.uint8)])
    v = b.reshape(-1, 4) @ np.array([8, 4, 2, 1])
    return "".join("0123456789abcdef"[int(d)] for d in v)


def _moebius(f: np.ndarray, n: int, field2: bool):
    """Coefficients of the multilinear polynomial (real) or ANF (GF(2)) of f.
    f is indexed in itertools order; returns {subset tuple of input indices: coefficient}."""
    # itertools order: row index bit (n-1-i) is input i; convert to mask order
    c = f.astype(np.int64).copy()
    for i in range(n):
        step = 1 << i
        for s in range(0, 1 << n, step << 1):
            if field2:
                c[s + step:s + 2 * step] ^= c[s:s + step]
            else:
                c[s + step:s + 2 * step] -= c[s:s + step]
    out = {}
    for idx in np.nonzero(c)[0]:
        sub = tuple(i for i in range(n) if (idx >> (n - 1 - i)) & 1)
        out[sub] = int(c[idx])
    return out


def _poly_strings(f: np.ndarray, names: List[str]):
    n = len(names)
    real = _moebius(f, n, field2=False)
    anf = _moebius(f, n, field2=True)
    term = lambda s: "·".join(names[i] for i in s) if s else "1"
    items = sorted(real.items(), key=lambda kv: (len(kv[0]), kv[0]))
    parts = []
    for s, c in items:
        t = term(s)
        if not parts:
            parts.append(("-" if c < 0 else "") + (t if abs(c) == 1 and s else f"{abs(c)}" + ("·" + t if s else "")))
        else:
            parts.append((" − " if c < 0 else " + ") + (t if abs(c) == 1 and s else f"{abs(c)}" + ("·" + t if s else "")))
    poly = "".join(parts[:10]) + (f"  … +{len(parts) - 10} more terms" if len(parts) > 10 else "") if parts else "0"
    ring_terms = [term(s) for s, _ in sorted(anf.items(), key=lambda kv: (len(kv[0]), kv[0]))]
    ring = " ⊕ ".join(ring_terms[:10]) + (f"  … +{len(ring_terms) - 10} more terms" if len(ring_terms) > 10 else "") \
        if ring_terms else "0"
    # neuron view of the same function: z = 2·p(x) − 1, fires (z > 0) exactly when the output is 1
    monos = [{"subset": list(s), "name": term(s), "degree": len(s), "weight": float(2 * c), "active": True}
             for s, c in real.items() if s]
    monos.sort(key=lambda m: -abs(m["weight"]))
    bias = float(2 * real.get((), 0) - 1)
    return poly, ring, monos, bias, len(real), len(anf)


def _graph(model, names: List[str], onames: List[str], Xall: np.ndarray, extra=()):
    """Nodes used by any output (and by the ``extra`` pool signals), in pool order
    (a topological order), with readable names."""
    pool = model.pool
    cols = model._columns(Xall)

    def deps(s):
        k, a = s.kind, s.args
        if k == "product":
            return [a[0], a[1]]
        if k == "and":
            return [i for i, _ in a[0]]
        if k in ("parity", "count", "circuit"):
            return list(a[0])
        if k == "dlist":
            return [i for t, lf in a[0] for i, _ in t] + [lf[1] for t, lf in a[0] if lf[0] == "l"]
        return []

    used, stack = set(), [o for o in model.outputs if o is not None] + list(extra)
    while stack:
        i = stack.pop()
        if i in used:
            continue
        used.add(i)
        stack += deps(pool[i])
    out_of = {o: j for j, o in enumerate(model.outputs) if o is not None}
    name, hidden = {}, 0
    for i in sorted(used):
        s = pool[i]
        if s.kind == "input":
            name[i] = names[s.args[0]]
        elif s.kind == "const":
            name[i] = str(s.args[0])
        elif i in out_of:
            name[i] = onames[out_of[i]]
        else:
            hidden += 1
            name[i] = f"h{hidden}"
    nm = lambda i: name.get(i, f"s{i}")
    lit = lambda i, pol: nm(i) if pol else f"¬{nm(i)}"
    nodes = []
    for i in sorted(used):
        s = pool[i]
        k, a = s.kind, s.args
        if k == "input":
            continue
        if k == "const":
            label, sym, d = nm(i), "1", "constant 1"
        elif k == "product":
            label, sym, d = f"{nm(a[0])}·{nm(a[1])}", "AND", f"{nm(a[0])} AND {nm(a[1])}"
        elif k == "and":
            label = "·".join(lit(j, p) for j, p in a[0])
            sym, d = "AND", " AND ".join(lit(j, p) for j, p in a[0])
        elif k == "parity":
            S, b = a
            label, sym = "⊕" + (" ¬" if b else ""), "XOR"
            d = " ⊕ ".join([nm(j) for j in S] + (["1"] if b else [])) or "0"
            if all(pool[j].kind == "const" for j in S):
                d = f"constant {int(cols[i][0])}"
        elif k == "count":
            S, bit, neg = a[0], a[1], (set(a[2]) if len(a) > 2 else set())
            label, sym = f"#{1 << bit}", "COUNT"
            d = f"bit {bit} of the count #({', '.join(('NOT ' if t in neg else '') + nm(j) for t, j in enumerate(S))})" + (" — a carry" if bit == 1 else "")
        elif k == "circuit":
            S, circ = a
            label, sym = "θ", "THRESHOLD"
            d = circ.describe() + "  over (" + ", ".join(f"x{t}={nm(j)}" for t, j in enumerate(S)) + ")"
        elif k == "dlist":
            label, sym = "if", "DECISION LIST"
            parts = []
            for term, leaf in a[0]:
                cond = " ∧ ".join(lit(j, p) for j, p in term) or "otherwise"
                val = str(leaf[1]) if leaf[0] == "c" else lit(leaf[1], leaf[2])
                parts.append(f"if {cond} → {val}")
            d = "; ".join(parts)
        else:
            label, sym, d = k, k.upper(), k
        ins = []
        for j in dict.fromkeys(deps(s)):
            if pool[j].kind == "input":
                ins.append({"input": int(pool[j].args[0])})
            elif pool[j].kind != "const":
                ins.append({"node": int(j)})
        nodes.append({"id": int(i), "name": nm(i), "kind": k, "sym": sym, "label": label, "def": d,
                      "ins": ins, "bits": _hex(cols[i])})
    # depth by longest path from the inputs (the drawing's columns)
    depth = {}
    for nd in nodes:
        depth[nd["id"]] = 1 + max([depth[x["node"]] for x in nd["ins"] if "node" in x] or [0])
        nd["depth"] = depth[nd["id"]]
    return nodes, {i: nm(i) for i in used}


def _chain(nodes, out_id) -> str:
    """Definition lines of every signal feeding one output, inputs first."""
    by = {nd["id"]: nd for nd in nodes}
    need, stack = set(), [out_id]
    while stack:
        i = stack.pop()
        if i in need or i not in by:
            continue
        need.add(i)
        stack += [x["node"] for x in by[i]["ins"] if "node" in x]
    return "\n".join(f"{by[i]['name']} = {by[i]['def']}" for i in sorted(need))


def _rounds(model, n_out: int, rows_given: int):
    """Outputs solved and examples seen (given + queried) after each peeling round."""
    by_round: Dict[int, Dict[str, int]] = {}
    for e in model.log:
        r = int(e.get("round", 0))
        d = by_round.setdefault(r, {"solved": 0, "queries": 0})
        if "output" in e:
            d["solved"] += 1
        how = e.get("how", "")
        if how.endswith("membership queries; revoked 0 output(s)") or "membership queries" in how:
            try:
                d["queries"] += int(how.split()[0])
            except ValueError:
                pass
    hist, solved, q = {"round": [], "solved": [], "examples": []}, 0, 0
    for r in sorted(by_round):
        solved = min(n_out, solved + by_round[r]["solved"])
        q += by_round[r]["queries"]
        hist["round"].append(r)
        hist["solved"].append(round(100 * solved / max(n_out, 1), 1))
        hist["examples"].append(rows_given + q)
    final = round(100 * model.solved / max(n_out, 1), 1)
    if hist["solved"]:
        hist["solved"][-1] = final
    return hist


FRAME_BUDGET = 70      # live frames sent per run (the page replays them at a readable pace)
SHOW_CANDIDATES = 8    # non-input candidate signals drawn while an output is being fitted


class _Frames:
    """Observer for DeepPeeler.on_step: turns the learner's steps into drawable frames
    (the partial circuit, and the candidates being tried for an output)."""

    def __init__(self, learner, D, Xall, emit):
        self.l, self.D, self.Xall, self.emit = learner, D, Xall, emit
        self.sent, self.last_key = 0, None

    def __call__(self, kind, info):
        from neural_circuits.hybrid.deep import DeepModel

        l = self.l
        outs = list(getattr(l, "_live_outputs", []))
        if not outs:
            return
        final = kind == "round" and info.get("round") == -1
        # "try" frames are the first to go when the budget runs low; the final state always goes
        if not final and self.sent >= FRAME_BUDGET - (10 if kind == "try" else 2):
            return
        n = len(l._X[0])
        tries = []
        if kind == "try":
            j = info["out"]
            cands = [i for i in info["cands"] if l.pool[i].kind != "const"]
            inputs = [i for i in cands if l.pool[i].kind == "input"]
            other = [i for i in cands if l.pool[i].kind != "input"][-SHOW_CANDIDATES:]  # newest signals
            tries = inputs + other
        key = (kind, info.get("out"), tuple(outs), len(l.pool), len(l._X))
        if key == self.last_key and not final:
            return
        self.last_key = key
        model = DeepModel(n, list(l.pool), outs, [], 0.0)
        nodes, _ = _graph(model, self.D["names"], self.D["onames"], self.Xall,
                          extra=[i for i in tries if l.pool[i].kind != "input"])
        src = lambda i: {"input": int(l.pool[i].args[0])} if l.pool[i].kind == "input" else {"node": int(i)}
        self.sent += 1
        self.emit({
            "phase": kind, "out": info.get("out"),
            "outputs": [None if o is None else int(o) for o in outs],
            "nodes": nodes, "tries": [src(i) for i in tries],
            "pool": len(l.pool), "rows": len(l._X),
            "queries": int(l._queries + l._support_queries),
            "solved": sum(o is not None for o in outs),
        })


def deep_job(D: Dict[str, Any], examples_pct: float, queries: bool, cancelled=None,
             on_frame=None) -> Dict[str, Any]:
    t0 = time.time()
    Xall, Yall = _full_table(D)
    n, k = D["n_in"], Yall.shape[1]
    rng = np.random.default_rng(D["seed"])
    rows = len(Xall)
    # at least 16 rows (all of them for tables this small): fewer cannot pin down even a 2-input gate
    m = max(min(rows, 16), min(rows, int(round(rows * examples_pct / 100.0))))
    idx = np.sort(rng.choice(rows, m, replace=False))
    Xtr, Ytr = Xall[idx], Yall[idx]
    look = {tuple(r): y for r, y in zip(Xall.tolist(), Yall)}
    oracle = (lambda Xq: np.stack([look[tuple(r)] for r in np.asarray(Xq, dtype=np.uint8).tolist()])) \
        if queries else None
    # slack = how many extra rows a fit must explain beyond its free parameters (evidence that it
    # generalises); with the complete table there is nothing left to generalise to
    learner = DeepPeeler(seed=D["seed"] % (2 ** 31), time_limit=40.0,
                         slack=0 if m == rows else 8, complete_table=(m == rows))
    if on_frame is not None:
        learner.on_step = _Frames(learner, D, Xall, on_frame)
    model = learner.fit(Xtr, Ytr, oracle=oracle)
    if cancelled is not None and cancelled.is_set():
        raise RuntimeError("cancelled")
    P = model.predict(Xall)
    exact = (P == Yall).all(0)
    nodes, _ = _graph(model, D["names"], D["onames"], Xall)
    outs = []
    for j in range(k):
        f = P[:, j] if model.outputs[j] is not None else np.zeros(rows, dtype=np.uint8)
        poly, ring, monos, bias, n_real, n_anf = _poly_strings(f, D["names"])
        acc = float((f == Yall[:, j]).mean())
        o = model.outputs[j]
        outs.append({
            "name": D["onames"][j], "symbolic_expr": poly if o is not None else "unsolved",
            "boolean_ring": ring if o is not None else "unsolved",
            "bias": bias, "monomials": monos[:SHOW_TERMS], "n_terms": n_real,
            "n_ring_terms": n_anf, "accuracy": round(acc * 100, 1), "verified": bool(exact[j]),
            "node": int(o) if o is not None else None, "definition": _chain(nodes, o) if o is not None else "",
            "history": {"epoch": [], "loss": [], "accuracy": [], "active": []},
        })
    hist = _rounds(model, k, m)
    return {
        "outputs": outs, "Xtr_idx": idx.tolist(), "Yall": Yall, "Xall": Xall,
        "deep": {
            "nodes": nodes, "outputs": [None if o is None else int(o) for o in model.outputs],
            "rounds": hist, "rows_given": int(m), "rows_total": int(rows),
            "queries": int(getattr(model, "queries", 0)), "examples_pct": examples_pct,
            "membership": bool(queries), "hidden": sum(1 for nd in nodes if nd["name"] not in D["onames"]),
            "depth": max([nd["depth"] for nd in nodes] or [0]), "proven": bool(exact.all()),
            "proven_outputs": int(exact.sum()), "seconds": round(time.time() - t0, 2),
        },
    }
