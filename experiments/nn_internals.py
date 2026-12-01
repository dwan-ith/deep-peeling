"""
Direction 2 (GOAL.md, criterion 4): how much of the credit assignment can an
ordinary backprop network supply?

For each circuit:

1. Train a multi-output MLP by backprop on random examples.
2. **Recovery:** for every true hidden signal (adder carries; multiplier
   partial products and column-count bits), the best agreement of any
   binarised hidden neuron (or its complement) on fresh inputs.
3. **Completion:** run deep peeling with the algebraic count rule *off*, and
   with the network's binarised neurons as the only hidden-signal proposals.
   Each neuron is snapped to one exact threshold neuron over the pool.
   Certify with counterexamples.

Controls:
- no proposals at all;
- the algebraic count rule (our method);
- the true hidden signals offered as proposals (an upper bound).

    python -u experiments/nn_internals.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "nn_internals.jsonl")
TASKS = [("add", 8, 4000), ("add", 16, 8000), ("mul", 4, 4000), ("mul", 6, 8000)]


def train_mlp(X, Y, width=256, depth=3, steps=6000, seed=0, lr=1e-3, batch=256):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    nn = torch.nn
    layers, d = [], X.shape[1]
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, Y.shape[1]))
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt = torch.tensor(2.0 * X - 1.0, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        i = torch.randint(0, len(X), (min(batch, len(X)),), generator=g)
        opt.zero_grad()
        lossf(net(Xt[i]), Yt[i]).backward()
        opt.step()

    def outputs(Z):
        with torch.no_grad():
            return (net(torch.tensor(2.0 * Z - 1.0, dtype=torch.float32)) > 0).numpy().astype(np.uint8)

    def neurons(Z):
        """Binarised pre-activations (> 0) of every hidden neuron."""
        cols = []
        h = torch.tensor(2.0 * Z - 1.0, dtype=torch.float32)
        with torch.no_grad():
            for layer in net:
                h = layer(h)
                if isinstance(layer, nn.Linear) and h.shape[1] == width:
                    cols.append((h > 0).numpy().astype(np.uint8))
        return np.hstack(cols)

    return outputs, neurons


def true_hidden(family, m, X):
    """Reference hidden signals: adder carries; multiplier partial products and
    the column-count bits of a schoolbook (column-compression) multiplier."""
    a, b = X[:, :m].astype(np.int64), X[:, m:2 * m].astype(np.int64)
    sig = {}
    if family == "add":
        c = np.zeros(len(X), dtype=np.int64)
        for i in range(m):
            c = ((a[:, i] + b[:, i] + c) >= 2).astype(np.int64)
            sig[f"carry{i + 1}"] = c.astype(np.uint8)
    elif family == "mul":
        carry_in = {}
        for k in range(2 * m):
            terms = [a[:, i] * b[:, k - i] for i in range(m) if 0 <= k - i < m]
            for i in range(m):
                if 0 <= k - i < m:
                    sig[f"a{i}b{k - i}"] = (a[:, i] * b[:, k - i]).astype(np.uint8)
            tot = sum(terms) if terms else np.zeros(len(X), dtype=np.int64)
            tot = tot + carry_in.get(k, 0)
            for bit in range(1, 8):
                v = (tot >> bit) & 1
                if v.any():
                    carry_in[k + bit] = carry_in.get(k + bit, 0) + v
                    sig[f"col{k}_bit{bit}"] = v.astype(np.uint8)
    return sig


def certify_with(learner, X, f, checker, propose, max_rounds=20):
    """Counterexample loop where proposals are recomputed on the grown data."""
    history = []
    for rnd in range(max_rounds + 1):
        model = learner.fit(X, f(X), candidates=propose(X) if propose else None)
        status, cex = checker.check(model)
        history.append(sum(v == "proven" for v in status.values()))
        if all(v == "proven" for v in status.values()) or not cex or rnd == max_rounds:
            break
        X = np.vstack([X] + [c[None, :] for c in cex])
    snapped = sum(1 for e in model.log if "snapped" in e.get("how", ""))
    return {"proven": history[-1], "solved": model.solved, "cex_rounds": len(history) - 1, "snapped": snapped}


def run(family, m, N, seed=0):
    from neural_circuits.hybrid.deep import DeepPeeler
    from neural_circuits.hybrid.families import get_family

    n, k, f, checker = get_family(family, m)
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (N, n), dtype=np.uint8)
    Xt = rng.integers(0, 2, (20000, n), dtype=np.uint8)
    t0 = time.time()
    out_fn, neur_fn = train_mlp(X, f(X), seed=seed)
    mlp_acc = (out_fn(Xt) == f(Xt)).mean(0)
    H = neur_fn(Xt)
    ref = true_hidden(family, m, Xt)
    rec = {}
    for name, s in ref.items():
        agree = (H == s[:, None]).mean(0)
        rec[name] = float(np.maximum(agree, 1 - agree).max())
    vals = np.array(list(rec.values()))
    print(f"[nn]   {family} {m} | MLP trained in {time.time() - t0:.0f}s, outputs >= 99.9%: "
          f"{int((mlp_acc >= 0.999).sum())}/{k}, hidden signals recovered >= 99.9%: "
          f"{int((vals >= 0.999).sum())}/{len(vals)}", flush=True)
    row = {"family": family, "m": m, "N": N, "n_outputs": k, "mlp_train_seconds": round(time.time() - t0, 1),
           "mlp_outputs_ge_999": int((mlp_acc >= 0.999).sum()), "mlp_min_acc": float(mlp_acc.min()),
           "hidden_signals": len(rec), "recovered_ge_99": int((vals >= 0.99).sum()),
           "recovered_ge_999": int((vals >= 0.999).sum()), "recovered_exact": int((vals == 1.0).sum()),
           "recovery": rec}

    def nn_props(Z):
        C = neur_fn(Z)
        _, keep = np.unique(C, axis=1, return_index=True)  # drop duplicate neurons
        return C[:, np.sort(keep)]

    def oracle(Z):
        return np.stack(list(true_hidden(family, m, Z).values()), axis=1)

    variants = {
        "no proposals": (DeepPeeler(count_rule=False, seed=seed), None),
        "network neurons": (DeepPeeler(count_rule=False, seed=seed), nn_props),
        "algebra (count rule)": (DeepPeeler(seed=seed), None),
        "true signals (upper bound)": (DeepPeeler(count_rule=False, seed=seed), oracle),
    }
    for name, (learner, prop) in variants.items():
        t1 = time.time()
        try:
            r = certify_with(learner, X, f, checker, prop)
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {e}"}
        r["seconds"] = round(time.time() - t1, 1)
        row[name] = r
        print(f"[nn]   {family} {m} | {name}: {r}", flush=True)
    return row


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()]
    L = ["# Direction 2: what a backprop network supplies (credit assignment)", "",
         "MLP: 3 hidden layers x 256, Adam, 6,000 steps, multi-output. *Recovered* = some binarised hidden neuron "
         "(or its complement) agrees with the true hidden signal on >= 99.9% of 20,000 fresh inputs. "
         "*Proven* = outputs proven exactly correct after counterexample rounds.", "",
         "| circuit | outputs | MLP outputs >= 99.9% | true hidden signals | recovered >= 99% | recovered >= 99.9% | "
         "proven: no proposals | **proven: network neurons** | proven: algebra | proven: true signals |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        g = lambda v: f"{r[v].get('proven', '—')}/{r['n_outputs']}" if isinstance(r.get(v), dict) else "—"
        L.append(f"| {r['family']} {r['m']}-bit | {r['n_outputs']} | {r['mlp_outputs_ge_999']} | {r['hidden_signals']} | "
                 f"{r['recovered_ge_99']} | {r['recovered_ge_999']} | {g('no proposals')} | {g('network neurons')} | "
                 f"{g('algebra (count rule)')} | {g('true signals (upper bound)')} |")
    with open(os.path.join(OUT, "NN_INTERNALS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--report-only" not in sys.argv:
        os.makedirs(OUT, exist_ok=True)
        done = set()
        if os.path.exists(JSONL):
            done = {(r["family"], r["m"]) for r in map(json.loads, filter(str.strip, open(JSONL)))}
        for fam, m, N in TASKS:
            if (fam, m) in done:
                continue
            row = run(fam, m, N)
            with open(JSONL, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"[nn] {fam} {m}: recovered {row['recovered_ge_999']}/{row['hidden_signals']}, proven via network "
                  f"{row['network neurons'].get('proven')}/{row['n_outputs']}", flush=True)
    report()
