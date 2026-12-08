"""
Direction 2 (GOAL.md, criterion 4): what does a backprop network supply
towards credit assignment, and can it be turned into exact neurons?

For each circuit, train a multi-output MLP by backprop on random examples,
then measure, on fresh inputs:

1. **Single neurons:** the best agreement of any binarised hidden neuron (or
   its complement) with each true hidden signal (carries, column-count bits).
2. **Independent directions (unsupervised):** decompose each hidden layer by
   ICA, binarise each component by its sign, and take the best agreement.
   This needs no knowledge of the true signals.
3. **Linear probe (supervised upper bound):** a logistic regression from the
   whole hidden layer to each true signal.  It is told the answers, so it
   shows only whether the information is there.

Then **completion**: deep peeling with *both* algebraic rules off (no count
rule, no cofactoring), where the only hidden-signal proposals are

- nothing;
- single neurons;
- ICA directions;
- the true signals (an upper bound).

Each proposal is snapped to one exact threshold neuron over the pool, and the
result is proved.  The algebraic learner is shown alongside.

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
JSONL = os.path.join(OUT, "nn_internals_v4.jsonl")
FIT_LIMIT_S = 600  # per fit; a counterexample loop makes at most 9 fits
TASKS = [("add", 8, 4000), ("add", 16, 8000), ("mul", 4, 4000), ("mul", 6, 8000)]
STEPS = 15000


def train_mlp(X, Y, width=256, depth=3, steps=STEPS, seed=0, lr=1e-3, batch=256):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nn = torch.nn
    layers, d = [], X.shape[1]
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, Y.shape[1]))
    net = nn.Sequential(*layers).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt = torch.tensor(2.0 * X - 1.0, dtype=torch.float32, device=dev)
    Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    g = torch.Generator().manual_seed(seed)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        i = torch.randint(0, len(X), (min(batch, len(X)),), generator=g).to(dev)
        opt.zero_grad()
        lossf(net(Xt[i]), Yt[i]).backward()
        opt.step()

    def outputs(Z):
        with torch.no_grad():
            return (net(torch.tensor(2.0 * Z - 1.0, dtype=torch.float32, device=dev)) > 0).cpu().numpy().astype(np.uint8)

    def layers_pre(Z):
        """Continuous pre-activations of every hidden layer: list of (rows x width)."""
        out = []
        h = torch.tensor(2.0 * Z - 1.0, dtype=torch.float32, device=dev)
        with torch.no_grad():
            for layer in net:
                h = layer(h)
                if isinstance(layer, nn.Linear) and h.shape[1] == width:
                    out.append(h.cpu().numpy().copy())
        return out

    return outputs, layers_pre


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


def best_agreement(C, s):
    agree = (C == s[:, None]).mean(0)
    return float(np.maximum(agree, 1 - agree).max())


def make_extractors(layers_pre_fn, Xfit, n_ica=64, seed=0):
    """Binarised single neurons and ICA directions, fitted on Xfit only."""
    from sklearn.decomposition import FastICA

    Hs = layers_pre_fn(Xfit)
    icas = []
    for H in Hs:
        ica = FastICA(n_components=min(n_ica, H.shape[1]), random_state=seed, max_iter=400, whiten="unit-variance")
        S = ica.fit_transform(H)
        icas.append((ica, np.median(S, axis=0)))

    def neurons(Z):
        C = np.hstack([(H > 0).astype(np.uint8) for H in layers_pre_fn(Z)])
        _, keep = np.unique(C, axis=1, return_index=True)
        return C[:, np.sort(keep)]

    def ica_dirs(Z):
        cols = []
        for (ica, thr), H in zip(icas, layers_pre_fn(Z)):
            S = ica.transform(H)
            cols.append((S > 0).astype(np.uint8))
            cols.append((S > thr).astype(np.uint8))
        C = np.hstack(cols)
        _, keep = np.unique(C, axis=1, return_index=True)
        return C[:, np.sort(keep)]

    return neurons, ica_dirs


def certify_with(learner, X, f, checker, propose, max_rounds=8):
    """Counterexample loop; proposals are recomputed on the grown data."""
    history = []
    for rnd in range(max_rounds + 1):
        model = learner.fit(X, f(X), candidates=propose(X) if propose else None, candidate_fn=propose)
        status, cex = checker.check(model)
        history.append(sum(v == "proven" for v in status.values()))
        if all(v == "proven" for v in status.values()) or not cex or rnd == max_rounds:
            break
        X = np.vstack([X] + [c[None, :] for c in cex])
    snapped = sum(1 for e in model.log if "snapped" in e.get("how", ""))
    return {"proven": history[-1], "solved": model.solved, "cex_rounds": len(history) - 1, "snapped": snapped,
            "wide": len(getattr(model, "wide", []))}


def run(family, m, N, seed=0):
    from sklearn.linear_model import LogisticRegression

    from neural_circuits.hybrid.deep import DeepPeeler
    from neural_circuits.hybrid.families import get_family

    n, k, f, checker = get_family(family, m, max_cex=32)
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (N, n), dtype=np.uint8)
    Xt = rng.integers(0, 2, (20000, n), dtype=np.uint8)
    t0 = time.time()
    out_fn, layers_fn = train_mlp(X, f(X), seed=seed)
    mlp_acc = (out_fn(Xt) == f(Xt)).mean(0)
    neur_fn, ica_fn = make_extractors(layers_fn, X, seed=seed)
    ref_tr, ref_te = true_hidden(family, m, X), true_hidden(family, m, Xt)
    Cn, Ci = neur_fn(Xt), ica_fn(Xt)
    Htr = np.hstack(layers_fn(X))
    Hte = np.hstack(layers_fn(Xt))
    rec = {}
    for name in ref_te:
        s_tr, s_te = ref_tr[name], ref_te[name]
        if s_tr.min() == s_tr.max():
            probe = float((s_te == s_tr[0]).mean())
        else:
            probe = float(LogisticRegression(max_iter=3000, C=10).fit(Htr, s_tr).score(Hte, s_te))
        rec[name] = {"neuron": best_agreement(Cn, s_te), "ica": best_agreement(Ci, s_te), "probe": probe}

    def count(kind, thr):
        return int(sum(v[kind] >= thr for v in rec.values()))

    row = {"family": family, "m": m, "N": N, "n_outputs": k, "mlp_steps": STEPS,
           "mlp_train_seconds": round(time.time() - t0, 1),
           "mlp_outputs_ge_999": int((mlp_acc >= 0.999).sum()), "mlp_min_acc": float(mlp_acc.min()),
           "hidden_signals": len(rec),
           "neuron_ge_99": count("neuron", 0.99), "ica_ge_99": count("ica", 0.99), "probe_ge_99": count("probe", 0.99),
           "neuron_ge_999": count("neuron", 0.999), "ica_ge_999": count("ica", 0.999),
           "probe_ge_999": count("probe", 0.999), "recovery": rec}
    print(f"[nn]   {family} {m} | MLP {STEPS} steps, outputs >= 99.9%: {row['mlp_outputs_ge_999']}/{k}; "
          f"signals >= 99%: neuron {row['neuron_ge_99']}, ICA {row['ica_ge_99']}, probe {row['probe_ge_99']} "
          f"of {len(rec)}", flush=True)

    def oracle(Z):
        return np.stack(list(true_hidden(family, m, Z).values()), axis=1)

    # every fit gets a time limit (v4: without one, a fit over thousands of
    # binarised-neuron proposals ran for hours on the 8-bit adder)
    off = {"count_rule": False, "cofactor_rule": False, "dlist_rule": False, "seed": seed,
           "time_limit": FIT_LIMIT_S}
    variants = {
        "no proposals": (DeepPeeler(**off), None),
        "single neurons": (DeepPeeler(**off), neur_fn),
        "ICA directions": (DeepPeeler(**off), ica_fn),
        "true signals (upper bound)": (DeepPeeler(**off), oracle),
        "algebra (our learner)": (DeepPeeler(seed=seed, time_limit=FIT_LIMIT_S), None),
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
         f"MLP: 3 hidden layers x 256, Adam, {STEPS:,} steps, all outputs at once. Agreement measured on 20,000 "
         "fresh inputs. *Single neuron*: best binarised hidden neuron. *ICA*: best binarised independent "
         "direction (unsupervised). *Probe*: logistic regression from the whole hidden layer, trained with the "
         "true signal (supervised upper bound). Completion: deep peeling with both algebraic rules off; the "
         "proposals are snapped to exact threshold neurons and the circuit is proved.", "",
         "## Is the hidden signal in the network?", "",
         "| circuit | MLP outputs >= 99.9% | true hidden signals | single neuron >= 99% | ICA >= 99% | "
         "probe >= 99% (supervised) |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['family']} {r['m']}-bit | {r['mlp_outputs_ge_999']}/{r['n_outputs']} | {r['hidden_signals']} | "
                 f"{r['neuron_ge_99']} | {r['ica_ge_99']} | {r['probe_ge_99']} |")
    names = ["no proposals", "single neurons", "ICA directions", "true signals (upper bound)", "algebra (our learner)"]
    L += ["", "## Can it be turned into an exact circuit? (outputs proven)", "",
          "| circuit | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for r in rows:
        g = lambda v: f"{r[v].get('proven', '—')}/{r['n_outputs']}" if isinstance(r.get(v), dict) else "—"
        L.append(f"| {r['family']} {r['m']}-bit | " + " | ".join(g(v) for v in names) + " |")
    with open(os.path.join(OUT, "NN_INTERNALS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--report-only" not in sys.argv:
        os.makedirs(OUT, exist_ok=True)
        done = set()
        if os.path.exists(JSONL):
            done = {(r["family"], r["m"]) for r in map(json.loads, filter(str.strip, open(JSONL)))}
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from _resources import is_oom, wait_for_memory

        for fam, m, N in TASKS:
            if (fam, m) in done:
                continue
            for attempt in (1, 2):  # retry once if any variant died for lack of memory
                wait_for_memory(4.0, log=lambda s: print(s, flush=True))
                row = run(fam, m, N)
                if not any(isinstance(v, dict) and is_oom(v.get("error", "")) for v in row.values()):
                    break
                row["resource_failure"] = True
            with open(JSONL, "a") as fh:
                fh.write(json.dumps(row) + "\n")
    report()
