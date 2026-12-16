"""
Gradient and classical baselines on the deep-peeling benchmark circuits.

Same circuits and the same number of random examples N as deep peeling (seed 0).
The plain baselines get **no membership queries** (deep peeling used a few
dozen to a few thousand, reported alongside).  The "+q" variants train on
exactly the rows deep peeling saw (its examples plus its queries), so the
comparison is also run with equal data.  For each output bit we ask: is the learned
model exactly right?

* n <= 20 inputs: checked on all 2^n inputs (a proof for that model).
* n > 20: checked on 200,000 fresh random inputs ("exact on test", not a proof).

Methods
-------
mlp         2 x 512 ReLU MLP, Adam, binary cross-entropy, trained to zero
            training error or the time limit.
mlp_10x     the same network with 10x as many random examples (data-hungry
            reference point).
difflogic   differentiable logic gate network (Petersen et al., NeurIPS 2022):
            layers of 2-input gates, each a softmax over the 16 Boolean
            functions, random fixed wiring, group-sum outputs; discretised to
            the argmax gates before testing (so the tested model is a circuit).
dtree       decision tree (CART, unlimited depth), one per output.
rnn         bit-serial GRU for add/sub only: reads (a_i, b_i) least significant
            bit first and emits s_i.  It is *given* the bit-serial structure
            (weight sharing across positions), so it is an upper-bound style
            baseline; it is also tested on longer words than it was trained on.

    python -u experiments/baselines/baselines.py [--only add:32,mul:8] [--methods mlp,difflogic]
    python -u experiments/baselines/baselines.py --report-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "hybrid")
JSONL = os.path.join(OUT, "baselines.jsonl")

TASKS = [("add", 8, 2000), ("add", 32, 4000), ("add", 128, 8000), ("sub", 8, 4000), ("mul", 6, 4000),
         ("mul", 8, 8000), ("max", 8, 4000), ("comparator", 8, 4000), ("priority", 16, 4000),
         ("shifter", 8, 4000), ("popcount", 16, 4000), ("vote", 5, 4000)]
METHODS = ["mlp", "mlp_10x", "difflogic", "dtree", "rnn", "espresso", "mlp+q", "difflogic+q", "dtree+q", "espresso+q"]
# "+q": trained on exactly the rows deep peeling saw (its N random examples plus
# the inputs it chose to query), so the comparison is not data-unequal
ROWS = os.path.join(OUT, "rows")
# ESPRESSO (Berkeley two-level logic minimiser), built from source into data/external
ESPRESSO = os.environ.get("ESPRESSO") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "external", "espresso-src",
    "espresso-logic-master", "espresso.exe")
LIMIT_S = 900
TEST = 200_000


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def exact_outputs(predict, f, n, k, rng):
    """Per output: exact on all 2^n inputs (n <= 20) or on TEST random inputs."""
    ok = np.ones(k, dtype=bool)
    if n <= 20:
        for s in range(0, 1 << n, 1 << 16):
            idx = np.arange(s, min(s + (1 << 16), 1 << n), dtype=np.int64)
            X = ((idx[:, None] >> np.arange(n)) & 1).astype(np.uint8)
            ok &= (predict(X) == f(X)).all(0)
        return ok, "all inputs"
    for _ in range(TEST // 20_000):
        X = rng.integers(0, 2, (20_000, n), dtype=np.uint8)
        ok &= (predict(X) == f(X)).all(0)
    return ok, f"{TEST:,} random inputs"


# --------------------------------------------------------------------- models
def train_mlp(X, Y, deadline, seed):
    import torch
    torch.manual_seed(seed)
    dev = _device()
    n, k = X.shape[1], Y.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(n, 512), torch.nn.ReLU(), torch.nn.Linear(512, 512),
                              torch.nn.ReLU(), torch.nn.Linear(512, k)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.tensor(X, dtype=torch.float32, device=dev) * 2 - 1
    Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    epochs, clean = 0, 0
    while time.time() < deadline:
        perm = torch.randperm(len(Xt), device=dev)
        for s in range(0, len(Xt), 256):
            b = perm[s:s + 256]
            opt.zero_grad()
            loss_fn(net(Xt[b]), Yt[b]).backward()
            opt.step()
        epochs += 1
        with torch.no_grad():
            clean = clean + 1 if ((net(Xt) > 0).float() == Yt).all() else 0
        if clean >= 20:  # zero training error for 20 epochs in a row
            break

    def predict(Xn):
        with torch.no_grad():
            out = []
            for s in range(0, len(Xn), 50_000):
                xb = torch.tensor(Xn[s:s + 50_000], dtype=torch.float32, device=dev) * 2 - 1
                out.append((net(xb) > 0).to(torch.uint8).cpu().numpy())
            return np.concatenate(out)
    return predict, {"epochs": epochs}


def train_difflogic(X, Y, deadline, seed, width=2048, depth=6, group=32):
    """Differentiable logic gate network, discretised for testing."""
    import torch
    torch.manual_seed(seed)
    dev = _device()
    n, k = X.shape[1], Y.shape[1]
    g = torch.Generator().manual_seed(seed)
    widths = [n] + [width] * (depth - 1) + [k * group]
    wires = [(torch.randint(0, widths[i], (widths[i + 1],), generator=g).to(dev),
              torch.randint(0, widths[i], (widths[i + 1],), generator=g).to(dev)) for i in range(depth)]
    logits = [torch.nn.Parameter(torch.randn(widths[i + 1], 16, device=dev) * 0.1) for i in range(depth)]
    opt = torch.optim.Adam(logits, lr=0.01)

    def gates(a, b):  # the 16 two-input Boolean functions, relaxed to [0, 1]
        ab = a * b
        return torch.stack([torch.zeros_like(a), ab, a - ab, a, b - ab, b, a + b - 2 * ab, a + b - ab,
                            1 - (a + b - ab), 1 - (a + b - 2 * ab), 1 - b, 1 - b + ab, 1 - a, 1 - a + ab,
                            1 - ab, torch.ones_like(a)], -1)

    def forward(x, hard=False):
        for (ia, ib), w in zip(wires, logits):
            G = gates(x[:, ia], x[:, ib])
            p = torch.nn.functional.one_hot(w.argmax(-1), 16).float() if hard else torch.softmax(w, -1)
            x = (G * p).sum(-1)
        s = x.view(len(x), k, group).sum(-1)
        return s - group / 2  # logit: more than half of the group says 1

    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    epochs, clean = 0, 0
    while time.time() < deadline:
        perm = torch.randperm(len(Xt), device=dev)
        for s in range(0, len(Xt), 256):
            b = perm[s:s + 256]
            opt.zero_grad()
            loss_fn(forward(Xt[b]) / 2.0, Yt[b]).backward()
            opt.step()
        epochs += 1
        with torch.no_grad():
            right = all(((forward(Xt[s:s + 1024], hard=True) > 0).float() == Yt[s:s + 1024]).all()
                        for s in range(0, len(Xt), 1024))
            clean = clean + 1 if right else 0
        if clean >= 5:
            break

    def predict(Xn):
        with torch.no_grad():
            out = []
            for s in range(0, len(Xn), 1024):
                xb = torch.tensor(Xn[s:s + 1024], dtype=torch.float32, device=dev)
                out.append((forward(xb, hard=True) > 0).to(torch.uint8).cpu().numpy())
            return np.concatenate(out)
    return predict, {"epochs": epochs, "gates": sum(widths[1:])}


def train_dtree(X, Y, deadline, seed):
    from sklearn.tree import DecisionTreeClassifier
    t = DecisionTreeClassifier(random_state=seed).fit(X, Y)
    pred = lambda Xn: t.predict(Xn).reshape(len(Xn), -1).astype(np.uint8)
    return pred, {"leaves": int(t.get_n_leaves())}


def train_espresso(X, Y, deadline, seed):
    """Logic-synthesis baseline (IWLS 2020 style): the examples become a multi-output PLA with
    on-set and off-set given (.type fr), every unseen input is a don't-care, and ESPRESSO
    returns a minimal sum-of-products cover. The cover is the learned circuit."""
    import subprocess
    import tempfile
    rows = {}
    for x, y in zip(X, Y):  # duplicate examples: keep one
        rows["".join("01"[v] for v in x)] = "".join("01"[v] for v in y)
    pla = [f".i {X.shape[1]}", f".o {Y.shape[1]}", ".type fr", f".p {len(rows)}"]
    pla += [f"{a} {b}" for a, b in rows.items()] + [".e"]
    with tempfile.NamedTemporaryFile("w", suffix=".pla", delete=False) as fh:
        fh.write("\n".join(pla) + "\n")
        path = fh.name
    try:
        out = subprocess.run([ESPRESSO, path], capture_output=True, text=True,
                             timeout=max(1.0, deadline - time.time())).stdout
    except subprocess.TimeoutExpired:
        raise TimeoutError("espresso hit the time limit")
    finally:
        os.unlink(path)
    cubes = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line[0] in ".#":
            continue
        a, b = line.split()
        care = np.array([c != "-" for c in a])
        val = np.array([c == "1" for c in a], dtype=np.uint8)
        cubes.append((care, val[care], np.array([c == "1" for c in b])))

    def predict(Xn):
        P = np.zeros((len(Xn), Y.shape[1]), dtype=np.uint8)
        for care, val, outs in cubes:
            hit = (Xn[:, care] == val).all(1)
            P[np.ix_(hit, outs)] = 1
        return P
    return predict, {"cubes": len(cubes), "literals": int(sum(c[0].sum() for c in cubes))}


def train_rnn(X, Y, deadline, seed, m):
    """Bit-serial GRU: step i reads (a_i, b_i) and emits output bit i (one extra step for the carry)."""
    import torch
    torch.manual_seed(seed)
    dev = _device()
    k = Y.shape[1]

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = torch.nn.GRU(2, 64, batch_first=True)
            self.out = torch.nn.Linear(64, 1)

        def forward(self, A, B):
            steps = A.shape[1] + (k - A.shape[1])
            pad = steps - A.shape[1]
            z = torch.zeros(A.shape[0], pad, device=dev)
            seq = torch.stack([torch.cat([A, z], 1), torch.cat([B, z], 1)], -1)
            return self.out(self.rnn(seq)[0]).squeeze(-1)

    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    A = torch.tensor(X[:, :m], dtype=torch.float32, device=dev)
    B = torch.tensor(X[:, m:2 * m], dtype=torch.float32, device=dev)
    Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    epochs, clean = 0, 0
    while time.time() < deadline:
        perm = torch.randperm(len(A), device=dev)
        for s in range(0, len(A), 256):
            b = perm[s:s + 256]
            opt.zero_grad()
            loss_fn(net(A[b], B[b]), Yt[b]).backward()
            opt.step()
        epochs += 1
        with torch.no_grad():
            clean = clean + 1 if ((net(A, B) > 0).float() == Yt).all() else 0
        if clean >= 20:
            break

    def predict_width(Xn, mm, kk):
        nonlocal k
        k0, k = k, kk
        with torch.no_grad():
            out = []
            for s in range(0, len(Xn), 2000):
                xb = Xn[s:s + 2000]
                a = torch.tensor(xb[:, :mm], dtype=torch.float32, device=dev)
                b = torch.tensor(xb[:, mm:2 * mm], dtype=torch.float32, device=dev)
                out.append((net(a, b) > 0).to(torch.uint8).cpu().numpy())
        k = k0
        return np.concatenate(out)
    return predict_width, {"epochs": epochs}


# ----------------------------------------------------------------------- runs
def deep_rows(fam, m, N, X, f):
    """The rows deep peeling (v4, seed 0, membership queries) trained on: the
    same N random examples plus the inputs it queried.  Cached on disk."""
    path = os.path.join(ROWS, f"family_{fam}{m}_N{N}_s0.npz")
    if os.path.exists(path):
        return np.load(path)["X"]
    from neural_circuits.hybrid.deep import DeepPeeler
    M = DeepPeeler(seed=0, time_limit=LIMIT_S).fit(X, f(X), oracle=f)
    os.makedirs(ROWS, exist_ok=True)
    np.savez_compressed(path, X=np.asarray(M.X, dtype=np.uint8))
    return np.asarray(M.X, dtype=np.uint8)


def run(fam, m, N, method):
    from neural_circuits.hybrid.families import get_family
    n, k, f, _ = get_family(fam, m)
    if method == "rnn" and fam not in ("add", "sub"):
        return None
    if method.startswith("espresso") and not os.path.exists(ESPRESSO):
        print(f"[baselines] espresso: binary not found at {ESPRESSO}; skipped", flush=True)
        return None
    label = method
    rng = np.random.default_rng(0)
    NN = N * 10 if method == "mlp_10x" else N
    X = rng.integers(0, 2, (NN, n), dtype=np.uint8)
    if method.endswith("+q"):
        X = deep_rows(fam, m, N, X, f)
        method, NN = method[:-2], len(X)
    Y = f(X)
    t0 = time.time()
    deadline = t0 + LIMIT_S
    extra = {}
    try:
        if method in ("mlp", "mlp_10x"):
            pred, info = train_mlp(X, Y, deadline, 0)
        elif method == "difflogic":
            pred, info = train_difflogic(X, Y, deadline, 0)
        elif method == "dtree":
            pred, info = train_dtree(X, Y, deadline, 0)
        elif method == "espresso":
            pred, info = train_espresso(X, Y, deadline, 0)
        else:
            pw, info = train_rnn(X, Y, deadline, 0, m)
            pred = lambda Xn: pw(Xn, m, k)
            # length generalisation: same trained network on longer words
            for mm in (32, 128):
                if mm > m:
                    n2, k2, f2, _ = get_family(fam, mm)
                    ok2, _ = exact_outputs(lambda Xn: pw(Xn, mm, k2), f2, n2, k2, np.random.default_rng(2))
                    extra[f"exact_outputs_at_{mm}_bits"] = f"{int(ok2.sum())}/{k2}"
        train_s = time.time() - t0
        ok, how = exact_outputs(pred, f, n, k, np.random.default_rng(1))
    except Exception as e:  # report failures (e.g. out of GPU memory) instead of dying
        return {"family": fam, "m": m, "N": NN, "method": label, "error": repr(e)[:300]}
    return {"family": fam, "m": m, "n_inputs": n, "n_outputs": k, "N": NN, "method": label,
            "exact_outputs": int(ok.sum()), "checked_on": how, "train_seconds": round(train_s, 1),
            "hit_time_limit": train_s >= LIMIT_S - 1, **info, **extra}


def report():
    rows = [json.loads(l) for l in open(JSONL) if l.strip()] if os.path.exists(JSONL) else []
    by = {(r["family"], r["m"], r["method"]): r for r in rows}
    deep = {}
    p = os.path.join(OUT, "deep_v4.jsonl")
    if os.path.exists(p):
        for r in map(json.loads, filter(str.strip, open(p))):
            if (r.get("seed") == 0 and r.get("ablation", "full") == "full" and not r.get("order")
                    and r.get("membership", True) and not r.get("error")):
                deep[(r["family"], r["m"])] = r
    L = ["# Baselines vs deep peeling (seed 0)", "",
         "Outputs exactly right / outputs. Same N random examples for every method (mlp_10x: 10x N). "
         "Plain baselines get no membership queries; deep peeling's queries are shown. "
         "'+q' columns: the baseline trained on exactly the rows deep peeling saw (its examples plus its queries). "
         "n <= 20: checked on all inputs (proof); n > 20: on 200,000 random inputs (baselines) "
         "or proved with Z3 (deep peeling). "
         f"{LIMIT_S // 60}-minute training limit per baseline run.", "",
         "| circuit | inputs | N | **deep peeling** (queries) | mlp | mlp 10x data | difflogic | decision tree | "
         "espresso (logic synthesis) | bit-serial RNN (given the structure) | mlp +q | difflogic +q | "
         "decision tree +q | espresso +q |", "|---|---:|---:|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam, m, N in TASKS:
        d = deep.get((fam, m))
        ds = f"**{d['proven']}/{d['n_outputs']}** ({d.get('membership_queries', 0)})" if d else "—"

        def c(meth):
            r = by.get((fam, m, meth))
            if r is None:
                return "—"
            if r.get("error"):
                return "error"
            s = f"{r['exact_outputs']}/{r['n_outputs']}"
            if r.get("hit_time_limit"):
                s += " (limit)"
            for mm in (32, 128):
                if f"exact_outputs_at_{mm}_bits" in r:
                    s += f"; at {mm} bits {r[f'exact_outputs_at_{mm}_bits']}"
            return s
        n = d["n_inputs"] if d else ""
        L.append(f"| {fam} {m} | {n} | {N} | {ds} | {c('mlp')} | {c('mlp_10x')} | {c('difflogic')} | "
                 f"{c('dtree')} | {c('espresso')} | {c('rnn') if fam in ('add', 'sub') else 'n/a'} | "
                 f"{c('mlp+q')} | {c('difflogic+q')} | {c('dtree+q')} | {c('espresso+q')} |")
    with open(os.path.join(OUT, "BASELINES.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="e.g. add:32,mul:8")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--limit", type=int, default=LIMIT_S)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    LIMIT_S = a.limit
    if not a.report_only:
        os.makedirs(OUT, exist_ok=True)
        done = set()
        if os.path.exists(JSONL):
            done = {(r["family"], r["m"], r["method"]) for r in map(json.loads, filter(str.strip, open(JSONL)))}
        only = {tuple(x.split(":")) for x in a.only.split(",") if x}
        for fam, m, N in TASKS:
            if only and (fam, str(m)) not in only:
                continue
            for meth in a.methods.split(","):
                if (fam, m, meth) in done:
                    continue
                row = run(fam, m, N, meth)
                if row is None:
                    continue
                with open(JSONL, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"[baselines] {fam} {m} {meth}: {row.get('exact_outputs')}/{row.get('n_outputs')} "
                      f"{row.get('error', '')} ({row.get('train_seconds')}s)", flush=True)
    report()
