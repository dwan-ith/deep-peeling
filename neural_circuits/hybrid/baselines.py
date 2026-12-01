"""
Baselines for the threshold-modular benchmark.

Every baseline has the same interface::

    predict = METHODS[name](X_train, y_train, seed=0, budget=...)
    y_hat   = predict(X_test)

The set is chosen to cover the obvious objections:

* ``mlp``        -- a gradient-trained ReLU network (the default deep learner).
* ``dlgn``       -- a differentiable logic gate network (Petersen et al. 2022):
                    the closest learned-circuit method; evaluated with hard,
                    discretised gates.
* ``logistic``   -- a single perceptron-like linear model.
* ``tree``       -- an unpruned decision tree (strong in the IWLS-2020
                    learning-from-examples contest).
* ``gboost``     -- histogram gradient boosting (strong tabular learner).
* ``gauss``      -- Gaussian elimination alone over GF(2): learns any affine
                    parity exactly, fails as soon as anything else is mixed in.
* ``peel``       -- the hybrid learner.

Gradient methods are given a fixed compute budget (``budget`` optimisation
steps).  Their failures are therefore failures *at that budget*; the
statistical-query lower bound (docs/HYBRID.md) says why more samples and
steps are needed, but the budget is stated wherever results are reported.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from .zp import nullspace_streaming

Predictor = Callable[[np.ndarray], np.ndarray]


# --------------------------------------------------------------------------- #
# gradient-trained networks
# --------------------------------------------------------------------------- #
def _torch_setup(seed: int):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    return torch


def fit_mlp(X, y, *, seed=0, budget=3000, width=256, depth=2, lr=1e-3, batch=256) -> Predictor:
    torch = _torch_setup(seed)
    nn = torch.nn
    n = X.shape[1]
    layers, d = [], n
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, 1))
    model = nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.tensor(2.0 * X - 1.0, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    N = X.shape[0]
    g = torch.Generator().manual_seed(seed)
    lossf = nn.BCEWithLogitsLoss()
    for step in range(budget):
        idx = torch.randint(0, N, (min(batch, N),), generator=g)
        opt.zero_grad()
        loss = lossf(model(Xt[idx]).squeeze(1), yt[idx])
        loss.backward()
        opt.step()
        if step % 250 == 249:
            with torch.no_grad():
                acc = ((model(Xt).squeeze(1) > 0).float() == yt).float().mean().item()
            if acc == 1.0 and loss.item() < 0.01:
                break

    def predict(Z):
        with torch.no_grad():
            out = model(torch.tensor(2.0 * Z - 1.0, dtype=torch.float32)).squeeze(1)
        return (out > 0).numpy().astype(np.uint8)

    return predict


# Each of the 16 two-input gates, relaxed to probabilities, is
#   c0 + c1*a + c2*b + c3*a*b.   Rows are (c0, c1, c2, c3) in the usual order:
#   FALSE, AND, A&~B, A, ~A&B, B, XOR, OR, NOR, XNOR, ~B, A|~B, ~A, ~A|B, NAND, TRUE
_GATE_COEFFS = np.array(
    [
        [0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, -1], [0, 1, 0, 0],
        [0, 0, 1, -1], [0, 0, 1, 0], [0, 1, 1, -2], [0, 1, 1, -1],
        [1, -1, -1, 1], [1, -1, -1, 2], [1, 0, -1, 0], [1, 0, -1, 1],
        [1, -1, 0, 0], [1, -1, 0, 1], [1, 0, 0, -1], [1, 0, 0, 0],
    ],
    dtype=np.float32,
)


def fit_dlgn(X, y, *, seed=0, budget=3000, width=1024, layers=4, lr=0.01, batch=256, tau=None) -> Predictor:
    """Minimal differentiable logic gate network (random fixed wiring,
    softmax over the 16 gates per neuron, GroupSum read-out)."""
    torch = _torch_setup(seed)
    nn = torch.nn
    n = X.shape[1]
    rng = np.random.default_rng(seed)
    wires, d = [], n
    for _ in range(layers):
        wires.append((torch.tensor(rng.integers(0, d, width)), torch.tensor(rng.integers(0, d, width))))
        d = width
    logits = nn.ParameterList([nn.Parameter(torch.randn(width, 16) * 0.1) for _ in range(layers)])
    # residual-style init: bias towards the "pass a" gate (Petersen et al. 2024)
    with torch.no_grad():
        for L in logits:
            L[:, 3] += 2.0
    tau = tau or width / 2 / 10.0
    opt = torch.optim.Adam(logits.parameters(), lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    N = X.shape[0]
    g = torch.Generator().manual_seed(seed)

    C = torch.tensor(_GATE_COEFFS)

    def forward(h, hard=False):
        for (ia, ib), L in zip(wires, logits):
            a, b = h[:, ia], h[:, ib]
            if hard:
                k = C[L.argmax(dim=1)]  # (width, 4)
            else:
                k = torch.softmax(L, dim=1) @ C  # expected gate, (width, 4)
            h = k[:, 0] + k[:, 1] * a + k[:, 2] * b + k[:, 3] * a * b
        half = h.shape[1] // 2
        return torch.stack([h[:, :half].sum(1), h[:, half:].sum(1)], dim=1) / tau

    lossf = nn.CrossEntropyLoss()
    for step in range(budget):
        idx = torch.randint(0, N, (min(batch, N),), generator=g)
        opt.zero_grad()
        loss = lossf(forward(Xt[idx]), yt[idx])
        loss.backward()
        opt.step()

    def predict(Z):
        with torch.no_grad():
            out = forward(torch.tensor(Z, dtype=torch.float32), hard=True)
        return out.argmax(1).numpy().astype(np.uint8)

    return predict


# --------------------------------------------------------------------------- #
# classical learners
# --------------------------------------------------------------------------- #
def fit_logistic(X, y, *, seed=0, budget=None) -> Predictor:
    from sklearn.linear_model import LogisticRegression

    if y.min() == y.max():
        c = int(y[0])
        return lambda Z: np.full(len(Z), c, dtype=np.uint8)
    m = LogisticRegression(max_iter=3000, C=10.0).fit(X, y)
    return lambda Z: m.predict(Z).astype(np.uint8)


def fit_tree(X, y, *, seed=0, budget=None) -> Predictor:
    from sklearn.tree import DecisionTreeClassifier

    m = DecisionTreeClassifier(random_state=seed).fit(X, y)
    return lambda Z: m.predict(Z).astype(np.uint8)


def fit_gboost(X, y, *, seed=0, budget=None) -> Predictor:
    from sklearn.ensemble import HistGradientBoostingClassifier

    if y.min() == y.max():
        c = int(y[0])
        return lambda Z: np.full(len(Z), c, dtype=np.uint8)
    m = HistGradientBoostingClassifier(max_iter=300, random_state=seed).fit(X, y)
    return lambda Z: m.predict(Z).astype(np.uint8)


def fit_gauss(X, y, *, seed=0, budget=None) -> Predictor:
    """y = a.x + b over GF(2), if any such a, b exists; else the majority class."""
    N, n = X.shape
    # solve  a.x + b + y == 0  <=>  [X | 1 | y] . (a, b, 1) == 0
    A = np.hstack([X.astype(np.int64), np.ones((N, 1), np.int64), y.astype(np.int64)[:, None]])
    rep = nullspace_streaming(A, 2)
    for col in rep.basis.T:
        if col[-1] % 2 == 1:
            a, b = col[:n], int(col[n])
            return lambda Z: ((Z.astype(np.int64) @ a + b) % 2).astype(np.uint8)
    c = int(np.round(y.mean()))
    return lambda Z: np.full(len(Z), c, dtype=np.uint8)


def fit_peel(X, y, *, seed=0, budget=None, **kw) -> Predictor:
    from .learner import PeelLearner

    model = PeelLearner(seed=seed, **kw).fit(X, y)

    def predict(Z):
        return model.predict(Z)

    predict.model = model  # expose the circuit to the harness
    return predict


def fit_peel_front(X, y, *, seed=0, budget=None, inner="gboost", **kw) -> Predictor:
    """Peeling as a front end for an ordinary learner.

    1. Run peel-and-learn.  If it returns an exact circuit, use it.
    2. Otherwise, if a congruence system M was still peeled from one class
       (all examples of that class satisfy M), learn the rest with gradient
       boosting *inside* M only, and predict the other class outside M.
    3. Otherwise fall back to plain gradient boosting.
    Which branch ran is recorded on ``predict.branch``.

    ``inner="mlp"`` uses a gradient-trained MLP instead of boosting in steps
    2 and 3: algebra for the modular structure, a neural network for the rest.
    """
    if inner == "mlp":
        def fit_inner(A, b):
            return fit_mlp(A, b, seed=seed, budget=budget or 3000)
        inner_name = "MLP"
    else:
        def fit_inner(A, b):
            return fit_gboost(A, b, seed=seed)
        inner_name = "boosting"
    from .learner import PeelLearner

    learner = PeelLearner(seed=seed, fallback="none", **kw)
    model = learner.fit(X, y)
    if model.exact:
        def predict(Z):
            return model.predict(Z)

        predict.model, predict.branch = model, "exact circuit"
        return predict
    for polarity in (1, 0):
        factors = learner.peeled_.get(polarity)
        if not factors:
            continue
        inside = np.ones(len(X), dtype=bool)
        for u in factors:
            inside &= u.evaluate(X).astype(bool)
        target = (y == polarity).astype(np.uint8)
        if inside.sum() < 50 or target[~inside].any():
            continue
        inner_model = fit_inner(X[inside], target[inside])

        def predict(Z, factors=factors, inner=inner_model, polarity=polarity):
            ins = np.ones(len(Z), dtype=bool)
            for u in factors:
                ins &= u.evaluate(Z).astype(bool)
            t = np.zeros(len(Z), dtype=np.uint8)
            if ins.any():
                t[ins] = inner(Z[ins])
            return t if polarity == 1 else (1 - t).astype(np.uint8)

        predict.branch = f"peeled {len(factors)} congruence(s) + {inner_name}"
        predict.factors = [u.describe([f"x{i}" for i in range(X.shape[1])]) for u in factors]
        return predict
    gb = fit_inner(X, y)

    def predict(Z):
        return gb(Z)

    predict.branch = f"no structure: {inner_name}"
    return predict


METHODS: Dict[str, Callable[..., Predictor]] = {
    "peel_front": fit_peel_front,
    "peel": fit_peel,
    "mlp": fit_mlp,
    "dlgn": fit_dlgn,
    "logistic": fit_logistic,
    "tree": fit_tree,
    "gboost": fit_gboost,
    "gauss": fit_gauss,
    # the neural hybrid: algebra peels the modular part, an MLP learns the rest
    "peel_mlp": lambda X, y, **kw: fit_peel_front(X, y, inner="mlp", **kw),
    # ablation: the learner without XOR peeling (the version before it existed)
    "peel_noxor": lambda X, y, **kw: fit_peel(X, y, xor_support=0, **kw),
    "peel_front_noxor": lambda X, y, **kw: fit_peel_front(X, y, xor_support=0, **kw),
}
