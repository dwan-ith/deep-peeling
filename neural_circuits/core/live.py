"""
Live training jobs: truth table -> random-init network -> backprop -> discovered circuit.

Two interfaces over the same loop (no LLM anywhere):
  train_job(payload)   -> blocking, returns the final discovered circuit
  stream_events(D)     -> generator of live SSE events (start/prog/out/done/error)

payload:
  problem: "xor" | ...            -> builtin truth table
  or custom: {n_inputs, bitstrings: ["0110", ...], input_names?}
  degree, epochs, lr, l1, seed    -> hyperparameters (seed None = random)
"""

import itertools
import queue
import random
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional

_TRAINING_SEMAPHORE = threading.Semaphore(4)  # concurrent training streams guard

import torch

from neural_circuits.core.benchmarks import ALL_PROBLEMS, resolve_key
from neural_circuits.core.circuit import LinearPerceptron, StandardMLP
from neural_circuits.neurons.polynomial import (
    get_multilinear_subsets,
    train_polynomial_circuit,
)
from neural_circuits.verification.z3_verifier import Z3_AVAILABLE

MAX_INPUTS = 16  # 2^16 = 65536 truth-table rows; larger problems use the CEGIS driver
MAX_ROWS = 1 << MAX_INPUTS
# A polynomial unit over n inputs needs sum_k C(n, k) monomials, so the dense
# monomial matrix is (2**n) x (2**n - 1).  Beyond 12 inputs that is tens of
# gigabytes, so such problems are offered by the CLI but not by the live
# studio -- the CEGIS driver is the right tool for them.
MAX_STUDIO_INPUTS = 12


def _is_studio_sizable(problem: Dict[str, Any]) -> bool:
    return problem["n_inputs"] <= MAX_STUDIO_INPUTS


def list_problems() -> List[Dict[str, Any]]:
    """Metadata only (no tensors) for the quick-start chips."""
    out = []
    for key, factory in ALL_PROBLEMS.items():
        p = factory()
        out.append({
            "key": key,
            "name": p["name"],
            "description": p["description"],
            "n_inputs": p["n_inputs"],
            "n_outputs": p["n_outputs"],
            "input_names": p["input_names"],
            "output_names": p["output_names"],
            "min_degree": p.get("min_poly_degree", p["n_inputs"]),
            "available": _is_studio_sizable(p),
            "unavailable_reason": (
                "" if _is_studio_sizable(p)
                else f"{p['n_inputs']} inputs need a {2 ** p['n_inputs']}-row truth table; "
                     "use the CLI or the CEGIS driver instead"
            ),
        })
    return out


def _table_from_bits(n_inputs: int, bitstrings: List[str], input_names: Optional[List[str]] = None):
    """bitstrings[i] is the truth table of output i, index order = itertools.product order."""
    rows = list(itertools.product([0, 1], repeat=n_inputs))
    names = input_names or [chr(97 + i) for i in range(n_inputs)]
    if not bitstrings:
        raise ValueError("at least one output bitstring is required")
    for b in bitstrings:
        if len(b) != 2 ** n_inputs or any(ch not in "01" for ch in b):
            raise ValueError(
                f"bitstring must be {2 ** n_inputs} characters of 0/1 (got '{b}')"
            )
    X = torch.tensor(rows, dtype=torch.float32)
    cols = [[float(bits[i]) for bits in bitstrings] for i in range(len(rows))]
    Y = torch.tensor(cols, dtype=torch.float32)
    if Y.shape[1] == 1:
        Y = Y.squeeze(-1)
    onames = [f"out{j}" if len(bitstrings) > 1 else "out" for j in range(len(bitstrings))]
    return X, Y, names, onames


def prepare(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate payload and build tensors. Raises KeyError/ValueError on bad input."""
    degree = payload.get("degree")
    degree = int(degree) if degree else None
    epochs = max(50, min(2000, int(payload.get("epochs", 400))))
    lr = float(payload.get("lr", 0.05))
    l1 = float(payload.get("l1", 0.02))
    seed = payload.get("seed")
    seed = int(seed) if seed is not None else random.randrange(2 ** 31)

    problem_key = payload.get("problem")
    if problem_key:
        problem_key = resolve_key(problem_key)
        if problem_key not in ALL_PROBLEMS:
            raise KeyError(problem_key)
        prob = ALL_PROBLEMS[problem_key]()
        if not _is_studio_sizable(prob):
            raise ValueError(
                f"{prob['name']} has {prob['n_inputs']} inputs, which needs a "
                f"{2 ** prob['n_inputs']}-row truth table. Use the CLI "
                f"(`python -m neural_circuits.cli train -p {problem_key}`) or the "
                f"CEGIS driver instead."
            )
        X, Y = prob["X"], prob["Y"]
        n_in, n_out = prob["n_inputs"], prob["n_outputs"]
        names, onames = prob["input_names"], prob["output_names"]
        name, description = prob["name"], prob["description"]
        degree = degree or prob.get("min_poly_degree", n_in)
    else:
        custom = payload.get("custom") or {}
        n_in = int(custom.get("n_inputs", 2))
        if not 1 <= n_in <= MAX_INPUTS:
            raise ValueError(f"n_inputs must be between 1 and {MAX_INPUTS}")
        X, Y, names, onames = _table_from_bits(
            n_in, list(custom.get("bitstrings") or ["01"]),
            custom.get("input_names"),
        )
        if custom.get("output_names") and len(custom["output_names"]) == len(onames):
            onames = [str(o) for o in custom["output_names"]]
        n_out = len(onames)
        name = custom.get("name") or f"custom {n_in}-input function"
        description = custom.get("description") or             f"custom truth table · 2^{n_in} = {2 ** n_in} rows · {n_out} output(s)"
        degree = degree or n_in

    degree = max(1, min(degree, n_in))
    examples = float(payload.get("examples", 50))
    examples = max(5.0, min(100.0, examples))
    queries = payload.get("queries", True)
    queries = str(queries).lower() not in ("0", "false", "no", "off")
    return {
        "X": X, "Y": Y, "n_in": n_in, "n_out": n_out,
        "names": names, "onames": onames, "name": name,
        "description": description, "degree": degree, "epochs": epochs,
        "lr": lr, "l1": l1, "seed": seed, "examples": examples, "queries": queries,
    }


def _skeleton_outputs(D: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Zero-weight output shells so the UI can draw structure before training lands."""
    outs = []
    for oname in D["onames"]:
        monos = [{
            "subset": list(s),
            "name": "*".join(D["names"][i] for i in s),
            "degree": len(s),
            "weight": 0.0,
            "active": False,
        } for s in get_multilinear_subsets(D["n_in"], D["degree"])]
        outs.append({
            "name": oname, "symbolic_expr": "training…", "boolean_ring": "training…",
            "bias": 0.0, "monomials": monos, "accuracy": 0.0, "verified": False,
            "history": {"epoch": [], "loss": [], "accuracy": [], "active": []},
        })
    return outs


def _snapshot(model, hist, oname, X, y_j) -> Dict[str, Any]:
    with torch.no_grad():
        preds = model.forward_discrete(X)
        acc = float((preds == y_j).float().mean().item())
    monomials = []
    for s in model.subsets:
        w = model.discrete_weights.get(s, 0.0)
        monomials.append({
            "subset": list(s),
            "name": "*".join(model.var_names[i] for i in s),
            "degree": len(s),
            "weight": float(w),
            "active": abs(w) > 1e-4,
        })
    return {
        "name": oname,
        "symbolic_expr": model.get_symbolic_expression(),
        "boolean_ring": model.get_boolean_ring_form(),
        "bias": float(model.discrete_bias),
        "monomials": monomials,
        "accuracy": round(acc * 100, 1),
        "verified": bool((preds == y_j).all().item()),
        "active_terms": model.active_terms(),
        "active_degree": model.active_degree(),
        "history": {
            "epoch": hist["epoch"], "loss": hist["loss"],
            "accuracy": [round(a * 100, 1) for a in hist["accuracy"]],
            "active": hist["active"],
        },
    }


def _truth_table(X, Y, names, onames, n_out, limit: int = 512) -> List[Dict[str, Any]]:
    tt = []
    for i, row in enumerate(X[:limit].tolist()):
        inputs = dict(zip(names, [int(v) for v in row]))
        if n_out == 1:
            tt.append({"inputs": inputs, "output": int(Y[i].item())})
        else:
            tt.append({
                "inputs": inputs,
                "outputs": {onames[k]: int(Y[i][k].item()) for k in range(n_out)},
            })
    return tt


def _baselines(X, Y, n_in, n_out, epochs, X_eval=None, Y_eval=None):
    """Linear perceptron + small MLP trained on (X, Y) for comparison; accuracy
    is measured on (X_eval, Y_eval) -- all rows -- when given."""
    Yt = Y if n_out > 1 else Y.unsqueeze(-1)
    epochs = min(epochs, 350)
    Xe = X if X_eval is None else X_eval
    Ye = Yt if Y_eval is None else (Y_eval if n_out > 1 else Y_eval.unsqueeze(-1))

    def acc_of(model):
        return round((model.forward_discrete(Xe) == Ye).float().mean().item() * 100, 1)

    def train_acc(model):
        return round((model.forward_discrete(X) == Yt).float().mean().item() * 100, 1)

    lp = LinearPerceptron(n_in, n_out)
    lp_opt = torch.optim.Adam(lp.parameters(), lr=0.08)
    lp_bce = torch.nn.BCELoss()
    for _ in range(epochs):
        lp_opt.zero_grad()
        loss = lp_bce(lp(X), Yt)
        loss.backward()
        lp_opt.step()
        if train_acc(lp) == 100.0:
            break

    mlp = StandardMLP(n_in, max(4, n_in * 2), n_out)
    mlp_opt = torch.optim.Adam(mlp.parameters(), lr=0.05)
    mlp_bce = torch.nn.BCELoss()
    for _ in range(epochs):
        mlp_opt.zero_grad()
        loss = mlp_bce(mlp(X), Yt)
        loss.backward()
        mlp_opt.step()
        if train_acc(mlp) == 100.0 and loss.item() < 0.01:
            break

    return {"perceptron": acc_of(lp), "mlp": acc_of(mlp)}


def _train_outputs(D: Dict[str, Any], sample_every: int,
                   on_sample: Optional[Callable] = None) -> List[Dict[str, Any]]:
    """Train one polynomial neuron per output bit from seeded random init."""
    X, Y = D["X"], D["Y"]
    outs = []
    for j, oname in enumerate(D["onames"]):
        y_j = Y if D["n_out"] == 1 else Y[:, j]
        model, hist = train_polynomial_circuit(
            X_train=X, Y_train=y_j, n_inputs=D["n_in"], max_degree=D["degree"],
            var_names=D["names"], epochs=D["epochs"], lr=D["lr"],
            lambda_l1=D["l1"], verbose=False, seed=D["seed"] + j,
            sample_every=sample_every,
            on_sample=(lambda ep, info, _j=j: on_sample(_j, ep, info)) if on_sample else None,
        )
        outs.append(_snapshot(model, hist, oname, X, y_j))
    return outs


def _finalize(D: Dict[str, Any], outputs_res: List[Dict[str, Any]],
              baselines: Dict[str, float], train_ms: float) -> Dict[str, Any]:
    circuit_acc = round(sum(o["accuracy"] for o in outputs_res) / D["n_out"], 1)
    exact = all(o["verified"] for o in outputs_res)
    return {
        "name": D["name"],
        "description": D["description"],
        "n_inputs": D["n_in"],
        "n_outputs": D["n_out"],
        "input_names": D["names"],
        "output_names": D["onames"],
        "outputs": outputs_res,
        "truth_table": _truth_table(D["X"], D["Y"], D["names"], D["onames"], D["n_out"]),
        "accuracy": circuit_acc,
        "verified": exact,
        "verify_mode": (
            f"exhaustive check of all 2^{D['n_in']} = {2 ** D['n_in']} rows"
            + (" (SMT proof also available)" if Z3_AVAILABLE else "")
        ),
        "baselines": {**baselines, "circuit": circuit_acc},
        "degree": D["degree"],
        "epochs": D["epochs"],
        "l1": D["l1"],
        "seed": D["seed"],
        "train_ms": round(train_ms),
    }


def _deep_result(D: Dict[str, Any], cancelled=None, on_frame=None) -> Dict[str, Any]:
    """Deep peeling on a share of the truth table, proved on all rows, plus baselines
    trained on the same rows (scored on all rows)."""
    from neural_circuits.core.live_deep import deep_job

    t0 = time.time()
    res = deep_job(D, D["examples"], D["queries"], cancelled, on_frame)
    Xall = torch.tensor(res["Xall"], dtype=torch.float32)
    Yall = torch.tensor(res["Yall"], dtype=torch.float32)
    if D["n_out"] == 1:
        Yall = Yall[:, 0]
    idx = torch.tensor(res["Xtr_idx"], dtype=torch.long)
    baselines = _baselines(Xall[idx], Yall[idx], D["n_in"], D["n_out"], D["epochs"], Xall, Yall)
    out = _finalize(D, res["outputs"], baselines, (time.time() - t0) * 1000)
    dp = res["deep"]
    n = D["n_in"]
    out.update({
        "deep": dp, "examples": D["examples"], "queries": D["queries"],
        "train_rows": [list(map(int, r)) for r in res["Xall"][res["Xtr_idx"]].tolist()],
        "verify_mode": f"checked on all 2^{n} = {2 ** n} rows",
    })
    return out


def train_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _deep_result(prepare(payload))


HEARTBEAT_INTERVAL = 10.0  # seconds between keep-alives so the client never stalls
IDLE_TIMEOUT = 180.0       # abandon a stream that has produced nothing for this long


class _Cancelled(Exception):
    """Raised by the training worker when the client closed the stream."""


def stream_events(D: Dict[str, Any], cancel: Optional[threading.Event] = None) -> Iterator[Dict[str, Any]]:
    """
    Live event stream for one prepared job. Events:
      heartbeat {n}                               (send immediately, then every HEARTBEAT_INTERVAL sec)
      start {meta..., outputs: skeleton, truth_table}
      prog  {out, epoch, epochs, loss, accuracy, active, weights, bias}
      out   {index, output: discretized snapshot}
      done  {result: full train_job-style dict}
      error {message}
    Training runs in a worker thread; snapshots flow through a queue.

    ``cancel`` is an optional ``threading.Event`` that the caller sets when
    the client disconnects.  The training worker is asked to stop, the
    events stop flowing, and the generator returns quietly.  This is how
    the UI's "cancel & retrain" behaviour terminates work rather than
    paying for it anyway.
    """
    q: "queue.Queue" = queue.Queue()
    if cancel is None:
        cancel = threading.Event()
    cancelled = cancel
    if not _TRAINING_SEMAPHORE.acquire(timeout=5.0):
        yield {"t": "error", "message": "another training is already running; wait a moment or try again"}
        return

    # immediate sentinel so the client sees the first byte at once
    yield {"t": "heartbeat", "n": 0}

    yield {
        "t": "start",
        "name": D["name"], "description": D["description"],
        "n_inputs": D["n_in"], "n_outputs": D["n_out"],
        "input_names": D["names"], "output_names": D["onames"],
        "degree": D["degree"], "epochs": D["epochs"], "l1": D["l1"],
        "seed": D["seed"], "examples": D["examples"], "queries": D["queries"], "deep": None,
        "outputs": [{"name": o, "symbolic_expr": "peeling…", "boolean_ring": "peeling…", "bias": -1.0,
                     "monomials": [], "accuracy": 0.0, "verified": False,
                     "history": {"epoch": [], "loss": [], "accuracy": [], "active": []}}
                    for o in D["onames"]],
        "truth_table": _truth_table(D["X"], D["Y"], D["names"], D["onames"], D["n_out"]),
    }

    def _on_sample(j, ep, info):
        if cancelled.is_set():
            raise _Cancelled()
        q.put(("prog", j, ep, info))

    def _on_frame(fr):
        if cancelled.is_set():
            raise _Cancelled()
        q.put(("frame", fr))

    def run():
        try:
            res = _deep_result(D, cancelled, _on_frame)
            if cancelled.is_set():
                raise _Cancelled()
            q.put(("done", res))
        except _Cancelled:
            # client went away — stop quietly
            pass
        except Exception as e:  # noqa: BLE001 - must surface to the stream
            q.put(("error", str(e)))

    threading.Thread(target=run, daemon=True).start()

    try:
        # ``q.get`` blocks forever on a hung worker; instead poll on a short
        # cadence so we can interleave heartbeats and enforce a hard timeout.
        last_event = time.time()
        heartbeat_n = 0
        while True:
            if cancelled.is_set():
                return
            try:
                msg = q.get(timeout=1.0)
                last_event = time.time()
            except queue.Empty:
                if time.time() - last_event > IDLE_TIMEOUT:
                    yield {"t": "error", "message": "training timed out or client disconnected"}
                    return
                heartbeat_n += 1
                if heartbeat_n % 2 == 0:
                    yield {"t": "heartbeat", "n": heartbeat_n}
                continue
            kind = msg[0]
            if kind == "prog":
                _, j, ep, info = msg
                yield {
                    "t": "prog", "out": j, "epoch": ep, "epochs": D["epochs"],
                    "loss": round(info["loss"], 4),
                    "accuracy": round(info["accuracy"] * 100, 1),
                    "active": info["active"],
                    "weights": [round(float(w), 4) for w in info["weights"]],
                    "bias": round(info["bias"], 4),
                }
            elif kind == "frame":
                yield {"t": "frame", **msg[1]}
            elif kind == "out":
                _, j, snap = msg
                yield {"t": "out", "index": j, "output": snap}
            elif kind == "done":
                yield {"t": "done", "result": msg[1]}
                return
            else:
                yield {"t": "error", "message": msg[1]}
                return
    finally:
        _TRAINING_SEMAPHORE.release()
