"""Black-box circuit fitting. Input dimensions and bit samples only."""
import numpy as np
from .local_rules import Graph, Lut


def learn_bits(n, ask, seed=0, rows=256):
    """Infer small lookup tables from changes under single-pin flips."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (rows, n), dtype=np.uint8)
    Y = ask(X)
    graph = Graph(n, [], [], [])
    # Keep memory bounded on designs with many thousands of pins.
    contexts = min(12, 3072 // n, rows)
    support = np.zeros((n, Y.shape[1]), bool) if contexts else None
    batches = [(X,Y)]
    for i in range(contexts):
        probes = np.tile(X[i], (n, 1))
        probes[np.diag_indices(n)] = 1 - X[i]
        answers = ask(probes)
        support |= answers != Y[i]
        batches.append((probes,answers))
    queries = rows + n*contexts
    if contexts:
        extra = []
        seen = set()
        for col in support.T:
            pins = tuple(np.flatnonzero(col).tolist())
            if not 1 <= len(pins) <= 8 or pins in seen:
                continue
            seen.add(pins)
            idx = X[:, pins] @ (1 << np.arange(len(pins)))
            missing = np.setdiff1d(np.arange(1 << len(pins)),idx)
            if not len(missing) or queries+len(missing) > rows+n*contexts+1024:
                continue
            samples = rng.integers(0,2,(len(missing),n),dtype=np.uint8)
            samples[:,pins] = (missing[:,None] >> np.arange(len(pins))) & 1
            extra.append(samples)
            queries += len(missing)
        if extra:
            probes = np.vstack(extra)
            batches.append((probes,ask(probes)))
        X,Y = (np.vstack(cols) for cols in zip(*batches))
    wires = {col.tobytes(): j for j, col in enumerate(X.T)}
    for j, y in enumerate(Y.T):
        if y.tobytes() in wires:
            graph.outputs.append(wires[y.tobytes()])
            continue
        pins = tuple(np.flatnonzero(support[:, j]).tolist()) if contexts else ()
        if len(pins) > 8:
            graph.outputs.append(None)
            continue
        idx = X[:, pins] @ (1 << np.arange(len(pins)))
        table = np.zeros(1 << len(pins), dtype=np.uint8)
        table[idx] = y
        if not np.array_equal(table[idx], y):
            graph.outputs.append(None)
            continue
        graph.outputs.append(n + len(graph.gates))
        graph.gates.append(Lut(pins, sum(1 << int(i) for i in np.flatnonzero(table))))
    return graph, queries
