"""Discover a shared Boolean DAG from observed outputs and unlabeled local gates."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class Lut:
    pins: tuple
    table: int


@dataclass
class Graph:
    n: int
    gates: list
    outputs: list
    contexts: list
    controls: tuple = ()

    def _run(self, values, mux, const):
        nodes = list(values)
        for gate in self.gates:
            level = [const((gate.table >> i) & 1) for i in range(1 << len(gate.pins))]
            for pin in gate.pins:
                level = [mux(nodes[pin], b, a) for a, b in zip(level[::2], level[1::2])]
            nodes.append(level[0])
        return [nodes[i] if i is not None else None for i in self.outputs]

    def predict(self, X):
        """Unresolved columns are zero-filled. Inspect outputs for None."""
        zero = np.zeros(len(X), dtype=np.uint8)
        cols = self._run(np.asarray(X).T, np.where, lambda b: zero ^ b)
        return np.column_stack([zero if c is None else c for c in cols])

    def z3_outputs(self, xs):
        import z3
        return self._run(xs, z3.If, lambda b: z3.BoolVal(bool(b)))

    @property
    def solved(self):
        return sum(i is not None for i in self.outputs)


def fit(X, Y, *, hidden=True, counts_only=False, factor=False):
    """Search y = f(raw subset) XOR h(inputs of an earlier learned cell).

    f ranges over every essential binary gate up to complementation, wires,
    constants and a three-pin parity at the root. h is a learned truth table.
    factor=True additionally learns the downstream LUT via a two-row
    factorization. Greedy, noiseless, partial. Unsolved outputs have None indices.
    """
    X, Y = np.asarray(X), np.asarray(Y)
    if (X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y) or not X.size or not Y.size
            or not np.isin(X, [0,1]).all() or not np.isin(Y, [0,1]).all()):
        raise ValueError("expected nonempty aligned binary matrices")
    n = X.shape[1]
    mask = (1 << len(X)) - 1

    def pack(A):
        return [int.from_bytes(row.tobytes(), "little") for row in
                np.packbits(A.T.astype(np.uint8), axis=1, bitorder="little")]

    x, y = pack(X), pack(Y)
    graph = Graph(n, [], [None]*len(y), [])
    ids = {}

    def intern(pins, table):
        if len(pins) == 1 and table == 2:
            return pins[0]
        gate = Lut(pins, table)
        if gate not in ids:
            ids[gate] = n + len(graph.gates)
            graph.gates.append(gate)
        return ids[gate]

    # Quotient out complementation using the first example.
    def norm(v):
        return v ^ (mask if v & 1 else 0)

    candidates = {0: ((), 0, 0)}
    for i, v in enumerate(x):
        candidates.setdefault(norm(v), ((i,), 2, v))
    for i, j in combinations(range(n), 2):
        a, b = x[i], x[j]
        for table, v in ((6,a^b), (8,a&b), (4,b&~a), (2,a&~b), (1,mask&~(a|b))):
            candidates.setdefault(norm(v), ((i,j), table, v))

    def match(v, root):
        hit = candidates.get(norm(v))
        if hit is None and root:
            for i, a in enumerate(x):
                pair = candidates.get(norm(v ^ a))
                if pair and pair[1] == 6 and i not in pair[0]:
                    return ((i, *pair[0]), 150, a ^ pair[2])
        return hit

    # Each context carries pin ids and their packed values. Learn h by trying
    # every labeling of its cells, skipping one representative per complement.
    def rules(pins, values):
        if not pins:
            yield 0, 0
            return
        buckets = [mask]
        for v in values:
            buckets = [b & ~v for b in buckets] + [b & v for b in buckets]
        if counts_only:
            t = sum(1 << i for i in range(len(buckets)) if i.bit_count() >= 2)
            yield t, sum(b for i,b in enumerate(buckets) if (t >> i) & 1)
            return
        if not all(buckets):
            return  # unseen assignments would require guessing
        cols = [0]
        for b in buckets[1:]:
            cols += [v ^ b for v in cols]
        for i, v in enumerate(cols[1:], 1):
            yield i << 1, v

    def splits(pins, values):
        # Partition examples by the candidate parent's argument assignment.
        # For each raw pair, each partition must give a deterministic four-bit
        # truth table and there can be at most two distinct such tables.
        groups = [mask]
        for v in values:
            groups = [b & ~v for b in groups] + [b & v for b in groups]
        if min(b.bit_count() for b in groups) < 4:
            return
        order = sorted(range(len(groups)), key=lambda i: -groups[i].bit_count())
        for i, j in combinations(range(n), 2):
            if i in pins or j in pins:
                continue
            a,b = x[i], x[j]
            cells = (mask & ~(a|b), a & ~b, b & ~a, a & b)
            todo = list(pending)
            rows = {o:{} for o in todo}
            for k in order:
                block = [groups[k] & c for c in cells]
                if not all(block):
                    break
                keep = []
                for o in todo:
                    row = 0
                    for r,c in enumerate(block):
                        v = y[o] & c
                        if v and v != c:
                            break
                        row |= int(bool(v)) << r
                    else:
                        lut = rows[o]
                        lut[row] = lut.get(row,0) | (1<<k)
                        if len(lut) <= 2:
                            keep.append(o)
                todo = keep
                if not todo:
                    break
            else:
                for o in todo:
                    if len(rows[o]) != 2:
                        continue
                    low, high = sorted(rows[o], key=lambda r: not (rows[o][r] & 1))
                    transition = rows[o][high]
                    h = sum(g for k,g in enumerate(groups) if transition >> k & 1)
                    yield o,(i,j),transition,h,low | (high<<4)
            if not pending:
                return

    queue = [((), ())]
    seen = set()
    pending = set(range(len(y)))
    for pins, values in queue:
        if not pending:
            break
        for table, h in rules(pins, values):
            for j in sorted(pending):
                hit = match(y[j] ^ h, not pins)
                if hit is None:
                    continue
                raw, f, col = hit
                inv = int(col != (y[j] ^ h))
                if inv:
                    f ^= (1 << (1 << len(raw))) - 1
                if pins:
                    state = intern(pins, table)
                    args = (*raw, state)
                    out_table = f | ((f ^ ((1 << (1 << len(raw))) - 1)) << (1 << len(raw)))
                    args_values = (*[x[i] for i in raw], h)
                else:
                    args, out_table = raw, f
                    args_values = tuple(x[i] for i in raw)
                graph.outputs[j] = intern(args, out_table)
                graph.contexts.append((j, pins, table, raw))
                pending.remove(j)
                if hidden and 2 <= len(args) <= 3 and args not in seen:
                    queue.append((args, args_values))
                    seen.add(args)
        if factor and pins and pending:
            for j,raw,table,h,out_table in splits(pins,values):
                args = (*raw, intern(pins,table))
                graph.outputs[j] = intern(args,out_table)
                graph.contexts.append((j,pins,table,raw))
                pending.remove(j)
                if args not in seen:
                    queue.append((args, (*[x[i] for i in raw], h)))
                    seen.add(args)
    return graph


def portfolio(X, Y):
    """Same policy across tasks. Exact local fits first, specialist fallbacks second."""
    from . import signed_count, anchored, sparse_count
    graph = fit(X, Y)
    if graph.solved == Y.shape[1]:
        return "local", graph
    forest = sparse_count.fit(X, Y, forest=True)
    if forest.solved == Y.shape[1]:
        return "forest", forest
    signed = signed_count.fit(X, Y, errors=6, search_switch=True)
    if signed is not None:
        return "signed6", signed
    backward = anchored.fit(X, Y, search_switch=True)
    if backward is not None:
        return "backward", backward
    return ("forest", forest) if forest.solved > graph.solved else ("local", graph)


def discover(X, Y, *, factor_limit=48, ranker=None, reuse=False):
    """Learn local cells, then seek shared decisions for the residual outputs.

    No operation hints. Restrict the quadratic pair factorization to small
    problems. Score control pins only on the still unexplained columns.
    """
    from . import routing
    graph = fit(X, Y, factor=X.shape[1] <= factor_limit)
    rest = [j for j, v in enumerate(graph.outputs) if v is None]
    if not rest:
        return graph
    ranking = None if ranker is None else ranker(X, Y[:,rest])
    bank = routing.fit(X, Y[:,rest], ranking=ranking, reuse=reuse)
    if bank is None:
        return graph
    offset = len(graph.gates)

    def remap(i):
        return i if i < graph.n else i+offset

    for gate in bank.gates:
        graph.gates.append(Lut(tuple(map(remap,gate.pins)),gate.table))
    for j,i in zip(rest,bank.outputs,strict=True):
        graph.outputs[j] = remap(i)
    graph.controls = bank.controls
    return graph
