"""Learn a shared set of controlling inputs and a bank of Boolean mux trees."""
import numpy as np
from .local_rules import Graph, Lut


def scores(X, Y):
    """Total squared pairwise Walsh coefficients incident on each input pin."""
    a = 1 - 2*X[:2048].astype(np.float32)
    b = 1 - 2*Y[:2048].astype(np.float32)
    # Gram identity for squared third moments. Avoid a rows x rows matrix.
    result = []
    for i in range(a.shape[1]):
        pairs = (a * a[:,i,None]).T @ b / len(a)
        pairs[i] = 0
        result.append(float(np.sum(pairs**2)))
    return np.array(result)


def _infer_by_reuse(leaves):
    """Resolve a tie only if repeated sibling pairs agree on one candidate.

    A structural prior, not an implication of the data. No chained guesses.
    """
    ambiguous = [(g,j) for g,row in enumerate(leaves)
                 for j,opts in enumerate(row) if len(opts)>1]
    axes = (len(leaves)-1).bit_length()
    if ambiguous:
        counts = {}
        for g,row in enumerate(leaves):
            for a in range(axes):
                if g >> a & 1:
                    continue
                for low,high in zip(row,leaves[g^(1<<a)]):
                    if len(low)==len(high)==1:
                        key = (a,low[0],high[0])
                        counts[key] = counts.get(key,0)+1
        fixes = []
        for g,j in ambiguous:
            votes = set()
            for a in range(axes):
                sibling = leaves[g^(1<<a)][j]
                if len(sibling)!=1:
                    continue
                for v in leaves[g][j]:
                    key = (a,sibling[0],v) if g>>a & 1 else (a,v,sibling[0])
                    if counts.get(key,0)>=2:
                        votes.add(v)
            if len(votes)!=1:
                return None
            fixes.append((g,j,votes.pop()))
        for g,j,v in fixes:
            leaves[g][j] = [v]
    return [[opts[0] for opts in row] for row in leaves]


def fit(X, Y, *, max_controls=10, ranking=None, reuse=False):
    """Infer control count and pins. Each output cofactor is a literal or constant.

    Require two or more rows per branch. By default reject ambiguous leaf
    fits. Optional reuse resolves some ties using other outputs.
    """
    X, Y = np.asarray(X), np.asarray(Y)
    if (X.ndim!=2 or Y.ndim!=2 or not X.size or not Y.size or len(X)!=len(Y)
            or not np.isin(X,[0,1]).all() or not np.isin(Y,[0,1]).all()):
        raise ValueError("nonempty binary matrices required")
    X, Y = X.astype(np.uint8), Y.astype(np.uint8)
    n = X.shape[1]
    rank = np.argsort(-scores(X,Y)) if ranking is None else np.asarray(ranking)
    group = np.zeros(len(X),dtype=int)
    for k in range(min(max_controls,n)+1):
        if k:
            group |= X[:,rank[k-1]].astype(int) << (k-1)
        if np.bincount(group,minlength=1<<k).min() < 2:
            break
        leaves = []
        for g in range(1<<k):
            rows = group == g
            mapping = {}
            for col, i in zip(X[rows][:,rank[k:]].T,rank[k:]):
                for val, code in [(col,int(i)),(1-col,~int(i))]:
                    key = val.tobytes()
                    mapping.setdefault(key,[]).append(code)
            for bit in (0,1):
                key = bytes([bit])*int(rows.sum())
                mapping.setdefault(key,[]).append(n if not bit else ~n)
            row = [mapping.get(v.tobytes()) for v in Y[rows].T]
            if None in row or (not reuse and any(len(opts)>1 for opts in row)):
                break
            leaves.append(row)
        else:
            leaves = _infer_by_reuse(leaves)
            if leaves is None:
                continue
            graph = Graph(n,[],[],[])
            index = {}

            def gate(pins,t):
                node = Lut(pins,t)
                if node not in index:
                    index[node] = n+len(graph.gates)
                    graph.gates.append(node)
                return index[node]

            def literal(code):
                if code in (n,~n):
                    return gate((),int(code<0))
                return code if code>=0 else gate((~code,),1)

            # LUT index order: low child, high child, selector.
            for path in zip(*leaves):
                level = [literal(i) for i in path]
                for pin in rank[:k]:
                    level = [a if a==b else gate((a,b,int(pin)),0xCA)
                             for a,b in zip(level[::2],level[1::2])]
                graph.outputs.append(level[0])
            graph.controls = tuple(map(int,rank[:k]))
            return graph
    return None
