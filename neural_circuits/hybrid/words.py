"""Bounded enumeration from unsigned word examples. No target syntax as input."""
import operator
from itertools import combinations, permutations

BINARY = {"+":operator.add, "-":operator.sub, "*":operator.mul, "&":operator.and_,
          "|":operator.or_, "^":operator.xor, "<":operator.lt, ">":operator.gt,
          "<=":operator.le, ">=":operator.ge, "==":operator.eq, "!=":operator.ne,
          "min":min, "max":max, "/":lambda x,y:x//y if y else 0,
          "%":lambda x,y:x%y if y else 0}


def apply(op, args, bits):
    mask = (1 << bits)-1
    x = args[0]
    if op == "~": return mask ^ x
    if op == "!": return int(not x)
    if op == "popcount": return x.bit_count()
    if op == "maj": return int(sum(bool(v) for v in args) >= 2)
    if op == "mux": return args[1] if x else args[2]
    if op in ("<<", ">>"):
        y = args[1]
        return 0 if y >= bits else ((x << y) & mask if op == "<<" else x >> y)
    return int(BINARY[op](*args)) & mask


def evaluate(tree, values, bits):
    if isinstance(tree, str): return values[tree]
    if isinstance(tree, int): return tree & ((1 << bits)-1)
    return apply(tree[0], [evaluate(t, values, bits) for t in tree[1:]], bits)


def display(t):
    if not isinstance(t, tuple): return str(t)
    op, *xs = t
    args = list(map(display,xs))
    if op.isalpha(): return op + "(" + ", ".join(args) + ")"
    if len(xs) == 1: return op + args[0]
    return "(" + (" " + op + " ").join(args) + ")"


def candidates(names):
    atoms = [*names, 0, 1, 2, 3, 4, 8]
    yield from atoms
    first = []
    for a in names:
        for op in ("~","!","popcount"):
            first.append((op,a))
        for b in atoms:
            for op in (*BINARY, "<<", ">>"):
                first.append((op,a,b))
    yield from first
    for trio in permutations(names,3):
        yield ("mux", *trio)
        yield ("maj", *trio)
    for a,b in combinations(names,2):
        for op in ("<",">","==","!="):
            for x,y in permutations(names,2):
                yield ("mux",(op,a,b),x,y)
    for sub in first:
        for b in atoms:
            for op in ("+","-","^","&","|","*","==","<",">=",">","<=","!=","<<",">>"):
                yield (op,sub,b)
                if op in ("-","<<",">>"): yield (op,b,sub)


def joins(names, rows, labels, bits):
    """Join two independently fitted subexpressions by sample signatures."""
    subset = rows[:12]
    goal = tuple(labels[:12])
    pool = {}
    for tree in candidates(names):
        if isinstance(tree,tuple) and (len(tree)>3 or isinstance(tree[1],tuple)):
            break
        sig = tuple(evaluate(tree,x,bits) for x in subset)
        pool.setdefault(sig,tree)
    mask = (1 << bits)-1
    for sig,left in pool.items():
        for op in ("^","+","-"):
            need = tuple((y^v if op=="^" else y-v if op=="+" else v-y)&mask
                         for y,v in zip(goal,sig))
            if need in pool:
                yield (op,left,pool[need])
    for op in ("&","|"):
        combine = BINARY[op]
        viable = [s for s in pool if all(combine(y,v)==y for y,v in zip(goal,s))]
        for a,b in combinations(viable,2):
            if all(combine(u,v)==y for u,v,y in zip(a,b,goal)):
                yield (op,pool[a],pool[b])


def fit_words(names, rows, labels, bits, limit=40000):
    """Return the first fully consistent expression within the search budget."""
    if len(rows) != len(labels) or not rows:
        raise ValueError("Need aligned, nonempty examples")
    def search():
        joined = False
        for item in candidates(names):
            if not joined and isinstance(item,tuple) and isinstance(item[1],tuple):
                yield from joins(names,rows,labels,bits)
                joined = True
            yield item
    for count, tree in enumerate(search(),1):
        if count > limit: return None, limit
        if all(evaluate(tree,x,bits)==y for x,y in zip(rows,labels)):
            return tree,count
    return None,count
