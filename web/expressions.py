"""Unsigned expression oracles and equivalence checks for word experiments."""
import ast
import operator
import random
import re
from time import perf_counter

import z3

from neural_circuits.hybrid.words import display, evaluate, fit_words


OPS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%",
    ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^", ast.LShift: "<<",
    ast.RShift: ">>", ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.GtE: ">=",
    ast.Eq: "==", ast.NotEq: "!=",
}


def parse(expr):
    if not re.fullmatch(r"[a-z0-9 +*/%&|^~!<>=?:(),-]{1,160}", expr):
        raise ValueError("Use single lowercase letters and integer operations.")
    if "?" in expr:
        cond, yes, no = re.split("[?:]", expr)
        expr = f"mux({cond},{yes},{no})"
    names = set()

    def convert(node):
        if isinstance(node, ast.Name) and len(node.id) == 1:
            names.add(node.id)
            return node.id
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return "~", convert(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)], convert(node.left), convert(node.right)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in OPS:
            return OPS[type(node.ops[0])], convert(node.left), convert(node.comparators[0])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            arity = {"popcount": 1, "min": 2, "max": 2, "mux": 3, "maj": 3}
            if not node.keywords and arity.get(node.func.id) == len(node.args):
                return (node.func.id, *map(convert, node.args))
        raise ValueError("Unsupported expression")

    try:
        target = convert(ast.parse(expr.strip(), mode="eval").body)
    except SyntaxError as exc:
        raise ValueError("Invalid expression") from exc
    if not 1 <= len(names) <= 8:
        raise ValueError("Use one to eight input words.")
    return sorted(names), target


def symbolic(tree, words, bits):
    if isinstance(tree, str):
        return words[tree]
    if isinstance(tree, int):
        return z3.BitVecVal(tree, bits)
    op = tree[0]
    x, *rest = [symbolic(t, words, bits) for t in tree[1:]]

    def flag(condition):
        return z3.If(condition, z3.BitVecVal(1, bits), z3.BitVecVal(0, bits))

    if op == "popcount":
        return sum(z3.ZeroExt(bits - 1, z3.Extract(i, i, x)) for i in range(bits))
    if op == "~":
        return ~x
    if op == "!":
        return flag(x == 0)
    y = rest[0]
    if op == "mux":
        return z3.If(x != 0, y, rest[1])
    if op == "maj":
        return flag(z3.AtLeast(x != 0, y != 0, rest[1] != 0, 2))
    if op in ("/", "%"):
        fn = z3.UDiv if op == "/" else z3.URem
        return z3.If(y == 0, 0, fn(x, y))
    if op in ("min", "max"):
        return z3.If((z3.ULT if op == "min" else z3.UGT)(x, y), x, y)
    comparisons = {"<": z3.ULT, ">": z3.UGT, "<=": z3.ULE, ">=": z3.UGE,
                   "==": operator.eq, "!=": operator.ne}
    if op in comparisons:
        return flag(comparisons[op](x, y))
    return {"+": operator.add, "-": operator.sub, "*": operator.mul,
            "&": operator.and_, "|": operator.or_, "^": operator.xor,
            "<<": operator.lshift, ">>": z3.LShR}[op](x, y)


def learn(expr, width, rows, seed):
    names, target = parse(expr)
    bits = 2 * width
    rng = random.Random(seed)
    samples = [{k: rng.getrandbits(width) for k in names} for _ in range(rows)]
    edges = [0, 1, 2, (1 << width) - 1, 1 << (width - 1)]
    samples.extend(dict.fromkeys(names, v) for v in edges if v < 1 << width)
    for name in names:
        samples.extend({k: v if k == name else 0 for k in names}
                       for v in edges[1:] if v < 1 << width)
    labels = [evaluate(target, x, bits) for x in samples]
    start = perf_counter()
    tree, count = fit_words(names, samples, labels, bits)
    data = dict(width=width, rows=rows, seed=seed, variables=names, expression=expr,
                probes=len(samples) - rows, bits=bits, candidates=count,
                status="incomplete", fit_ms=round(1000 * (perf_counter() - start), 2))
    if tree is not None:
        words = {k: z3.ZeroExt(width, z3.BitVec(k, width)) for k in names}
        solver = z3.Solver()
        solver.set(timeout=3000)
        solver.add(symbolic(target, words, bits) != symbolic(tree, words, bits))
        result = solver.check()
        data.update(status=str(result), learned=display(tree), tree=tree)
        if result == z3.sat:
            data["counterexample"] = {
                k: solver.model().eval(v, model_completion=True).as_long()
                for k, v in words.items()
            }
    data["examples"] = [{"inputs": x, "output": y} for x, y in zip(samples[:4], labels)]
    return data
