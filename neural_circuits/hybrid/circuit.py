"""
Threshold-modular circuits: the exact object the hybrid learner outputs.

A circuit has two kinds of unit, both reading the raw Boolean inputs:

    ThrUnit   t(x) = 1[ sum_i w_i x_i >= theta ]          (perceptron)
    ModUnit   m(x) = 1[ sum_i a_i x_i + b == 0 (mod p) ]  (modular perceptron)

and a small Boolean formula (AND / OR / XOR / NOT) that combines the unit
outputs.  All coefficients are integers, so the circuit is an exact
discrete object: it can be evaluated, printed, and handed to Z3.

``check_equivalence`` builds a miter between two circuits and asks Z3 for
an input on which they differ.  ``unsat`` is a proof of equivalence over
all ``2^n`` inputs -- it does not enumerate them, so it works at n = 1000.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "ThrUnit",
    "ModUnit",
    "Unit",
    "Var",
    "Not",
    "And",
    "Or",
    "Xor",
    "Const",
    "Node",
    "HybridCircuit",
    "EquivalenceResult",
    "check_equivalence",
]


# --------------------------------------------------------------------------- #
# units
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ThrUnit:
    """``1[ sum_i w_i x_i >= theta ]`` with integer weights."""

    weights: Tuple[Tuple[int, int], ...]  # (input index, weight), weight != 0
    theta: int

    def __post_init__(self):
        clean = tuple(sorted((int(i), int(w)) for i, w in self.weights if int(w) != 0))
        object.__setattr__(self, "weights", clean)
        object.__setattr__(self, "theta", int(self.theta))

    @property
    def support(self) -> Tuple[int, ...]:
        return tuple(i for i, _ in self.weights)

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        if not self.weights:
            return np.full(X.shape[0], 1 if 0 >= self.theta else 0, dtype=np.uint8)
        idx = np.fromiter((i for i, _ in self.weights), dtype=np.int64)
        w = np.fromiter((w for _, w in self.weights), dtype=np.int64)
        return (X[:, idx].astype(np.int64) @ w >= self.theta).astype(np.uint8)

    def describe(self, names: Sequence[str]) -> str:
        if not self.weights:
            return "1" if 0 >= self.theta else "0"
        s = ""
        for j, (i, w) in enumerate(self.weights):
            mag = "" if abs(w) == 1 else f"{abs(w)}*"
            if j == 0:
                s = ("-" if w < 0 else "") + mag + names[i]
            else:
                s += (" - " if w < 0 else " + ") + mag + names[i]
        return f"[{s} >= {self.theta}]"


@dataclass(frozen=True)
class ModUnit:
    """``1[ sum_i a_i x_i + b == 0 (mod p) ]`` with ``a_i, b`` in Z_p."""

    p: int
    coeffs: Tuple[Tuple[int, int], ...]  # (input index, a_i), a_i in 1..p-1
    b: int

    def __post_init__(self):
        p = int(self.p)
        clean = tuple(
            sorted((int(i), int(a) % p) for i, a in self.coeffs if int(a) % p != 0)
        )
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "coeffs", clean)
        object.__setattr__(self, "b", int(self.b) % p)

    @property
    def support(self) -> Tuple[int, ...]:
        return tuple(i for i, _ in self.coeffs)

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        if not self.coeffs:
            return np.full(X.shape[0], 1 if self.b == 0 else 0, dtype=np.uint8)
        idx = np.fromiter((i for i, _ in self.coeffs), dtype=np.int64)
        a = np.fromiter((a for _, a in self.coeffs), dtype=np.int64)
        z = (X[:, idx].astype(np.int64) @ a + self.b) % self.p
        return (z == 0).astype(np.uint8)

    def canonical(self) -> "ModUnit":
        """Scale so the first coefficient is 1 (a unit and its non-zero
        multiples define the same predicate over a field)."""
        if not self.coeffs:
            return self
        inv = pow(self.coeffs[0][1], -1, self.p)
        return ModUnit(
            self.p, tuple((i, (a * inv) % self.p) for i, a in self.coeffs), (self.b * inv) % self.p
        )

    def describe(self, names: Sequence[str]) -> str:
        if not self.coeffs:
            return "1" if self.b == 0 else "0"
        terms = [names[i] if a == 1 else f"{a}*{names[i]}" for i, a in self.coeffs]
        s = " + ".join(terms)
        if self.b:
            s += f" + {self.b}"
        return f"[{s} = 0 (mod {self.p})]"


@dataclass(frozen=True)
class PolyModUnit:
    """``1[ sum_S c_S prod_{i in S} x_i + b == 0 (mod p) ]``: a polynomial
    congruence over Boolean inputs (multilinear, since x^2 = x on {0,1}).

    Degree 1 is exactly a :class:`ModUnit`.  Degree d lets one unit express,
    e.g., ``a.x != 0 (mod p)`` (Fermat: z^(p-1) = 1 for z != 0) or a set of
    allowed residues ``prod_r (a.x - r) == 0``.
    """

    p: int
    terms: Tuple[Tuple[Tuple[int, ...], int], ...]  # (monomial, coefficient)
    b: int

    def __post_init__(self):
        p = int(self.p)
        acc: Dict[Tuple[int, ...], int] = {}
        for mono, c in self.terms:
            key = tuple(sorted(set(int(i) for i in mono)))
            acc[key] = (acc.get(key, 0) + int(c)) % p
        b = int(self.b) % p
        if () in acc:  # a constant monomial folds into b
            b = (b + acc.pop(())) % p
        clean = tuple(sorted(((m, c) for m, c in acc.items() if c), key=lambda t: (len(t[0]), t[0])))
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "terms", clean)
        object.__setattr__(self, "b", b)

    @property
    def degree(self) -> int:
        return max((len(m) for m, _ in self.terms), default=0)

    @property
    def support(self) -> Tuple[int, ...]:
        return tuple(sorted({i for m, _ in self.terms for i in m}))

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        z = np.full(X.shape[0], self.b, dtype=np.int64)
        for mono, c in self.terms:
            z += c * np.all(X[:, list(mono)] == 1, axis=1).astype(np.int64)
        return (z % self.p == 0).astype(np.uint8)

    def describe(self, names: Sequence[str]) -> str:
        if not self.terms:
            return "1" if self.b == 0 else "0"
        parts = []
        for mono, c in self.terms:
            m = "*".join(names[i] for i in mono)
            parts.append(m if c == 1 else f"{c}*{m}")
        s = " + ".join(parts) + (f" + {self.b}" if self.b else "")
        return f"[{s} = 0 (mod {self.p})]"


Unit = Union[ThrUnit, ModUnit, PolyModUnit]


# --------------------------------------------------------------------------- #
# combining formula
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Var:
    unit: int


@dataclass(frozen=True)
class Const:
    value: int


@dataclass(frozen=True)
class Not:
    child: "Node"


@dataclass(frozen=True)
class And:
    children: Tuple["Node", ...]


@dataclass(frozen=True)
class Or:
    children: Tuple["Node", ...]


@dataclass(frozen=True)
class Xor:
    children: Tuple["Node", ...]


Node = Union[Var, Const, Not, And, Or, Xor]


def _eval_node(node: Node, U: np.ndarray) -> np.ndarray:
    if isinstance(node, Var):
        return U[:, node.unit]
    if isinstance(node, Const):
        return np.full(U.shape[0], int(node.value) & 1, dtype=np.uint8)
    if isinstance(node, Not):
        return 1 - _eval_node(node.child, U)
    vals = [_eval_node(c, U) for c in node.children]
    if isinstance(node, And):
        out = np.ones(U.shape[0], dtype=np.uint8)
        for v in vals:
            out &= v
        return out
    if isinstance(node, Or):
        out = np.zeros(U.shape[0], dtype=np.uint8)
        for v in vals:
            out |= v
        return out
    if isinstance(node, Xor):
        out = np.zeros(U.shape[0], dtype=np.uint8)
        for v in vals:
            out ^= v
        return out
    raise TypeError(node)


def _describe_node(node: Node, units: Sequence[Unit], names: Sequence[str]) -> str:
    if isinstance(node, Var):
        return units[node.unit].describe(names)
    if isinstance(node, Const):
        return str(int(node.value))
    if isinstance(node, Not):
        return "NOT " + _describe_node(node.child, units, names)
    sym = {And: " AND ", Or: " OR ", Xor: " XOR "}[type(node)]
    parts = [_describe_node(c, units, names) for c in node.children]
    return "(" + sym.join(parts) + ")" if len(parts) > 1 else parts[0]


# --------------------------------------------------------------------------- #
# the circuit
# --------------------------------------------------------------------------- #
@dataclass
class HybridCircuit:
    n_inputs: int
    units: Tuple[Unit, ...]
    formula: Node
    names: Optional[Tuple[str, ...]] = None

    def __post_init__(self):
        self.units = tuple(self.units)
        if self.names is None:
            self.names = tuple(f"x{i}" for i in range(self.n_inputs))

    # ---- evaluation ------------------------------------------------------ #
    def unit_outputs(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.uint8)
        if not self.units:
            return np.zeros((X.shape[0], 0), dtype=np.uint8)
        return np.stack([u.evaluate(X) for u in self.units], axis=1)

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.uint8)
        return _eval_node(self.formula, self.unit_outputs(X)).astype(np.uint8)

    __call__ = evaluate

    # ---- inspection ------------------------------------------------------ #
    def describe(self) -> str:
        return _describe_node(self.formula, self.units, self.names)

    def size(self) -> Dict[str, int]:
        return {
            "threshold_units": sum(isinstance(u, ThrUnit) for u in self.units),
            "modular_units": sum(isinstance(u, (ModUnit, PolyModUnit)) for u in self.units),
            "max_degree": max([u.degree for u in self.units if isinstance(u, PolyModUnit)] + [1]),
            "wires": sum(len(u.support) for u in self.units),
            "relevant_inputs": len({i for u in self.units for i in u.support}),
        }

    def to_dict(self) -> dict:
        def unit_dict(u: Unit) -> dict:
            if isinstance(u, ThrUnit):
                return {"type": "thr", "weights": list(map(list, u.weights)), "theta": u.theta}
            if isinstance(u, PolyModUnit):
                return {"type": "polymod", "p": u.p, "terms": [[list(m), c] for m, c in u.terms], "b": u.b}
            return {"type": "mod", "p": u.p, "coeffs": list(map(list, u.coeffs)), "b": u.b}

        def node_dict(n: Node) -> dict:
            if isinstance(n, Var):
                return {"var": n.unit}
            if isinstance(n, Const):
                return {"const": n.value}
            if isinstance(n, Not):
                return {"not": node_dict(n.child)}
            key = {And: "and", Or: "or", Xor: "xor"}[type(n)]
            return {key: [node_dict(c) for c in n.children]}

        return {
            "n_inputs": self.n_inputs,
            "units": [unit_dict(u) for u in self.units],
            "formula": node_dict(self.formula),
            "describe": self.describe(),
            "size": self.size(),
        }

    # ---- hardware export ------------------------------------------------- #
    def to_verilog(self, module: str = "learned_rule") -> str:
        """Synthesisable combinational Verilog for the circuit.

        Modular units become an XOR reduction (p = 2) or a small adder plus
        a modulo comparison; threshold units become a signed adder and a
        comparator.  The cost of each unit is therefore explicit in the
        netlist rather than hidden inside an abstract "neuron".
        """
        n = self.n_inputs
        out = [f"// generated by neural_circuits.hybrid: {self.describe()}",
               f"module {module} (input wire [{n - 1}:0] x, output wire y);"]
        for k, u in enumerate(self.units):
            if isinstance(u, PolyModUnit):
                cmax = sum(c for _, c in u.terms) + u.b + 2
                width = max(4, int(np.ceil(np.log2(cmax))) + 1)
                terms = " + ".join(
                    f"({c} * ({' & '.join(f'x[{i}]' for i in m)}))" for m, c in u.terms
                ) or "0"
                out.append(f"  wire [{width - 1}:0] s{k} = {terms} + {u.b};")
                out.append(f"  wire u{k} = (s{k} % {u.p}) == 0;")
            elif isinstance(u, ModUnit) and u.p == 2 and u.coeffs:
                bits = " ^ ".join(f"x[{i}]" for i, _ in u.coeffs)
                out.append(f"  wire u{k} = (({bits}) ^ 1'b{u.b}) == 1'b0;")
            elif isinstance(u, ModUnit):
                width = max(4, int(np.ceil(np.log2(sum(a for _, a in u.coeffs) + u.b + 2))) + 1)
                terms = " + ".join(f"({a} * x[{i}])" for i, a in u.coeffs) or "0"
                out.append(f"  wire [{width - 1}:0] s{k} = {terms} + {u.b};")
                out.append(f"  wire u{k} = (s{k} % {u.p}) == 0;")
            else:
                mag = sum(abs(w) for _, w in u.weights) + abs(u.theta) + 1
                width = int(np.ceil(np.log2(mag + 1))) + 2
                terms = " + ".join(f"({w} * $signed({{1'b0, x[{i}]}}))" for i, w in u.weights) or "0"
                out.append(f"  wire signed [{width - 1}:0] s{k} = {terms};")
                out.append(f"  wire u{k} = s{k} >= {u.theta};")

        def node_v(nd: Node) -> str:
            if isinstance(nd, Var):
                return f"u{nd.unit}"
            if isinstance(nd, Const):
                return f"1'b{int(nd.value) & 1}"
            if isinstance(nd, Not):
                return f"~({node_v(nd.child)})"
            op = {And: " & ", Or: " | ", Xor: " ^ "}[type(nd)]
            return "(" + op.join(node_v(c) for c in nd.children) + ")"

        out.append(f"  assign y = {node_v(self.formula)};")
        out.append("endmodule")
        return "\n".join(out) + "\n"

    # ---- Z3 -------------------------------------------------------------- #
    def to_z3(self, xs):
        import z3

        def unit_expr(u: Unit):
            if isinstance(u, PolyModUnit):
                if not u.terms:
                    return z3.BoolVal(u.b == 0)
                s = z3.Sum([z3.If(z3.And([xs[i] for i in m]), c, 0) for m, c in u.terms]) + u.b
                return s % u.p == 0
            if isinstance(u, ThrUnit):
                if not u.weights:
                    return z3.BoolVal(0 >= u.theta)
                s = z3.Sum([z3.If(xs[i], w, 0) for i, w in u.weights])
                return s >= u.theta
            if not u.coeffs:
                return z3.BoolVal(u.b == 0)
            if u.p == 2:
                acc = xs[u.coeffs[0][0]]
                for i, _ in u.coeffs[1:]:
                    acc = z3.Xor(acc, xs[i])
                # sum + b == 0 (mod 2)  <=>  parity(x_S) == b
                return acc if u.b == 1 else z3.Not(acc)
            s = z3.Sum([z3.If(xs[i], a, 0) for i, a in u.coeffs]) + u.b
            return s % u.p == 0

        exprs = [unit_expr(u) for u in self.units]

        def node_expr(n: Node):
            if isinstance(n, Var):
                return exprs[n.unit]
            if isinstance(n, Const):
                return z3.BoolVal(bool(n.value))
            if isinstance(n, Not):
                return z3.Not(node_expr(n.child))
            parts = [node_expr(c) for c in n.children]
            if isinstance(n, And):
                return z3.And(parts) if parts else z3.BoolVal(True)
            if isinstance(n, Or):
                return z3.Or(parts) if parts else z3.BoolVal(False)
            acc = z3.BoolVal(False)
            for q in parts:
                acc = z3.Xor(acc, q)
            return acc

        return node_expr(self.formula)


@dataclass
class EquivalenceResult:
    status: str  # "equivalent" | "counterexample" | "unknown"
    counterexample: Optional[np.ndarray] = None
    seconds: float = 0.0
    method: str = "z3-miter"

    @property
    def proven(self) -> bool:
        return self.status == "equivalent"


def check_equivalence(
    a: HybridCircuit, b: HybridCircuit, *, timeout_ms: int = 60_000
) -> EquivalenceResult:
    """Prove ``a == b`` on all ``2^n`` inputs, or return an input where they differ."""
    import time

    import z3

    if a.n_inputs != b.n_inputs:
        raise ValueError("circuits have different input counts")
    t0 = time.time()
    xs = [z3.Bool(f"x{i}") for i in range(a.n_inputs)]
    s = z3.Solver()
    s.set("timeout", int(timeout_ms))
    s.add(a.to_z3(xs) != b.to_z3(xs))
    r = s.check()
    dt = time.time() - t0
    if r == z3.unsat:
        return EquivalenceResult("equivalent", None, dt)
    if r == z3.sat:
        model = s.model()
        cex = np.array(
            [1 if z3.is_true(model.eval(x, model_completion=True)) else 0 for x in xs],
            dtype=np.uint8,
        )
        return EquivalenceResult("counterexample", cex, dt)
    return EquivalenceResult("unknown", None, dt)
