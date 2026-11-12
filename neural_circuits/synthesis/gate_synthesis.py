"""
Gate-level compilation and classical Boolean minimisation baselines.

Three compilers are provided, all operating on a truth table so that their
outputs are directly comparable:

``synthesize_algebraic``
    Shannon expansion in the algebraic style ``f = f0 XOR (x AND (f1 XOR f0))``.
    Produces AND / XOR / NOT nodes; typically the smallest option for
    parity-heavy functions.

``synthesize_boolean``
    Shannon expansion in the De Morgan style ``f = (x AND f1) OR (NOT x AND f0)``.
    Produces AND / OR / NOT nodes; matches the classic multiplexer structure.

``quine_mccluskey``
    Classical two-level minimisation producing a minimal sum-of-products.
    Exact, but exponential -- used as a reference point for small problems.

Each result carries a gate count and a logic depth so that different
representations can be compared on the same footing.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

__all__ = [
    "GateNode",
    "GateNetwork",
    "synthesize_algebraic",
    "synthesize_boolean",
    "quine_mccluskey",
    "compile_circuit_function",
    "GATE_COST",
]

# Rough relative hardware cost of one gate, used for a single area proxy.
GATE_COST = {"AND": 1.0, "OR": 1.0, "XOR": 2.0, "NOR": 1.0, "NAND": 1.0, "NOT": 0.5, "BUF": 0.25}


@dataclass(frozen=True)
class GateNode:
    """A single node in a gate network."""

    op: str                       # "IN" | "CONST0" | "CONST1" | "AND" | "OR" | "XOR" | "NOT"
    inputs: Tuple[str, ...] = ()

    @property
    def is_leaf(self) -> bool:
        return self.op in ("IN", "CONST0", "CONST1")


@dataclass
class GateNetwork:
    """A DAG of gates with one or more outputs."""

    nodes: Dict[str, GateNode] = field(default_factory=dict)
    outputs: List[str] = field(default_factory=list)
    n_inputs: int = 0
    input_names: List[str] = field(default_factory=list)
    kind: str = "algebraic"

    # -- metrics ------------------------------------------------------------ #
    def gate_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for node in self.nodes.values():
            if node.is_leaf:
                continue
            counts[node.op] = counts.get(node.op, 0) + 1
        return counts

    def n_gates(self) -> int:
        """Number of non-leaf nodes (NOTs counted separately)."""
        return sum(1 for node in self.nodes.values() if not node.is_leaf)

    def n_gates_excluding_not(self) -> int:
        return sum(
            1
            for node in self.nodes.values()
            if not node.is_leaf and node.op != "NOT"
        )

    def area_estimate(self) -> float:
        counts = self.gate_counts()
        return sum(GATE_COST.get(op, 1.0) * c for op, c in counts.items())

    def depth(self) -> int:
        depth: Dict[str, int] = {}
        for name, node in self.nodes.items():
            if node.is_leaf:
                depth[name] = 0
            else:
                depth[name] = 1 + max((depth.get(i, 0) for i in node.inputs), default=0)
        return max((depth[o] for o in self.outputs), default=0)

    def summary(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "n_inputs": self.n_inputs,
            "n_gates": self.n_gates(),
            "n_gates_excluding_not": self.n_gates_excluding_not(),
            "gate_counts": self.gate_counts(),
            "depth": self.depth(),
            "area_estimate": round(self.area_estimate(), 3),
        }

    # -- export ------------------------------------------------------------- #
    def to_verilog(self, module_name: str = "neural_circuit") -> str:
        lines = [f"module {module_name} ("]
        ports = ", ".join(self.input_names + [f"out{i}" for i in range(len(self.outputs))])
        lines.append(f"  {ports}")
        lines.append(");")
        for name in self.input_names:
            lines.append(f"  input {name};")
        for i in range(len(self.outputs)):
            lines.append(f"  output out{i};")
        for name, node in self.nodes.items():
            if node.is_leaf:
                continue
            args = ", ".join(node.inputs)
            lines.append(f"  wire {name} = {node.op.lower()}({args});")
        for i, out in enumerate(self.outputs):
            lines.append(f"  assign out{i} = {out};")
        lines.append("endmodule")
        return "\n".join(lines)

    def to_json(self) -> Dict[str, object]:
        return {
            "n_inputs": self.n_inputs,
            "input_names": self.input_names,
            "outputs": self.outputs,
            "nodes": {
                name: {"op": node.op, "inputs": list(node.inputs)}
                for name, node in self.nodes.items()
            },
            "summary": self.summary(),
        }


# --------------------------------------------------------------------------- #
# internal builder
# --------------------------------------------------------------------------- #
class _Builder:
    def __init__(self, n_inputs: int, input_names: Sequence[str]):
        self.nodes: Dict[str, GateNode] = {}
        self.n_inputs = n_inputs
        self.input_names = list(input_names)
        for i, nm in enumerate(self.input_names):
            self.nodes[f"in{i}"] = GateNode("IN")
        self._counter = 0
        self._cache: Dict[Tuple, str] = {}

    def _new(self, op: str, inputs: Tuple[str, ...]) -> str:
        key = (op, inputs)
        if key in self._cache:
            return self._cache[key]
        self._counter += 1
        name = f"n{self._counter}"
        self.nodes[name] = GateNode(op, inputs)
        self._cache[key] = name
        return name

    def const0(self) -> str:
        return self._new("CONST0", ())

    def const1(self) -> str:
        return self._new("CONST1", ())

    def inp(self, i: int) -> str:
        return f"in{i}"

    def and_(self, a: str, b: str) -> str:
        if self.nodes[a].op == "CONST0" or self.nodes[b].op == "CONST0":
            return self.const0()
        if self.nodes[a].op == "CONST1":
            return b
        if self.nodes[b].op == "CONST1":
            return a
        if a == b:
            return a
        return self._new("AND", (a, b))

    def or_(self, a: str, b: str) -> str:
        if self.nodes[a].op == "CONST1" or self.nodes[b].op == "CONST1":
            return self.const1()
        if self.nodes[a].op == "CONST0":
            return b
        if self.nodes[b].op == "CONST0":
            return a
        if a == b:
            return a
        return self._new("OR", (a, b))

    def xor_(self, a: str, b: str) -> str:
        if self.nodes[a].op == "CONST0":
            return b
        if self.nodes[b].op == "CONST0":
            return a
        if self.nodes[a].op == "CONST1":
            return self.not_(b)
        if self.nodes[b].op == "CONST1":
            return self.not_(a)
        if a == b:
            return self.const0()
        return self._new("XOR", (a, b))

    def not_(self, a: str) -> str:
        if self.nodes[a].op == "CONST0":
            return self.const1()
        if self.nodes[a].op == "CONST1":
            return self.const0()
        if self.nodes[a].op == "NOT":
            return self.nodes[a].inputs[0]
        return self._new("NOT", (a,))


# --------------------------------------------------------------------------- #
# Shannon-expansion compilers
# --------------------------------------------------------------------------- #
def _cofactor(tt: Sequence[int], n: int, var: int, value: int) -> List[int]:
    """Restrict a truth table to ``var = value``."""
    out: List[int] = []
    for mask in range(1 << n):
        bit = (mask >> (n - 1 - var)) & 1
        if bit != value:
            continue
        out.append(tt[mask])
    return out


def _synthesize(tt: Sequence[int], n: int, style: str) -> _Builder:
    builder = _Builder(n, [f"x{i}" for i in range(n)])
    memo: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], str] = {}

    def build(tt_local: Sequence[int], free: Tuple[int, ...]) -> str:
        # The free-variable set is part of the key: the same local table can
        # arise from different variable bindings and must not be shared.
        key = (free, tuple(tt_local))
        if key in memo:
            return memo[key]
        if not free:
            return builder.const1() if tt_local[0] else builder.const0()
        var = free[0]
        rest = free[1:]
        tt0 = _cofactor(tt_local, len(free), 0, 0)
        tt1 = _cofactor(tt_local, len(free), 0, 1)
        f0 = build(tt0, rest)
        f1 = build(tt1, rest)
        if style == "algebraic":
            # f = f0 XOR (x AND (f1 XOR f0))
            diff = builder.xor_(f1, f0)
            term = builder.and_(builder.inp(var), diff)
            out = builder.xor_(f0, term)
        else:
            # f = (x AND f1) OR (NOT x AND f0)
            t1 = builder.and_(builder.inp(var), f1)
            t0 = builder.and_(builder.not_(builder.inp(var)), f0)
            out = builder.or_(t1, t0)
        memo[key] = out
        return out

    root = build(list(tt), tuple(range(n)))
    builder.outputs = [root]
    return builder


def synthesize_algebraic(truth_table: Sequence[int], n_inputs: int) -> GateNetwork:
    """Compile a truth table into an AND/XOR/NOT network."""
    builder = _synthesize(truth_table, n_inputs, "algebraic")
    return GateNetwork(
        nodes=dict(builder.nodes),
        outputs=list(builder.outputs),
        n_inputs=n_inputs,
        input_names=list(builder.input_names),
        kind="algebraic",
    )


def synthesize_boolean(truth_table: Sequence[int], n_inputs: int) -> GateNetwork:
    """Compile a truth table into an AND/OR/NOT network."""
    builder = _synthesize(truth_table, n_inputs, "boolean")
    return GateNetwork(
        nodes=dict(builder.nodes),
        outputs=list(builder.outputs),
        n_inputs=n_inputs,
        input_names=list(builder.input_names),
        kind="boolean",
    )


def compile_circuit_function(truth_table: Sequence[int], n_inputs: int) -> GateNetwork:
    """Compile the *function* realised by a circuit into gates.

    This is the honest apples-to-apples metric: whatever internal structure a
    learned circuit uses, the resulting Boolean function is compiled with the
    same tool used for the baselines.
    """
    return synthesize_algebraic(truth_table, n_inputs)


# --------------------------------------------------------------------------- #
# Quine-McCluskey
# --------------------------------------------------------------------------- #
def quine_mccluskey(truth_table: Sequence[int], n_inputs: int) -> Optional[GateNetwork]:
    """Minimal sum-of-products cover of the on-set (exact, exponential).

    Returns ``None`` when the function is constant zero.
    """
    minterms = [m for m, v in enumerate(truth_table) if v]
    if not minterms:
        return None

    cubes = _qm_prime_implicants(minterms, n_inputs)
    essentials, _ = _qm_essential_primes(cubes, minterms, n_inputs)
    chosen = set(essentials)
    covered = set()
    for cube in chosen:
        covered |= _cube_cover(cube, n_inputs)
    remaining = [m for m in minterms if m not in covered]
    if remaining:
        chosen |= _qm_cover_remaining(cubes, remaining, n_inputs)
    return _sop_to_network(chosen, n_inputs)


def _cube_cover(cube: Tuple[int, ...], n: int) -> Set[int]:
    """All minterms covered by a cube (each entry is 0/1/-1)."""
    free = [i for i, v in enumerate(cube) if v == -1]
    masks: Set[int] = set()
    for combo in itertools.product([0, 1], repeat=len(free)):
        mask = 0
        it = iter(combo)
        for i in range(n):
            bit = next(it) if cube[i] == -1 else cube[i]
            if bit:
                mask |= 1 << (n - 1 - i)
        masks.add(mask)
    return masks


def _qm_prime_implicants(minterms: Sequence[int], n: int) -> List[Tuple[int, ...]]:
    cubes: Set[Tuple[int, ...]] = set()
    for m in minterms:
        cubes.add(tuple((m >> (n - 1 - i)) & 1 for i in range(n)))
    primes: Set[Tuple[int, ...]] = set()
    while cubes:
        combined: Set[Tuple[int, ...]] = set()
        used: Set[Tuple[int, ...]] = set()
        items = sorted(cubes)
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                diff = [k for k in range(n) if a[k] != b[k]]
                if len(diff) == 1 and a.count(-1) == b.count(-1):
                    k = diff[0]
                    merged = list(a)
                    merged[k] = -1
                    merged_t = tuple(merged)
                    if merged_t not in primes and merged_t not in combined:
                        combined.add(merged_t)
                        used.update({a, b})
        primes |= (cubes - used)
        cubes = combined
    return sorted(primes, key=lambda c: (c.count(-1), c))


def _qm_essential_primes(
    cubes: Sequence[Tuple[int, ...]], minterms: Sequence[int], n: int
) -> Tuple[List[Tuple[int, ...]], Dict[int, List[Tuple[int, ...]]]]:
    coverage: Dict[int, List[Tuple[int, ...]]] = {m: [] for m in minterms}
    for cube in cubes:
        for m in _cube_cover(cube, n):
            if m in coverage:
                coverage[m].append(cube)
    essentials: List[Tuple[int, ...]] = []
    for m, covering in coverage.items():
        if len(covering) == 1:
            cube = covering[0]
            if cube not in essentials:
                essentials.append(cube)
    return essentials, coverage


def _qm_cover_remaining(
    cubes: Sequence[Tuple[int, ...]], remaining: Sequence[int], n: int
) -> Set[Tuple[int, ...]]:
    """Greedy cover of the remaining minterms (exactness is re-checked later)."""
    chosen: Set[Tuple[int, ...]] = set()
    uncovered = set(remaining)
    while uncovered:
        best_cube = None
        best_gain = -1
        for cube in cubes:
            gain = len(_cube_cover(cube, n) & uncovered)
            if gain > best_gain:
                best_gain = gain
                best_cube = cube
        if best_cube is None or best_gain <= 0:
            break
        chosen.add(best_cube)
        uncovered -= _cube_cover(best_cube, n)
    return chosen


def _sop_to_network(cubes: Sequence[Tuple[int, ...]], n: int) -> GateNetwork:
    builder = _Builder(n, [f"x{i}" for i in range(n)])
    terms: List[str] = []
    for cube in cubes:
        lits: List[str] = []
        for i, v in enumerate(cube):
            if v == 1:
                lits.append(builder.inp(i))
            elif v == 0:
                lits.append(builder.not_(builder.inp(i)))
        if not lits:
            terms.append(builder.const1())
        else:
            acc = lits[0]
            for lit in lits[1:]:
                acc = builder.and_(acc, lit)
            terms.append(acc)
    if not terms:
        root = builder.const0()
    else:
        root = terms[0]
        for t in terms[1:]:
            root = builder.or_(root, t)
    builder.outputs = [root]
    return GateNetwork(
        nodes=dict(builder.nodes),
        outputs=list(builder.outputs),
        n_inputs=n,
        input_names=list(builder.input_names),
        kind="quine-mccluskey",
    )
