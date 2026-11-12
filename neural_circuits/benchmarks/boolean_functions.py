"""
Boolean function benchmarks.

The set is chosen to span the interesting axis of the research question:
functions that need only linear computation, functions that need one
interaction term, functions that need high-degree interactions, and
functions that are best expressed as *several* small units rather than one
big one.
"""

from __future__ import annotations

from typing import Dict, List

from neural_circuits.benchmarks.spec import ProblemSpec

__all__ = ["BOOLEAN_PROBLEMS", "get_problem", "random_boolean_spec"]


def _spec(
    key: str,
    name: str,
    n_inputs: int,
    func,
    *,
    n_outputs: int = 1,
    input_names: List[str] | None = None,
    output_names: List[str] | None = None,
    description: str = "",
    min_poly_degree: int = 1,
    expected_structure: str = "",
    tags: List[str] | None = None,
) -> ProblemSpec:
    return ProblemSpec(
        key=key,
        name=name,
        n_inputs=n_inputs,
        n_outputs=n_outputs,
        func=func,
        input_names=input_names or [],
        output_names=output_names or [],
        description=description,
        min_poly_degree=min_poly_degree,
        expected_structure=expected_structure,
        tags=tags or [],
    )


# --------------------------------------------------------------------------- #
# individual functions
# --------------------------------------------------------------------------- #
def _and2(a, b):
    return a & b


def _or2(a, b):
    return a | b


def _xor2(a, b):
    return a ^ b


def _xnor2(a, b):
    return 1 - (a ^ b)


def _nand2(a, b):
    return 1 - (a & b)


def _nor2(a, b):
    return 1 - (a | b)


def _majority3(a, b, c):
    return 1 if (a + b + c) >= 2 else 0


def _parity3(a, b, c):
    return a ^ b ^ c


def _parity4(a, b, c, d):
    return a ^ b ^ c ^ d


def _parity5(a, b, c, d, e):
    return a ^ b ^ c ^ d ^ e


def _mux2(s, a, b):
    return b if s else a


def _mux4(s1, s0, a, b, c, d):
    idx = (s1 << 1) | s0
    return [a, b, c, d][idx]


def _eq2(a0, a1, b0, b1):
    return 1 if ((a1 << 1) | a0) == ((b1 << 1) | b0) else 0


def _eq3(a0, a1, a2, b0, b1, b2):
    return 1 if ((a2 << 2) | (a1 << 1) | a0) == ((b2 << 2) | (b1 << 1) | b0) else 0


def _exactly_one(*bits):
    return 1 if sum(bits) == 1 else 0


def _at_most_one(*bits):
    return 1 if sum(bits) <= 1 else 0


def _at_least_two(*bits):
    return 1 if sum(bits) >= 2 else 0


def _odd_count(*bits):
    return sum(bits) % 2


def _threshold3(k, *bits):
    return 1 if sum(bits) >= k else 0


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def _build() -> Dict[str, ProblemSpec]:
    problems: List[ProblemSpec] = [
        _spec("and2", "AND Gate (2-input)", 2, _and2,
              description="Linearly separable: the canonical linear baseline.",
              min_poly_degree=1, expected_structure="linear",
              tags=["linear", "baseline"]),
        _spec("or2", "OR Gate (2-input)", 2, _or2,
              description="Linearly separable with a negative bias.",
              min_poly_degree=1, expected_structure="linear",
              tags=["linear", "baseline"]),
        _spec("xor2", "XOR Gate (2-input)", 2, _xor2,
              description="The classic non-separable benchmark. Needs one quadratic interaction.",
              min_poly_degree=2, expected_structure="quadratic",
              tags=["quadratic", "minsky-papert"]),
        _spec("xnor2", "XNOR Gate (2-input)", 2, _xnor2,
              description="Equivalence; separable in the quadratic feature space.",
              min_poly_degree=2, expected_structure="quadratic",
              tags=["quadratic"]),
        _spec("nand2", "NAND Gate (2-input)", 2, _nand2,
              description="Linearly separable.",
              min_poly_degree=1, expected_structure="linear",
              tags=["linear"]),
        _spec("nor2", "NOR Gate (2-input)", 2, _nor2,
              description="Linearly separable.",
              min_poly_degree=1, expected_structure="linear",
              tags=["linear"]),
        _spec("majority3", "Majority-3 Gate", 3, _majority3,
              description="Threshold logic: 1 if at least two inputs are 1.",
              min_poly_degree=1, expected_structure="linear",
              tags=["linear", "threshold"]),
        _spec("parity3", "Parity-3 (3-input XOR)", 3, _parity3,
              description="Odd parity; needs cubic terms in a single real polynomial.",
              min_poly_degree=3, expected_structure="cubic",
              tags=["cubic", "parity"]),
        _spec("parity4", "Parity-4 (4-input XOR)", 4, _parity4,
              description="Even harder for a single unit; a parity tree is natural.",
              min_poly_degree=4, expected_structure="cubic+",
              tags=["parity", "compositional"]),
        _spec("parity5", "Parity-5 (5-input XOR)", 5, _parity5,
              description="A single polynomial becomes large; composition should win.",
              min_poly_degree=5, expected_structure="compositional",
              tags=["parity", "compositional"]),
        _spec("mux2", "Multiplexer 2-to-1", 3, _mux2,
              description="Y = A(1-S) + B*S.",
              min_poly_degree=2, expected_structure="quadratic",
              tags=["quadratic"]),
        _spec("mux4", "Multiplexer 4-to-1", 6, _mux4,
              description="Two select bits over four data inputs.",
              min_poly_degree=4, expected_structure="compositional",
              tags=["compositional"]),
        _spec("eq2", "2-bit Equality Comparator", 4, _eq2,
              description="Compares two 2-bit words.",
              min_poly_degree=4, expected_structure="multiple-interactions",
              tags=["comparator"]),
        _spec("eq3", "3-bit Equality Comparator", 6, _eq3,
              description="Compares two 3-bit words.",
              min_poly_degree=6, expected_structure="compositional",
              tags=["comparator", "compositional"]),
        _spec("exactly_one", "Exactly-One-of-4", 4, _exactly_one,
              description="1 if exactly one input is 1.",
              min_poly_degree=4, expected_structure="quadratic",
              tags=["counting"]),
        _spec("at_most_one", "At-Most-One-of-4", 4, _at_most_one,
              description="1 if at most one input is 1.",
              min_poly_degree=4, expected_structure="cubic",
              tags=["counting"]),
        _spec("at_least_two", "At-Least-Two-of-4", 4, _at_least_two,
              description="1 if at least two inputs are 1.",
              min_poly_degree=2, expected_structure="quadratic",
              tags=["counting"]),
        _spec("odd_count4", "Odd Hamming Weight (4-bit)", 4, _odd_count,
              description="Parity of the Hamming weight.",
              min_poly_degree=4, expected_structure="cubic",
              tags=["counting", "parity"]),
        _spec("threshold3_of_5", "Threshold-3-of-5", 5, lambda *b: _threshold3(3, *b),
              description="1 if at least three of five inputs are 1.",
              min_poly_degree=3, expected_structure="cubic",
              tags=["threshold", "counting"]),
    ]
    return {p.key: p for p in problems}


BOOLEAN_PROBLEMS: Dict[str, ProblemSpec] = _build()


def get_problem(key: str) -> ProblemSpec:
    """Look up a problem by key."""
    if key not in BOOLEAN_PROBLEMS:
        raise KeyError(f"unknown problem '{key}'. Available: {sorted(BOOLEAN_PROBLEMS)}")
    return BOOLEAN_PROBLEMS[key]


def random_boolean_spec(
    key: str,
    n_inputs: int,
    n_outputs: int = 1,
    seed: int = 0,
    density: float = 0.5,
    description: str = "",
) -> ProblemSpec:
    """A random Boolean function, used to avoid cherry-picked examples."""
    import random

    rng = random.Random(seed)
    size = 1 << n_inputs
    table = [1 if rng.random() < density else 0 for _ in range(size)]

    def func(*bits: int):
        mask = 0
        for i, b in enumerate(bits):
            if b:
                mask |= 1 << (n_inputs - 1 - i)
        if n_outputs == 1:
            return table[mask]
        return tuple(table[(mask + j * 7919) % size] for j in range(n_outputs))

    return ProblemSpec(
        key=key,
        name=f"Random Boolean ({n_inputs} in, {n_outputs} out, seed {seed})",
        n_inputs=n_inputs,
        n_outputs=n_outputs,
        func=func,
        description=description or "Uniformly random truth table.",
        min_poly_degree=n_inputs,
        expected_structure="unknown",
        tags=["random"],
    )
