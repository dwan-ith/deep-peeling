"""
Benchmarks designed to probe *mixed* algebraic structure.

A function belongs here when its specification couples a modular-counting
property with a threshold / equality / parity property, such that a
polynomial-threshold unit alone needs an awkward high-degree polynomial
while a mixed unit could cover it with a small one.

Each spec carries ``expected_structure`` so the degree sweep can report its
hypothesis, and tags for the harness.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from neural_circuits.benchmarks.spec import ProblemSpec

__all__ = ["MIXED_PROBLEMS", "get_mixed_problem"]


def _spec(
    key: str,
    name: str,
    n_inputs: int,
    func: Callable[..., Any],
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
        tags=tags or ["mixed"],
    )


# --------------------------------------------------------------------------- #
# benchmark functions
# --------------------------------------------------------------------------- #
def _parity(*bits: int) -> int:
    return sum(bits) % 2


def _count_mod3(*bits: int) -> int:
    return sum(bits) % 3


def _ge5_and_mod2(*bits: int) -> int:
    """1 if at least 5 inputs are 1 AND the count is even."""
    s = sum(bits)
    return 1 if s >= 5 and s % 2 == 0 else 0


def _ge6_and_mod3_1(*bits: int) -> int:
    """1 if at least 6 inputs are 1 AND the count ≡ 1 (mod 3)."""
    s = sum(bits)
    return 1 if s >= 6 and s % 3 == 1 else 0


def _exactly4_and_mod2(*bits: int) -> int:
    """1 if exactly 4 inputs are 1 AND the count is odd (impossible? no: 4 is even -> 0? no)."""
    s = sum(bits)
    return 1 if s == 4 else 0


def _xor_majority(a: int, b: int, c: int, d: int) -> int:
    """1 if odd number of ones AND at least two ones."""
    s = a + b + c + d
    return 1 if s % 2 == 1 and s >= 2 else 0


def _rns_consistency(*bits: int) -> int:
    """RNS redundancy check: 1 iff (r5, r7, r8) spans a redundant triple.

    r5, r7 are the information residues (moduli 5 and 7); r8 is the
    redundant check modulus 8.  x = CRT(r5, r7) in [0, 34]; the check passes
    iff r8 == x mod 8 and r5 < 5 and r7 < 7.
    """
    r5 = bits[0] << 2 | bits[1] << 1 | bits[2]
    r7 = bits[3] << 2 | bits[4] << 1 | bits[5]
    r8 = bits[6] << 2 | bits[7] << 1 | bits[8]
    if r5 > 4 or r7 > 6:
        return 0
    x_list = None
    for x in range(35):
        if x % 5 == r5 and x % 7 == r7:
            x_list = x
            break
    assert x_list is not None
    return 1 if (x_list % 8) == r8 else 0


def _mod3_of_majority4(a: int, b: int, c: int, d: int) -> int:
    """1 if the sum is ≡ 0 (mod 3), which mixes parity/threshold structure."""
    return 1 if (a + b + c + d) % 3 == 0 else 0


def _two_ax_and_count(a: int, b: int, c: int, d: int, e: int, f: int) -> int:
    """Threshold ∧ congruence: at least 4 ones AND sum ≡ 1 (mod 3)."""
    s = a + b + c + d + e + f
    return 1 if s >= 4 and s % 3 == 1 else 0


def _parity_aridge(a: int, b: int, c: int) -> int:
    """Parity variants for the MOD-2 units to shine on."""
    return a ^ b ^ c


def _build() -> Dict[str, ProblemSpec]:
    problems: List[ProblemSpec] = [
        _spec("parity3_mixed", "Parity-3 (expect MOD-2)", 3, _parity,
              description="If modular units were free of cost, parity should select a MOD-2 unit.",
              min_poly_degree=3, expected_structure="modular(2)",
              tags=["mixed", "parity", "modular"]),
        _spec("parity4_mixed", "Parity-4 (expect MOD-2)", 4, _parity,
              description="A 4-bit parity; the MOD-2 unit captures the whole function.",
              min_poly_degree=4, expected_structure="modular(2)",
              tags=["mixed", "parity", "modular"]),
        _spec("count_ge5_mod2_8", "Count ≥ 5 ∧ Even parity (8 inputs)", 8, _ge5_and_mod2,
              description="Threshold and parity structure coupled.",
              min_poly_degree=8, expected_structure="threshold+modular(2)",
              tags=["mixed", "threshold", "modular"]),
        _spec("count_ge6_mod3_8", "Count ≥ 6 ∧ Count ≡ 1 (mod 3) (8 inputs)", 8, _ge6_and_mod3_1,
              description="Threshold and mod-3 counting structure coupled.",
              min_poly_degree=8, expected_structure="threshold+modular(3)",
              tags=["mixed", "threshold", "modular"]),
        _spec("xor_majority4", "Parity ∧ Majority (4 inputs)", 4, _xor_majority,
              description="Odd parity AND at least two ones.",
              min_poly_degree=4, expected_structure="threshold+modular(2)",
              tags=["mixed", "threshold", "modular"]),
        _spec("mod3_of_sum4", "Sum ≡ 0 (mod 3) (4 inputs)", 4, _mod3_of_majority4,
              description="Discriminate counts ≡ 0 (mod 3).",
              min_poly_degree=3, expected_structure="modular(3)",
              tags=["mixed", "modular"]),
        _spec("two_ax_and_count6", "Count ≥ 4 ∧ Count ≡ 1 (mod 3) (6 inputs)", 6, _two_ax_and_count,
              description="Threshold and mod-3 coupled at 6 inputs.",
              min_poly_degree=6, expected_structure="threshold+modular(3)",
              tags=["mixed", "threshold", "modular"]),
        _spec("rns_consistency", "RNS Redundancy Check (5/7//8)", 9, _rns_consistency,
              input_names=[f"r5_{2 - i}" for i in range(3)] + [f"r7_{2 - i}" for i in range(3)] + [f"r8_{2 - i}" for i in range(3)],
              output_names=["valid"],
              description=(
                  "Information moduli 5 and 7 with redundant modulus 8. Returns 1 iff "
                  "CRT(r5,r7) mod 8 == r8 and r5 <= 4 and r7 <= 6. "
                  "35 valid input triples out of 512."
              ),
              min_poly_degree=9, expected_structure="modular(5,7,8)+equality",
              tags=["mixed", "rns", "modular", "flagship"]),
    ]
    return {p.key: p for p in problems}


MIXED_PROBLEMS: Dict[str, ProblemSpec] = _build()


def get_mixed_problem(key: str) -> ProblemSpec:
    if key not in MIXED_PROBLEMS:
        raise KeyError(f"unknown mixed problem '{key}'. Available: {sorted(MIXED_PROBLEMS)}")
    return MIXED_PROBLEMS[key]
