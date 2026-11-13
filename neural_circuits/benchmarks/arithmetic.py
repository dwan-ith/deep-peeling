"""
Arithmetic benchmarks.

These are the problems where *composition* should pay off: the sum of two
numbers is a sequence of dependent additions, and a circuit that reuses a
carry computation is structurally different from one polynomial per output.

The reference functions are given as ordinary Python code so that they can be
evaluated on demand -- a 16-bit adder has 2**32 rows, which is fine for
sampling and for SMT miters but impossible to tabulate.
"""

from __future__ import annotations

from typing import Dict, List

from neural_circuits.benchmarks.spec import ProblemSpec

__all__ = ["ARITHMETIC_PROBLEMS", "get_arithmetic_problem"]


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
# adders
# --------------------------------------------------------------------------- #
def _half_adder(a, b):
    return a ^ b, a & b


def _full_adder(a, b, cin):
    total = a + b + cin
    return total & 1, total >> 1


def _ripple_carry_adder(width: int):
    """Return ``(func, n_outputs)`` for a ``width``-bit ripple-carry adder."""

    def func(*bits: int):
        a = bits[:width]
        b = bits[width:]
        carry = 0
        sums: List[int] = []
        for i in range(width):
            total = a[i] + b[i] + carry
            sums.append(total & 1)
            carry = total >> 1
        return tuple(sums + [carry])

    return func


def _adder_comparator(width: int):
    """Return a function computing ``a+b``, ``a<b``, ``a==b`` for ``width`` bits."""

    def func(*bits: int):
        a = bits[:width]
        b = bits[width:]
        carry = 0
        sums: List[int] = []
        for i in range(width):
            total = a[i] + b[i] + carry
            sums.append(total & 1)
            carry = total >> 1
        av = sum(bit << i for i, bit in enumerate(a))
        bv = sum(bit << i for i, bit in enumerate(b))
        return tuple(sums + [1 if av < bv else 0, 1 if av == bv else 0])

    return func


# --------------------------------------------------------------------------- #
# other arithmetic-ish circuits
# --------------------------------------------------------------------------- #
def _crc3(d0: int, d1: int, d2: int):
    """CRC-3 (polynomial x^3 + x + 1) over three data bits."""
    crc = 0
    for bit in (d0, d1, d2):
        top = (crc >> 2) & 1
        crc = ((crc << 1) | bit) & 0x7
        if top:
            crc ^= 0b011
    return crc & 1, (crc >> 1) & 1, (crc >> 2) & 1


def _popcount3(*bits: int):
    s = sum(bits)
    return 1 if s == 3 else 0


def _bcd_add(a0, a1, a2, a3, b0, b1, b2, b3):
    """4-bit BCD addition with carry-out.

    Outputs (LSB first): s0..s3 = BCD-sum bits, s4 = carry.  Runs in two
    phases like real BCD adders: 4-bit binary sum + 6 correction if the
    raw sum exceeds 9.
    """
    a = a0 + 2 * a1 + 4 * a2 + 8 * a3
    b = b0 + 2 * b1 + 4 * b2 + 8 * b3
    raw = a + b
    carry = 1 if raw > 9 else 0
    corrected = raw - 10 if carry else raw
    return (corrected & 1,
            (corrected >> 1) & 1,
            (corrected >> 2) & 1,
            (corrected >> 3) & 1,
            carry)


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def _build() -> Dict[str, ProblemSpec]:
    problems: List[ProblemSpec] = [
        _spec("half_adder", "Half Adder (1-bit)", 2, _half_adder,
              n_outputs=2,
              input_names=["A", "B"], output_names=["Sum", "Carry"],
              description="Sum = A XOR B, Carry = A AND B.",
              min_poly_degree=2, expected_structure="quadratic",
              tags=["adder", "multi-output"]),
        _spec("full_adder", "Full Adder (1-bit)", 3, _full_adder,
              n_outputs=2,
              input_names=["A", "B", "Cin"], output_names=["Sum", "Cout"],
              description="Sum = A XOR B XOR Cin, Cout = majority(A, B, Cin).",
              min_poly_degree=3, expected_structure="compositional",
              tags=["adder", "multi-output", "compositional"]),
        _spec("ripple_add4", "4-bit Ripple-Carry Adder", 8, _ripple_carry_adder(4),
              n_outputs=5,
              input_names=[f"a{i}" for i in range(4)] + [f"b{i}" for i in range(4)],
              output_names=["s0", "s1", "s2", "s3", "cout"],
              description="Four dependent bit additions; the carry chain is reusable.",
              min_poly_degree=4, expected_structure="compositional",
              tags=["adder", "multi-output", "compositional"]),
        _spec("ripple_add8", "8-bit Ripple-Carry Adder", 16, _ripple_carry_adder(8),
              n_outputs=9,
              input_names=[f"a{i}" for i in range(8)] + [f"b{i}" for i in range(8)],
              output_names=[f"s{i}" for i in range(8)] + ["cout"],
              description="Eight dependent bit additions.",
              min_poly_degree=8, expected_structure="compositional",
              tags=["adder", "multi-output", "compositional", "large"]),
        _spec("add_compare4", "4-bit Adder + Comparator", 8, _adder_comparator(4),
              n_outputs=6,
              input_names=[f"a{i}" for i in range(4)] + [f"b{i}" for i in range(4)],
              output_names=["s0", "s1", "s2", "s3", "lt", "eq"],
              description="Sum plus less-than and equality flags.",
              min_poly_degree=4, expected_structure="compositional",
              tags=["adder", "comparator", "multi-output", "compositional"]),
        _spec("crc3", "CRC-3 (x^3 + x + 1)", 3, _crc3,
              n_outputs=3,
              input_names=["d0", "d1", "d2"], output_names=["c0", "c1", "c2"],
              description="Linear-feedback shift register; outputs share state.",
              min_poly_degree=3, expected_structure="compositional",
              tags=["checksum", "multi-output", "compositional"]),
        _spec("bcd_add4", "4-bit BCD Adder", 8, _bcd_add,
              n_outputs=5,
              input_names=[f"a{i}" for i in range(4)] + [f"b{i}" for i in range(4)],
              output_names=["s0", "s1", "s2", "s3", "carry"],
              description="BCD addition with correction: raw 4-bit sum + 6 if >= 10; outputs s0..s3 (BCD sum bits) and carry.",
              min_poly_degree=4, expected_structure="compositional",
              tags=["adder", "multi-output"]),
        _spec("popcount3_eq", "Popcount-3 Equals Three", 3, _popcount3,
              description="1 if all three inputs are 1.",
              min_poly_degree=3, expected_structure="quadratic",
              tags=["counting"]),
    ]
    return {p.key: p for p in problems}


ARITHMETIC_PROBLEMS: Dict[str, ProblemSpec] = _build()


def get_arithmetic_problem(key: str) -> ProblemSpec:
    if key not in ARITHMETIC_PROBLEMS:
        raise KeyError(
            f"unknown arithmetic problem '{key}'. Available: {sorted(ARITHMETIC_PROBLEMS)}"
        )
    return ARITHMETIC_PROBLEMS[key]
