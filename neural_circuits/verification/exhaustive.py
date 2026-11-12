"""
Exhaustive equivalence checking.

Enumerating all ``2**n`` assignments is a complete proof of equivalence over
the Boolean input domain -- but it is *not* an SMT proof object and it does
not scale.  This module therefore keeps the two clearly separated:

* :func:`verify_exhaustive` -- complete enumeration, returns a structured
  result with the first counterexample found;
* :mod:`neural_circuits.verification.z3_verifier` -- a genuine solver-based
  equivalence proof.

Both operate on the unified :class:`~neural_circuits.architecture.topology.DiscreteCircuit`
representation.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from neural_circuits.architecture.topology import DiscreteCircuit

__all__ = ["VerificationResult", "verify_exhaustive", "first_mismatch"]


@dataclass
class VerificationResult:
    """Outcome of an equivalence check."""

    equivalent: bool
    method: str
    checked_rows: int = 0
    counterexample: Optional[Tuple[int, ...]] = None
    expected: Optional[List[int]] = None
    actual: Optional[List[int]] = None
    detail: str = ""

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.equivalent

    def to_dict(self) -> dict:
        return {
            "equivalent": self.equivalent,
            "method": self.method,
            "checked_rows": self.checked_rows,
            "counterexample": list(self.counterexample) if self.counterexample else None,
            "expected": self.expected,
            "actual": self.actual,
            "detail": self.detail,
        }


def first_mismatch(
    circuit: DiscreteCircuit, target: Callable[..., object]
) -> Tuple[Optional[Tuple[int, ...]], Optional[List[int]], Optional[List[int]]]:
    """Return ``(assignment, expected, actual)`` of the first disagreeing row."""
    for bits in itertools.product([0, 1], repeat=circuit.n_inputs):
        expected_raw = target(*bits)
        if isinstance(expected_raw, (list, tuple)):
            expected = [int(bool(v)) for v in expected_raw]
        else:
            expected = [int(bool(expected_raw))]
        actual = circuit.evaluate(bits)
        if actual != expected:
            return bits, expected, actual
    return None, None, None


def verify_exhaustive(
    circuit: DiscreteCircuit, target: Callable[..., object]
) -> VerificationResult:
    """Check the circuit against ``target`` on every Boolean assignment."""
    n = circuit.n_inputs
    checked = 0
    for bits in itertools.product([0, 1], repeat=n):
        checked += 1
        expected_raw = target(*bits)
        if isinstance(expected_raw, (list, tuple)):
            expected = [int(bool(v)) for v in expected_raw]
        else:
            expected = [int(bool(expected_raw))]
        actual = circuit.evaluate(bits)
        if actual != expected:
            return VerificationResult(
                equivalent=False,
                method="exhaustive",
                checked_rows=checked,
                counterexample=bits,
                expected=expected,
                actual=actual,
                detail="counterexample found",
            )
    return VerificationResult(
        equivalent=True,
        method="exhaustive",
        checked_rows=1 << n,
        detail=f"verified on all {1 << n} assignments",
    )
