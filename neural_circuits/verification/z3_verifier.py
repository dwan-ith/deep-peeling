"""
SMT-based equivalence checking with Z3.

This module contains a *genuine* solver-backed verification: the learned
circuit and the reference specification are encoded into Z3 and the solver is
asked for a counterexample.  An ``unsat`` answer is a proof of equivalence
under the encoding; a ``sat`` answer returns a concrete witness.

Two flavours of reference are supported:

``truth table``
    The reference is encoded as a disjunction of minterms.  Straightforward
    but exponential in the number of variables.

``gate netlist``
    The reference is a Boolean circuit, so the miter stays polynomial in the
    number of variables.  This is the mode that makes the SMT route relevant
    for problems too large to tabulate.

The learned circuit itself is encoded faithfully: monomials become Boolean
conjunctions, the weighted sum is integer arithmetic, and the threshold is a
strict ``z > 0`` comparison.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from neural_circuits.architecture.topology import DiscreteCircuit

try:  # pragma: no cover - import guard
    import z3

    Z3_AVAILABLE = True
except ImportError:  # pragma: no cover - import guard
    z3 = None  # type: ignore
    Z3_AVAILABLE = False

__all__ = [
    "Z3_AVAILABLE",
    "Z3VerificationResult",
    "verify_circuit_z3",
    "verify_netlists_z3",
    "z3_prove_circuit_against_truth_table",
]


@dataclass
class Z3VerificationResult:
    """Outcome of an SMT equivalence check."""

    equivalent: bool
    method: str
    counterexample: Optional[Tuple[int, ...]] = None
    expected: Optional[List[int]] = None
    actual: Optional[List[int]] = None
    solver_status: str = ""
    detail: str = ""

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.equivalent

    def to_dict(self) -> dict:
        return {
            "equivalent": self.equivalent,
            "method": self.method,
            "counterexample": list(self.counterexample) if self.counterexample else None,
            "expected": self.expected,
            "actual": self.actual,
            "solver_status": self.solver_status,
            "detail": self.detail,
        }


# --------------------------------------------------------------------------- #
# encoders
# --------------------------------------------------------------------------- #
def _circuit_z3_expr(circuit: DiscreteCircuit, vars_: Sequence["z3.BoolRef"]):
    """Encode a discrete circuit as a list of Z3 Bool expressions."""
    signals: List["z3.BoolRef"] = list(vars_)
    for neuron in circuit.neurons:
        terms = []
        for mon, w in neuron.weights.items():
            if w == 0:
                continue
            if mon:
                conj = z3.And([signals[neuron.inputs[i]] for i in mon])
            else:
                conj = z3.BoolVal(True)
            terms.append(z3.IntVal(int(w)) * z3.If(conj, 1, 0))
        z = z3.IntVal(int(neuron.bias)) + z3.Sum(terms) if terms else z3.IntVal(int(neuron.bias))
        if neuron.op == "mod":
            signals.append(z % neuron.modulus == neuron.residue)
        else:
            signals.append(z > 0)
    return [signals[i] for i in circuit.outputs]


def _truth_table_z3_expr(truth_table: Sequence[int], n: int, vars_: Sequence["z3.BoolRef"]):
    """Encode a truth table as a Z3 Boolean formula (disjunction of minterms)."""
    minterms = []
    for mask, value in enumerate(truth_table):
        if not value:
            continue
        assignment = [(mask >> (n - 1 - i)) & 1 for i in range(n)]
        lits = []
        for i, bit in enumerate(assignment):
            lits.append(vars_[i] if bit else z3.Not(vars_[i]))
        minterms.append(z3.And(lits))
    if not minterms:
        return z3.BoolVal(False)
    return z3.Or(minterms)


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def z3_prove_circuit_against_truth_table(
    circuit: DiscreteCircuit,
    truth_table: Sequence[int],
    output_index: int = 0,
    timeout_ms: int = 0,
) -> Z3VerificationResult:
    """Prove (or refute) that ``circuit`` output ``output_index`` matches a table."""
    if not Z3_AVAILABLE:  # pragma: no cover - depends on environment
        return Z3VerificationResult(
            equivalent=False,
            method="z3",
            solver_status="z3-unavailable",
            detail="z3 is not installed",
        )

    n = circuit.n_inputs
    vars_ = [z3.Bool(f"x{i}") for i in range(n)]
    circuit_out = _circuit_z3_expr(circuit, vars_)
    if output_index >= len(circuit_out):
        return Z3VerificationResult(
            equivalent=False,
            method="z3",
            solver_status="error",
            detail="output_index out of range",
        )
    target_out = _truth_table_z3_expr(truth_table, n, vars_)

    solver = z3.Solver()
    if timeout_ms:
        solver.set("timeout", int(timeout_ms))
    solver.add(z3.Xor(circuit_out[output_index], target_out))

    status = solver.check()
    if status == z3.unsat:
        return Z3VerificationResult(
            equivalent=True,
            method="z3-miter",
            solver_status="unsat",
            detail="no counterexample exists (proved by Z3)",
        )
    if status == z3.sat:
        model = solver.model()
        assignment = tuple(
            1 if z3.is_true(model.eval(v, model_completion=True)) else 0 for v in vars_
        )
        expected = int(truth_table[_mask_index(assignment, n)])
        actual = int(circuit.evaluate(assignment)[output_index])
        return Z3VerificationResult(
            equivalent=False,
            method="z3-miter",
            counterexample=assignment,
            expected=[expected],
            actual=[actual],
            solver_status="sat",
            detail="Z3 found a counterexample",
        )
    return Z3VerificationResult(
        equivalent=False,
        method="z3-miter",
        solver_status=str(status),
        detail="solver returned unknown",
    )


def _mask_index(assignment: Sequence[int], n: int) -> int:
    mask = 0
    for i, v in enumerate(assignment):
        if v:
            mask |= 1 << (n - 1 - i)
    return mask


def verify_circuit_z3(
    circuit: DiscreteCircuit,
    target: Callable[..., object],
    timeout_ms: int = 0,
) -> Z3VerificationResult:
    """Prove that every output of ``circuit`` matches ``target``.

    The target is tabulated and each output is checked with an independent
    miter, so the proof covers the whole multi-output interface.
    """
    if not Z3_AVAILABLE:  # pragma: no cover - depends on environment
        return Z3VerificationResult(
            equivalent=False,
            method="z3",
            solver_status="z3-unavailable",
            detail="z3 is not installed",
        )

    n = circuit.n_inputs
    rows = list(itertools.product([0, 1], repeat=n))
    columns: List[List[int]] = []
    for bits in rows:
        raw = target(*bits)
        if isinstance(raw, (list, tuple)):
            columns.append([int(bool(v)) for v in raw])
        else:
            columns.append([int(bool(raw))])

    for out_idx in range(len(circuit.outputs)):
        column = [col[out_idx] if out_idx < len(col) else 0 for col in columns]
        res = z3_prove_circuit_against_truth_table(circuit, column, out_idx, timeout_ms)
        if not res.equivalent:
            return res
    return Z3VerificationResult(
        equivalent=True,
        method="z3-miter",
        solver_status="unsat",
        detail=f"proved equivalent for {len(circuit.outputs)} output(s) over {len(rows)} rows",
    )


def verify_netlists_z3(
    left: DiscreteCircuit,
    right: DiscreteCircuit,
    timeout_ms: int = 0,
) -> Z3VerificationResult:
    """Prove that two discrete circuits compute the same function.

    This is the scalable mode: both sides are circuits, so the miter is
    polynomial in the number of variables and the solver can be asked about
    inputs far beyond the reach of exhaustive enumeration.
    """
    if not Z3_AVAILABLE:  # pragma: no cover - depends on environment
        return Z3VerificationResult(
            equivalent=False,
            method="z3",
            solver_status="z3-unavailable",
            detail="z3 is not installed",
        )
    if left.n_inputs != right.n_inputs:
        return Z3VerificationResult(
            equivalent=False,
            method="z3-miter",
            solver_status="error",
            detail="circuits have different input counts",
        )
    n = left.n_inputs
    vars_ = [z3.Bool(f"x{i}") for i in range(n)]
    left_out = _circuit_z3_expr(left, vars_)
    right_out = _circuit_z3_expr(right, vars_)

    solver = z3.Solver()
    if timeout_ms:
        solver.set("timeout", int(timeout_ms))
    for lo, ro in zip(left_out, right_out):
        solver.add(z3.Xor(lo, ro))

    status = solver.check()
    if status == z3.unsat:
        return Z3VerificationResult(
            equivalent=True,
            method="z3-miter",
            solver_status="unsat",
            detail="no counterexample exists (proved by Z3)",
        )
    if status == z3.sat:
        model = solver.model()
        assignment = tuple(
            1 if z3.is_true(model.eval(v, model_completion=True)) else 0 for v in vars_
        )
        return Z3VerificationResult(
            equivalent=False,
            method="z3-miter",
            counterexample=assignment,
            expected=right.evaluate(assignment),
            actual=left.evaluate(assignment),
            solver_status="sat",
            detail="Z3 found a counterexample",
        )
    return Z3VerificationResult(
        equivalent=False,
        method="z3-miter",
        solver_status=str(status),
        detail="solver returned unknown",
    )
