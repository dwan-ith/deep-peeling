"""
Counterexample-guided inductive synthesis (CEGIS).

Training once and hoping the result is correct is the weakest possible link
in the pipeline.  CEGIS closes the loop:

    1. collect training examples from the reference specification;
    2. train the circuit on those examples;
    3. discretise into an exact candidate;
    4. ask the verifier whether a disagreeing input exists;
    5. if it does, add that input to the training set and train again;
    6. if it does not, the candidate is *equivalent* -- stop.

The loop combines neural learning with algebraic representations and exact
verification, and it does not require the full truth table: the verifier can
be an SMT miter against a reference circuit, which is what makes the method
usable on problems too large to tabulate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from neural_circuits.algebra.anf import mask_of
from neural_circuits.architecture.topology import DiscreteCircuit
from neural_circuits.verification.exhaustive import verify_exhaustive

__all__ = ["CegisResult", "run_cegis"]


@dataclass
class CegisResult:
    """The outcome of a CEGIS run."""

    circuit: Optional[DiscreteCircuit] = None
    verified: bool = False
    iterations: int = 0
    counterexamples: List[Tuple[int, ...]] = field(default_factory=list)
    final_accuracy: float = 0.0
    history: List[Dict[str, Any]] = field(default_factory=list)
    verifier: str = "exhaustive"
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "verified": self.verified,
            "iterations": self.iterations,
            "n_counterexamples": len(self.counterexamples),
            "counterexamples": [list(c) for c in self.counterexamples],
            "final_accuracy": self.final_accuracy,
            "verifier": self.verifier,
            "detail": self.detail,
            "circuit": self.circuit.summary() if self.circuit else None,
            "history": self.history,
        }


def run_cegis(
    train_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[Any, Dict[str, Any]]],
    X_full: torch.Tensor,
    Y_full: torch.Tensor,
    target: Callable[..., object],
    to_circuit: Callable[[Any], DiscreteCircuit],
    max_iterations: int = 8,
    initial_fraction: float = 0.5,
    seed: int = 0,
    verbose: bool = False,
) -> CegisResult:
    """Run the CEGIS loop.

    Parameters
    ----------
    train_fn:
        ``(X, Y) -> (model, history)``; trains from scratch on the given rows.
    X_full, Y_full:
        The complete specification (all rows of the truth table).
    target:
        Reference function used by the verifier.
    to_circuit:
        Converts the trained model into a :class:`DiscreteCircuit`.
    """
    n_rows = X_full.shape[0]
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_rows, generator=generator)

    n_initial = max(2, int(n_rows * initial_fraction))
    train_idx = sorted(perm[:n_initial].tolist())

    result = CegisResult()
    for iteration in range(max_iterations):
        result.iterations = iteration + 1
        Xs = X_full[train_idx]
        Ys = Y_full[train_idx]

        model, hist = train_fn(Xs, Ys)
        circuit = to_circuit(model)

        ver = verify_exhaustive(circuit, target)
        result.history.append(
            {
                "iteration": iteration,
                "train_rows": len(train_idx),
                "accuracy": hist.get("final_accuracy", 0.0),
                "exact": ver.equivalent,
                "circuit": circuit.summary(),
            }
        )
        if verbose:
            print(
                f"[cegis] iter {iteration}: rows={len(train_idx)} "
                f"exact={ver.equivalent} acc={hist.get('final_accuracy', 0.0):.3f}"
            )

        if ver.equivalent:
            result.circuit = circuit
            result.verified = True
            result.final_accuracy = 1.0
            result.verifier = "exhaustive"
            result.detail = f"proved equivalent after {iteration + 1} iteration(s)"
            return result

        if ver.counterexample is None:
            break

        result.counterexamples.append(ver.counterexample)
        # the counterexample is an *assignment*; the training set is indexed
        # by row, and the rows follow ``itertools.product`` order, so the row
        # index is the bitmask of the assignment.
        row = mask_of(tuple(ver.counterexample))
        if row not in train_idx:
            train_idx = sorted(set(train_idx) | {row})

    result.final_accuracy = result.history[-1]["accuracy"] if result.history else 0.0
    result.detail = "no exact circuit found within the iteration budget"
    return result
