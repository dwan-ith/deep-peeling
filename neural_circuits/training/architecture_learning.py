"""
Architecture learning: letting the network decide how complex it needs to be.

The original prototype took the maximum polynomial degree as a hyper-
parameter, which means the experimenter -- not the learner -- decided how
much computational power each neuron was given.  This module removes that
assumption and measures it instead.

Three complementary mechanisms are provided:

``degree_sweep``
    Train at every degree from 1 upwards and report which degrees reach an
    exact representation.  This yields the *empirical minimum degree* of a
    single polynomial unit for a given function -- the "does majority really
    only need linear computation?" measurement.

``adaptive_degree_training``
    Train once with a deliberately generous degree and then remove the
    unnecessary higher-order terms while preserving exactness.  This is the
    "give it more power than it needs and see whether it gives the power
    back" experiment.

``select_feature_budget``
    Choose a small candidate pool by correlation ranking so that wide inputs
    do not require materialising every monomial.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron
from neural_circuits.architecture.pruning import reduce_circuit
from neural_circuits.neurons.polynomial import (
    PolynomialNeuron,
    rank_monomials_against_target,
    train_polynomial_circuit,
)
from neural_circuits.verification.exhaustive import verify_exhaustive

__all__ = [
    "DegreeSweepResult",
    "degree_sweep",
    "adaptive_degree_training",
    "select_feature_budget",
]


@dataclass
class DegreeSweepResult:
    """Outcome of a degree sweep for one function."""

    degrees: List[int] = field(default_factory=list)
    exact_at: List[int] = field(default_factory=list)
    best_degree: Optional[int] = None
    details: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "degrees": self.degrees,
            "exact_at": self.exact_at,
            "best_degree": self.best_degree,
            "details": self.details,
        }


def _neuron_to_circuit(
    model: PolynomialNeuron, name: str = "out"
) -> DiscreteCircuit:
    """Export a trained neuron as an exact discrete circuit."""
    circuit = DiscreteCircuit.empty(model.n_inputs, model.var_names)
    weights = {
        tuple(m): int(round(w))
        for m, w in model.discrete_weights.items()
        if abs(w) > 1e-9
    }
    circuit.add_neuron(
        DiscreteNeuron(
            name=name,
            inputs=list(range(model.n_inputs)),
            weights=weights,
            bias=int(round(model.discrete_bias)),
            role="output",
        )
    )
    circuit.outputs = [circuit.n_inputs]
    circuit.output_names = [name]
    return circuit


def degree_sweep(
    X: torch.Tensor,
    Y: torch.Tensor,
    target: Callable[..., object],
    n_inputs: int,
    max_degree: Optional[int] = None,
    epochs: int = 300,
    lr: float = 0.05,
    lambda_l1: float = 0.01,
    lambda_degree: float = 0.0,
    seeds: Sequence[int] = (0,),
    var_names: Optional[Sequence[str]] = None,
    feature_budget: Optional[int] = None,
) -> DegreeSweepResult:
    """Train at every degree and report which degrees are sufficient."""
    max_degree = max_degree if max_degree is not None else n_inputs
    result = DegreeSweepResult()

    for degree in range(1, max_degree + 1):
        result.degrees.append(degree)
        per_seed: List[Dict[str, Any]] = []
        for seed in seeds:
            model, hist = train_polynomial_circuit(
                X_train=X,
                Y_train=Y,
                n_inputs=n_inputs,
                max_degree=degree,
                var_names=var_names,
                epochs=epochs,
                lr=lr,
                lambda_l1=lambda_l1,
                lambda_degree=lambda_degree,
                seed=seed,
                feature_budget=feature_budget,
                exact_discretize=True,
            )
            circuit = _neuron_to_circuit(model)
            ver = verify_exhaustive(circuit, target)
            # the circuit must not use a higher degree than the one the
            # neuron was allowed to use, otherwise the sweep is measuring
            # something else
            within_degree = circuit.max_degree() <= degree
            per_seed.append(
                {
                    "seed": seed,
                    "accuracy": hist["final_accuracy"],
                    "verified": ver.equivalent and within_degree,
                    "active_terms": model.active_terms(),
                    "active_degree": model.active_degree(),
                    "symbolic_expr": model.get_symbolic_expression(),
                }
            )
        any_exact = any(d["verified"] for d in per_seed)
        result.details.append(
            {
                "degree": degree,
                "exact": any_exact,
                "success_rate": sum(1 for d in per_seed if d["verified"]) / len(per_seed),
                "mean_active_terms": sum(d["active_terms"] for d in per_seed) / len(per_seed),
                "mean_active_degree": sum(d["active_degree"] for d in per_seed) / len(per_seed),
                "runs": per_seed,
            }
        )
        if any_exact and result.best_degree is None:
            result.best_degree = degree
    return result


def adaptive_degree_training(
    X: torch.Tensor,
    Y: torch.Tensor,
    target: Callable[..., object],
    n_inputs: int,
    max_degree: Optional[int] = None,
    epochs: int = 400,
    lr: float = 0.05,
    lambda_l1: float = 0.01,
    lambda_degree: float = 0.01,
    seed: Optional[int] = None,
    var_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Train with a generous degree, then remove the excess exactly.

    The question this answers: *if we hand the neuron more computational
    power than the function needs, does it give the power back?*
    """
    max_degree = max_degree if max_degree is not None else n_inputs
    model, hist = train_polynomial_circuit(
        X_train=X,
        Y_train=Y,
        n_inputs=n_inputs,
        max_degree=max_degree,
        var_names=var_names,
        epochs=epochs,
        lr=lr,
        lambda_l1=lambda_l1,
        lambda_degree=lambda_degree,
        seed=seed,
        exact_discretize=True,
    )
    circuit = _neuron_to_circuit(model)
    before = circuit.summary()
    reduced, report = reduce_circuit(circuit, target)
    ver = verify_exhaustive(reduced, target)
    return {
        "trained_degree": max_degree,
        "before": before,
        "after": reduced.summary(),
        "reduction": report.to_dict(),
        "verified": ver.equivalent,
        "symbolic_expr": " | ".join(reduced.symbolic()),
        "active_degree": reduced.max_degree(),
        "active_terms": reduced.n_active_terms(),
        "history": hist,
    }


def select_feature_budget(
    truth_table: Sequence[int],
    n_inputs: int,
    max_degree: int,
    budget: int,
) -> List[Tuple[int, ...]]:
    """Pick the ``budget`` most promising candidate monomials.

    Ranking uses the correlation between the monomial indicator and the
    target, computed for *all* monomials with a single zeta transform, so the
    selection costs ``O(n 2**n)`` instead of materialising the full monomial
    matrix of size ``2**n x sum_k C(n, k)``.
    """
    ranked = rank_monomials_against_target(truth_table, n_inputs, max_degree)
    return [m for m, _ in ranked[: max(1, int(budget))]]
