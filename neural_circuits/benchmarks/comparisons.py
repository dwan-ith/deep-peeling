"""
The comparison harness.

This module replaces the prototype's single-trial benchmark with a
multi-seed, multi-model evaluation that reports *honest* numbers:

* every learned model is trained with several random seeds and the
  **success rate** is reported, not a single lucky run;
* a model is only called *verified* when an independent checker proves
  equivalence with the specification -- training accuracy is reported
  separately and never conflated with verification;
* the *canonical* exact representation (the real multilinear polynomial of
  the function) and classical Boolean minimisation (Quine-McCluskey) are
  included as reference points, so a learned circuit is always compared
  against a guaranteed-correct baseline of known size;
* every circuit is compiled to gates with the same tool used for the
  baselines, so "gate count" means the same thing everywhere.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.optim as optim

from neural_circuits.algebra.transformations import truth_table_to_canonical_real
from neural_circuits.architecture.circuit import (
    CompositionalNeuralCircuit,
    LinearPerceptron,
    StandardMLP,
)
from neural_circuits.architecture.pruning import reduce_circuit
from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron
from neural_circuits.benchmarks.spec import ProblemSpec, truth_table_from_spec
from neural_circuits.neurons.polynomial import train_polynomial_circuit
from neural_circuits.synthesis.circuit_export import (
    compile_baselines,
    compile_function,
    repair_circuit_outputs,
)
from neural_circuits.synthesis.gate_synthesis import GateNetwork
from neural_circuits.synthesis.minimality import min_degree_threshold_representation
from neural_circuits.verification.exhaustive import verify_exhaustive

__all__ = ["evaluate_problem", "run_suite", "MODEL_ORDER"]

MODEL_ORDER = [
    "linear_perceptron",
    "standard_mlp",
    "polynomial_neuron",
    "compositional_circuit",
    "canonical_exact",
    "quine_mccluskey",
]


def _baseline_metrics(
    model: nn.Module,
    X: torch.Tensor,
    Y: torch.Tensor,
    n_out: int,
) -> Dict[str, Any]:
    Yt = Y if n_out > 1 else Y.unsqueeze(-1)
    with torch.no_grad():
        disc = model.forward_discrete(X)
        accuracy = float((disc == Yt).float().mean().item())
    return {"discrete_accuracy": accuracy * 100.0, "verified": accuracy == 1.0}


def _train_perceptron(
    X: torch.Tensor, Y: torch.Tensor, n_out: int, epochs: int, lr: float = 0.08
) -> LinearPerceptron:
    Yt = Y if n_out > 1 else Y.unsqueeze(-1)
    model = LinearPerceptron(X.shape[1], n_out)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCELoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss = bce(model(X), Yt)
        loss.backward()
        opt.step()
    return model


def _train_mlp(
    X: torch.Tensor, Y: torch.Tensor, n_out: int, epochs: int, lr: float = 0.05
) -> StandardMLP:
    Yt = Y if n_out > 1 else Y.unsqueeze(-1)
    n_hidden = max(4, X.shape[1] * 2)
    model = StandardMLP(X.shape[1], n_hidden, n_out)
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCELoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss = bce(model(X), Yt)
        loss.backward()
        opt.step()
    return model


def _neuron_circuit(
    neuron, name: str = "out"
) -> DiscreteCircuit:
    circuit = DiscreteCircuit.empty(neuron.n_inputs, neuron.var_names)
    weights = {
        tuple(m): int(round(w)) for m, w in neuron.discrete_weights.items() if abs(w) > 1e-9
    }
    circuit.add_neuron(
        DiscreteNeuron(
            name=name,
            inputs=list(range(neuron.n_inputs)),
            weights=weights,
            bias=int(round(neuron.discrete_bias)),
            role="output",
        )
    )
    circuit.outputs = [circuit.n_inputs]
    circuit.output_names = [name]
    return circuit


def _gate_metrics(network: Optional[GateNetwork]) -> Optional[Dict[str, Any]]:
    if network is None:
        return None
    return network.summary()


def _circuit_metrics(circuit: Optional[DiscreteCircuit]) -> Optional[Dict[str, Any]]:
    if circuit is None:
        return None
    metrics = circuit.summary()
    metrics["symbolic"] = " | ".join(circuit.symbolic())
    return metrics


def evaluate_problem(
    spec: ProblemSpec,
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 400,
    max_degree: Optional[int] = None,
    hidden_sizes: Sequence[int] = (4, 4),
    include_qm: bool = True,
    include_baselines: bool = True,
    compile_gates: bool = True,
) -> Dict[str, Any]:
    """Evaluate every model on one problem, over several seeds."""
    X, Y = spec.truth_table()
    n_in = spec.n_inputs
    n_out = spec.n_outputs
    degree = max_degree if max_degree is not None else spec.min_poly_degree

    results: Dict[str, Any] = {
        "problem": spec.to_dict(),
        "seeds": list(seeds),
        "models": {},
    }

    # ------------------------------------------------------------------ #
    # 1) linear perceptron
    # ------------------------------------------------------------------ #
    if include_baselines:
        runs = []
        t0 = time.time()
        for seed in seeds:
            torch.manual_seed(seed)
            model = _train_perceptron(X, Y, n_out, epochs)
            m = _baseline_metrics(model, X, Y, n_out)
            m["seed"] = seed
            runs.append(m)
        results["models"]["linear_perceptron"] = {
            "name": "Linear Perceptron (Minsky 1969)",
            "runs": runs,
            "success_rate": sum(r["verified"] for r in runs) / len(runs),
            "discrete_accuracy": max(r["discrete_accuracy"] for r in runs),
            "verified": any(r["verified"] for r in runs),
            "train_time_ms": round((time.time() - t0) * 1000),
            "parameters": n_in * n_out + n_out,
        }

        # -------------------------------------------------------------- #
        # 2) standard MLP
        # -------------------------------------------------------------- #
        runs = []
        t0 = time.time()
        for seed in seeds:
            torch.manual_seed(seed)
            model = _train_mlp(X, Y, n_out, epochs)
            m = _baseline_metrics(model, X, Y, n_out)
            m["seed"] = seed
            runs.append(m)
        results["models"]["standard_mlp"] = {
            "name": "Standard MLP (depth 2)",
            "runs": runs,
            "success_rate": sum(r["verified"] for r in runs) / len(runs),
            "discrete_accuracy": max(r["discrete_accuracy"] for r in runs),
            "verified": any(r["verified"] for r in runs),
            "train_time_ms": round((time.time() - t0) * 1000),
            "parameters": (n_in * max(4, n_in * 2) + max(4, n_in * 2))
            + (max(4, n_in * 2) * n_out + n_out),
        }

    # ------------------------------------------------------------------ #
    # 3) polynomial neuron (direct, one unit per output)
    # ------------------------------------------------------------------ #
    runs = []
    best_circuit: Optional[DiscreteCircuit] = None
    t0 = time.time()
    for seed in seeds:
        circuits = []
        verified = True
        for j in range(n_out):
            y_j = Y if n_out == 1 else Y[:, j]
            neuron, hist = train_polynomial_circuit(
                X_train=X,
                Y_train=y_j,
                n_inputs=n_in,
                max_degree=degree,
                var_names=spec.input_names,
                epochs=epochs,
                lr=0.05,
                lambda_l1=0.02,
                seed=seed * 100 + j,
                exact_discretize=True,
            )
            circuits.append(_neuron_circuit(neuron, spec.output_names[j]))
        combined = _combine_circuits(circuits, spec)
        ver = verify_exhaustive(combined, spec.func)
        verified = ver.equivalent
        runs.append(
            {
                "seed": seed,
                "verified": ver.equivalent,
                "accuracy": ver.equivalent
                and 1.0
                or _circuit_accuracy(combined, spec),
                "n_terms": combined.n_active_terms(),
                "max_degree": combined.max_degree(),
                "max_abs_coeff": combined.max_abs_coeff(),
            }
        )
        if verified:
            best_circuit = combined
    results["models"]["polynomial_neuron"] = {
        "name": f"Polynomial Neuron (degree <= {degree})",
        "runs": runs,
        "success_rate": sum(r["verified"] for r in runs) / len(runs),
        "verified": any(r["verified"] for r in runs),
        "train_time_ms": round((time.time() - t0) * 1000),
        "circuit": _circuit_metrics(best_circuit),
        "active_terms": best_circuit.n_active_terms() if best_circuit else None,
        "max_degree": best_circuit.max_degree() if best_circuit else None,
        "max_abs_coeff": best_circuit.max_abs_coeff() if best_circuit else None,
    }
    if compile_gates and best_circuit is not None:
        results["models"]["polynomial_neuron"]["compiled_gates"] = _gate_metrics(
            compile_function(best_circuit, spec.func)
        )

    # ------------------------------------------------------------------ #
    # 4) compositional circuit
    # ------------------------------------------------------------------ #
    runs = []
    best_circuit = None
    t0 = time.time()
    for seed in seeds:
        torch.manual_seed(seed)
        model = CompositionalNeuralCircuit(
            n_inputs=n_in,
            n_outputs=n_out,
            hidden_sizes=hidden_sizes,
            max_degree=min(degree, 2),
            input_names=spec.input_names,
            output_names=spec.output_names,
            lambda_l1=0.0,
            lambda_l0=0.0,
            warmup_epochs=60,
        )
        hist = model.train_circuit(X, Y, epochs=max(epochs, 500), lr=0.1)
        circuit = model.to_discrete_circuit()
        repaired, rep = repair_circuit_outputs(circuit, spec.func)
        ver = verify_exhaustive(repaired, spec.func)
        if not ver.equivalent:
            reduced, _ = reduce_circuit(repaired, spec.func)
            ver = verify_exhaustive(reduced, spec.func)
            if ver.equivalent:
                repaired = reduced
        runs.append(
            {
                "seed": seed,
                "verified": ver.equivalent,
                "accuracy": hist.get("final_accuracy", 0.0),
                "repair": rep.to_dict(),
                "n_neurons": repaired.n_neurons(),
                "n_terms": repaired.n_active_terms(),
                "depth": repaired.depth(),
            }
        )
        if ver.equivalent:
            best_circuit = repaired
    results["models"]["compositional_circuit"] = {
        "name": f"Compositional Circuit (hidden={list(hidden_sizes)})",
        "runs": runs,
        "success_rate": sum(r["verified"] for r in runs) / len(runs),
        "verified": any(r["verified"] for r in runs),
        "train_time_ms": round((time.time() - t0) * 1000),
        "circuit": _circuit_metrics(best_circuit),
        "active_terms": best_circuit.n_active_terms() if best_circuit else None,
        "depth": best_circuit.depth() if best_circuit else None,
    }
    if compile_gates and best_circuit is not None:
        results["models"]["compositional_circuit"]["compiled_gates"] = _gate_metrics(
            compile_function(best_circuit, spec.func)
        )

    # ------------------------------------------------------------------ #
    # 5) reference baselines: the canonical exact form and the *provably
    #    minimal* threshold representation.
    # ------------------------------------------------------------------ #
    table = truth_table_from_spec(spec)
    canonical_per_output = []
    for j in range(n_out):
        column = [row[j] for row in table]
        canonical_per_output.append(truth_table_to_canonical_real(column))
    results["models"]["canonical_exact"] = {
        "name": "Canonical Exact Real Polynomial (reference, not learned)",
        "verified": True,
        "learned": False,
        "n_terms": sum(p.n_terms() for p in canonical_per_output),
        "max_degree": max((p.degree() for p in canonical_per_output), default=0),
        "max_abs_coeff": max((p.max_abs_coeff() for p in canonical_per_output), default=0),
        "per_output": [
            {
                "n_terms": p.n_terms(),
                "max_degree": p.degree(),
                "max_abs_coeff": p.max_abs_coeff(),
            }
            for p in canonical_per_output
        ],
    }

    # The minimality oracle: the smallest exact threshold representation.
    # It is exponential, so it is only attempted for small problems.
    if n_in <= 6 and n_out == 1:
        oracle = min_degree_threshold_representation(
            [row[0] for row in table], n_in, timeout_ms=20000
        )
        results["models"]["minimal_threshold"] = {
            "name": "Provably Minimal Threshold Representation (reference)",
            "learned": False,
            "verified": True,
            "min_degree": oracle.min_degree,
            "min_terms": oracle.min_terms,
            "n_terms": oracle.min_terms,
            "max_degree": oracle.min_degree,
            "detail": oracle.detail,
        }
        results["minimality"] = oracle.to_dict()

    # ------------------------------------------------------------------ #
    # 6) gate-level baselines
    # ------------------------------------------------------------------ #
    if compile_gates:
        baselines = compile_baselines([r[0] for r in table], n_in, include_qm=include_qm)
        for key, network in baselines.items():
            if key == "qm" and n_in > 8:
                continue
            results["models"][f"gates_{key}"] = {
                "name": f"Gate baseline ({key})",
                "learned": False,
                "verified": True,
                "gates": _gate_metrics(network),
            }

    return results


def _circuit_accuracy(circuit: DiscreteCircuit, spec: ProblemSpec) -> float:
    rows = spec.rows()
    correct = 0
    for bits in rows:
        raw = spec.func(*bits)
        expected = (
            [int(bool(v)) for v in raw]
            if isinstance(raw, (list, tuple))
            else [int(bool(raw))]
        )
        if circuit.evaluate(bits) == expected:
            correct += 1
    return correct / max(1, len(rows))


def _combine_circuits(
    circuits: Sequence[DiscreteCircuit], spec: ProblemSpec
) -> DiscreteCircuit:
    """Merge per-output circuits into one multi-output circuit."""
    merged = DiscreteCircuit.empty(spec.n_inputs, spec.input_names)
    outputs = []
    for circ, name in zip(circuits, spec.output_names):
        neuron = circ.neurons[0]
        merged.add_neuron(
            DiscreteNeuron(
                name=name,
                inputs=list(neuron.inputs),
                weights=dict(neuron.weights),
                bias=neuron.bias,
                role="output",
            )
        )
        outputs.append(merged.n_inputs + len(merged.neurons) - 1)
    merged.outputs = outputs
    merged.output_names = list(spec.output_names)
    return merged


def run_suite(
    specs: Sequence[ProblemSpec],
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 400,
    max_degree: Optional[int] = None,
    hidden_sizes: Sequence[int] = (4, 4),
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Evaluate a list of problems."""
    return [
        evaluate_problem(
            spec,
            seeds=seeds,
            epochs=epochs,
            max_degree=max_degree,
            hidden_sizes=hidden_sizes,
            **kwargs,
        )
        for spec in specs
    ]
