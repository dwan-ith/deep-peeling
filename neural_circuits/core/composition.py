"""
Compositional training as a service.

Used by the web API (``POST /api/compose``).  It mirrors the CLI's
``compose`` command: train a compositional circuit, repair its coefficients
exactly, reduce it exactly, verify it, and compile it to gates.
"""

from __future__ import annotations

import time
from typing import Any, Dict

import torch

from neural_circuits.architecture.circuit import CompositionalNeuralCircuit
from neural_circuits.architecture.pruning import reduce_circuit
from neural_circuits.core.benchmarks import SPEC_REGISTRY
from neural_circuits.synthesis.circuit_export import compile_function, repair_circuit_outputs
from neural_circuits.verification.exhaustive import verify_exhaustive
from neural_circuits.verification.z3_verifier import verify_circuit_z3

__all__ = ["compose_job"]


def compose_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Train, reduce, verify and compile a compositional circuit."""
    problem = payload.get("problem")
    if not problem:
        raise ValueError("'problem' is required")
    if problem not in SPEC_REGISTRY:
        raise KeyError(problem)
    spec = SPEC_REGISTRY[problem]

    X, Y = spec.truth_table()
    hidden = payload.get("hidden") or [4, 4]
    if isinstance(hidden, str):
        hidden = [int(h) for h in hidden.split(",") if h.strip()]
    hidden = [int(h) for h in hidden]
    degree = int(payload.get("degree") or min(2, spec.n_inputs))
    epochs = max(50, min(2000, int(payload.get("epochs", 600))))
    lr = float(payload.get("lr", 0.1))
    fan_in = payload.get("fan_in")
    fan_in = int(fan_in) if fan_in else None
    seed = payload.get("seed")
    seed = int(seed) if seed is not None else 0

    torch.manual_seed(seed)
    model = CompositionalNeuralCircuit(
        n_inputs=spec.n_inputs,
        n_outputs=spec.n_outputs,
        hidden_sizes=tuple(hidden),
        max_degree=degree,
        input_names=spec.input_names,
        output_names=spec.output_names,
        lambda_l1=0.0,
        warmup_epochs=60,
        max_fan_in=fan_in,
    )
    t0 = time.time()
    hist = model.train_circuit(X, Y, epochs=epochs, lr=lr)
    train_ms = (time.time() - t0) * 1000

    circuit = model.to_discrete_circuit()
    repaired, repair_report = repair_circuit_outputs(circuit, spec.func)
    reduced, reduction = reduce_circuit(repaired, spec.func)
    exhaustive = verify_exhaustive(reduced, spec.func)
    smt = verify_circuit_z3(reduced, spec.func)
    netlist = compile_function(reduced, spec.func)

    return {
        "name": spec.name,
        "description": spec.description,
        "n_inputs": spec.n_inputs,
        "n_outputs": spec.n_outputs,
        "input_names": spec.input_names,
        "output_names": spec.output_names,
        "hidden_sizes": hidden,
        "degree": degree,
        "seed": seed,
        "train_ms": round(train_ms),
        "accuracy": round((hist.get("final_accuracy", 0.0)) * 100, 1),
        "verified": exhaustive.equivalent,
        "verify_mode": f"exhaustive check of all 2^{spec.n_inputs} = {2 ** spec.n_inputs} rows",
        "z3_proof": smt.solver_status,
        "z3_detail": smt.detail,
        "counterexample": (
            list(exhaustive.counterexample) if exhaustive.counterexample else None
        ),
        "repair": repair_report.to_dict(),
        "reduction": reduction.to_dict(),
        "circuit": reduced.summary(),
        "structure": reduced.symbolic(),
        "graph": _graph_from_circuit(reduced),
        "gates": netlist.summary() if netlist else None,
        "architecture": model.describe(),
    }


def _graph_from_circuit(circuit) -> Dict[str, Any]:
    """Node/edge graph of the final discrete circuit for the UI."""
    labels = circuit.signal_labels()
    nodes = []
    for idx, neuron in enumerate(circuit.neurons):
        node = {
            "name": neuron.name,
            "op": neuron.op,
            "modulus": neuron.modulus if neuron.op == "mod" else None,
            "residue": neuron.residue if neuron.op == "mod" else None,
            "role": neuron.role,
            "inputs": list(neuron.inputs),
            "n_terms": neuron.n_active_terms(),
            "degree": neuron.degree(),
            "max_abs_coeff": neuron.max_abs_coeff(),
            "bias": neuron.bias,
            "monomials": [
                {"monomial": list(mon), "weight": w}
                for mon, w in sorted(neuron.weights.items())
                if w != 0
            ],
        }
        nodes.append(node)
    outputs = [
        {"name": name, "signal": s}
        for s, name in zip(circuit.outputs, circuit.output_names)
    ]
    return {
        "input_names": list(circuit.input_names),
        "nodes": nodes,
        "outputs": outputs,
        "signal_labels": labels[circuit.n_inputs:],
    }
