"""
The mixed-modulus constraint network: the architecture the title points at.

A :class:`MixedAlgebraicCircuit` is a DAG of units, each of which computes a
sparse integer polynomial and applies a *learnable* predicate (threshold, or
congruence modulo one of a fixed candidate set of moduli).  Wiring is
learned (top-k over per-candidate scores, straight-through gradients), the
raw inputs fan out to every layer, and intermediate results are shared
across outputs.

The network is then:

* exported to an exact :class:`DiscreteCircuit` (integer coefficients and
  committed predicates);
* discretised with a *predicate-aware* exact integer solve;
* reduced with the exactness-preserving structural reduction;
* verified exhaustively and with a Z3 miter.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from neural_circuits.architecture.connections import build_mask
from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron
from neural_circuits.neurons.mixed import MixedAlgebraicLayer, DEFAULT_CANDIDATE_OPS

__all__ = ["MixedAlgebraicCircuit"]


class MixedAlgebraicCircuit(nn.Module):
    """A multi-layer mixed threshold/modular algebraic circuit."""

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        hidden_sizes: Sequence[int] = (4, 4),
        max_degree: int = 2,
        input_names: Optional[Sequence[str]] = None,
        output_names: Optional[Sequence[str]] = None,
        lambda_l1: float = 0.002,
        lambda_l2: float = 1e-4,
        init_gate_logit: float = 2.0,
        gate_mode: str = "topk",
        max_fan_in: Optional[int] = None,
        default_fan_in: int = 4,
        include_inputs: bool = True,
        modular_candidates: Sequence[Tuple[str, int, int]] = DEFAULT_CANDIDATE_OPS,
        warmup_epochs: int = 0,
    ):
        super().__init__()
        self.n_inputs = int(n_inputs)
        self.n_outputs = int(n_outputs)
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self.max_degree = int(max_degree)
        self.include_inputs = bool(include_inputs)
        self.input_names = list(input_names) if input_names else [f"x{i}" for i in range(self.n_inputs)]
        self.output_names = (
            list(output_names) if output_names else [f"out{j}" for j in range(self.n_outputs)]
        )
        self.modular_candidates = list(modular_candidates)
        self.lambda_l1 = lambda_l1
        self.lambda_l2 = lambda_l2
        self.max_fan_in = max_fan_in
        self.default_fan_in = int(default_fan_in)
        self.warmup_epochs = int(warmup_epochs)

        layers: List[MixedAlgebraicLayer] = []
        prev = self.n_inputs
        for k, size in enumerate(self.hidden_sizes):
            skip = self.n_inputs if (self.include_inputs and k > 0) else 0
            layers.append(
                MixedAlgebraicLayer(
                    prev,
                    size,
                    self.max_degree,
                    candidate_ops=self.modular_candidates,
                    init_gate_logit=init_gate_logit,
                    name_prefix=f"h{k}_",
                    gate_mode=gate_mode,
                    max_fan_in=max_fan_in or min(prev + skip, self.default_fan_in),
                    n_skip=skip,
                )
            )
            prev = size
        layers.append(
            MixedAlgebraicLayer(
                prev,
                self.n_outputs,
                self.max_degree,
                candidate_ops=self.modular_candidates,
                init_gate_logit=init_gate_logit,
                name_prefix="out_",
                gate_mode=gate_mode,
                max_fan_in=max_fan_in or min(prev + (self.n_inputs if self.include_inputs else 0), self.default_fan_in),
                n_skip=self.n_inputs if self.include_inputs else 0,
            )
        )
        self.layers = nn.ModuleList(layers)

    # -- forward ------------------------------------------------------------ #
    def _layer_inputs(self, h: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        if self.include_inputs:
            return torch.cat([h, X], dim=1)
        return h

    def forward(
        self, X: torch.Tensor, beta: float = 1.0, force_open: bool = False, hard: bool = False,
        restrict_to_first_op: bool = False,
    ) -> torch.Tensor:
        h = X
        for layer in self.layers:
            h = layer(
                self._layer_inputs(h, X), beta=beta, force_open=force_open, hard=hard,
                restrict_to_first_op=restrict_to_first_op,
            )
        return h

    def forward_discrete(self, X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = X
            for layer in self.layers:
                h = layer.forward_discrete(self._layer_inputs(h, X))
            return h

    # -- training ----------------------------------------------------------- #
    def monomial_l1(self) -> torch.Tensor:
        total = torch.zeros(())
        for layer in self.layers:
            total = total + torch.sum(layer.weights.abs())
        return total

    def n_monomial_weights(self) -> int:
        return sum(layer.weights.numel() for layer in self.layers)

    def monomial_l1_normalized(self) -> torch.Tensor:
        n = self.n_monomial_weights()
        return self.monomial_l1() / float(n) if n else torch.zeros(())

    def monomial_l2(self) -> torch.Tensor:
        total = torch.zeros(())
        for layer in self.layers:
            total = total + torch.sum(layer.weights ** 2)
        return total

    def train_circuit(
        self,
        X_train: torch.Tensor,
        Y_train: torch.Tensor,
        epochs: int = 400,
        lr: float = 0.05,
        lambda_l1: Optional[float] = None,
        lambda_l2: Optional[float] = None,
        verbose: bool = False,
        on_epoch: Optional[Callable[[int, Dict[str, Any]], None]] = None,
        sample_every: int = 10,
        warmup_epochs: Optional[int] = None,
        beta_max: float = 10.0,
        pos_weight: Optional[float] = None,
        op_warmup_epochs: int = 0,
    ) -> Dict[str, Any]:
        if lambda_l1 is not None:
            self.lambda_l1 = lambda_l1
        if lambda_l2 is not None:
            self.lambda_l2 = lambda_l2
        warmup = self.warmup_epochs if warmup_epochs is None else int(warmup_epochs)
        self.warmup_epochs = warmup

        Y = Y_train if Y_train.dim() > 1 else Y_train.unsqueeze(-1)
        optimizer = optim.Adam(self.parameters(), lr=lr)
        bce = nn.BCELoss()
        if pos_weight is not None and pos_weight > 1.0:
            sample_weights = torch.where(Y > 0.5, torch.tensor(float(pos_weight)), torch.tensor(1.0))
        else:
            sample_weights = None

        history: Dict[str, List] = {
            "epoch": [], "loss": [], "bce": [], "accuracy": [], "ops": [],
        }
        for epoch in range(epochs):
            self.train()
            optimizer.zero_grad()
            beta = 1.0 + (beta_max - 1.0) * (epoch / max(1, epochs))
            force_open = epoch < warmup
            # anneal the op-selection temperature: start soft (explore), end hard (commit)
            tau = max(0.2, 1.0 * (1.0 - 0.8 * (epoch / max(1, epochs))))
            for layer in self.layers:
                layer.op_temperature = tau
            preds = self.forward(
                X_train, beta=beta, force_open=force_open,
                restrict_to_first_op=(epoch < op_warmup_epochs),
            )
            if sample_weights is not None:
                loss_task = nn.functional.binary_cross_entropy(
                    preds, Y.float(), weight=sample_weights, reduction="mean"
                )
            else:
                loss_task = bce(preds, Y)
            total = loss_task + self.lambda_l1 * self.monomial_l1_normalized() + self.lambda_l2 * self.monomial_l2()
            total.backward()
            optimizer.step()

            with torch.no_grad():
                disc = self.forward_discrete(X_train)
                accuracy = (disc == Y).float().mean().item()

            if epoch % sample_every == 0 or epoch == epochs - 1:
                history["epoch"].append(epoch)
                history["loss"].append(float(total.item()))
                history["bce"].append(float(loss_task.item()))
                history["accuracy"].append(accuracy)
                history["ops"].append(
                    [SpecForUI(self.layers[li].selected_op_specs()) for li in range(len(self.layers))]
                )
                if on_epoch is not None:
                    on_epoch(epoch, {"loss": float(total.item()), "accuracy": accuracy})
                if verbose:
                    print(f"Epoch {epoch:4d} | Loss: {total.item():.4f} | Acc: {accuracy*100:.1f}%")
                if accuracy == 1.0 and epoch > 100:
                    break

        with torch.no_grad():
            disc = self.forward_discrete(X_train)
            history["final_accuracy"] = (disc == Y).float().mean().item()
        return history

    # -- export ------------------------------------------------------------- #
    def hard_unit_outputs(self, X: torch.Tensor) -> List[List[int]]:
        """Committed hard outputs of every unit, per row of X."""
        with torch.no_grad():
            h = X
            outs_all: List[List[int]] = []
            for layer in self.layers:
                h = layer.forward_discrete(self._layer_inputs(h, X))
                outs_all.append(h.float().tolist())
            return outs_all

    def to_real_circuit(self) -> DiscreteCircuit:
        circuit = DiscreteCircuit.empty(self.n_inputs, self.input_names)
        prev_map: List[int] = list(range(self.n_inputs))
        skip_map: List[int] = list(range(self.n_inputs))

        for layer in self.layers:
            gates = layer.mask.hard_mask()
            candidate_map = prev_map + skip_map
            layer_signals: List[int] = []
            for j in range(layer.n_neurons):
                wires_local = [i for i in range(layer.n_candidates) if gates[j][i] > 0.5]
                wires_global = [candidate_map[i] for i in wires_local]
                new_position: List[Optional[int]] = [None] * layer.n_candidates
                for pos, cand in enumerate(wires_local):
                    new_position[cand] = pos
                weights: Dict[Tuple[int, ...], float] = {}
                for midx, mon in enumerate(layer.subsets):
                    w = float(layer.weights[j][midx].item())
                    if abs(w) < 1e-9:
                        continue
                    positions = [new_position[g] for g in mon]
                    if any(p is None for p in positions):
                        continue
                    local_mon = tuple(int(p) for p in positions)
                    weights[local_mon] = weights.get(local_mon, 0.0) + w
                op_name, modulus, residue = layer.candidate_ops[layer.op_scores.argmax(dim=-1)[j]]
                d_neuron = DiscreteNeuron(
                    name=layer.names[j],
                    inputs=list(wires_global),
                    weights=weights,  # type: ignore[arg-type]
                    bias=float(layer.bias[j].item()),  # type: ignore[arg-type]
                    role="output" if layer is self.layers[-1] else "hidden",
                    op=("thr" if modulus == 0 else "mod"),
                    modulus=(modulus if modulus else 2),
                    residue=residue,
                )
                layer_signals.append(circuit.add_neuron(d_neuron))
            prev_map = layer_signals
        circuit.outputs = list(prev_map)
        circuit.output_names = list(self.output_names)
        return circuit

    def to_discrete_circuit(self) -> DiscreteCircuit:
        from neural_circuits.synthesis.mixed_discretization import discretize_mixed_circuit

        return discretize_mixed_circuit(self)

    def describe(self) -> Dict[str, Any]:
        return {
            "n_inputs": self.n_inputs,
            "n_outputs": self.n_outputs,
            "hidden_sizes": list(self.hidden_sizes),
            "max_degree": self.max_degree,
            "layers": [
                {
                    "n_neurons": layer.n_neurons,
                    "n_candidates": layer.n_candidates,
                    "n_monomials": layer.n_monomials,
                    "selected_ops": layer.selected_op_specs(),
                    "wire_count": int(layer.mask.n_open()),
                }
                for layer in self.layers
            ],
        }


def SpecForUI(specs: List[Tuple[str, int, int]]) -> List[str]:
    """Human readable op names for logs/UI."""
    return [s[0] for s in specs]
