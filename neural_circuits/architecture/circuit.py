"""
Circuit architectures.

Two architectures are provided, and they are deliberately kept side by side
because their comparison *is* the central experiment of the project:

``MultiOutputNeuralCircuit``
    The baseline: one polynomial unit per output bit, each reading the
    original inputs.  No intermediate computation is shared or reused.

``CompositionalNeuralCircuit``
    The research contribution: a multi-layer network in which every neuron
    computes a polynomial over the outputs of *earlier neurons*.  Wiring is
    learned, intermediate results are reused across outputs, and the whole
    thing is reduced afterwards to an exact, verified circuit.

Both can be exported to the unified
:class:`~neural_circuits.architecture.topology.DiscreteCircuit` form.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from neural_circuits.architecture.connections import build_mask
from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron
from neural_circuits.neurons.polynomial import (
    PolynomialNeuron,
    get_multilinear_subsets,
    train_polynomial_circuit,
)

Monomial = Tuple[int, ...]

__all__ = [
    "MultiOutputNeuralCircuit",
    "CompositionalNeuralCircuit",
    "StandardMLP",
    "LinearPerceptron",
    "PolynomialLayer",
]


# --------------------------------------------------------------------------- #
# baselines
# --------------------------------------------------------------------------- #
class LinearPerceptron(nn.Module):
    """Single linear perceptron baseline (the Minsky & Papert limit)."""

    def __init__(self, n_inputs: int, n_outputs: int):
        super().__init__()
        self.fc = nn.Linear(n_inputs, n_outputs)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc(X))

    def forward_discrete(self, X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return (self.fc(X) > 0).float()


class StandardMLP(nn.Module):
    """Standard two-layer MLP baseline (linear units + ReLU)."""

    def __init__(self, n_inputs: int, n_hidden: int, n_outputs: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_outputs),
            nn.Sigmoid(),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X)

    def forward_discrete(self, X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return (self.net(X) > 0.5).float()


# --------------------------------------------------------------------------- #
# direct multi-output circuit (baseline)
# --------------------------------------------------------------------------- #
class MultiOutputNeuralCircuit(nn.Module):
    """One polynomial unit per output bit, all reading the original inputs.

    This is the "learn a formula" baseline: it cannot reuse an intermediate
    computation, because no output is ever fed to another unit.
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        max_degree: Optional[int] = None,
        input_names: Optional[Sequence[str]] = None,
        output_names: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.input_names = list(input_names) if input_names else [f"in_{i}" for i in range(n_inputs)]
        self.output_names = (
            list(output_names) if output_names else [f"out_{j}" for j in range(n_outputs)]
        )
        self.neurons = nn.ModuleList(
            [
                PolynomialNeuron(
                    n_inputs=n_inputs,
                    max_degree=max_degree,
                    var_names=self.input_names,
                )
                for _ in range(n_outputs)
            ]
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        outs = [neuron(X).unsqueeze(1) for neuron in self.neurons]
        return torch.cat(outs, dim=1)

    def forward_discrete(self, X: torch.Tensor) -> torch.Tensor:
        outs = [neuron.forward_discrete(X).unsqueeze(1) for neuron in self.neurons]
        return torch.cat(outs, dim=1)

    def train_circuit(
        self,
        X_train: torch.Tensor,
        Y_train: torch.Tensor,
        epochs: int = 400,
        lr: float = 0.05,
        lambda_l1: float = 0.01,
    ) -> Dict[str, Any]:
        """Train each output unit independently from a random initialisation."""
        results: Dict[str, Any] = {}
        for j in range(self.n_outputs):
            name = self.output_names[j]
            y_j = Y_train[:, j]
            model, hist = train_polynomial_circuit(
                X_train=X_train,
                Y_train=y_j,
                n_inputs=self.n_inputs,
                max_degree=self.neurons[j].max_degree,
                var_names=self.input_names,
                epochs=epochs,
                lr=lr,
                lambda_l1=lambda_l1,
            )
            self.neurons[j] = model
            results[name] = hist
        return results

    def get_circuit_summary(self) -> List[Dict[str, Any]]:
        summary = []
        for j in range(self.n_outputs):
            neuron = self.neurons[j]
            summary.append(
                {
                    "output_name": self.output_names[j],
                    "symbolic_expr": neuron.get_symbolic_expression(),
                    "boolean_ring": neuron.get_boolean_ring_form(),
                    "discrete_bias": neuron.discrete_bias,
                    "active_terms": neuron.active_terms(),
                    "active_degree": neuron.active_degree(),
                }
            )
        return summary

    def to_discrete_circuit(self) -> DiscreteCircuit:
        """Export to the unified exact representation."""
        circuit = DiscreteCircuit.empty(self.n_inputs, self.input_names)
        for j, neuron in enumerate(self.neurons):
            weights = {
                tuple(m): int(round(w))
                for m, w in neuron.discrete_weights.items()
                if abs(w) > 1e-9
            }
            d_neuron = DiscreteNeuron(
                name=self.output_names[j],
                inputs=list(range(self.n_inputs)),
                weights=weights,
                bias=int(round(neuron.discrete_bias)),
                role="output",
            )
            circuit.add_neuron(d_neuron)
        circuit.outputs = [circuit.n_inputs + j for j in range(self.n_outputs)]
        circuit.output_names = list(self.output_names)
        return circuit


# --------------------------------------------------------------------------- #
# compositional circuit (the research contribution)
# --------------------------------------------------------------------------- #
class PolynomialLayer(nn.Module):
    """A layer of polynomial units over the previous layer's signals.

    Every unit has a *bounded fan-in*: it selects at most ``fan_in`` of the
    candidate signals (the previous layer's outputs plus, optionally, the
    raw inputs) and computes its polynomial over exactly those.  The
    selection is learned -- it is a top-``k`` over per-wire scores with a
    straight-through gradient -- and the fan-in bound is what keeps the
    polynomial of each unit small no matter how wide the layer above is.

    When ``include_inputs`` is set, the original inputs are offered to every
    layer as well.  Without this, a unit can only ever see the outputs of
    the previous layer, which makes a *stratified* circuit: an adder whose
    second stage needs both the carry produced in stage one *and* the
    original operand bits is simply not expressible.  Real circuits fan the
    inputs out to every stage, and so does this one.
    """

    def __init__(
        self,
        n_prev: int,
        n_neurons: int,
        max_degree: int,
        init_gate_logit: float = 2.0,
        name_prefix: str = "h",
        gate_mode: str = "topk",
        max_fan_in: Optional[int] = None,
        n_skip: int = 0,
    ):
        super().__init__()
        self.n_prev = n_prev
        self.n_skip = int(n_skip)
        self.n_candidates = n_prev + self.n_skip
        self.n_neurons = n_neurons
        self.max_degree = max(1, min(max_degree, max(1, self.n_candidates)))
        self.fan_in = max(1, min(int(max_fan_in or self.n_candidates), self.n_candidates))
        # The polynomial is evaluated over *all* candidate wires and the gate
        # decides which of them are actually present.  Keeping the monomial
        # structure over the full candidate set is what lets the
        # straight-through gradient reach the scores of wires that are
        # currently closed -- otherwise a closed wire could never reopen.
        self.subsets: List[Monomial] = get_multilinear_subsets(self.n_candidates, self.max_degree)
        self.n_monomials = len(self.subsets)

        logits = torch.full((n_neurons, self.n_candidates), float(init_gate_logit))
        # small random spread so the neurons start with different preferences
        logits = logits + torch.randn_like(logits) * 0.5
        self.mask = build_mask(gate_mode, logits, max_fan_in=self.fan_in)
        self.bias = nn.Parameter(torch.randn(n_neurons) * 0.1)
        self.weights = nn.Parameter(torch.randn(n_neurons, self.n_monomials) * 0.2)
        self.names = [f"{name_prefix}{i}" for i in range(n_neurons)]

    # -- selection ---------------------------------------------------------- #
    def selected(self) -> torch.Tensor:
        """``(n_neurons, fan_in)`` indices of the selected candidate wires."""
        return self.mask.scores.topk(self.fan_in, dim=1).indices

    def monomial_matrix(self, X: torch.Tensor) -> torch.Tensor:
        """``(B, n_monomials)`` monomial values for one unit's inputs."""
        B = X.shape[0]
        M = torch.empty((B, self.n_monomials), dtype=X.dtype, device=X.device)
        for idx, subset in enumerate(self.subsets):
            term = X[:, subset[0]]
            for i in subset[1:]:
                term = term * X[:, i]
            M[:, idx] = term
        return M

    def _gate_products(self, gates: torch.Tensor) -> torch.Tensor:
        """``(n_neurons, n_monomials)`` products of the gate values per monomial.

        Because the gate values are binary, masking an input multiplies
        every monomial containing it by zero.  Factoring the mask out of the
        monomial lets the (expensive) monomial matrix be computed **once**
        per layer instead of once per neuron.
        """
        gp = torch.empty(
            (self.n_neurons, self.n_monomials), dtype=gates.dtype, device=gates.device
        )
        for idx, subset in enumerate(self.subsets):
            prod = gates[:, subset[0]]
            for i in subset[1:]:
                prod = prod * gates[:, i]
            gp[:, idx] = prod
        return gp

    def preactivations(
        self, H: torch.Tensor, force_open: bool = False
    ) -> torch.Tensor:
        """``(B, n_neurons)`` pre-activations of the layer."""
        if force_open:
            gates = torch.ones_like(self.mask.hard_mask())
        else:
            gates = self.mask()
        M = self.monomial_matrix(H)
        gp = self._gate_products(gates)
        zs = []
        for j in range(self.n_neurons):
            Mj = M * gp[j].unsqueeze(0)
            zs.append(Mj @ self.weights[j] + self.bias[j])
        return torch.stack(zs, dim=1)

    def forward(
        self,
        H: torch.Tensor,
        beta: float = 1.0,
        force_open: bool = False,
        hard: bool = False,
    ) -> torch.Tensor:
        """``H`` is ``(B, n_candidates)``; returns ``(B, n_neurons)`` in ``[0, 1]``.

        With ``hard=True`` the forward value is the *threshold* itself, with
        the gradient of a smoothed version.  That makes the training path
        identical to the discrete path that is extracted and verified at the
        end -- the circuit that is trained is the circuit that is checked.
        """
        z = self.preactivations(H, force_open=force_open)
        if not hard:
            return torch.sigmoid(beta * z)
        soft = torch.sigmoid(beta * z)
        return (z > 0).to(z.dtype) + soft - soft.detach()

    def l0_penalty(self) -> torch.Tensor:
        return self.mask.l0_penalty()

    def open_wires(self, j: int) -> List[int]:
        """Candidate indices wired into unit ``j``."""
        gates = self.mask.hard_mask()[j]
        return [i for i in range(self.n_candidates) if gates[i] > 0.5]


class CompositionalNeuralCircuit(nn.Module):
    """A multi-layer circuit whose neurons consume other neurons' outputs.

    Parameters
    ----------
    n_inputs, n_outputs:
        Interface sizes.
    hidden_sizes:
        Number of neurons in each hidden layer.  An empty tuple gives a
        single output layer directly over the inputs.
    max_degree:
        Maximum polynomial degree *per neuron*.
    lambda_l1, lambda_l2, lambda_l0:
        Regularisation: monomial sparsity, weight decay, and connection
        sparsity (number of open wires).
    init_gate_logit:
        Initial logit of every candidate wire (positive = mostly open).
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        hidden_sizes: Sequence[int] = (4,),
        max_degree: int = 2,
        input_names: Optional[Sequence[str]] = None,
        output_names: Optional[Sequence[str]] = None,
        lambda_l1: float = 0.05,
        lambda_l2: float = 1e-4,
        lambda_l0: float = 0.0,
        init_gate_logit: float = 2.0,
        max_fan_in: Optional[int] = None,
        gate_mode: str = "topk",
        warmup_epochs: int = 0,
        default_fan_in: int = 4,
        include_inputs: bool = True,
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
        self.lambda_l1 = lambda_l1
        self.lambda_l2 = lambda_l2
        self.lambda_l0 = lambda_l0
        self.max_fan_in = max_fan_in
        self.gate_mode = gate_mode
        self.warmup_epochs = int(warmup_epochs)
        self.default_fan_in = int(default_fan_in)

        layers: List[PolynomialLayer] = []
        prev = self.n_inputs
        for k, size in enumerate(self.hidden_sizes):
            # The first layer already reads the raw inputs, so it needs no
            # skip connection -- offering them twice would give two
            # candidate wires for the same signal.
            skip = self.n_inputs if (self.include_inputs and k > 0) else 0
            layers.append(
                PolynomialLayer(
                    prev,
                    size,
                    self.max_degree,
                    init_gate_logit,
                    name_prefix=f"h{k}_",
                    gate_mode=gate_mode,
                    max_fan_in=max_fan_in or min(prev + skip, self.default_fan_in),
                    n_skip=skip,
                )
            )
            prev = size
        layers.append(
            PolynomialLayer(
                prev,
                self.n_outputs,
                self.max_degree,
                init_gate_logit,
                name_prefix="out_",
                gate_mode=gate_mode,
                max_fan_in=max_fan_in or min(prev + skip, self.default_fan_in),
                n_skip=skip,
            )
        )
        self.layers = nn.ModuleList(layers)

    def forward_discrete(self, X: torch.Tensor) -> torch.Tensor:
        """Exact discrete forward pass using the extracted binary gates."""
        with torch.no_grad():
            h = X
            for layer in self.layers:
                gates = layer.mask.hard_mask()
                M = layer.monomial_matrix(self._layer_inputs(h, X))
                gp = layer._gate_products(gates)
                outs = []
                for j in range(layer.n_neurons):
                    Mj = M * gp[j].unsqueeze(0)
                    z = Mj @ layer.weights[j] + layer.bias[j]
                    outs.append((z > 0).float())
                h = torch.stack(outs, dim=1)
            return h

    # -- regularisation ----------------------------------------------------- #
    def l0_penalty(self) -> torch.Tensor:
        total = torch.zeros(())
        for layer in self.layers:
            total = total + layer.l0_penalty()
        return total

    def monomial_l1(self) -> torch.Tensor:
        total = torch.zeros(())
        for layer in self.layers:
            total = total + torch.sum(torch.abs(layer.weights))
        return total

    def n_monomial_weights(self) -> int:
        return sum(layer.weights.numel() for layer in self.layers)

    def monomial_l1_normalized(self) -> torch.Tensor:
        """Mean absolute coefficient (scale-free sparsity pressure).

        An *unnormalised* $L_1$ penalty is a trap: its gradient per weight
        is constant, so on a deeper network -- which simply has more
        weights -- it overwhelms the task gradient and collapses the
        network to a constant output.  Normalising by the number of weights
        makes the penalty scale-free.
        """
        n = self.n_monomial_weights()
        if n == 0:
            return torch.zeros(())
        return self.monomial_l1() / float(n)

    def monomial_l2(self) -> torch.Tensor:
        total = torch.zeros(())
        for layer in self.layers:
            total = total + torch.sum(layer.weights ** 2)
        return total

    # -- training ----------------------------------------------------------- #
    def _layer_inputs(self, h: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """Concatenate the previous layer's signals with the raw inputs."""
        if self.include_inputs:
            return torch.cat([h, X], dim=1)
        return h

    def _preactivations(
        self, X: torch.Tensor, beta: float = 1.0, force_open: bool = False, hard: bool = False
    ) -> torch.Tensor:
        """Pre-activations of every output unit (before the sigmoid)."""
        h = X
        for layer in self.layers:
            z = layer.preactivations(self._layer_inputs(h, X), force_open=force_open)
            if hard:
                soft = torch.sigmoid(beta * z)
                h = (z > 0).to(z.dtype) + soft - soft.detach()
            else:
                h = torch.sigmoid(beta * z)
        return h

    def forward(
        self, X: torch.Tensor, beta: float = 1.0, force_open: bool = False, hard: bool = False
    ) -> torch.Tensor:
        """Returns ``(B, n_outputs)`` relaxed outputs."""
        h = X
        for layer in self.layers:
            h = layer(
                self._layer_inputs(h, X),
                beta=beta,
                force_open=force_open,
                hard=hard,
            )
        return h

    def train_circuit(
        self,
        X_train: torch.Tensor,
        Y_train: torch.Tensor,
        epochs: int = 400,
        lr: float = 0.05,
        lambda_l1: Optional[float] = None,
        lambda_l2: Optional[float] = None,
        lambda_l0: Optional[float] = None,
        verbose: bool = False,
        on_epoch: Optional[Callable[[int, Dict[str, Any]], None]] = None,
        sample_every: int = 10,
        warmup_epochs: Optional[int] = None,
        reg_ramp: float = 0.5,
        reg_start: float = 0.5,
        loss: str = "bce",
        margin: float = 1.0,
        hard_forward: bool = False,
        beta_max: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Train the compositional circuit from a random initialisation.

        ``loss="hinge"`` (the default) optimises the *discrete* objective
        directly: a margin loss on the pre-activation, which asks the sign of
        ``z`` to match the label.  Cross-entropy on a sigmoid is a smoother
        surrogate but it spends most of its gradient budget on values that
        are already classified correctly, and it plateaus at a few percent of
        misclassified rows -- which is fatal when the requirement is *exact*
        equivalence.  ``loss="bce"`` selects the surrogate instead.

        ``warmup_epochs`` keeps every wire open while the polynomial
        coefficients learn.  Without it the gate logits can saturate at zero
        before the task has a gradient to give, and the network collapses to
        a constant.

        ``reg_ramp`` ramps the sparsity penalties in linearly over the first
        fraction of training.  Applying them from the first step is harmful:
        the penalty gradient on a randomly initialised network is larger than
        the task gradient, and the network collapses to a constant output
        before it ever learns.
        """
        if lambda_l1 is not None:
            self.lambda_l1 = lambda_l1
        if lambda_l2 is not None:
            self.lambda_l2 = lambda_l2
        if lambda_l0 is not None:
            self.lambda_l0 = lambda_l0
        warmup = self.warmup_epochs if warmup_epochs is None else int(warmup_epochs)
        ramp_epochs = max(1, int(reg_ramp * epochs))
        reg_start_epoch = int(reg_start * epochs)
        if beta_max is None:
            # Sharp sigmoids are good for shallow circuits (they make the
            # relaxed output close to the discrete one) but they kill the
            # gradient of a deep one.  Scale the sharpness with the depth.
            beta_max = 10.0 if len(self.layers) <= 2 else 3.0

        Y = Y_train if Y_train.dim() > 1 else Y_train.unsqueeze(-1)
        optimizer = optim.Adam(self.parameters(), lr=lr)
        bce = nn.BCELoss()
        sign = 2.0 * Y - 1.0

        history: Dict[str, Any] = {
            "epoch": [],
            "loss": [],
            "bce": [],
            "accuracy": [],
            "open_wires": [],
            "depth": [],
        }

        for epoch in range(epochs):
            self.train()
            optimizer.zero_grad()
            beta = 1.0 + (beta_max - 1.0) * (epoch / max(1, epochs))
            force_open = epoch < warmup
            # the sparsity pressure is switched on only once the task has
            # started to be solved, and it is normalised by the number of
            # weights so that it does not grow with the depth of the network
            reg_scale = min(1.0, max(0.0, (epoch + 1 - reg_start_epoch) / ramp_epochs))

            if loss == "hinge":
                z = self._preactivations(
                    X_train, beta=beta, force_open=force_open, hard=hard_forward
                )
                loss_task = torch.clamp(margin - sign * z, min=0.0).mean()
                with torch.no_grad():
                    loss_bce_val = float(bce(torch.sigmoid(beta * z), Y).item())
            else:
                preds = self.forward(
                    X_train,
                    beta=beta,
                    force_open=force_open,
                    hard=hard_forward,
                )
                loss_bce = bce(preds, Y)
                loss_task = loss_bce
                loss_bce_val = float(loss_bce.item())

            total = (
                loss_task
                + reg_scale * self.lambda_l1 * self.monomial_l1_normalized()
                + reg_scale * self.lambda_l2 * self.monomial_l2()
                + reg_scale * self.lambda_l0 * self.l0_penalty()
            )
            total.backward()
            optimizer.step()

            with torch.no_grad():
                disc = self.forward_discrete(X_train)
                accuracy = (disc == Y).float().mean().item()

            if epoch % sample_every == 0 or epoch == epochs - 1:
                history["epoch"].append(epoch)
                history["loss"].append(float(total.item()))
                history["bce"].append(loss_bce_val)
                history["accuracy"].append(accuracy)
                history["open_wires"].append(
                    sum(layer.mask.n_open() for layer in self.layers)
                )
                history["depth"].append(len(self.layers))
                if on_epoch is not None:
                    on_epoch(
                        epoch,
                        {
                            "loss": float(total.item()),
                            "accuracy": accuracy,
                            "open_wires": history["open_wires"][-1],
                            "bce": loss_bce_val,
                        },
                    )
                if verbose:
                    print(
                        f"Epoch {epoch:4d} | Loss: {total.item():.4f} | "
                        f"BCE: {loss_bce_val:.4f} | Acc: {accuracy * 100:.1f}%"
                    )
                if accuracy == 1.0 and epoch > 100:
                    break

        with torch.no_grad():
            disc = self.forward_discrete(X_train)
            history["final_accuracy"] = (disc == Y).float().mean().item()
        return history

    # -- export ------------------------------------------------------------- #
    def to_real_circuit(self) -> DiscreteCircuit:
        """Export the trained network, keeping the real-valued coefficients.

        The topology (which neurons exist, which wires connect them) is the
        *learned* part; the coefficients are still continuous.  Use
        :func:`neural_circuits.synthesis.discretization.discretize_circuit`
        to turn them into exact integers.
        """
        circuit = DiscreteCircuit.empty(self.n_inputs, self.input_names)
        # ``prev_map`` maps a *local* position in the previous layer to the
        # corresponding global signal index.  The raw inputs are appended to
        # the candidate list of every layer when ``include_inputs`` is set.
        prev_map: List[int] = list(range(self.n_inputs))
        skip_map: List[int] = list(range(self.n_inputs))

        for layer in self.layers:
            gates = layer.mask.hard_mask()
            candidate_map = prev_map + skip_map
            layer_signals: List[int] = []
            for j in range(layer.n_neurons):
                wires_local = [
                    i for i in range(layer.n_candidates) if gates[j][i] > 0.5
                ]
                wires_global = [candidate_map[i] for i in wires_local]
                # ``new_position`` is indexed by *candidate* position (not by
                # global signal), so that two candidates carrying the same
                # signal keep distinct local positions.
                new_position: List[Optional[int]] = [None] * layer.n_candidates
                for pos, cand in enumerate(wires_local):
                    new_position[cand] = pos
                weights: Dict[Monomial, float] = {}
                for midx, mon in enumerate(layer.subsets):
                    w = float(layer.weights[j][midx].item())
                    if abs(w) < 1e-9:
                        continue
                    positions = [new_position[g] for g in mon]
                    if any(p is None for p in positions):
                        continue
                    local_mon = tuple(int(p) for p in positions)
                    weights[local_mon] = weights.get(local_mon, 0.0) + w
                d_neuron = DiscreteNeuron(
                    name=layer.names[j],
                    inputs=list(wires_global),
                    weights=weights,  # type: ignore[arg-type]
                    bias=float(layer.bias[j].item()),  # type: ignore[arg-type]
                    role="output" if layer is self.layers[-1] else "hidden",
                )
                layer_signals.append(circuit.add_neuron(d_neuron))
            prev_map = layer_signals

        circuit.outputs = list(prev_map)
        circuit.output_names = list(self.output_names)
        return circuit

    def to_discrete_circuit(self) -> DiscreteCircuit:
        """Export the trained network as an *exact* integer circuit.

        The continuous coefficients are replaced by integers that reproduce
        the trained network's behaviour exactly (the sign of every
        pre-activation is preserved on every input).  The result still has
        to be verified against the specification -- see
        :mod:`neural_circuits.verification`.
        """
        from neural_circuits.synthesis.discretization import (
            Z3_AVAILABLE,
            discretize_circuit,
        )

        real = self.to_real_circuit()
        if Z3_AVAILABLE:
            circuit, _report = discretize_circuit(real)
            return circuit
        for neuron in real.neurons:
            neuron.weights = {m: int(round(c)) for m, c in neuron.weights.items()}  # type: ignore[union-attr]
            neuron.bias = int(round(float(neuron.bias)))  # type: ignore[arg-type]
        return real

    def describe(self) -> Dict[str, Any]:
        return {
            "n_inputs": self.n_inputs,
            "n_outputs": self.n_outputs,
            "hidden_sizes": list(self.hidden_sizes),
            "max_degree": self.max_degree,
            "gate_mode": self.gate_mode,
            "layers": [
                {
                    "n_neurons": layer.n_neurons,
                    "n_prev": layer.n_prev,
                    "open_wires": layer.mask.n_open(),
                    "candidate_wires": layer.n_neurons * layer.n_prev,
                    "n_monomials": layer.n_monomials,
                }
                for layer in self.layers
            ],
        }
