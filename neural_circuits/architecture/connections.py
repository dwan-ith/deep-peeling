"""
Learnable connectivity.

The compositional architecture needs to decide *which* wires exist.  A fully
unrestricted architecture search explodes immediately, so the project uses a
bounded but learnable search space:

* a fixed number of neurons per layer;
* a fixed maximum polynomial degree per neuron;
* a learnable gate on every candidate wire;
* an L0 (hard-concrete flavoured) penalty that pushes unnecessary wires to
  exactly zero;
* straight-through gradients so the *forward* pass uses a binary decision
  that is identical to the one extracted at the end of training.

Two failure modes had to be designed around:

**Dead zones.**  A straight-through gate whose probability has saturated at
zero receives no gradient and can never reopen.  The mitigation is a warm-up
phase in which every wire is forced open while the polynomial coefficients
learn, so that the gate logits are only asked to make decisions once the
task has a gradient to give.

**Structure vs. function.**  Sparsity pressure on the gates and exactness
pressure on the function pull in different directions.  The pipeline
resolves this by keeping the *learned* topology conservative and letting the
exactness-preserving reduction (:mod:`neural_circuits.architecture.pruning`)
remove what is provably unnecessary -- a removal that is checked against the
specification rather than against a penalty.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

__all__ = ["HardConcreteMask", "TopKMask", "build_mask"]

STRAIGHT_THROUGH_GATE = True


class HardConcreteMask(nn.Module):
    """A learnable binary mask over a ``(n_to, n_from)`` matrix of wires.

    Parameters
    ----------
    logits:
        Initial gate logits (shape ``(n_to, n_from)``).
    gamma, zeta:
        Standard hard-concrete stretch parameters.  ``gamma`` is negative so
        that a gate can be pushed *below* zero and clipped to exactly zero.
    beta:
        Temperature of the relaxation.
    """

    def __init__(
        self,
        logits: torch.Tensor,
        gamma: float = -0.1,
        zeta: float = 1.0,
        beta: float = 2.0 / 3.0,
    ):
        super().__init__()
        self.logits = nn.Parameter(logits.clone())
        self.log_alpha = nn.Parameter(torch.tensor(math.log(-gamma)))
        self.gamma = float(gamma)
        self.zeta = float(zeta)
        self.beta = float(beta)

    # -- gate value --------------------------------------------------------- #
    def probabilities(self) -> torch.Tensor:
        """Deterministic gate probability in ``[0, 1]``."""
        p = torch.sigmoid(self.logits)
        stretched = p * (self.zeta - self.gamma) + self.gamma
        return stretched.clamp(0.0, 1.0)

    def hard_mask(self) -> torch.Tensor:
        """Binary decision used by the forward pass *and* by extraction."""
        return (self.probabilities() > 0.5).to(self.logits.dtype)

    def forward(self) -> torch.Tensor:
        """Binary mask with a straight-through gradient."""
        p = self.probabilities()
        hard = (p > 0.5).to(p.dtype)
        return hard + p - p.detach()

    # -- regularisation ----------------------------------------------------- #
    def l0_penalty(self) -> torch.Tensor:
        """Expected L0 norm of the gates (number of open wires)."""
        return torch.sum(
            torch.sigmoid(self.logits - self.beta * math.log(-self.gamma / self.zeta))
        )

    def n_open(self) -> int:
        """Number of wires that survive extraction."""
        return int((self.probabilities() > 0.5).sum().item())

    def sparsity(self) -> float:
        total = self.logits.numel()
        return 1.0 - (self.n_open() / total if total else 1.0)


class TopKMask(nn.Module):
    """Per-neuron selection of at most ``k`` incoming wires.

    Unlike a thresholded gate this has no dead zone: the scores of the
    wires that are currently closed still receive a softmax gradient, so a
    closed wire can overtake an open one.  It also bounds the fan-in
    explicitly, which keeps the polynomial of each unit small.
    """

    def __init__(self, scores: torch.Tensor, k: int, temperature: float = 1.0):
        super().__init__()
        self.scores = nn.Parameter(scores.clone())
        self.n_from = scores.shape[1]
        self.k = max(1, min(int(k), self.n_from))
        self.temperature = float(temperature)

    def hard_mask(self) -> torch.Tensor:
        idx = self.scores.topk(self.k, dim=1).indices
        mask = torch.zeros_like(self.scores)
        return mask.scatter(1, idx, 1.0)

    def forward(self) -> torch.Tensor:
        hard = self.hard_mask()
        soft = torch.softmax(self.scores / self.temperature, dim=1) * self.n_from
        return hard + soft - soft.detach()

    def l0_penalty(self) -> torch.Tensor:
        return torch.full((), float(self.k * self.scores.shape[0]))

    def n_open(self) -> int:
        return int(self.hard_mask().sum().item())

    def sparsity(self) -> float:
        total = self.scores.numel()
        return 1.0 - (self.n_open() / total if total else 1.0)


def build_mask(
    mode: str,
    logits: torch.Tensor,
    max_fan_in: Optional[int] = None,
    temperature: float = 1.0,
) -> nn.Module:
    """Factory for the two gate mechanisms."""
    if mode == "topk":
        k = max_fan_in if max_fan_in else logits.shape[1]
        return TopKMask(logits, k=k, temperature=temperature)
    if mode == "hard_concrete":
        return HardConcreteMask(logits)
    raise ValueError(f"unknown gate mode '{mode}' (expected 'topk' or 'hard_concrete')")
