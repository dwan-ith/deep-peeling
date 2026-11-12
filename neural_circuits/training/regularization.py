"""
Regularisation for complexity-aware training.

Plain $L_1$ on weights encourages sparse coefficients but says nothing about
*which* kind of term should be preferred.  The project therefore uses a
small family of penalties that make the objective match the research
question ("compute this function with the simplest possible circuit"):

``l1``            -- sparsity over monomials;
``degree``        -- extra penalty proportional to ``|S| - 1``, so higher
                     order interactions are more expensive than linear ones;
``group``         -- group sparsity over whole degree levels (a level is
                     either used or not);
``l0``            -- number of open wires, via the hard-concrete relaxation.

Group sparsity is what actually implements "discover that majority needs only
linear computation": with a group penalty on degree-2 terms, the optimiser
can switch a whole level off instead of leaving many small non-zero weights
behind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Sequence

import torch

__all__ = [
    "RegularizationConfig",
    "l1_penalty",
    "degree_penalty",
    "group_l1_penalty",
    "hard_concrete_l0",
    "monomial_degree_tensor",
]


@dataclass
class RegularizationConfig:
    """Weights of the individual regularisation terms."""

    l1: float = 0.01
    l2: float = 0.001
    degree: float = 0.0
    group: float = 0.0
    l0: float = 0.0

    def total(self, terms: Dict[str, torch.Tensor]) -> torch.Tensor:
        out = torch.zeros(())
        for name, value in terms.items():
            weight = getattr(self, name, 0.0)
            if weight:
                out = out + weight * value
        return out


def l1_penalty(weights: torch.Tensor) -> torch.Tensor:
    """Sum of absolute coefficients."""
    return torch.sum(torch.abs(weights))


def degree_penalty(weights: torch.Tensor, degrees: torch.Tensor) -> torch.Tensor:
    """Degree-weighted $L_1$: a degree-``k`` monomial costs ``k - 1`` extra."""
    return torch.sum((degrees - 1).clamp(min=0) * torch.abs(weights))


def group_l1_penalty(weights: torch.Tensor, degrees: torch.Tensor) -> torch.Tensor:
    """Group sparsity over degree levels.

    Each degree level contributes the $L_2$ norm of its coefficients, so the
    optimiser can switch an entire level off.
    """
    if weights.numel() == 0:
        return torch.zeros(())
    total = torch.zeros(())
    for d in torch.unique(degrees):
        mask = degrees == d
        total = total + torch.sqrt(torch.sum(weights[mask] ** 2) + 1e-12)
    return total


def hard_concrete_l0(logits: torch.Tensor, gamma: float = -0.1, zeta: float = 1.0,
                      beta: float = 2.0 / 3.0) -> torch.Tensor:
    """Expected number of open wires for a hard-concrete relaxation."""
    return torch.sum(torch.sigmoid(logits - beta * math.log(-gamma / zeta)))


def monomial_degree_tensor(subsets: Sequence[Sequence[int]], like: torch.Tensor) -> torch.Tensor:
    """Tensor of monomial degrees matching the dtype/device of ``like``."""
    return torch.tensor(
        [float(len(s)) for s in subsets], dtype=like.dtype, device=like.device
    )
