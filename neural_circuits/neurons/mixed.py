"""
Mixed algebraic units -- the engine of the intended architecture.

Each unit computes a sparse integer-polynomial over its candidate inputs

    P(x) = bias + sum_S w_S prod_{i in S} x_i

and then applies *one* of several predicates:

    THR             y = 1[P(x) > 0]                      (polynomial-threshold)
    MOD-m, r        y = 1[P(x) ≡ r (mod m)]              (modular predicate)

The unit type / modulus / residue are **learned**, per unit, by a
straight-through categorical distribution over a fixed candidate set.  The
soft relaxation of the modular predicate is exact at integer points:

    1[P ≡ r (mod m)] = (1/m) Σ_{k=0}^{m-1} cos(2π k (P − r)/m)   (P ∈ ℤ)

so the training forward pass can be differentiable in both the polynomial
coefficients and the op-selection scores, while the *extracted* circuit is
a discrete, exact network evaluated with the hard predicate.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_circuits.neurons.polynomial import get_multilinear_subsets
from neural_circuits.architecture.connections import build_mask

Monomial = Tuple[int, ...]

#: The op candidates a unit may select.  THR, plus modular predicates
#: restricted to small moduli (2, 3, 5, 7) -- the interesting periodic
#: structure and the simplest testbed for modulus selection.
DEFAULT_CANDIDATE_OPS: List[Tuple[str, int, int]] = [("thr", 0, 0)] + [
    (f"mod{m}_r{r}", m, r) for m in (2, 3, 5, 7) for r in range(m)
]


class MixedAlgebraicLayer(nn.Module):
    """A layer of mixed threshold / modular units over earlier signals."""

    def __init__(
        self,
        n_prev: int,
        n_neurons: int,
        max_degree: int,
        candidate_ops: Sequence[Tuple[str, int, int]] = DEFAULT_CANDIDATE_OPS,
        init_gate_logit: float = 2.0,
        name_prefix: str = "h",
        gate_mode: str = "topk",
        max_fan_in: Optional[int] = None,
        n_skip: int = 0,
        op_temperature: float = 1.0,
    ):
        super().__init__()
        self.n_prev = n_prev
        self.n_skip = int(n_skip)
        self.n_candidates = n_prev + self.n_skip
        self.n_neurons = n_neurons
        self.max_degree = max(1, min(max_degree, max(1, self.n_candidates)))
        self.fan_in = max(1, min(int(max_fan_in or self.n_candidates), self.n_candidates))
        self.subsets: List[Monomial] = get_multilinear_subsets(self.n_candidates, self.max_degree)
        self.n_monomials = len(self.subsets)

        self.candidate_ops = list(candidate_ops)
        self.n_ops = len(self.candidate_ops)

        logits = torch.full((n_neurons, self.n_candidates), float(init_gate_logit))
        logits = logits + torch.randn_like(logits) * 0.5
        self.mask = build_mask(gate_mode, logits, max_fan_in=self.fan_in)
        self.bias = nn.Parameter(torch.randn(n_neurons) * 0.1)
        self.weights = nn.Parameter(torch.randn(n_neurons, self.n_monomials) * 0.2)

        # per-unit op-type scores, as a one-hot-ish categorical in training.
        # Initialise THR (index 0) heavily: most units start as THR and only
        # migrate to a modular predicate if the task gradient pulls them there.
        self.op_scores = nn.Parameter(torch.zeros(n_neurons, self.n_ops))
        with torch.no_grad():
            self.op_scores[:, 0] = 4.0
            self.op_scores.add_(torch.randn_like(self.op_scores) * 0.1)
        self.op_temperature = float(op_temperature)

        self.names = [f"{name_prefix}{i}" for i in range(n_neurons)]

    # -- structure ---------------------------------------------------------- #
    def selected(self) -> torch.Tensor:
        """``(n_neurons, fan_in)`` indices of the selected candidate wires."""
        return self.mask.scores.topk(self.fan_in, dim=1).indices

    def monomial_matrix(self, X: torch.Tensor) -> torch.Tensor:
        B = X.shape[0]
        M = torch.empty((B, self.n_monomials), dtype=X.dtype, device=X.device)
        for idx, subset in enumerate(self.subsets):
            term = X[:, subset[0]]
            for i in subset[1:]:
                term = term * X[:, i]
            M[:, idx] = term
        return M

    def _gate_products(self, gates: torch.Tensor) -> torch.Tensor:
        gp = torch.empty(
            (self.n_neurons, self.n_monomials), dtype=gates.dtype, device=gates.device
        )
        for idx, subset in enumerate(self.subsets):
            prod = gates[:, subset[0]]
            for i in subset[1:]:
                prod = prod * gates[:, i]
            gp[:, idx] = prod
        return gp

    def preactivations(self, H: torch.Tensor, force_open: bool = False) -> torch.Tensor:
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

    # -- op-type selection -------------------------------------------------- #
    def _soft_indicators(self, z: torch.Tensor) -> torch.Tensor:
        """``(B, n_neurons, n_ops)`` soft predicates for every op candidate."""
        out = []
        for _op, m, r in self.candidate_ops:
            if m == 0:  # THR
                out.append(torch.sigmoid(10.0 * z))
                continue
            # exact Fourier series of the residue-class indicator at integer
            # points: (1/m) * sum_{k} cos(2*pi*k*(z - r)/m), k = 0..m-1
            terms = torch.ones_like(z)
            for k in range(1, m):
                terms = terms + torch.cos(2.0 * math.pi * k * (z - float(r)) / float(m))
            out.append((terms / float(m)).clamp(0.0, 1.0))
        return torch.stack(out, dim=-1)

    def op_mix(self, restrict_to_first_op: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(hard_indicator_mix, soft_probs)`` for the op selection.

        Follows the same straight-through pattern used for the wiring:
        the forward value is the *single chosen* op's indicator, matched
        exactly to the discrete extraction; the gradient flows through the
        softmax relaxaton.

        ``restrict_to_first_op=True`` pins every unit to candidate 0 (THR),
        implementing a curriculum: learn the THR representation first, then
        relax to let units migrate to modular predicates.
        """
        soft = torch.softmax(self.op_scores / self.op_temperature, dim=-1)
        hard_scores = self.op_scores
        if restrict_to_first_op:
            masked = torch.full_like(self.op_scores, -1e9)
            masked[:, 0] = 1.0
            soft = torch.softmax(masked, dim=-1)
            hard = F.one_hot(torch.zeros(self.n_neurons, dtype=torch.long), self.n_ops).to(soft.dtype)
            return hard, soft
        hard = F.one_hot(self.op_scores.argmax(dim=-1), self.n_ops).to(soft.dtype)
        mix = hard + soft - soft.detach()
        return mix, soft

    def selected_op_index(self) -> List[int]:
        """The op candidate each unit chose (hard selection)."""
        return self.op_scores.argmax(dim=-1).tolist()

    def selected_op_specs(self) -> List[Tuple[str, int, int]]:
        return [self.candidate_ops[i] for i in self.selected_op_index()]

    # -- forward ------------------------------------------------------------ #
    def forward(
        self,
        H: torch.Tensor,
        beta: float = 1.0,
        force_open: bool = False,
        hard: bool = False,
        restrict_to_first_op: bool = False,
    ) -> torch.Tensor:
        z = self.preactivations(H, force_open=force_open)
        soft_ops = self._soft_indicators(z)
        mix, _ = self.op_mix(restrict_to_first_op=restrict_to_first_op)
        out = (soft_ops * mix.unsqueeze(0)).sum(-1).clamp(0.0, 1.0)
        if hard:
            return out.detach() + soft_ops.max(dim=-1).values - soft_ops.max(dim=-1).values.detach()
        return out

    def forward_discrete(self, H: torch.Tensor, force_open: bool = False) -> torch.Tensor:
        """Exact discrete forward pass with committed predicates."""
        with torch.no_grad():
            z = self.preactivations(H, force_open=force_open)
            chosen = self.op_scores.argmax(dim=-1)
            out = torch.empty_like(z)
            for j in range(self.n_neurons):
                op, m, r = self.candidate_ops[chosen[j].item()]
                zj = z[:, j]
                if m == 0:
                    out[:, j] = (zj > 0).float()
                else:
                    out[:, j] = ((zj % m) == r).float()
            return out

    # -- regularisation ----------------------------------------------------- #
    def l0_penalty(self) -> torch.Tensor:
        return self.mask.l0_penalty()

    def open_wires(self, j: int) -> List[int]:
        gates = self.mask.hard_mask()[j]
        return [i for i in range(self.n_candidates) if gates[i] > 0.5]
