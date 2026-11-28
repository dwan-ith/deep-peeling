"""
The higher-order polynomial neuron.

A neuron computes a multilinear polynomial over its inputs and thresholds it:

    z(x)  = b + sum_S w_S prod_{i in S} x_i
    y_hat = sigmoid(beta * z(x))     during training
    y     = 1[z(x) > 0]              in the discrete / exact path

Improvements over the original prototype:

* **Selective feature generation.**  The candidate monomial pool is built by
  ranking monomials against the target (via a zeta/Mobius transform over the
  truth table) instead of materialising every subset up front.  Only the
  top-``feature_budget`` candidates are ever allocated.
* **Degree-weighted regularisation.**  Higher degree terms are penalised
  more heavily, so the unit *prefers* a simple computation when one suffices.
* **Honest algebraic forms.**  ``get_boolean_ring_form`` returns a genuine
  algebraic normal form computed from the induced truth table, not a
  pattern-matched label.
* **An exactly preserved modular channel.**  The optional ``MOD`` feature is
  an exact integer remainder of the input sum and therefore survives
  discretisation exactly.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from neural_circuits.algebra.anf import truth_table_to_anf
from neural_circuits.algebra.real_polynomial import RealPolynomial
from neural_circuits.algebra.transformations import (
    truth_table_to_canonical_real,
    truth_table_to_ring,
)

Monomial = Tuple[int, ...]

__all__ = [
    "get_multilinear_subsets",
    "subset_to_str",
    "rank_monomials_against_target",
    "PolynomialNeuron",
    "train_polynomial_circuit",
    "verify_circuit_exhaustive",
    "verify_circuit_z3",
]


# --------------------------------------------------------------------------- #
# feature generation
# --------------------------------------------------------------------------- #
def get_multilinear_subsets(
    n_inputs: int, max_degree: Optional[int] = None
) -> List[Monomial]:
    """All monomials over ``n_inputs`` up to ``max_degree``.

    For Boolean inputs ``x_i**2 == x_i``, so only multilinear terms matter
    and the number of candidates is ``sum_k C(n, k)``.
    """
    if max_degree is None or max_degree > n_inputs:
        max_degree = n_inputs
    max_degree = max(1, int(max_degree))
    subsets: List[Monomial] = []
    for deg in range(1, max_degree + 1):
        for combo in itertools.combinations(range(n_inputs), deg):
            subsets.append(combo)
    return subsets


def subset_to_str(subset: Monomial, var_names: Optional[Sequence[str]] = None) -> str:
    """Format a monomial as ``x0*x1`` (or ``a*b`` with custom names)."""
    names = list(var_names) if var_names else None
    if not subset:
        return "1"
    if names:
        return "*".join(names[i] for i in subset)
    return "*".join(f"x{i}" for i in subset)


def rank_monomials_against_target(
    truth_table: Sequence[int], n_inputs: int, max_degree: int
) -> List[Tuple[Monomial, float]]:
    """Rank monomials by their correlation with the target.

    The correlation of the monomial indicator ``m_S`` with the label ``y`` is

        corr(S) = sum_{x : x_i = 1 for all i in S} (y(x) - mean_y)

    which can be computed for *every* subset with a single zeta transform in
    ``O(n 2**n)`` -- without ever materialising the monomial matrix.  This is
    what makes selective feature generation possible for wide inputs.
    """
    n = n_inputs
    size = 1 << n
    tt = [1 if v else 0 for v in truth_table]
    total = sum(tt)
    mean = total / size if size else 0.0

    # zeta transform: acc[S] = sum_{T subset of S} y(1_T)
    acc = list(tt)
    for i in range(n):
        bit = 1 << (n - 1 - i)
        for m in range(size):
            if m & bit:
                acc[m] += acc[m ^ bit]

    scored: List[Tuple[Monomial, float]] = []
    for mask in range(size):
        support = tuple(i for i in range(n) if mask & (1 << (n - 1 - i)))
        if not support or len(support) > max_degree:
            continue
        count = acc[mask]
        corr = count - len(_cube_cover_mask(mask, n)) * mean
        scored.append((support, corr))
    scored.sort(key=lambda item: (-abs(item[1]), len(item[0]), item[0]))
    return scored


def _cube_cover_mask(mask: int, n: int) -> List[int]:
    free = [i for i in range(n) if not (mask & (1 << (n - 1 - i)))]
    out = []
    for combo in itertools.product([0, 1], repeat=len(free)):
        m = mask
        it = iter(combo)
        for i in free:
            if next(it):
                m |= 1 << (n - 1 - i)
        out.append(m)
    return out


# --------------------------------------------------------------------------- #
# the neuron
# --------------------------------------------------------------------------- #
class PolynomialNeuron(nn.Module):
    """A single higher-order polynomial threshold unit.

    Parameters
    ----------
    n_inputs:
        Number of Boolean inputs.
    max_degree:
        Maximum degree of the candidate monomials.
    var_names:
        Names used when rendering symbolic expressions.
    include_mod_channel:
        Add an exact integer-modulo channel ``sum(x) mod q`` to the
        pre-activation.  The channel is an integer remainder, so it is
        preserved exactly by the discrete path (unlike a periodic feature).
    mod_modulus:
        The modulus ``q`` of the modular channel.
    feature_budget:
        If given, only this many candidate monomials are allocated; the
        remaining candidates are selected by correlation with the target.
    candidate_subsets:
        Explicit candidate set (overrides the automatic generation).
    """

    def __init__(
        self,
        n_inputs: int,
        max_degree: Optional[int] = None,
        var_names: Optional[Sequence[str]] = None,
        include_mod_channel: bool = False,
        mod_modulus: int = 2,
        feature_budget: Optional[int] = None,
        candidate_subsets: Optional[Sequence[Monomial]] = None,
        target_truth_table: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.n_inputs = int(n_inputs)
        self.max_degree = int(max_degree) if max_degree is not None else self.n_inputs
        self.max_degree = max(1, min(self.max_degree, self.n_inputs))
        self.var_names = list(var_names) if var_names else [f"x{i}" for i in range(self.n_inputs)]
        self.include_mod_channel = bool(include_mod_channel)
        self.mod_modulus = max(2, int(mod_modulus))

        if candidate_subsets is not None:
            self.subsets: List[Monomial] = [tuple(s) for s in candidate_subsets]
        elif feature_budget is not None and target_truth_table is not None:
            ranked = rank_monomials_against_target(
                target_truth_table, self.n_inputs, self.max_degree
            )
            self.subsets = [m for m, _ in ranked[: max(1, int(feature_budget))]]
        else:
            self.subsets = get_multilinear_subsets(self.n_inputs, self.max_degree)
        self.n_monomials = len(self.subsets)

        self.bias = nn.Parameter(torch.randn(1) * 0.1)
        self.weights = nn.Parameter(torch.randn(self.n_monomials) * 0.2)

        if self.include_mod_channel:
            self.mod_weight = nn.Parameter(torch.randn(1) * 0.1)
            self.mod_freq = nn.Parameter(torch.tensor([math.pi]))
        else:
            self.register_parameter("mod_weight", None)
            self.register_parameter("mod_freq", None)

        self.beta = 1.0

        # discrete state
        self.is_discretized = False
        self.discrete_bias: float = 0.0
        self.discrete_weights: Dict[Monomial, float] = {}

    # -- forward paths ------------------------------------------------------ #
    def compute_monomial_matrix(self, X: torch.Tensor) -> torch.Tensor:
        """``(B, n_monomials)`` matrix of monomial values."""
        B = X.shape[0]
        M = torch.empty((B, self.n_monomials), dtype=X.dtype, device=X.device)
        for idx, subset in enumerate(self.subsets):
            term = X[:, subset[0]]
            for i in subset[1:]:
                term = term * X[:, i]
            M[:, idx] = term
        return M

    def _mod_value(self, X: torch.Tensor) -> torch.Tensor:
        """Exact integer remainder ``sum(x) mod q`` (differentiable-free path)."""
        total = torch.sum(X, dim=-1)
        return torch.remainder(total, float(self.mod_modulus))

    def forward_preactivation(self, X: torch.Tensor) -> torch.Tensor:
        """Continuous pre-activation ``z = b + w^T m(x)``."""
        M = self.compute_monomial_matrix(X)
        z = torch.matmul(M, self.weights) + self.bias
        if self.include_mod_channel and self.mod_weight is not None:
            z = z + self.mod_weight * self._mod_value(X)
        return z

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Relaxed output in ``[0, 1]`` (sigmoid of the scaled pre-activation)."""
        return torch.sigmoid(self.beta * self.forward_preactivation(X))

    def forward_discrete(self, X: torch.Tensor) -> torch.Tensor:
        """Exact output ``1[z > 0]`` for a single-output neuron."""
        with torch.no_grad():
            if self.is_discretized:
                B = X.shape[0]
                z = torch.full((B,), self.discrete_bias, dtype=X.dtype, device=X.device)
                for subset, w in self.discrete_weights.items():
                    term = X[:, subset[0]]
                    for i in subset[1:]:
                        term = term * X[:, i]
                    z = z + w * term
                if self.include_mod_channel and self.mod_weight is not None:
                    z = z + float(self.mod_weight) * self._mod_value(X)
                return (z > 0).float()
            return (self.forward_preactivation(X) > 0).float()

    # -- discretisation ----------------------------------------------------- #
    def prune_and_discretize(
        self, threshold: float = 0.05, max_denominator: int = 12
    ) -> Dict[str, Any]:
        """Legacy heuristic discretisation (kept for backwards compatibility).

        Prefer :func:`neural_circuits.synthesis.discretization.extract_integer_coefficients`,
        which searches for a *verified* integer representation.
        """
        with torch.no_grad():
            w_raw = self.weights.detach().cpu().numpy()
            b_raw = float(self.bias.detach().cpu().item())

            active: Dict[Monomial, float] = {}
            for idx, subset in enumerate(self.subsets):
                val = float(w_raw[idx])
                if abs(val) >= threshold:
                    active[subset] = val

            if not active:
                self.is_discretized = True
                self.discrete_bias = 1.0 if b_raw > 0 else -1.0
                self.discrete_weights = {}
                return {"bias": self.discrete_bias, "terms": {}}

            mags = [abs(v) for v in active.values()] + [abs(b_raw)]
            mags = [m for m in mags if m > 1e-4]
            min_val = min(mags) if mags else 1.0

            scaled = {s: round(v / min_val * 2.0) / 2.0 for s, v in active.items()}
            scaled_bias = round(b_raw / min_val * 2.0) / 2.0

            self.is_discretized = True
            self.discrete_bias = float(scaled_bias)
            self.discrete_weights = {s: float(w) for s, w in scaled.items() if abs(w) > 1e-4}

            return {
                "bias": self.discrete_bias,
                "weights": {subset_to_str(s, self.var_names): w for s, w in self.discrete_weights.items()},
            }

    def set_discrete(self, bias: float, weights: Dict[Monomial, float]) -> None:
        """Install an externally computed discrete representation."""
        self.is_discretized = True
        self.discrete_bias = float(bias)
        self.discrete_weights = {tuple(k): float(v) for k, v in weights.items()}

    # -- symbolic forms ----------------------------------------------------- #
    def discrete_polynomial(self) -> RealPolynomial:
        """The discrete polynomial currently installed on the neuron."""
        coeffs: Dict[Monomial, float] = {(): float(self.discrete_bias)}
        for m, w in self.discrete_weights.items():
            if w:
                coeffs[tuple(m)] = float(w)
        return RealPolynomial.from_coeffs(coeffs)

    def get_symbolic_expression(self) -> str:
        """Exact symbolic form of the installed discrete representation."""
        if not self.is_discretized:
            self.prune_and_discretize()
        poly = self.discrete_polynomial()
        expr = poly.symbolic(self.var_names, threshold=True)
        if self.include_mod_channel and self.mod_weight is not None:
            expr = expr.replace(
                " > 0 ]",
                f" + {float(self.mod_weight):g}*(sum({'+'.join(self.var_names)}) mod {self.mod_modulus}) > 0 ]",
            )
        return expr

    def get_boolean_ring_form(self) -> str:
        """The genuine algebraic normal form of the induced Boolean function.

        This is *computed* by taking the ANF of the truth table realised by
        the discrete polynomial.  It is not a pattern match and it is not the
        real polynomial -- the two are different representations.
        """
        if not self.is_discretized:
            self.prune_and_discretize()
        tt = self.discrete_polynomial().threshold_truth_table(self.n_inputs)
        ring = truth_table_to_ring(tt, self.n_inputs)
        return ring.symbolic(self.var_names)

    def get_anf_coefficients(self) -> List[int]:
        """ANF coefficients (indexed by mask) of the induced Boolean function."""
        if not self.is_discretized:
            self.prune_and_discretize()
        tt = self.discrete_polynomial().threshold_truth_table(self.n_inputs)
        return truth_table_to_anf(tt)

    def get_canonical_real_polynomial(self) -> RealPolynomial:
        """The exact real multilinear polynomial of the induced function."""
        if not self.is_discretized:
            self.prune_and_discretize()
        tt = self.discrete_polynomial().threshold_truth_table(self.n_inputs)
        return truth_table_to_canonical_real(tt)

    # -- reporting ---------------------------------------------------------- #
    def active_terms(self) -> int:
        return sum(1 for w in self.discrete_weights.values() if w != 0)

    def active_degree(self) -> int:
        degrees = [len(m) for m, w in self.discrete_weights.items() if w != 0]
        return max(degrees) if degrees else 0

    def describe(self) -> Dict[str, Any]:
        return {
            "n_inputs": self.n_inputs,
            "n_monomials": self.n_monomials,
            "max_degree": self.max_degree,
            "active_terms": self.active_terms(),
            "active_degree": self.active_degree(),
            "discrete_bias": self.discrete_bias,
            "symbolic_expr": self.get_symbolic_expression(),
            "boolean_ring": self.get_boolean_ring_form(),
        }


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train_polynomial_circuit(
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    n_inputs: int,
    max_degree: Optional[int] = None,
    var_names: Optional[Sequence[str]] = None,
    epochs: int = 500,
    lr: float = 0.05,
    lambda_l1: float = 0.01,
    lambda_l2: float = 0.001,
    include_mod_channel: bool = False,
    verbose: bool = False,
    seed: Optional[int] = None,
    sample_every: int = 25,
    on_sample: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    lambda_degree: float = 0.0,
    feature_budget: Optional[int] = None,
    candidate_subsets: Optional[Sequence[Monomial]] = None,
    exact_discretize: bool = False,
) -> Tuple[PolynomialNeuron, Dict[str, Any]]:
    """Train a polynomial neuron from scratch (no LLM anywhere).

    The loss is

        L = BCE + lambda_l1 * ||w||_1 + lambda_l2 * ||w||^2
            + lambda_degree * sum_S (|S| - 1) |w_S|

    so higher-order interactions are penalised more than linear ones: the
    unit *prefers* a simple computation whenever a simple one exists.

    ``exact_discretize`` replaces the heuristic rounding of the trained
    coefficients with an *exact* integer solve: the smallest integer
    coefficients whose threshold function reproduces the specification on
    every input.  The heuristic is kept for backwards compatibility (and
    for the live UI, where a solver call per output would be too slow), but
    it can silently produce a circuit that computes the wrong function --
    which is exactly why the verification step exists.
    """
    if seed is not None:
        torch.manual_seed(seed)

    target_truth_table: Optional[List[int]] = None
    if candidate_subsets is None and feature_budget is not None:
        target_truth_table = [int(v) for v in torch.as_tensor(Y_train).reshape(-1).tolist()]

    model = PolynomialNeuron(
        n_inputs=n_inputs,
        max_degree=max_degree,
        var_names=var_names,
        include_mod_channel=include_mod_channel,
        feature_budget=feature_budget,
        candidate_subsets=candidate_subsets,
        target_truth_table=target_truth_table,
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)
    bce_loss = nn.BCELoss()

    history: Dict[str, Any] = {
        "epoch": [],
        "loss": [],
        "bce": [],
        "l1": [],
        "accuracy": [],
        "active": [],
    }

    # Precompute constant monomial matrix and mod values once for speed
    M_train = model.compute_monomial_matrix(X_train)
    mod_val = model._mod_value(X_train) if (model.include_mod_channel and model.mod_weight is not None) else None
    degrees = (
        torch.tensor([float(len(s) - 1) for s in model.subsets], dtype=model.weights.dtype)
        if lambda_degree
        else None
    )

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        model.beta = 1.0 + 9.0 * (epoch / max(1, epochs))

        z = torch.matmul(M_train, model.weights) + model.bias
        if mod_val is not None:
            z = z + model.mod_weight * mod_val
        preds = torch.sigmoid(model.beta * z)
        loss_bce = bce_loss(preds, Y_train)

        loss_l1 = lambda_l1 * torch.sum(torch.abs(model.weights))
        loss_l2 = lambda_l2 * torch.sum(model.weights ** 2)
        loss_degree = (lambda_degree * torch.sum(degrees * torch.abs(model.weights))) if degrees is not None else torch.zeros((), dtype=model.weights.dtype)

        total_loss = loss_bce + loss_l1 + loss_l2 + loss_degree
        total_loss.backward()
        optimizer.step()

        with torch.no_grad():
            discrete_preds = (z > 0).float()
            accuracy = (discrete_preds == Y_train).float().mean().item()

        if epoch % sample_every == 0 or epoch == epochs - 1:
            history["epoch"].append(epoch)
            history["loss"].append(float(total_loss.item()))
            history["bce"].append(float(loss_bce.item()))
            history["l1"].append(float(loss_l1.item()))
            history["accuracy"].append(accuracy)
            n_active = int((model.weights.abs() >= 0.05).sum().item())
            history["active"].append(n_active)

            if on_sample is not None:
                on_sample(
                    epoch,
                    {
                        "loss": float(total_loss.item()),
                        "accuracy": accuracy,
                        "active": n_active,
                        "weights": model.weights.detach().cpu().tolist(),
                        "bias": float(model.bias.detach().cpu().item()),
                    },
                )

            if verbose:
                print(
                    f"Epoch {epoch:4d} | Loss: {total_loss.item():.4f} | "
                    f"BCE: {loss_bce.item():.4f} | Acc: {accuracy * 100:.1f}%"
                )

            if accuracy == 1.0 and loss_bce.item() < 0.02 and epoch > 100:
                break

    discrete_info = model.prune_and_discretize()
    exact_info: Optional[Dict[str, Any]] = None

    if exact_discretize:
        from neural_circuits.synthesis.discretization import extract_integer_coefficients

        truth_table = [int(v) for v in torch.as_tensor(Y_train).reshape(-1).tolist()]
        result = extract_integer_coefficients(
            truth_table,
            model.discrete_weights,
            model.discrete_bias,
            n_inputs=model.n_inputs,
            max_degree=model.max_degree,
        )
        if result is not None:
            model.set_discrete(result.bias, result.weights)
            discrete_info = {
                "bias": result.bias,
                "weights": {
                    subset_to_str(m, model.var_names): w
                    for m, w in sorted(result.weights.items())
                },
            }
            exact_info = result.to_dict()

    with torch.no_grad():
        final_discrete_preds = model.forward_discrete(X_train)
        final_acc = (final_discrete_preds == Y_train).float().mean().item()

    history["final_accuracy"] = final_acc
    history["discrete_info"] = discrete_info
    history["exact_discretization"] = exact_info
    history["symbolic_expr"] = model.get_symbolic_expression()
    history["boolean_ring"] = model.get_boolean_ring_form()
    history["active_terms"] = model.active_terms()
    history["active_degree"] = model.active_degree()

    return model, history


# --------------------------------------------------------------------------- #
# verification helpers (kept here for backwards compatibility)
# --------------------------------------------------------------------------- #
def verify_circuit_exhaustive(model: PolynomialNeuron, target_func_py) -> bool:
    """Check the discretised neuron against a reference on all ``2**n`` inputs."""
    n = model.n_inputs
    for bits in itertools.product([0, 1], repeat=n):
        X_vec = torch.tensor([bits], dtype=torch.float32)
        out = model.forward_discrete(X_vec).item()
        target = float(target_func_py(*bits))
        if out != target:
            return False
    return True


def verify_circuit_z3(model: PolynomialNeuron, target_func_py) -> bool:
    """Exhaustive verification of a neuron (historic name, honest label).

    The *real* SMT proof lives in
    :mod:`neural_circuits.verification.z3_verifier` and operates on the
    unified discrete circuit representation.
    """
    return verify_circuit_exhaustive(model, target_func_py)
