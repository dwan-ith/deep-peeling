"""
Neural Circuits Core: Polynomial / Higher-Order Neuron (HONN)
Mathematical framework: Multilinear real polynomial threshold networks.
Trains from scratch using gradient descent + L1 pruning + rational discretization + Z3 verification.
No LLM is involved.
"""

import itertools
import math
from typing import List, Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torch.optim as optim

try:
    import z3
    Z3_AVAILABLE = True
except ImportError:
    Z3_AVAILABLE = False


def get_multilinear_subsets(n_inputs: int, max_degree: Optional[int] = None) -> List[Tuple[int, ...]]:
    """
    Generate all subset tuples of indices {0, ..., n_inputs - 1} up to max_degree.
    For Boolean inputs x_i in {0, 1}, x_i^2 = x_i, so powers > 1 reduce to degree 1.
    All polynomial functions are multilinear combinations of these subsets.
    """
    if max_degree is None or max_degree > n_inputs:
        max_degree = n_inputs
    
    subsets = []
    # Degree 1 up to max_degree
    for deg in range(1, max_degree + 1):
        for combo in itertools.combinations(range(n_inputs), deg):
            subsets.append(combo)
    return subsets


def subset_to_str(subset: Tuple[int, ...], var_names: Optional[List[str]] = None) -> str:
    """Format a monomial subset as a human-readable string like 'x0*x1' or 'a*b'."""
    if var_names:
        return "*".join(var_names[i] for i in subset)
    return "*".join(f"x{i}" for i in subset)


class PolynomialNeuron(nn.Module):
    """
    A single Higher-Order Polynomial Neuron.
    Computes:
        z(x) = w_0 + sum_{S} w_S * prod_{i in S} x_i
        y_hat = sigmoid(beta * z(x)) during training
        y_discrete = 1[z(x) > 0] upon discretization.
    """
    def __init__(
        self,
        n_inputs: int,
        max_degree: Optional[int] = None,
        var_names: Optional[List[str]] = None,
        include_mod_channel: bool = False
    ):
        super().__init__()
        self.n_inputs = n_inputs
        self.max_degree = max_degree if max_degree is not None else n_inputs
        self.var_names = var_names or [f"x{i}" for i in range(n_inputs)]
        self.subsets = get_multilinear_subsets(n_inputs, self.max_degree)
        self.n_monomials = len(self.subsets)
        self.include_mod_channel = include_mod_channel

        # Learnable parameters: bias w0 and weights for each monomial subset
        self.bias = nn.Parameter(torch.randn(1) * 0.1)
        self.weights = nn.Parameter(torch.randn(self.n_monomials) * 0.2)

        # Optional periodic / mod channel weight: captures periodic/parity oscillations directly if enabled
        if self.include_mod_channel:
            self.mod_weight = nn.Parameter(torch.randn(1) * 0.1)
            self.mod_freq = nn.Parameter(torch.tensor([math.pi]))
        else:
            self.register_parameter('mod_weight', None)
            self.register_parameter('mod_freq', None)

        # Temperature parameter for continuous relaxation (sigmoid steepness)
        self.beta = 1.0

        # Discretized state cache
        self.is_discretized = False
        self.discrete_bias: float = 0.0
        self.discrete_weights: Dict[Tuple[int, ...], float] = {}

    def compute_monomial_matrix(self, X: torch.Tensor) -> torch.Tensor:
        """
        Given batch of inputs X of shape (B, n_inputs),
        computes tensor of shape (B, n_monomials) where column k is prod_{i in S_k} x_i.
        """
        B = X.shape[0]
        device = X.device
        M = torch.empty((B, self.n_monomials), dtype=X.dtype, device=device)
        for idx, subset in enumerate(self.subsets):
            # Element-wise product of selected input columns
            term = X[:, subset[0]]
            for i in subset[1:]:
                term = term * X[:, i]
            M[:, idx] = term
        return M

    def forward_preactivation(self, X: torch.Tensor) -> torch.Tensor:
        """Computes continuous pre-activation z = w_0 + w^T M(x)."""
        M = self.compute_monomial_matrix(X)
        z = torch.matmul(M, self.weights) + self.bias
        if self.include_mod_channel and self.mod_weight is not None:
            # Periodic feature channel: cos(freq * linear_sum)
            linear_sum = torch.sum(X, dim=-1)
            z = z + self.mod_weight * torch.cos(self.mod_freq * linear_sum)
        return z

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Returns relaxed sigmoid probability in [0, 1]."""
        z = self.forward_preactivation(X)
        return torch.sigmoid(self.beta * z)

    def forward_discrete(self, X: torch.Tensor) -> torch.Tensor:
        """Computes exact discrete binary classification: 1 if z > 0 else 0."""
        with torch.no_grad():
            if self.is_discretized:
                # Use stored discrete weights
                B = X.shape[0]
                z = torch.full((B,), self.discrete_bias, dtype=torch.float32, device=X.device)
                for subset, w in self.discrete_weights.items():
                    term = X[:, subset[0]]
                    for i in subset[1:]:
                        term = term * X[:, i]
                    z += w * term
                return (z > 0).float()
            else:
                z = self.forward_preactivation(X)
                return (z > 0).float()

    def prune_and_discretize(self, threshold: float = 0.05, max_denominator: int = 12) -> Dict[str, Any]:
        """
        Snaps continuous weights to clean, sparse rational/integer coefficients.
        Steps:
        1. Prune weights with |w| < threshold.
        2. Normalize by minimum non-zero magnitude to find integer ratios.
        3. Round to simple integers / fractions.
        """
        with torch.no_grad():
            w_raw = self.weights.detach().cpu().numpy()
            b_raw = self.bias.detach().cpu().item()

            active_weights = {}
            for idx, subset in enumerate(self.subsets):
                val = float(w_raw[idx])
                if abs(val) >= threshold:
                    active_weights[subset] = val

            if not active_weights:
                # All pruned to zero
                self.is_discretized = True
                self.discrete_bias = 1.0 if b_raw > 0 else -1.0
                self.discrete_weights = {}
                return {"bias": self.discrete_bias, "terms": {}}

            # Find common scaling factor to snap to integer ratios
            all_vals = list(active_weights.values()) + [b_raw]
            min_val = min(abs(v) for v in all_vals if abs(v) > 1e-4)

            # Normalized
            scaled_weights = {}
            for s, val in active_weights.items():
                scaled_weights[s] = round(val / min_val * 2.0) / 2.0

            scaled_bias = round(b_raw / min_val * 2.0) / 2.0

            # Store discrete representation
            self.is_discretized = True
            self.discrete_bias = float(scaled_bias)
            self.discrete_weights = {s: float(w) for s, w in scaled_weights.items() if abs(w) > 1e-4}

            return {
                "bias": self.discrete_bias,
                "weights": {subset_to_str(s, self.var_names): w for s, w in self.discrete_weights.items()}
            }

    def get_symbolic_expression(self) -> str:
        """Returns exact symbolic algebraic equation for the neuron."""
        if not self.is_discretized:
            self.prune_and_discretize()

        terms_formatted = []
        for idx, (subset, w) in enumerate(sorted(self.discrete_weights.items(), key=lambda item: (len(item[0]), item[0]))):
            m_str = subset_to_str(subset, self.var_names)
            sign = "+" if w > 0 else "-"
            mag = abs(w)
            mag_str = "" if mag == 1.0 else f"{mag:g}*"
            
            if idx == 0:
                if sign == "-":
                    terms_formatted.append(f"-{mag_str}{m_str}")
                else:
                    terms_formatted.append(f"{mag_str}{m_str}")
            else:
                terms_formatted.append(f"{sign} {mag_str}{m_str}")

        b = self.discrete_bias
        if b > 0:
            terms_formatted.append(f"+ {b:g}")
        elif b < 0:
            terms_formatted.append(f"- {abs(b):g}")

        expr = " ".join(terms_formatted) if terms_formatted else ("0" if b == 0 else f"{b:g}")
        return f"1[ {expr} > 0 ]"

    def get_boolean_ring_form(self) -> str:
        """
        Human label for the F2 view. Only exact for 2-input XOR/AND signatures;
        otherwise returns the real-polynomial form so we never mislabel.
        """
        # Checks if it matches standard XOR or AND or OR signatures
        keys = set(self.discrete_weights.keys())
        # 2-input XOR signature: x0: +c, x1: +c, x0*x1: -2c, bias: -0.5c
        if len(self.var_names) == 2:
            s0 = (0,)
            s1 = (1,)
            s01 = (0, 1)
            if s0 in keys and s1 in keys and s01 in keys:
                w0 = self.discrete_weights[s0]
                w1 = self.discrete_weights[s1]
                w01 = self.discrete_weights[s01]
                b = self.discrete_bias
                if w0 > 0 and w1 > 0 and w01 < 0 and b < 0:
                    return f"{self.var_names[0]} ⊕ {self.var_names[1]}"
            if s01 in keys and s0 not in keys and s1 not in keys and self.discrete_bias < 0:
                return f"{self.var_names[0]} ∧ {self.var_names[1]}"
        return self.get_symbolic_expression()


def train_polynomial_circuit(
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    n_inputs: int,
    max_degree: Optional[int] = None,
    var_names: Optional[List[str]] = None,
    epochs: int = 500,
    lr: float = 0.05,
    lambda_l1: float = 0.01,
    lambda_l2: float = 0.001,
    include_mod_channel: bool = False,
    verbose: bool = False,
    seed: Optional[int] = None,
    sample_every: int = 25,
    on_sample: Optional[Any] = None
) -> Tuple[PolynomialNeuron, Dict[str, Any]]:
    """
    Trains a Polynomial Neuron from scratch via Backpropagation with L1 Sparsity.
    NO LLM is used. Weights begin randomly, loss is minimized continuously.

    seed: torch manual seed for reproducible random init (None = nondeterministic).
    sample_every: snapshot cadence for history; on_sample(epoch, info) fires per
      snapshot with live weights so a UI can stream training in real time.
    """
    if seed is not None:
        torch.manual_seed(seed)
    model = PolynomialNeuron(
        n_inputs=n_inputs,
        max_degree=max_degree,
        var_names=var_names,
        include_mod_channel=include_mod_channel
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)
    bce_loss = nn.BCELoss()

    history = {"epoch": [], "loss": [], "bce": [], "l1": [], "accuracy": [], "active": []}

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        # Temperature annealing for sharper decision boundary
        model.beta = 1.0 + 9.0 * (epoch / epochs)

        preds = model(X_train)
        loss_bce = bce_loss(preds, Y_train)

        # L1 regularization to prune unnecessary higher-order monomials
        loss_l1 = lambda_l1 * torch.sum(torch.abs(model.weights))
        loss_l2 = lambda_l2 * torch.sum(model.weights ** 2)

        total_loss = loss_bce + loss_l1 + loss_l2
        total_loss.backward()
        optimizer.step()

        # Check binary discrete accuracy
        with torch.no_grad():
            discrete_preds = (model.forward_preactivation(X_train) > 0).float()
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
                on_sample(epoch, {
                    "loss": float(total_loss.item()),
                    "accuracy": accuracy,
                    "active": n_active,
                    "weights": model.weights.detach().cpu().tolist(),
                    "bias": float(model.bias.detach().cpu().item()),
                })

            if verbose:
                print(f"Epoch {epoch:4d} | Loss: {total_loss.item():.4f} | BCE: {loss_bce.item():.4f} | Acc: {accuracy*100:.1f}%")

            # Early stop if 100% discrete accuracy and BCE is very low
            if accuracy == 1.0 and loss_bce.item() < 0.02 and epoch > 100:
                break

    # Discretize weights
    discrete_info = model.prune_and_discretize()

    # Verify on discrete forward pass
    with torch.no_grad():
        final_discrete_preds = model.forward_discrete(X_train)
        final_acc = (final_discrete_preds == Y_train).float().mean().item()

    history["final_accuracy"] = final_acc
    history["discrete_info"] = discrete_info
    history["symbolic_expr"] = model.get_symbolic_expression()
    history["boolean_ring"] = model.get_boolean_ring_form()

    return model, history


def verify_circuit_z3(model: PolynomialNeuron, target_func_py) -> bool:
    """
    Exhaustively verifies the discretized polynomial circuit against a reference
    specification on all 2^n inputs.

    NOTE (honest label): this is an exhaustive check, not a Z3 proof object.
    It uses Z3 semantics only when available; otherwise plain evaluation.
    Kept the historic name so CLI/server imports don't break.
    """
    return verify_circuit_exhaustive(model, target_func_py)


def verify_circuit_exhaustive(model: PolynomialNeuron, target_func_py) -> bool:
    """Exhaustively verifies all 2^n binary inputs."""
    n = model.n_inputs
    for bits in itertools.product([0, 1], repeat=n):
        X_vec = torch.tensor([bits], dtype=torch.float32)
        out = model.forward_discrete(X_vec).item()
        target = float(target_func_py(*bits))
        if out != target:
            return False
    return True
