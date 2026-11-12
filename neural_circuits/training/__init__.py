"""Training: regularisation, architecture discovery and CEGIS."""

from neural_circuits.training.architecture_learning import (
    DegreeSweepResult,
    adaptive_degree_training,
    degree_sweep,
    select_feature_budget,
)
from neural_circuits.training.cegis import CegisResult, run_cegis
from neural_circuits.training.regularization import (
    RegularizationConfig,
    degree_penalty,
    group_l1_penalty,
    hard_concrete_l0,
    l1_penalty,
)

__all__ = [
    "RegularizationConfig",
    "l1_penalty",
    "degree_penalty",
    "group_l1_penalty",
    "hard_concrete_l0",
    "degree_sweep",
    "DegreeSweepResult",
    "adaptive_degree_training",
    "select_feature_budget",
    "run_cegis",
    "CegisResult",
]
