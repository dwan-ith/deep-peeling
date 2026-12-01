"""
Hybrid threshold-modular learning ("peel-and-learn").

Learns exact circuits that mix perceptron-style threshold units with
modular units 1[a.x + b == 0 (mod p)], by combining Gaussian elimination
over Z_p (for the modular part) with exact halfspace fitting (for the
threshold part), and proves the result with a Z3 miter.

See ``docs/HYBRID.md`` for the theory and the honest scope.
"""

from .circuit import (
    And,
    Const,
    EquivalenceResult,
    HybridCircuit,
    ModUnit,
    Not,
    Or,
    PolyModUnit,
    ThrUnit,
    Var,
    Xor,
    check_equivalence,
)
from .learner import (
    CertifyReport,
    HybridModel,
    PeelLearner,
    certify,
    fit_halfspace_exact,
    peel_congruences,
    perceptron_integer,
)
from .tasks import DESCRIPTIONS, FAMILIES, Task, make_task, sample_inputs

__all__ = [
    "And",
    "Const",
    "EquivalenceResult",
    "HybridCircuit",
    "ModUnit",
    "Not",
    "Or",
    "PolyModUnit",
    "ThrUnit",
    "Var",
    "Xor",
    "check_equivalence",
    "CertifyReport",
    "HybridModel",
    "PeelLearner",
    "certify",
    "fit_halfspace_exact",
    "peel_congruences",
    "perceptron_integer",
    "DESCRIPTIONS",
    "FAMILIES",
    "Task",
    "make_task",
    "sample_inputs",
]
