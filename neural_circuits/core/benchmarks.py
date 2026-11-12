"""
Backwards-compatible benchmark registry.

The problems themselves now live in :mod:`neural_circuits.benchmarks`, keyed
by a stable string.  This module keeps the historic ``dict``-shaped access
(``X``, ``Y``, ``func``, ``name``, ...) working for the web UI and for any
external scripts.
"""

from typing import Any, Dict

from neural_circuits.benchmarks.arithmetic import ARITHMETIC_PROBLEMS
from neural_circuits.benchmarks.boolean_functions import BOOLEAN_PROBLEMS
from neural_circuits.benchmarks.spec import ProblemSpec

__all__ = ["ALL_PROBLEMS", "get_problem_dict", "SPEC_REGISTRY", "LEGACY_ALIASES"]


SPEC_REGISTRY: Dict[str, ProblemSpec] = {}
SPEC_REGISTRY.update(BOOLEAN_PROBLEMS)
SPEC_REGISTRY.update(ARITHMETIC_PROBLEMS)

#: Keys used by the previous version of this project.  They still resolve,
#: so an old script or a saved bookmark keeps working.
LEGACY_ALIASES: Dict[str, str] = {
    "xor": "xor2",
    "xnor": "xnor2",
    "and": "and2",
    "or": "or2",
    "nand": "nand2",
    "nor": "nor2",
    "comparator2": "eq2",
    "sat_gadget": "crc3",
}


def resolve_key(key: str) -> str:
    """Map a (possibly legacy) problem key to a canonical one."""
    return LEGACY_ALIASES.get(key, key)


def get_problem_dict(key: str) -> Dict[str, Any]:
    """Return the historic dictionary form of a problem."""
    spec = SPEC_REGISTRY[key]
    X, Y = spec.truth_table()
    return {
        "key": spec.key,
        "name": spec.name,
        "n_inputs": spec.n_inputs,
        "n_outputs": spec.n_outputs,
        "input_names": spec.input_names,
        "output_names": spec.output_names,
        "min_poly_degree": spec.min_poly_degree,
        "X": X,
        "Y": Y,
        "func": spec.func,
        "description": spec.description,
        "expected_structure": spec.expected_structure,
        "tags": list(spec.tags),
    }


ALL_PROBLEMS = {key: (lambda k=key: get_problem_dict(k)) for key in SPEC_REGISTRY}
