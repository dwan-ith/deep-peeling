"""
Problem specifications.

A :class:`ProblemSpec` bundles everything the pipeline needs:

* the reference function (a plain Python callable over Boolean inputs);
* the interface sizes and names;
* optional hints about the structure a good circuit should have.

The reference function is evaluated on demand, so problems with many inputs
are supported as long as the *truth table* is not required.  The CEGIS
driver only ever needs a sample of rows plus a verifier.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple

import torch

__all__ = ["ProblemSpec", "generate_truth_table", "truth_table_from_spec"]


@dataclass
class ProblemSpec:
    """A Boolean computation to be learned."""

    key: str
    name: str
    n_inputs: int
    n_outputs: int
    func: Callable[..., Any]
    input_names: List[str] = field(default_factory=list)
    output_names: List[str] = field(default_factory=list)
    description: str = ""
    min_poly_degree: int = 1
    expected_structure: str = ""
    tags: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.input_names:
            self.input_names = [f"x{i}" for i in range(self.n_inputs)]
        if not self.output_names:
            self.output_names = (
                ["out"] if self.n_outputs == 1 else [f"out{j}" for j in range(self.n_outputs)]
            )

    # -- tables ------------------------------------------------------------- #
    def truth_table(self, max_rows: int = 1 << 20) -> Tuple[torch.Tensor, torch.Tensor]:
        return generate_truth_table(self, max_rows=max_rows)

    def rows(self) -> List[Tuple[int, ...]]:
        return list(itertools.product([0, 1], repeat=self.n_inputs))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "n_inputs": self.n_inputs,
            "n_outputs": self.n_outputs,
            "input_names": self.input_names,
            "output_names": self.output_names,
            "description": self.description,
            "min_poly_degree": self.min_poly_degree,
            "expected_structure": self.expected_structure,
            "tags": list(self.tags),
        }


def generate_truth_table(
    spec: ProblemSpec, max_rows: int = 1 << 20
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Materialise the full truth table of a problem."""
    rows = spec.rows()
    if len(rows) > max_rows:
        raise ValueError(
            f"{spec.key}: truth table of {len(rows)} rows exceeds the limit {max_rows}. "
            "Use the CEGIS driver with sampled rows instead."
        )
    inputs = torch.tensor(rows, dtype=torch.float32)
    outputs: List[List[float]] = []
    for row in rows:
        value = spec.func(*row)
        if isinstance(value, (list, tuple)):
            outputs.append([float(v) for v in value])
        else:
            outputs.append([float(value)])
    Y = torch.tensor(outputs, dtype=torch.float32)
    if spec.n_outputs == 1:
        Y = Y.squeeze(-1)
    return inputs, Y


def truth_table_from_spec(spec: ProblemSpec) -> List[List[int]]:
    """Truth table as plain lists (used by the gate compilers)."""
    rows: List[List[int]] = []
    for row in spec.rows():
        value = spec.func(*row)
        if isinstance(value, (list, tuple)):
            rows.append([int(bool(v)) for v in value])
        else:
            rows.append([int(bool(value))])
    return rows
