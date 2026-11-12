"""
Discrete circuit topology.

A :class:`DiscreteCircuit` is the *exact* representation that every stage of
the pipeline agrees on:

    training  ->  discretisation  ->  pruning  ->  verification  ->  synthesis

Semantics
---------
Signals are numbered: inputs occupy ``0 .. n_inputs-1``; the ``k``-th neuron
produces signal ``n_inputs + k``.  Neurons are stored in topological order,
so a neuron may only reference strictly earlier signals.

A neuron computes a sparse integer polynomial over its incoming signals:

    P(x) = bias + sum_{S in weights} w_S * prod_{i in S} x[inputs[i]]

and one of two predicates of ``P(x)``:

    op="thr"   out = 1[P(x) > 0]                  (polynomial-threshold unit)
    op="mod"   out = 1[P(x) ≡ residue (mod m)]    (modular predicate unit)

``inputs`` maps *local* positions to *global* signal indices and the
monomial ``S`` refers to local positions.  Coefficients are integers, so the
discrete circuit is exact -- no floating point ambiguity.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

Monomial = Tuple[int, ...]

__all__ = [
    "DiscreteNeuron",
    "DiscreteCircuit",
    "signal_name",
    "OP_TYPES",
    "canonicalise_residue",
]

#: Unit predicates supported by the intermediate representation.
OP_TYPES = ("thr", "mod")


def canonicalise_residue(residue: int, modulus: int) -> int:
    """Normalise a residue into ``[0, m)``; rejects invalid moduli."""
    modulus = int(modulus)
    if modulus < 2:
        raise ValueError(f"modulus must be >= 2, got {modulus}")
    return int(residue) % modulus


def signal_name(index: int, n_inputs: int, names: Sequence[str]) -> str:
    if index < n_inputs:
        return names[index]
    return f"h{index - n_inputs}"


@dataclass
class DiscreteNeuron:
    """A single algebraic unit over a selected set of incoming signals.

    ``op="thr"``  : out = 1[P(x) > 0]
    ``op="mod"``  : out = 1[P(x) ≡ residue (mod modulus)]
    """

    name: str
    inputs: List[int]                       # local position -> global signal index
    weights: Dict[Monomial, int]            # local monomial -> integer coefficient
    bias: int = 0
    role: str = "hidden"                    # "hidden" | "output"
    op: str = "thr"                         # "thr" | "mod"
    modulus: int = 2                        # for op="mod"
    residue: int = 0                        # for op="mod"

    def __post_init__(self) -> None:
        if self.op not in OP_TYPES:
            raise ValueError(f"unknown op {self.op!r} (expected one of {OP_TYPES})")
        self.inputs = list(self.inputs)
        self.weights = dict(self.weights)
        self.bias = int(self.bias)
        self.modulus = int(self.modulus)
        self.residue = canonicalise_residue(self.residue, self.modulus)

    # -- evaluation --------------------------------------------------------- #
    def preactivation(self, signals: Sequence[int]) -> int:
        z = self.bias
        for mon, w in self.weights.items():
            if w == 0:
                continue
            prod = 1
            for local in mon:
                if not signals[self.inputs[local]]:
                    prod = 0
                    break
            z += w * prod
        return z

    def _predicate(self, z: int) -> int:
        if self.op == "mod":
            return 1 if (z % self.modulus) == self.residue else 0
        return 1 if z > 0 else 0

    def output(self, signals: Sequence[int]) -> int:
        return self._predicate(self.preactivation(signals))

    def output_from_local(self, local_values: Sequence[int]) -> int:
        """Output given the neuron's incoming values in *local* order."""
        z = self.bias
        for mon, w in self.weights.items():
            if not w:
                continue
            prod = 1
            for local in mon:
                if not local_values[local]:
                    prod = 0
                    break
            z += w * prod
        return self._predicate(z)

    # -- structure ---------------------------------------------------------- #
    def n_active_terms(self) -> int:
        return sum(1 for w in self.weights.values() if w != 0)

    def degree(self) -> int:
        active = [len(m) for m, w in self.weights.items() if w != 0]
        return max(active) if active else 0

    def max_abs_coeff(self) -> int:
        mags = [abs(w) for w in self.weights.values() if w != 0]
        return max(mags) if mags else 0

    def copy(self) -> "DiscreteNeuron":
        return replace(
            self,
            inputs=list(self.inputs),
            weights=dict(self.weights),
            op=self.op,
            modulus=self.modulus,
            residue=self.residue,
        )

    def signature(self) -> Tuple:
        """Hashable identity used for structural comparisons."""
        return (
            self.name,
            self.op,
            self.modulus,
            self.residue,
            tuple(self.inputs),
            tuple(sorted((m, w) for m, w in self.weights.items() if w != 0)),
            self.bias,
            self.role,
        )


@dataclass
class DiscreteCircuit:
    """A topologically ordered network of :class:`DiscreteNeuron`."""

    n_inputs: int
    input_names: List[str] = field(default_factory=list)
    neurons: List[DiscreteNeuron] = field(default_factory=list)
    outputs: List[int] = field(default_factory=list)   # global signal indices
    output_names: List[str] = field(default_factory=list)

    # -- construction ------------------------------------------------------- #
    @classmethod
    def empty(cls, n_inputs: int, input_names: Optional[Sequence[str]] = None) -> "DiscreteCircuit":
        return cls(
            n_inputs=n_inputs,
            input_names=list(input_names) if input_names else [f"x{i}" for i in range(n_inputs)],
        )

    def add_neuron(self, neuron: DiscreteNeuron) -> int:
        """Append a neuron and return its global signal index."""
        self.neurons.append(neuron)
        return self.n_inputs + len(self.neurons) - 1

    def clone(self) -> "DiscreteCircuit":
        return DiscreteCircuit(
            n_inputs=self.n_inputs,
            input_names=list(self.input_names),
            neurons=[n.copy() for n in self.neurons],
            outputs=list(self.outputs),
            output_names=list(self.output_names),
        )

    # -- evaluation --------------------------------------------------------- #
    def evaluate(self, assignment: Sequence[int]) -> List[int]:
        """Evaluate the circuit on one assignment -> list of output bits."""
        signals: List[int] = [1 if v else 0 for v in assignment]
        for neuron in self.neurons:
            signals.append(neuron.output(signals))
        return [signals[i] for i in self.outputs]

    def signal_values(self, assignment: Sequence[int]) -> Dict[int, int]:
        """All intermediate signals (not just the outputs) for one assignment."""
        signals: Dict[int, int] = {i: int(v) for i, v in enumerate(assignment)}
        for idx, neuron in enumerate(self.neurons):
            values = [signals[s] for s in neuron.inputs]
            signals[self.n_inputs + idx] = neuron.output(values)
        return signals

    def evaluate_batch(self, assignments: Sequence[Sequence[int]]) -> List[List[int]]:
        return [self.evaluate(a) for a in assignments]

    def truth_table(self) -> List[List[int]]:
        """Full truth table (rows in ``itertools.product`` order)."""
        rows = []
        for bits in itertools.product([0, 1], repeat=self.n_inputs):
            rows.append(self.evaluate(bits))
        return rows

    # -- structure ---------------------------------------------------------- #
    def n_neurons(self) -> int:
        return len(self.neurons)

    def n_connections(self) -> int:
        """Number of distinct input wires that actually feed a neuron."""
        wires = set()
        for neuron in self.neurons:
            for sig in neuron.inputs:
                wires.add((id(neuron), sig))
        return len(wires)

    def n_active_terms(self) -> int:
        return sum(n.n_active_terms() for n in self.neurons)

    def max_degree(self) -> int:
        return max((n.degree() for n in self.neurons), default=0)

    def max_abs_coeff(self) -> int:
        mags = [n.max_abs_coeff() for n in self.neurons]
        return max(mags) if mags else 0

    def depth(self) -> int:
        """Longest chain of neurons from an input to an output."""
        depth_of_signal: Dict[int, int] = {i: 0 for i in range(self.n_inputs)}
        best = 0
        for k, neuron in enumerate(self.neurons):
            d = 1 + max((depth_of_signal.get(s, 0) for s in neuron.inputs), default=0)
            depth_of_signal[self.n_inputs + k] = d
            best = max(best, d)
        return best

    def signal_labels(self) -> List[str]:
        labels = list(self.input_names)
        for neuron in self.neurons:
            labels.append(neuron.name)
        return labels

    def symbolic(self) -> List[str]:
        """Per-neuron symbolic expressions."""
        labels = self.signal_labels()
        out = []
        for neuron in self.neurons:
            terms = []
            for mon, w in sorted(neuron.weights.items(), key=lambda kv: (len(kv[0]), kv[0])):
                if w == 0:
                    continue
                names = "*".join(labels[neuron.inputs[i]] for i in mon)
                terms.append(f"{w:+d}*{names}")
            body = " ".join(terms) if terms else "0"
            inner = f"{body} + {neuron.bias:+d}" if body != "0" else f"{neuron.bias:+d}"
            if neuron.op == "mod":
                out.append(
                    f"{neuron.name} = 1[ {inner} ≡ {neuron.residue} (mod {neuron.modulus}) ]"
                )
            else:
                out.append(f"{neuron.name} = 1[ {inner} > 0 ]")
        return out

    def summary(self) -> Dict[str, object]:
        return {
            "n_inputs": self.n_inputs,
            "n_neurons": self.n_neurons(),
            "n_outputs": len(self.outputs),
            "n_connections": self.n_connections(),
            "n_active_terms": self.n_active_terms(),
            "max_degree": self.max_degree(),
            "max_abs_coeff": self.max_abs_coeff(),
            "depth": self.depth(),
        }
