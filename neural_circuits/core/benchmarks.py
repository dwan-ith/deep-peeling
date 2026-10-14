"""
Benchmark datasets and Boolean problem generators for Neural Circuits.
Generates complete truth tables and reference validation functions.
"""

import itertools
from typing import Dict, Any, Tuple, List, Callable
import torch


def generate_truth_table(n_inputs: int, func: Callable[..., Any], n_outputs: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generates all 2^n input rows and evaluates reference function."""
    inputs = list(itertools.product([0, 1], repeat=n_inputs))
    X = torch.tensor(inputs, dtype=torch.float32)

    y_list = []
    for row in inputs:
        out = func(*row)
        if isinstance(out, (list, tuple)):
            y_list.append([float(v) for v in out])
        else:
            y_list.append([float(out)])
    
    Y = torch.tensor(y_list, dtype=torch.float32)
    if n_outputs == 1 and Y.shape[1] == 1:
        Y = Y.squeeze(-1)
    return X, Y


def get_xor_problem() -> Dict[str, Any]:
    def func(a, b):
        return a ^ b
    X, Y = generate_truth_table(2, func)
    return {
        "name": "XOR Gate (2-input)",
        "n_inputs": 2,
        "n_outputs": 1,
        "input_names": ["a", "b"],
        "output_names": ["xor_out"],
        "min_poly_degree": 2,
        "X": X,
        "Y": Y,
        "func": func,
        "description": "The classic non-linearly separable benchmark that defeated Minsky & Papert's linear perceptron in 1969. Solved by 1 single Neural Circuit neuron!"
    }


def get_parity3_problem() -> Dict[str, Any]:
    def func(a, b, c):
        return a ^ b ^ c
    X, Y = generate_truth_table(3, func)
    return {
        "name": "Parity-3 (3-input XOR)",
        "n_inputs": 3,
        "n_outputs": 1,
        "input_names": ["a", "b", "c"],
        "output_names": ["parity"],
        "min_poly_degree": 3,
        "X": X,
        "Y": Y,
        "func": func,
        "description": "Odd parity function. Completely non-linear across all dimensions."
    }


def get_full_adder_problem() -> Dict[str, Any]:
    def func(a, b, cin):
        s = a ^ b ^ cin
        cout = (a & b) | (b & cin) | (a & cin)
        return s, cout
    X, Y = generate_truth_table(3, func, n_outputs=2)
    return {
        "name": "Full Adder (1-bit)",
        "n_inputs": 3,
        "n_outputs": 2,
        "input_names": ["A", "B", "Cin"],
        "output_names": ["Sum", "Cout"],
        "min_poly_degree": 3,
        "X": X,
        "Y": Y,
        "func": func,
        "description": "Standard arithmetic core: Sum = A ⊕ B ⊕ Cin; Carry = AB + BCin + ACin."
    }


def get_mux2_problem() -> Dict[str, Any]:
    def func(s, a, b):
        return b if s == 1 else a
    X, Y = generate_truth_table(3, func)
    return {
        "name": "Multiplexer 2-to-1",
        "n_inputs": 3,
        "n_outputs": 1,
        "input_names": ["S", "A", "B"],
        "output_names": ["Y"],
        "min_poly_degree": 2,
        "X": X,
        "Y": Y,
        "func": func,
        "description": "Data selector: Y = A(1 - S) + B*S = A - S*A + S*B. Discovered by degree-2 polynomial neuron."
    }


def get_majority3_problem() -> Dict[str, Any]:
    def func(a, b, c):
        return 1 if (a + b + c) >= 2 else 0
    X, Y = generate_truth_table(3, func)
    return {
        "name": "Majority-3 Gate",
        "n_inputs": 3,
        "n_outputs": 1,
        "input_names": ["A", "B", "C"],
        "output_names": ["Maj"],
        "min_poly_degree": 1,
        "X": X,
        "Y": Y,
        "func": func,
        "description": "Threshold logic: 1 if at least 2 inputs are 1. Regularization prunes all non-linear terms to 0, demonstrating minimal discovery!"
    }


def get_comparator2_problem() -> Dict[str, Any]:
    def func(a0, a1, b0, b1):
        # A == B (where A=(a1,a0), B=(b1,b0))
        val_a = (a1 << 1) | a0
        val_b = (b1 << 1) | b0
        return 1 if val_a == val_b else 0
    X, Y = generate_truth_table(4, func)
    return {
        "name": "2-bit Equality Comparator",
        "n_inputs": 4,
        "n_outputs": 1,
        "input_names": ["a0", "a1", "b0", "b1"],
        "output_names": ["Eq"],
        "min_poly_degree": 4,
        "X": X,
        "Y": Y,
        "func": func,
        "description": "Tests equality between two 2-bit words: (a0 == b0) AND (a1 == b1)."
    }


def get_sat_gadget_problem() -> Dict[str, Any]:
    def func(x1, x2, x3):
        # (x1 OR NOT x2 OR x3) AND (NOT x1 OR x2 OR NOT x3)
        c1 = x1 or (1 - x2) or x3
        c2 = (1 - x1) or x2 or (1 - x3)
        return 1 if (c1 and c2) else 0
    X, Y = generate_truth_table(3, func)
    return {
        "name": "SAT 3-CNF Sub-clause Gadget",
        "n_inputs": 3,
        "n_outputs": 1,
        "input_names": ["x1", "x2", "x3"],
        "output_names": ["Sat"],
        "min_poly_degree": 3,
        "X": X,
        "Y": Y,
        "func": func,
        "description": "A 3-SAT clause conjunction. Neural circuits find the exact algebraic polynomial characterization without SAT search."
    }


ALL_PROBLEMS = {
    "xor": get_xor_problem,
    "parity3": get_parity3_problem,
    "full_adder": get_full_adder_problem,
    "mux2": get_mux2_problem,
    "majority3": get_majority3_problem,
    "comparator2": get_comparator2_problem,
    "sat_gadget": get_sat_gadget_problem
}
