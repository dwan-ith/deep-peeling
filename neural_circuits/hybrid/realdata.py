"""
Loaders for real benchmark data (downloaded separately, not redistributed).

IWLS 2020 "learning from examples" contest
    github.com/iwls2020-lsml-contest/iwls2020-lsml-contest
    100 single-output functions, each with 6,400 train / 6,400 validation /
    6,400 test minterms in Espresso PLA format (``.type fr``).

Place the clone at ``data/external/iwls2020`` (see README, section 3).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

__all__ = ["load_pla", "IWLSBenchmark", "iwls_benchmarks", "IWLS_CATEGORIES", "iwls_category"]

DEFAULT_IWLS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "external", "iwls2020", "benchmarks",
)

# From the contest README: function ID range -> category
IWLS_CATEGORIES: List[Tuple[range, str]] = [
    (range(0, 10), "adder (2 MSBs)"),
    (range(10, 20), "divider / remainder MSB"),
    (range(20, 30), "multiplier (MSB, middle bit)"),
    (range(30, 40), "comparator"),
    (range(40, 50), "square root (LSB, middle bit)"),
    (range(50, 60), "PicoJava outputs"),
    (range(60, 70), "MCNC i10 outputs"),
    (range(70, 80), "other MCNC + symmetric"),
    (range(80, 90), "MNIST pair classification"),
    (range(90, 100), "CIFAR-10 pair classification"),
]


def iwls_category(i: int) -> str:
    for r, name in IWLS_CATEGORIES:
        if i in r:
            return name
    return "unknown"


def load_pla(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read a fully specified single-output PLA (``.type fr``) into (X, y)."""
    n_in: Optional[int] = None
    rows: List[str] = []
    labels: List[int] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("."):
                parts = line.split()
                if parts[0] == ".i":
                    n_in = int(parts[1])
                elif parts[0] == ".o" and int(parts[1]) != 1:
                    raise ValueError(f"{path}: only single-output PLAs are supported")
                elif parts[0] == ".e":
                    break
                continue
            bits, out = line.split()
            if "-" in bits:
                raise ValueError(f"{path}: don't-care inputs are not supported")
            rows.append(bits)
            labels.append(1 if out == "1" else 0)
    if n_in is None:
        raise ValueError(f"{path}: missing .i header")
    X = np.frombuffer("".join(rows).encode(), dtype=np.uint8).reshape(len(rows), n_in) - ord("0")
    return X.astype(np.uint8), np.asarray(labels, dtype=np.uint8)


@dataclass
class IWLSBenchmark:
    index: int
    category: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_valid: np.ndarray
    y_valid: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray

    @property
    def name(self) -> str:
        return f"ex{self.index:02d}"

    @property
    def n(self) -> int:
        return self.X_train.shape[1]


def load_iwls(index: int, root: str = DEFAULT_IWLS) -> IWLSBenchmark:
    def part(sub, tag):
        return load_pla(os.path.join(root, sub, f"ex{index:02d}.{tag}.pla"))

    Xtr, ytr = part("train", "train")
    Xva, yva = part("validation", "valid")
    Xte, yte = part("test", "test")
    return IWLSBenchmark(index, iwls_category(index), Xtr, ytr, Xva, yva, Xte, yte)


DEFAULT_LOGICSR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "external", "logicsr", "dataset", "logicsr_core",
)


def load_truth(path: str, n_inputs: int) -> Tuple[np.ndarray, np.ndarray]:
    """LogicSR ``.truth`` file: one line per variable (inputs first, then
    outputs), one column per assignment.  Returns X (2^n x n) and Y (2^n x m)."""
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    M = np.array([[c == "1" for c in l] for l in lines], dtype=np.uint8)
    return M[:n_inputs].T.copy(), M[n_inputs:].T.copy()


def logicsr_core(root: str = DEFAULT_LOGICSR) -> Iterator[Tuple[str, str, np.ndarray, np.ndarray]]:
    """Yield (relative path, suite, X, Y) for every LogicSR-Core v1 instance."""
    import re

    manifest = os.path.join(root, "logicsr_core_v1.txt")
    with open(manifest) as f:
        paths = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    for rel in paths:
        m = re.search(r"in(\d+)_out(\d+)", rel)
        if not m:
            continue
        X, Y = load_truth(os.path.join(root, rel), int(m.group(1)))
        yield rel, rel.split("/")[0], X, Y


def iwls_benchmarks(indices=range(100), root: str = DEFAULT_IWLS) -> Iterator[IWLSBenchmark]:
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"IWLS 2020 benchmarks not found at {root}. Clone "
            "https://github.com/iwls2020-lsml-contest/iwls2020-lsml-contest into data/external/iwls2020"
        )
    for i in indices:
        yield load_iwls(i, root)
