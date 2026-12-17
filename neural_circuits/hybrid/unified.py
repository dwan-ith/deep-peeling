"""One circuit learner: no family hint, built from three existing pieces.

1. **Shared-probe front end** (``shared_probe.py``): one batch of membership
   queries shared across every output. Cheaply disposes of wires, constants,
   routing/mux banks, XOR groups, nested majorities, grouped ORs and
   popcount-style weight structure, plus small lookup tables.
2. **Joint deep peeling + decomposition** (``joint.py``, which itself calls
   frozen v4 arithmetic peeling and the query-based decomposition learner in
   ``decomp.py``): whatever the front end leaves unsolved is handed to the
   joint learner, which fits arithmetic (v4), splits on control inputs
   (Shannon splits chosen by flip queries, so multiplexers and opcodes are
   found without being named), and falls back to general decomposition.
3. **Counterexample repair.** ``decomp.py``/``joint.py`` already repair their
   own leaves. The front end's candidates have no such mechanism; this module
   adds it: an output the front end answered that is later refuted by a
   counterexample is demoted to a fresh :class:`~.decomp.DecompLearner`
   seeded at that counterexample, exactly the pattern ``joint.py`` already
   uses when a v4 leaf is refuted ("v4->decomp"). This was the integration
   SHARED_PROBE_REVIEW.md flagged as missing.

Every output ends up owned by exactly one of: the front-end graph, the joint
learner, or a repaired decomposition leaf. ``predict``/``z3_outputs`` dispatch
per output; ``repair`` routes a counterexample to the right owner.
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Callable, Dict, List, Optional

import numpy as np

from .decomp import Budget, DecompLearner
from .joint import DecompPeeler
from . import shared_probe


class UnifiedLearner:
    def __init__(self, F: Callable[[np.ndarray], np.ndarray], n: int, k: int, *,
                 seed: int = 0, time_limit: float = 600.0, probe_use_cover: bool = True,
                 joint_kw: Optional[dict] = None, decomp_kw: Optional[dict] = None,
                 repair_budget: float = 20.0):
        self.F, self.n, self.k = F, n, k
        self.seed, self.time_limit = seed, time_limit
        self.probe_use_cover = probe_use_cover
        self.joint_kw = dict(joint_kw or {})
        self.decomp_kw = dict(decomp_kw or {})
        self.repair_budget = repair_budget
        self.queries: Counter = Counter()
        self.graph = None              # shared_probe.Graph: owns outputs it solved
        self.methods: List[str] = []   # per-output front-end method label ("" if not front end)
        self.peeler: Optional[DecompPeeler] = None
        self.rest: List[int] = []      # output indices handed to the joint learner
        self.owner: Dict[int, str] = {}       # output -> "probe" | "joint"
        self.local_index: Dict[int, int] = {}  # output -> column inside the peeler (if owner == "joint")
        self.repaired: Dict[int, DecompLearner] = {}  # output -> demoted leaf, once refuted
        self.controls: tuple = ()      # set after fit() if the front end found a shared selector bank

    # ------------------------------------------------------------------ #
    def fit(self) -> "UnifiedLearner":
        def probed(X):
            self.queries["probe"] += len(X)
            return self.F(X)

        data = shared_probe.sample(self.n, probed, self.seed)
        self.graph, self.methods = shared_probe.fit(data, use_cover=self.probe_use_cover)
        self.controls = tuple(self.graph.controls)
        self.rest = [j for j in range(self.k) if self.graph.outputs[j] is None]
        for j in range(self.k):
            if j not in self.rest:
                self.owner[j] = "probe"
        if self.rest:
            cols = list(self.rest)

            def restricted(X):
                # not counted here: the peeler's own Counter already tracks every
                # row it sends, broken down by phase (see stats()).
                return self.F(X)[:, cols]

            self.peeler = DecompPeeler(restricted, self.n, len(cols), seed=self.seed,
                                        time_limit=self.time_limit, decomp_kw=self.decomp_kw,
                                        **self.joint_kw)
            self.peeler.fit()
            for i, j in enumerate(cols):
                self.owner[j] = "joint"
                self.local_index[j] = i
        return self

    # ------------------------------------------------------------------ #
    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.uint8)
        out = np.zeros((len(X), self.k), np.uint8)
        probe_js = [j for j in range(self.k) if self.owner.get(j) == "probe" and j not in self.repaired]
        if probe_js:
            P = self.graph.predict(X)
            for j in probe_js:
                out[:, j] = P[:, j]
        for j, L in self.repaired.items():
            out[:, j] = L.predict(L.root, X) if L.root is not None else 0
        for j in self.rest:
            if j in self.repaired:
                continue
            out[:, j] = self.peeler.predict(X, self.local_index[j])
        return out

    def z3_outputs(self, xs):
        """List of per-output z3 expressions, parallel to range(k). None means abstain."""
        import z3

        probe_out = self.graph.z3_outputs(xs)  # one pass covers every front-end output
        result = []
        for j in range(self.k):
            if j in self.repaired:
                L = self.repaired[j]
                result.append(None if L.root is None else _decomp_to_z3(L.root, xs))
            elif self.owner.get(j) == "probe":
                result.append(probe_out[j])
            else:
                i = self.local_index[j]
                result.append(self.peeler.z3_output(i, xs) if self.peeler.covered(i) else None)
        return result

    # ------------------------------------------------------------------ #
    def repair(self, j: int, x: np.ndarray) -> str:
        """x: a full input row on which output j is wrong. Returns what was done."""
        x = np.asarray(x, np.uint8)
        if j in self.repaired:
            L = self.repaired[j]
            if L.root is None:
                L.cex.append(x)
                try:
                    L.fit()
                except Budget:
                    pass
            else:
                try:
                    L.repair(x)
                except Budget:
                    pass
            return "decomp-repair"
        if self.owner.get(j) == "joint":
            return self.peeler.repair(self.local_index[j], x)
        # a front-end ("probe") answer was refuted: demote to a fresh decomposition
        # leaf seeded at the counterexample, the same move joint.py makes for v4.
        def f(X, j=j):
            self.queries["repair"] += len(X)
            return self.F(X)[:, j]

        L = DecompLearner(f, self.n, seed=self.seed + 1_000_003 + j,
                           deadline=time.time() + self.repair_budget, **self.decomp_kw)
        L.cex.append(x)
        try:
            L.fit()
        except Budget:
            pass
        self.repaired[j] = L
        return "probe->decomp"

    # ------------------------------------------------------------------ #
    def stats(self) -> dict:
        owner_counts = Counter(self.owner.values())
        method_counts = Counter(self.methods[j] for j in range(self.k) if self.owner.get(j) == "probe")
        joint_stats = self.peeler.stats() if self.peeler is not None else {}
        return {
            "queries_probe": self.queries["probe"],
            "queries_joint": int(joint_stats.get("queries", 0)),
            "queries_repair": self.queries["repair"],
            "queries_total": self.queries["probe"] + self.queries["repair"] + int(joint_stats.get("queries", 0)),
            "owner": dict(owner_counts),
            "probe_methods": dict(method_counts),
            "repaired": len(self.repaired),
            "joint": joint_stats,
        }


def _decomp_to_z3(root, xs):
    from .decomp import to_z3
    return to_z3(root, xs)
