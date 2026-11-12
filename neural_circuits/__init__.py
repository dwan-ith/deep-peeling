"""
Neural Circuits — trainable algebraic logic beyond linear perceptrons.

This package is organised around five research milestones:

1. ``neural_circuits.algebra``       — exact algebraic representations
                                     (real multilinear polynomials, the Boolean
                                     ring over F_2, and algebraic normal form).
2. ``neural_circuits.neurons``       — the higher-order polynomial unit itself.
3. ``neural_circuits.architecture``  — discrete circuit topology plus the
                                     *compositional* architecture in which neurons
                                     consume other neurons' outputs.
4. ``neural_circuits.training``      — regularisation, architecture discovery
                                     (degree/grow-and-prune) and the
                                     counterexample-guided (CEGIS) loop.
5. ``neural_circuits.verification``  — exhaustive and SMT-based equivalence
                                     checking with counterexample reporting.
6. ``neural_circuits.synthesis``     — exact integer coefficient extraction,
                                     gate-level compilation and classical
                                     Boolean minimisation baselines.
7. ``neural_circuits.benchmarks``    — problem suites and the multi-seed
                                     comparison harness.

No large language model participates in any part of the pipeline: every circuit
is learned by gradient descent from random initialisation and then *proved*
equivalent to its specification by an independent checker.
"""

__version__ = "0.2.0"

__all__ = ["__version__"]
