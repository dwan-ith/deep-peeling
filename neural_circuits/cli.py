"""
Neural Circuits CLI.

Commands
--------
``train``       learn one polynomial neuron per output bit and verify it.
``compose``     learn a *compositional* circuit (neurons consuming neurons).
``verify``      re-verify a discovered circuit and report a proof object.
``benchmark``   multi-seed head-to-head comparison against baselines.
``degree``      discover the minimum polynomial degree a function needs.
``cegis``       counterexample-guided synthesis of an exact circuit.
``problems``    list the available benchmark problems.
``serve``       start the interactive web dashboard.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from neural_circuits.architecture.circuit import CompositionalNeuralCircuit
from neural_circuits.architecture.pruning import reduce_circuit
from neural_circuits.benchmarks.boolean_functions import BOOLEAN_PROBLEMS
from neural_circuits.benchmarks.comparisons import evaluate_problem
from neural_circuits.benchmarks.spec import ProblemSpec
from neural_circuits.core.benchmarks import SPEC_REGISTRY
from neural_circuits.neurons.polynomial import train_polynomial_circuit
from neural_circuits.synthesis.circuit_export import compile_function, repair_circuit_outputs
from neural_circuits.training.architecture_learning import (
    adaptive_degree_training,
    degree_sweep,
)
from neural_circuits.verification.exhaustive import verify_exhaustive
from neural_circuits.verification.z3_verifier import verify_circuit_z3


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _resolve_problem(name: str) -> ProblemSpec:
    key = name.lower()
    if key not in SPEC_REGISTRY:
        raise SystemExit(
            f"Unknown problem '{name}'. Available: {', '.join(sorted(SPEC_REGISTRY))}"
        )
    return SPEC_REGISTRY[key]


def _neuron_circuit(neuron, name: str):
    from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron

    circuit = DiscreteCircuit.empty(neuron.n_inputs, neuron.var_names)
    weights = {
        tuple(m): int(round(w)) for m, w in neuron.discrete_weights.items() if abs(w) > 1e-9
    }
    circuit.add_neuron(
        DiscreteNeuron(
            name=name,
            inputs=list(range(neuron.n_inputs)),
            weights=weights,
            bias=int(round(neuron.discrete_bias)),
            role="output",
        )
    )
    circuit.outputs = [circuit.n_inputs]
    circuit.output_names = [name]
    return circuit


def _print_rule(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_problems(args: argparse.Namespace) -> None:
    print(f"{'KEY':<20} | {'NAME':<34} | {'IN':>3} | {'OUT':>3} | STRUCTURE")
    print("-" * 92)
    for key, spec in sorted(SPEC_REGISTRY.items()):
        print(
            f"{key:<20} | {spec.name[:34]:<34} | {spec.n_inputs:>3} | "
            f"{spec.n_outputs:>3} | {spec.expected_structure}"
        )


def cmd_train(args: argparse.Namespace) -> None:
    spec = _resolve_problem(args.problem)
    X, Y = spec.truth_table()
    degree = args.degree or spec.min_poly_degree

    print(f"\n[+] Training polynomial neurons for: {spec.name}")
    print(f"    Inputs: {spec.input_names}")
    print(f"    Outputs: {spec.output_names}")
    print(f"    Max degree: {degree} | epochs: {args.epochs} | lr: {args.lr} | L1: {args.l1}")
    print("    Random initialisation, gradient descent, no LLM in the loop.")

    circuits = []
    neurons = []
    for j, oname in enumerate(spec.output_names):
        y_j = Y if spec.n_outputs == 1 else Y[:, j]
        neuron, hist = train_polynomial_circuit(
            X_train=X,
            Y_train=y_j,
            n_inputs=spec.n_inputs,
            max_degree=degree,
            var_names=spec.input_names,
            epochs=args.epochs,
            lr=args.lr,
            lambda_l1=args.l1,
            lambda_degree=args.degree_penalty,
            seed=args.seed,
            exact_discretize=True,
        )
        neurons.append(neuron)
        circuits.append(_neuron_circuit(neuron, oname))

    _print_rule("DISCOVERED CIRCUIT")
    for j, oname in enumerate(spec.output_names):
        neuron = neurons[j]
        circ = circuits[j]
        print(f"  {oname} = {neuron.get_symbolic_expression()}")
        print(f"    ANF (F_2)   : {neuron.get_boolean_ring_form()}")
        ver = verify_exhaustive(circ, _column(spec, j))
        smt = verify_circuit_z3(circ, _column(spec, j))
        print(f"    active terms : {circ.n_active_terms()}   max degree: {circ.max_degree()}")
        print(f"    exhaustive   : {'EQUIVALENT' if ver.equivalent else 'MISMATCH ' + str(ver.counterexample)}")
        print(f"    z3 miter     : {smt.solver_status} ({smt.detail})")
        netlist = compile_function(circ, _column(spec, j))
        if netlist is not None:
            print(f"    gates        : {netlist.summary()}")
        print()


def _column(spec: ProblemSpec, index: int):
    def func(*bits: int) -> int:
        value = spec.func(*bits)
        if isinstance(value, (list, tuple)):
            return int(bool(value[index]))
        return int(bool(value))

    return func


def cmd_compose(args: argparse.Namespace) -> None:
    spec = _resolve_problem(args.problem)
    X, Y = spec.truth_table()
    hidden = tuple(int(h) for h in str(args.hidden).split(",") if h.strip())

    print(f"\n[+] Training a COMPOSITIONAL circuit for: {spec.name}")
    print(f"    hidden layers: {hidden} | degree: {args.degree} | fan-in: {args.fan_in}")
    print(f"    epochs: {args.epochs} | lr: {args.lr} | seed: {args.seed}")

    torch.manual_seed(args.seed)
    model = CompositionalNeuralCircuit(
        n_inputs=spec.n_inputs,
        n_outputs=spec.n_outputs,
        hidden_sizes=hidden,
        max_degree=args.degree,
        input_names=spec.input_names,
        output_names=spec.output_names,
        lambda_l1=args.l1,
        gate_mode=args.gate,
        max_fan_in=args.fan_in,
        warmup_epochs=args.warmup,
    )
    hist = model.train_circuit(X, Y, epochs=args.epochs, lr=args.lr, verbose=args.verbose)
    circuit = model.to_discrete_circuit()
    repaired, report = repair_circuit_outputs(circuit, spec.func)
    reduced, reduction = reduce_circuit(repaired, spec.func)
    ver = verify_exhaustive(reduced, spec.func)
    smt = verify_circuit_z3(reduced, spec.func)

    _print_rule("COMPOSITIONAL CIRCUIT")
    print(f"  training accuracy : {hist.get('final_accuracy', 0.0) * 100:.1f}%")
    print(f"  coefficient repair: {report.to_dict()}")
    print(f"  structural reduction: {reduction.to_dict()}")
    print(f"  exhaustive check  : {'EQUIVALENT' if ver.equivalent else 'MISMATCH'}")
    print(f"  z3 miter proof    : {smt.solver_status} ({smt.detail})")
    print(f"  circuit size      : {reduced.summary()}")
    print("  structure:")
    for line in reduced.symbolic():
        print(f"    {line}")

    netlist = compile_function(reduced, spec.func)
    if netlist is not None:
        print(f"  compiled gates    : {netlist.summary()}")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "problem": spec.to_dict(),
                    "verified": ver.equivalent,
                    "circuit": reduced.summary(),
                    "symbolic": reduced.symbolic(),
                    "gates": netlist.summary() if netlist else None,
                    "history": {k: v for k, v in hist.items() if k != "history"},
                },
                f,
                indent=2,
            )
        print(f"  written to {args.output}")


def cmd_verify(args: argparse.Namespace) -> None:
    spec = _resolve_problem(args.problem)
    print(f"[+] Verifying the canonical exact representation of {spec.name}")
    from neural_circuits.algebra.transformations import truth_table_to_canonical_real
    from neural_circuits.architecture.topology import DiscreteCircuit, DiscreteNeuron

    column = [int(bool(_column(spec, 0)(*b))) for b in spec.rows()]
    poly = truth_table_to_canonical_real(column)
    circuit = DiscreteCircuit.empty(spec.n_inputs, spec.input_names)
    weights = {m: int(c) for m, c in poly.coeffs.items() if m and c}
    circuit.add_neuron(
        DiscreteNeuron(
            name="canonical",
            inputs=list(range(spec.n_inputs)),
            weights=weights,
            bias=int(poly.bias),
            role="output",
        )
    )
    circuit.outputs = [circuit.n_inputs]
    ver = verify_exhaustive(circuit, _column(spec, 0))
    smt = verify_circuit_z3(circuit, _column(spec, 0))
    print(f"  canonical terms   : {poly.n_terms()} (degree {poly.degree()})")
    print(f"  exhaustive        : {'EQUIVALENT' if ver.equivalent else 'MISMATCH'}")
    print(f"  z3 miter          : {smt.solver_status} -- {smt.detail}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    seeds = tuple(range(args.seeds))
    if args.problems:
        specs = [_resolve_problem(p) for p in args.problems]
    else:
        specs = list(BOOLEAN_PROBLEMS.values())

    print(f"\nRunning Neural Circuits benchmark suite ({len(specs)} problems, {len(seeds)} seeds)")
    print("=" * 96)
    header = (
        f"{'PROBLEM':<26} | {'PERCEPTRON':>10} | {'MLP':>10} | "
        f"{'POLY NEURON':>12} | {'COMPOSITIONAL':>14} | {'CANONICAL':>10}"
    )
    print(header)
    print("-" * 96)
    results = []
    for spec in specs:
        res = evaluate_problem(
            spec,
            seeds=seeds,
            epochs=args.epochs,
            hidden_sizes=tuple(int(h) for h in str(args.hidden).split(",") if h.strip()),
        )
        results.append(res)
        models = res["models"]

        def pct(key: str) -> str:
            entry = models.get(key, {})
            rate = entry.get("success_rate")
            if rate is None:
                return "-"
            return f"{rate * 100:.0f}%"

        print(
            f"{spec.name[:26]:<26} | {pct('linear_perceptron'):>10} | "
            f"{pct('standard_mlp'):>10} | {pct('polynomial_neuron'):>12} | "
            f"{pct('compositional_circuit'):>14} | "
            f"{models.get('canonical_exact', {}).get('n_terms', '-'):>10}"
        )
    print("-" * 96)
    print("Success rate = fraction of random seeds whose circuit was *proved* equivalent.")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Results written to {args.output}")


def cmd_degree(args: argparse.Namespace) -> None:
    spec = _resolve_problem(args.problem)
    X, Y = spec.truth_table()
    seeds = tuple(range(args.seeds))
    print(f"\n[+] Degree sweep for {spec.name} (seeds={seeds})")
    if args.adaptive:
        result = adaptive_degree_training(
            X,
            Y,
            spec.func,
            spec.n_inputs,
            max_degree=args.max_degree or spec.n_inputs,
            epochs=args.epochs,
            seed=args.seed,
            var_names=spec.input_names,
        )
        print(f"  trained with degree <= {result['trained_degree']}")
        print(f"  after exact reduction: degree {result['active_degree']}, "
              f"{result['active_terms']} terms, verified={result['verified']}")
        print(f"  {result['symbolic_expr']}")
        return

    sweep = degree_sweep(
        X,
        Y,
        spec.func,
        spec.n_inputs,
        max_degree=args.max_degree,
        epochs=args.epochs,
        seeds=seeds,
        var_names=spec.input_names,
    )
    print(f"\n  {'DEGREE':>6} | {'EXACT':>6} | {'SUCCESS':>8} | {'TERMS':>6} | {'DISC.DEG':>8}")
    print("  " + "-" * 44)
    for detail in sweep.details:
        print(
            f"  {detail['degree']:>6} | {str(detail['exact']):>6} | "
            f"{detail['success_rate'] * 100:>7.0f}% | {detail['mean_active_terms']:>6.1f} | "
            f"{detail['mean_active_degree']:>8.1f}"
        )
    print(f"\n  Minimum degree that reaches an exact circuit: {sweep.best_degree}")


def cmd_minimal(args: argparse.Namespace) -> None:
    """Report the *provably* minimal threshold representation of a function."""
    from neural_circuits.synthesis.minimality import minimal_degree_threshold

    spec = _resolve_problem(args.problem)
    result = minimal_degree_threshold(spec, max_degree=args.max_degree)
    print(f"\n[+] Minimal threshold representation of {spec.name}")
    if not result.feasible:
        print(f"  none found: {result.detail}")
        return
    print(f"  minimum degree      : {result.min_degree}")
    print(f"  minimum monomials   : {result.min_terms}")
    print(f"  bias                : {result.bias}")
    print(f"  representation      : {result.representation}")
    print(f"  detail              : {result.detail}")
    print("\n  per degree:")
    for degree, info in sorted(result.per_degree.items()):
        if info.get("feasible"):
            print(
                f"    degree {degree}: feasible with {info['n_terms']} monomial(s), "
                f"max |coefficient| {info['max_abs_coeff']}"
            )
        else:
            print(f"    degree {degree}: infeasible")


def cmd_mixed(args: argparse.Namespace) -> None:
    from neural_circuits.benchmarks.mixed import MIXED_PROBLEMS, get_mixed_problem
    from neural_circuits.architecture.mixed import MixedAlgebraicCircuit
    from neural_circuits.architecture.pruning import reduce_circuit
    from neural_circuits.synthesis.hardware_cost import circuit_cost, circuit_cost_breakdown

    key = args.problem
    if key not in MIXED_PROBLEMS:
        raise SystemExit(f"unknown mixed problem '{key}'. Available: {sorted(MIXED_PROBLEMS)}")
    spec = get_mixed_problem(key)
    X, Y = spec.truth_table()
    hidden = tuple(int(h) for h in str(args.hidden).split(",") if h.strip())

    print(f"\n[+] Training a MIXED-MODULUS algebraic circuit for: {spec.name}")
    print(f"    hidden: {hidden} | degree: {args.degree} | fan_in: {args.fan_in}")
    print(f"    epochs: {args.epochs} | pos_weight: {args.pos_weight} | seed: {args.seed}")

    torch.manual_seed(args.seed)
    model = MixedAlgebraicCircuit(
        spec.n_inputs, spec.n_outputs, hidden_sizes=hidden, max_degree=args.degree,
        input_names=spec.input_names, output_names=spec.output_names,
        lambda_l1=args.l1, warmup_epochs=args.warmup, max_fan_in=args.fan_in,
    )
    hist = model.train_circuit(
        X, Y, epochs=args.epochs, lr=args.lr, verbose=args.verbose,
        pos_weight=args.pos_weight, op_warmup_epochs=args.op_warmup,
    )
    print(f"\n  training accuracy: {hist.get('final_accuracy', 0.0) * 100:.1f}%")
    print("  learned ops per layer:", [
        [s[0] for s in layer.selected_op_specs()] for layer in model.layers
    ])

    discrete_raw = model.to_discrete_circuit()
    print(f"  exported {discrete_raw.n_neurons()} neurons: "
          f"ops={[n.op + ('/' + str(n.modulus) if n.op == 'mod' else '') for n in discrete_raw.neurons]}")

    raw_cost = circuit_cost(discrete_raw)
    reduced, report = reduce_circuit(discrete_raw, spec.func)
    ver = verify_exhaustive(reduced, spec.func)
    smt = verify_circuit_z3(reduced, spec.func)
    print(f"  reduction: {report.to_dict()}")
    print(f"  exhaustive : {'EQUIVALENT' if ver.equivalent else 'MISMATCH'} ({ver.detail})")
    print(f"  z3 miter   : {smt.solver_status}")
    print(f"  hw cost    : raw {raw_cost} -> reduced {circuit_cost(reduced)} NAND2")
    print(f"  circuit    : {reduced.summary()}")
    print("  structure:")
    for line in reduced.symbolic():
        print(f"    {line}")


def cmd_cegis(args: argparse.Namespace) -> None:
    from neural_circuits.training.cegis import run_cegis

    spec = _resolve_problem(args.problem)
    X, Y = spec.truth_table()

    def train_fn(Xs: torch.Tensor, Ys: torch.Tensor):
        torch.manual_seed(args.seed)
        model = CompositionalNeuralCircuit(
            n_inputs=spec.n_inputs,
            n_outputs=spec.n_outputs,
            hidden_sizes=tuple(int(h) for h in str(args.hidden).split(",") if h.strip()),
            max_degree=args.degree,
            input_names=spec.input_names,
            output_names=spec.output_names,
            lambda_l1=args.l1,
            gate_mode=args.gate,
            max_fan_in=args.fan_in,
            warmup_epochs=args.warmup,
        )
        model.train_circuit(Xs, Ys, epochs=args.epochs, lr=args.lr)
        return model, {"final_accuracy": 0.0}

    def to_circuit(model):
        circuit = model.to_discrete_circuit()
        repaired, _ = repair_circuit_outputs(circuit, spec.func)
        return repaired

    result = run_cegis(
        train_fn,
        X,
        Y,
        spec.func,
        to_circuit,
        max_iterations=args.iterations,
        seed=args.seed,
        verbose=True,
    )
    print(f"\n  verified: {result.verified} | iterations: {result.iterations} | "
          f"counterexamples: {len(result.counterexamples)}")
    print(f"  {result.detail}")
    if result.circuit is not None:
        print(f"  circuit: {result.circuit.summary()}")


# --------------------------------------------------------------------------- #
# hybrid threshold-modular learning ("peel-and-learn")
# --------------------------------------------------------------------------- #
def cmd_peel_families(args: argparse.Namespace) -> None:
    from neural_circuits.hybrid.tasks import DESCRIPTIONS, make_task

    print(f"\n  {'family':18s} {'prediction':13s} description")
    print("  " + "-" * 78)
    for fam, desc in DESCRIPTIONS.items():
        print(f"  {fam:18s} {make_task(fam, 64).prediction:13s} {desc}")


def _print_hybrid_model(model, truth=None) -> None:
    print(f"\n  exact circuit : {model.exact}")
    print(f"  chosen        : {model.info.get('chosen')}")
    print(f"  learned       : {model.describe()}")
    if model.exact:
        print(f"  size          : {model.circuit.size()}")
    if truth is not None:
        print(f"  ground truth  : {truth.describe()}")


def cmd_peel(args: argparse.Namespace) -> None:
    import numpy as np

    from neural_circuits.hybrid import PeelLearner, certify, check_equivalence, make_task
    from neural_circuits.hybrid.baselines import METHODS

    task = make_task(args.family, args.n, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    X, y = task.sample(args.samples, rng)
    if args.noise > 0:
        y = (y ^ (rng.random(len(y)) < args.noise)).astype(np.uint8)
    Xt, yt = task.sample(20_000, np.random.default_rng(10_000 + args.seed))
    primes = tuple(int(p) for p in args.primes.split(","))
    learner = PeelLearner(primes, noise=args.noise, degree=args.degree, seed=args.seed)
    print(f"\n[+] {task.name}: {args.samples:,} random examples, prediction = {task.prediction}")

    if args.certify:
        rep = certify(learner, X, y, task.truth, max_rounds=args.rounds)
        model = rep.model
        _print_hybrid_model(model, task.truth)
        print(f"  test accuracy : {(model.predict(Xt) == yt).mean():.4f}")
        print(f"  Z3 proof      : {rep.status} after {rep.rounds} counterexample round(s), {rep.proof_seconds:.1f}s")
    else:
        model = learner.fit(X, y)
        _print_hybrid_model(model, task.truth)
        print(f"  test accuracy : {(model.predict(Xt) == yt).mean():.4f}")
        print(f"  fit time      : {model.info.get('seconds', 0):.1f}s")
        if model.exact:
            eq = check_equivalence(model.circuit, task.truth)
            print(f"  Z3 proof      : {eq.status} over all 2^{args.n} inputs ({eq.seconds:.2f}s)")

    if args.compare:
        print("\n  baselines on the same examples (test accuracy):")
        for name in args.compare.split(","):
            pred = METHODS[name](X, y, seed=args.seed)
            print(f"    {name:9s} {(pred(Xt) == yt).mean():.4f}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump({"task": task.name, "model": model.circuit.to_dict() if model.exact else None,
                       "truth": task.truth.to_dict()}, f, indent=2)
        print(f"\n  wrote {args.output}")


def cmd_peel_data(args: argparse.Namespace) -> None:
    """Learn an exact rule from a CSV of 0/1 columns (last column = label)."""
    import numpy as np

    from neural_circuits.hybrid import PeelLearner

    raw = np.loadtxt(args.csv, delimiter=",", skiprows=1 if args.header else 0, dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1] < 2:
        raise SystemExit("CSV must have at least one input column and a label column")
    if not np.isin(raw, (0, 1)).all():
        raise SystemExit("all CSV entries must be 0 or 1")
    names = None
    if args.header:
        with open(args.csv) as f:
            names = [c.strip() for c in f.readline().split(",")][:-1]
    X, y = raw[:, :-1].astype(np.uint8), raw[:, -1].astype(np.uint8)
    primes = tuple(int(p) for p in args.primes.split(","))
    model = PeelLearner(primes, noise=args.noise, degree=args.degree).fit(X, y)
    if model.exact and names:
        model.circuit.names = tuple(names)
    print(f"\n[+] {args.csv}: {X.shape[0]:,} rows x {X.shape[1]} inputs")
    _print_hybrid_model(model)
    print(f"  training accuracy: {(model.predict(X) == y).mean():.4f}")
    if model.exact and args.verilog:
        with open(args.verilog, "w") as f:
            f.write(model.circuit.to_verilog(args.module))
        print(f"  wrote Verilog module '{args.module}' to {args.verilog}")
    if model.exact and args.output:
        with open(args.output, "w") as f:
            json.dump(model.circuit.to_dict(), f, indent=2)
        print(f"  wrote {args.output}")


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Neural Circuits - trainable algebraic logic beyond linear perceptrons"
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    p = sub.add_parser("problems", help="List the benchmark problems")
    p.set_defaults(func=cmd_problems)

    p = sub.add_parser("train", help="Train polynomial neurons on a problem")
    p.add_argument("-p", "--problem", default="xor2")
    p.add_argument("-d", "--degree", type=int, default=None)
    p.add_argument("-e", "--epochs", type=int, default=400)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--l1", type=float, default=0.02)
    p.add_argument("--degree-penalty", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("compose", help="Train a compositional neural circuit")
    p.add_argument("-p", "--problem", default="full_adder")
    p.add_argument("--hidden", default="4,4", help="hidden layer sizes, e.g. 4,4")
    p.add_argument("-d", "--degree", type=int, default=2)
    p.add_argument("--fan-in", type=int, default=None)
    p.add_argument("--gate", default="topk", choices=["topk", "hard_concrete"])
    p.add_argument("-e", "--epochs", type=int, default=600)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--l1", type=float, default=0.002)
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("-o", "--output", default=None)
    p.set_defaults(func=cmd_compose)

    p = sub.add_parser("verify", help="Verify a circuit against its specification")
    p.add_argument("-p", "--problem", default="xor2")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("benchmark", help="Multi-seed head-to-head comparison")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--hidden", default="4,4")
    p.add_argument("--problems", nargs="*", default=None)
    p.add_argument("-o", "--output", default=None)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("degree", help="Discover the minimum polynomial degree needed")
    p.add_argument("-p", "--problem", default="majority3")
    p.add_argument("--max-degree", type=int, default=None)
    p.add_argument("-e", "--epochs", type=int, default=300)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--adaptive", action="store_true", help="train wide, then reduce exactly")
    p.set_defaults(func=cmd_degree)

    p = sub.add_parser("minimal", help="Provably minimal threshold representation")
    p.add_argument("-p", "--problem", default="xor2")
    p.add_argument("--max-degree", type=int, default=None)
    p.set_defaults(func=cmd_minimal)

    p = sub.add_parser("mixed", help="Train a mixed-modulus algebraic circuit")
    p.add_argument("-p", "--problem", default="xor_majority4")
    p.add_argument("--hidden", default="4,4")
    p.add_argument("-d", "--degree", type=int, default=2)
    p.add_argument("--fan-in", type=int, default=None)
    p.add_argument("-e", "--epochs", type=int, default=600)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--l1", type=float, default=0.002)
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--op-warmup", type=int, default=300, help="epochs where only THR units may be active")
    p.add_argument("--pos-weight", type=float, default=None, help="class-imbalance correction for sparse positives")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_mixed)

    p = sub.add_parser("cegis", help="Counterexample-guided synthesis of an exact circuit")
    p.add_argument("-p", "--problem", default="full_adder")
    p.add_argument("--hidden", default="4,4")
    p.add_argument("-d", "--degree", type=int, default=2)
    p.add_argument("--fan-in", type=int, default=None)
    p.add_argument("--gate", default="topk", choices=["topk", "hard_concrete"])
    p.add_argument("-e", "--epochs", type=int, default=400)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--l1", type=float, default=0.002)
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_cegis)

    p = sub.add_parser("peel-families", help="List the threshold-modular task families")
    p.set_defaults(func=cmd_peel_families)

    p = sub.add_parser("peel", help="Learn a threshold-modular task by algebraic peeling, then prove it")
    p.add_argument("-f", "--family", default="par_and_thr")
    p.add_argument("-n", type=int, default=128, help="input width")
    p.add_argument("-N", "--samples", type=int, default=8192, help="random training examples")
    p.add_argument("--primes", default="2,3,5")
    p.add_argument("--noise", type=float, default=0.0, help="label-noise rate (enables RANSAC peeling)")
    p.add_argument("--degree", type=int, default=1, help="max polynomial-peeling degree (n^d features)")
    p.add_argument("--certify", action="store_true", help="counterexample-guided proof loop")
    p.add_argument("--rounds", type=int, default=25)
    p.add_argument("--compare", default=None, help="comma list of baselines, e.g. mlp,tree,gboost")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", "--output", default=None)
    p.set_defaults(func=cmd_peel)

    p = sub.add_parser("peel-data", help="Learn an exact threshold-modular rule from a 0/1 CSV")
    p.add_argument("csv")
    p.add_argument("--header", action="store_true", help="first row holds column names")
    p.add_argument("--primes", default="2,3,5")
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--degree", type=int, default=1, help="max polynomial-peeling degree (n^d features)")
    p.add_argument("--verilog", default=None, help="write the circuit as a Verilog module")
    p.add_argument("--module", default="learned_rule")
    p.add_argument("-o", "--output", default=None, help="write the circuit as JSON")
    p.set_defaults(func=cmd_peel_data)

    p = sub.add_parser("serve", help="Start the interactive web dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_serve)

    return parser


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from web.server import app

    print(f"\n[+] Neural Circuits dashboard on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args()
    if not getattr(args, "command", None):
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
