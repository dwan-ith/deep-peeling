"""
Neural Circuits CLI.
Provides commands:
  - train: Train a neural circuit on any benchmark or custom truth table.
  - benchmark: Run the full head-to-head comparison suite.
  - verify: Formally verify circuit equivalence with Z3.
  - serve: Start the interactive web dashboard.
"""

import sys
import argparse
import json
import torch

from neural_circuits.core.benchmarks import ALL_PROBLEMS
from neural_circuits.core.polynomial_neuron import train_polynomial_circuit, verify_circuit_z3
from neural_circuits.core.circuit import MultiOutputNeuralCircuit
from neural_circuits.core.evaluator import run_full_suite, evaluate_single_problem


def cmd_benchmark(args):
    print("\nRunning Neural Circuits Empirical Benchmark Suite...")
    print("=" * 80)
    results = run_full_suite()
    print(f"{'PROBLEM':<25} | {'PERCEPTRON':<12} | {'MLP (2-LAYER)':<14} | {'NEURAL CIRCUIT':<20} | {'Z3 VERIFIED'}")
    print("=" * 80)
    for r in results:
        pname = r["problem_name"]
        lp_acc = f"{r['models']['linear_perceptron']['discrete_accuracy']:.0f}%"
        mlp_acc = f"{r['models']['standard_mlp']['discrete_accuracy']:.0f}%"
        nc_acc = f"{r['models']['neural_circuit']['discrete_accuracy']:.0f}%"
        verified = "YES (Proven)" if r['models']['neural_circuit']['z3_formally_verified'] else "NO"
        print(f"{pname:<25} | {lp_acc:<12} | {mlp_acc:<14} | {nc_acc:<20} | {verified}")
    print("=" * 80)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Results written to {args.output}")


def cmd_train(args):
    prob_key = args.problem.lower()
    if prob_key not in ALL_PROBLEMS:
        print(f"Unknown problem '{args.problem}'. Available: {list(ALL_PROBLEMS.keys())}")
        return

    prob = ALL_PROBLEMS[prob_key]()
    print(f"\n[+] Training Neural Circuit for: {prob['name']}")
    print(f"    Inputs: {prob['input_names']}, Outputs: {prob['output_names']}")
    print(f"    Max Degree: {args.degree or prob.get('min_poly_degree', prob['n_inputs'])}")
    print(f"    Epochs: {args.epochs}, Learning Rate: {args.lr}, L1 Sparsity: {args.l1}")
    print("    Starting optimization from random weights (No LLM in the loop)...")

    if prob["n_outputs"] == 1:
        model, hist = train_polynomial_circuit(
            X_train=prob["X"],
            Y_train=prob["Y"],
            n_inputs=prob["n_inputs"],
            max_degree=args.degree or prob.get("min_poly_degree", prob["n_inputs"]),
            var_names=prob["input_names"],
            epochs=args.epochs,
            lr=args.lr,
            lambda_l1=args.l1,
            verbose=True
        )
        print("\n" + "="*50)
        print("SYNTHESIZED EXACT DISCRETE NEURAL CIRCUIT:")
        print(f"  Exact Real Polynomial : {hist['symbolic_expr']}")
        print(f"  Boolean Ring / ANF   : {hist['boolean_ring']}")
        print(f"  Discrete Parameters  : {hist['discrete_info']}")
        is_verified = verify_circuit_z3(model, prob["func"])
        print(f"  Z3 Formal Verification: {'SUCCESS (100% Exact)' if is_verified else 'FAILED'}")
        print("="*50)
    else:
        circuit = MultiOutputNeuralCircuit(
            n_inputs=prob["n_inputs"],
            n_outputs=prob["n_outputs"],
            max_degree=args.degree or prob.get("min_poly_degree", prob["n_inputs"]),
            input_names=prob["input_names"],
            output_names=prob["output_names"]
        )
        circuit.train_circuit(prob["X"], prob["Y"], epochs=args.epochs, lr=args.lr, lambda_l1=args.l1)
        summary = circuit.get_circuit_summary()
        print("\n" + "="*50)
        print("SYNTHESIZED MULTI-OUTPUT NEURAL CIRCUIT:")
        for s in summary:
            print(f"  Output '{s['output_name']}': {s['symbolic_expr']}")
            print(f"    Boolean Ring / ANF: {s['boolean_ring']}")
        print("="*50)


def cmd_serve(args):
    import uvicorn
    from web.server import app
    print(f"\n[+] Launching Neural Circuits Web Dashboard on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description="Neural Circuits - Trainable Algebraic Logic Beyond Linear Perceptrons")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # benchmark
    p_bench = subparsers.add_parser("benchmark", help="Run full empirical benchmark suite")
    p_bench.add_argument("-o", "--output", help="Save results to JSON file", default=None)

    # train
    p_train = subparsers.add_parser("train", help="Train a neural circuit on a logic function")
    p_train.add_argument("-p", "--problem", default="xor", help=f"Problem: {list(ALL_PROBLEMS.keys())}")
    p_train.add_argument("-d", "--degree", type=int, default=None, help="Maximum polynomial degree")
    p_train.add_argument("-e", "--epochs", type=int, default=300, help="Training epochs")
    p_train.add_argument("--lr", type=float, default=0.05, help="Learning rate")
    p_train.add_argument("--l1", type=float, default=0.015, help="L1 sparsity regularization")

    # serve
    p_serve = subparsers.add_parser("serve", help="Start the interactive web dashboard")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command == "benchmark":
        cmd_benchmark(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "serve":
        cmd_serve(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
