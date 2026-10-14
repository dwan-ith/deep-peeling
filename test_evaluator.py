import sys
import json
sys.stdout.reconfigure(encoding='utf-8')

from neural_circuits.core.evaluator import run_full_suite

print("Running full benchmark suite...", flush=True)
results = run_full_suite()

print("\n" + "="*80)
print(f"{'PROBLEM':<25} | {'PERCEPTRON':<12} | {'MLP (2-LAYER)':<14} | {'NEURAL CIRCUIT':<20} | {'EXACT FORMULA'}")
print("="*80)

for r in results:
    pname = r["problem_name"]
    lp_acc = f"{r['models']['linear_perceptron']['discrete_accuracy']:.0f}%"
    mlp_acc = f"{r['models']['standard_mlp']['discrete_accuracy']:.0f}%"
    nc_acc = f"{r['models']['neural_circuit']['discrete_accuracy']:.0f}%"
    nc_verified = " [Z3 OK]" if r['models']['neural_circuit']['z3_formally_verified'] else ""
    formula = r['models']['neural_circuit']['exact_formula']
    if len(formula) > 35:
        formula = formula[:32] + "..."
    print(f"{pname:<25} | {lp_acc:<12} | {mlp_acc:<14} | {nc_acc + nc_verified:<20} | {formula}")

print("="*80)

# Save JSON report
with open("benchmark_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\nSaved benchmark_results.json successfully!")
