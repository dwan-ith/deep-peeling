"""Smoke test: can the mixed-modulus architecture train, discretise and verify?"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch

from neural_circuits.architecture.mixed import MixedAlgebraicCircuit
from neural_circuits.benchmarks.mixed import MIXED_PROBLEMS, get_mixed_problem
from neural_circuits.architecture.pruning import reduce_circuit
from neural_circuits.verification.exhaustive import verify_exhaustive
from neural_circuits.synthesis.hardware_cost import circuit_cost, circuit_cost_breakdown


def run(key: str, hidden=(4, 4), epochs=400, seed=0):
    spec = get_mixed_problem(key)
    X, Y = spec.truth_table()
    print(f"=== {spec.name}  ({spec.n_inputs} in -> {spec.n_outputs} out, {X.shape[0]} rows)")
    torch.manual_seed(seed)
    t0 = time.time()
    model = MixedAlgebraicCircuit(
        spec.n_inputs, spec.n_outputs, hidden_sizes=hidden, max_degree=2,
        input_names=spec.input_names, output_names=spec.output_names,
        lambda_l1=0.002, warmup_epochs=60,
    )
    hist = model.train_circuit(X, Y, epochs=epochs, lr=0.1, verbose=False, sample_every=50)
    print(f"   train acc {hist['final_accuracy']:.3f}  ({time.time()-t0:.0f}s)")
    print("   per-layer ops:", model.describe()["layers"])

    t0 = time.time()
    discrete = model.to_discrete_circuit()
    print(f"   exported {discrete.n_neurons()} neurons, ops: {[n.op + ('/'+str(n.modulus) if n.op == 'mod' else '') for n in discrete.neurons]}")

    try:
        reduced, rep = reduce_circuit(discrete, spec.func)
        ver = verify_exhaustive(reduced, spec.func)
        print(f"   reduced cost {circuit_cost(reduced)} (verified={ver.equivalent})")
        print(f"   structure: {reduced.summary()}")
        print("   symbolic:")
        for line in reduced.symbolic():
            print("      ", line)
    except Exception as e:
        print("   reduce/verify FAILED:", e)


if __name__ == "__main__":
    for key in ["parity3_mixed", "parity4_mixed", "xor_majority4", "count_ge6_mod3_8"]:
        run(key, hidden=(4, 4), epochs=400)
        print()
