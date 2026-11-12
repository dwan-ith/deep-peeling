# Neural Circuits — trainable algebraic logic beyond linear perceptrons

A research prototype for the question:

> **Can training networks with higher-order computational units produce simpler
> exact circuits than conventional multilayer perceptrons and existing
> logic-network methods?**

Every circuit in this repository is learned by gradient descent from a random
initialisation — no language model takes part in any part of the pipeline —
and is then **proved** equivalent to its specification by an independent
checker.

---

## 1. The idea in one picture

An ordinary perceptron computes a linear form and thresholds it.  A Neural
Circuit unit computes a *multilinear polynomial* and thresholds it:

```
z(x) = b + Σ_S w_S · ∏_{i∈S} x_i          y = 1[z(x) > 0]
```

Because `x_i² = x_i` for Boolean inputs, this is the most general polynomial
that can be written down in the variables — and a single unit can already
represent relations a perceptron cannot:

| x₁ | x₂ | `x₁ + x₂ − 2x₁x₂` |
|---|---|-------------------|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

The interaction term `x₁x₂` is the whole point: the neuron represents a
*relationship* between inputs directly, instead of a stack of linear units
constructing it indirectly.

The project asks how far that goes.  It has three layers:

1. **Algebra** — three separate, rigorously related representations:
   real multilinear polynomials, the Boolean ring over **F₂**, and gate
   networks.
2. **Architecture** — units that consume the outputs of *other* units, so a
   circuit can compute intermediate results and reuse them.
3. **Proof** — every circuit is checked by exhaustive enumeration *and* by a
   Z3 miter, and the *provably minimal* threshold representation of a
   function can be computed exactly for comparison.

---

## 2. Recent research direction: the mixed-modulus algebraic network

The repository then grew a second architecture, implemented from the same
exact discrete IR — the "modular predicate" unit beside the
polynomial-threshold unit:

```
y = 1[P(x) > 0]                  THR  (polynomial-threshold unit)
y = 1[P(x) ≡ r (mod m)]        MOD-m (modular predicate unit)
```

The current state of that work, in one line: **the wiring works, the unit
semantics are exact, the ops are selectable — but the modular units are not
yet discovered preferentially.** Cp. Section 5.3 for the honest negative
result and `docs/RESEARCH_SPEC.md` for the collaboration contract.

Objective of that branch is not XOR, but RNS residue-checker synthesis and a
measured comparison against classical synthesis under a mapped-cost model.


```
neural_circuits/
├── algebra/          real polynomials, the Boolean ring (F_2), ANF, conversions
│   ├── anf.py            Möbius transforms; the canonical exact real form
│   ├── boolean_ring.py   the F_2 ring (XOR / AND / NOT)
│   ├── real_polynomial.py
│   └── transformations.py
├── neurons/          the higher-order polynomial unit
├── architecture/     discrete topology, learnable connectivity, exact reduction
│   ├── topology.py       DiscreteCircuit / DiscreteNeuron — the exact IR
│   ├── connections.py    hard-concrete and top-k gates
│   ├── circuit.py        MultiOutputNeuralCircuit, CompositionalNeuralCircuit
│   └── pruning.py        exactness-preserving structural reduction
├── training/         regularisation, degree discovery, CEGIS
├── verification/     exhaustive checking, Z3 miters, counterexamples
├── synthesis/        exact integer extraction, gate compilation, minimality oracle
├── benchmarks/       problem suites and the multi-seed comparison harness
├── core/             backwards-compatible shims (old import paths still work)
└── cli.py

tests/                pytest suite (43 tests)
experiments/          reproducible experiment scripts
web/                  interactive studio (unchanged UI, new endpoints)
```

---

## 3. What is different from the previous prototype

The previous version of this repository was a working but narrow prototype.
Five things were wrong with it, and all five are now fixed.

### 3.1 Verification was mislabelled

`verify_circuit_z3` did *not* use Z3 — it enumerated all `2ⁿ` inputs.  The
README and the evaluator nonetheless advertised "Z3 SMT Prover / Proven".

* Now: exhaustive checking and SMT checking are **separate functions** with
  separate names.  `neural_circuits.verification.exhaustive.verify_exhaustive`
  enumerates; `neural_circuits.verification.z3_verifier.verify_circuit_z3`
  builds a real miter in Z3 and asks the solver for a counterexample.  An
  `unsat` answer is a proof; a `sat` answer comes with a witness assignment.

### 3.2 The "Boolean ring" form was a pattern match

`get_boolean_ring_form()` recognised two hand-written signatures and
otherwise returned the real polynomial.  The README presented gate algebra,
the Boolean ring over F₂ and real polynomials as an *isomorphism*.  They are
not: XOR is `a + b` over F₂ but `a + b − 2ab` over the reals.

* Now: the two rings are separate objects with separate modules, and the
  conversion between them is **computed** (Möbius transform over GF(2) for the
  ANF, over the integers for the exact real form).  `get_boolean_ring_form()`
  returns a genuine algebraic normal form.

### 3.3 Discretisation rounded coefficients and hoped for the best

Rounding a coefficient from 0.49 to 0.5 can flip an input near the decision
boundary.  The prototype did this and then checked the result — sometimes
correctly reporting a mismatch, sometimes not checking at all.

* Now: the discretisation *solves* for the coefficients instead of rounding
  them.  The objective

  ```
  minimise  Σ |w_S| + |b|      subject to   1[P(x) > 0] = f(x)  ∀x
  ```

  is integer linear arithmetic with strict inequalities, which Z3 decides
  exactly.  The result is a circuit that is correct by construction, and it
  is verified afterwards anyway.  For a whole circuit the coefficients are
  found **bottom-up**, preserving the sign of every pre-activation on every
  input, so the discretised circuit computes precisely the same function as
  the trained network.

  The old rounding heuristic is still available (and still used by the live
  web UI, where a solver call per output would be too slow) — but it is no
  longer what the benchmark measures.

### 3.4 The benchmarks reported a single lucky run

One seed, one training run, and the MLP baseline hard-coded as
"not discretisable" (rather than actually extracting its circuit).

* Now: every model is trained with several random seeds and the **success
  rate** is reported; a model is called *verified* only when an independent
  checker proves equivalence; the MLP's learned function is extracted and
  compiled to gates like every other model; and the benchmark includes two
  reference points that are not learned at all — the **canonical exact
  polynomial** and the **provably minimal threshold representation**.

### 3.5 The architecture could not compose

The multi-output model trained one polynomial unit per output bit, each
reading the original inputs.  Nothing was ever fed to anything else.

* Now: `CompositionalNeuralCircuit` is a multi-layer network in which every
  unit computes a polynomial over the outputs of *earlier* units.  Wiring is
  learned, intermediate results are reused across outputs, and the whole
  network is reduced afterwards to an exact, verified circuit.

---

## 4. How to run it

```bash
pip install -r requirements.txt

# list the benchmark problems
python -m neural_circuits.cli problems

# learn one polynomial unit per output bit, then verify it
python -m neural_circuits.cli train -p parity3

# learn a compositional circuit (neurons consuming neurons)
python -m neural_circuits.cli compose -p full_adder --hidden 4,4

# discover the minimum degree a function needs
python -m neural_circuits.cli degree -p majority3

# ... or train wide and see whether the extra power is given back
python -m neural_circuits.cli degree -p majority3 --adaptive

# the PROVABLY minimal threshold representation (exact, solver-backed)
python -m neural_circuits.cli minimal -p parity3

# counterexample-guided synthesis
python -m neural_circuits.cli cegis -p full_adder

# multi-seed head-to-head comparison
python -m neural_circuits.cli benchmark --seeds 3 -o results.json

# the interactive studio
python -m neural_circuits.cli serve
# -> http://127.0.0.1:8000
```

Tests: `python -m pytest tests/ -q`

---

## 5. Results

All numbers below were produced by `python -m neural_circuits.cli benchmark
--seeds 3 --epochs 300` on this repository.  "Success rate" is the fraction of
random seeds for which the resulting circuit was **proved** equivalent to the
specification — not the fraction that merely classified the training rows
correctly.

| Problem | Perceptron | MLP (depth 2) | Polynomial neuron | Compositional circuit | Minimal threshold (reference) |
|---|---:|---:|---:|---:|---:|
| AND (2) | 100% | 100% | **100%** | **100%** | 2 terms, degree 1 |
| NAND (2) | 100% | 100% | **100%** | **100%** | 2 terms, degree 1 |
| Majority-3 | 100% | 100% | **100%** | **100%** | 3 terms, degree 1 |
| XOR (2) | 0% | 67% | **100%** | **100%** | 3 terms, degree 2 |
| MUX 2:1 | 0% | 67% | **100%** | **100%** | 3 terms, degree 2 |
| CRC-3 | 100% | 100% | **100%** | **100%** | 3 terms, degree 1 |
| Parity-3 | 0% | 33% | **100%** | 67% | 7 terms, degree 3 |
| Full adder | 0% | 33% | **100%** | **100%** | — (multi-output) |
| 2-bit comparator | 0% | 67% | **100%** | **100%** | 6 terms, degree 2 |
| MUX 4:1 | 0% | 100% | **100%** | 67% | 7 terms, degree 3 |

### 5.1 The strongest result: the learned circuit is *provably minimal*

The `synthesis.minimality` module decides, with Z3, whether a Boolean function
admits a threshold representation of degree `d` using at most `k` monomials.
It is exponential, so it is used for small problems — but when it applies it
settles the question "could any circuit have been smaller?":

| Function | Learned circuit | Provably minimal | Match? |
|---|---|---|---|
| XOR | 3 terms, degree 2 | 3 terms, degree 2 | **yes** |
| AND | 2 terms, degree 1 | 2 terms, degree 1 | **yes** |
| NAND | 2 terms, degree 1 | 2 terms, degree 1 | **yes** |
| Majority-3 | 3 terms, degree 1 | 3 terms, degree 1 | **yes** |
| MUX 2:1 | 3 terms, degree 2 | 3 terms, degree 2 | **yes** |
| Parity-3 | 7 terms, degree 3 | 7 terms, degree 3 | **yes** |
| 2-bit comparator | 6 terms, degree 2 | 6 terms, degree 2 | **yes** |
| MUX 4:1 | 8 terms, degree 3 | 7 terms, degree 3 | no (one term away) |

So for seven of eight functions the network, trained by gradient descent with
no knowledge of the answer, finds a representation that is **provably the
smallest possible** in the polynomial-threshold model.  This is a much
stronger statement than "it found a small circuit", and it is only
available because the minimality oracle exists.

The same result can be obtained *without* knowing the answer in advance:
`python -m neural_circuits.cli degree -p majority3 --adaptive` trains the
neuron with degree 3 and then removes the excess exactly, returning
`1[ x0 + x1 + x2 − 1 > 0 ]` — the minimal representation.

### 5.2 Composition produces shared intermediate results

The full adder is the clearest example.  The learned circuit is:

```
h0_1  = 1[ 4 > 0 ]
h0_2  = 1[ −5·B·Cin + 3 > 0 ]
h1_2  = 1[ −3·B − Cin + 2·h0_1·B − 6·A·B − 5·A·Cin + 2 > 0 ]
h1_3  = 1[ 7·h0_2·B + 7·h0_2·Cin − 2 > 0 ]
out_0 = 1[ A + h1_2·h1_3 − h1_3·A > 0 ]        (Sum)
out_1 = 1[ −h1_2 + 1 > 0 ]                     (Carry)
```

`h1_2` is read by **both** outputs — a shared intermediate computation that
the direct multi-output model cannot express at all, because in that model no
output is ever fed to another unit.  The circuit is verified equivalent by
exhaustive enumeration *and* by a Z3 miter.

### 5.3 Where composition does *not* yet win

The 4-bit ripple-carry adder is the honest negative result.  The
compositional model reaches ~90% bit accuracy but does not reach exactness,
while a single polynomial per output would need degree 8 — far beyond what
the architecture searches.  A ripple-carry adder needs a *chain* of four
dependent additions; the architecture currently reaches the accuracy but not
the exactness.  Larger problems are the natural next target, and they are
where the CEGIS loop and the SMT miter (rather than enumeration) become
necessary.

### 5.4 Gate-level comparison

Every learned circuit is compiled to gates with the same tool used for the
classical baselines (Shannon expansion), and Quine–McCluskey minimisation
gives the classical two-level reference:

| Problem | Learned circuit | QM-minimised SOP | Depth (learned / QM) |
|---|---:|---:|---:|
| XOR | 4 gates | 5 gates | 4 / 3 |
| MUX 2:1 | 3 gates | 4 gates | 3 / 3 |
| Majority-3 | 7 gates | 5 gates | 6 / 3 |
| Parity-3 | 10 gates | 14 gates | 7 / 6 |
| 2-bit comparator | 14 gates | 19 gates | 9 / 7 |

The learned circuits are smaller than the QM two-level form for the
parity-like and comparator functions, and *larger* for Majority-3 — a
threshold function that QM happens to express very compactly.  This is a
sanity check, not a headline result:

* the QM column is a single-output, two-level form, which is not the same
  kind of object as the learned circuit;
* gate count is a proxy.  Area, delay and energy need a technology mapping
  that has not been performed, and no comparison against ABC, Espresso or
  SAT-based synthesis has been made.

---

## 6. Honest limitations

These are real, and they are not worked around in the code or the numbers.

* **The compositional architecture is not yet smaller.**  On the problems
  tested, the direct polynomial unit produces *fewer* polynomial terms than
  the compositional circuit.  Composition buys expressiveness and shared
  intermediates, not automatically a smaller circuit.  The reduction step is
  what recovers compactness, and it is verified rather than regularised.
* **The minimality oracle is exponential.**  It is applied to small problems
  only.  For larger ones there is no proof of minimality, only a comparison.
* **No hardware numbers.**  Gate counts are a proxy.  Area, delay and energy
  require a technology mapping that has not been done.
* **The benchmark suite is small and mostly hand-picked.**  Random Boolean
  functions are supported and tested
  (`benchmarks.boolean_functions.random_boolean_spec`), but they are not yet
  part of the default suite.
* **The optimiser is fragile.**  Several failure modes had to be designed
  around and are documented in the code: sparsity penalties applied from step
  zero collapse the network; an unnormalised `L₁` penalty collapses deeper
  networks; straight-through gates saturate and can never reopen.  These are
  worked around with warm-ups, normalisation and schedules — not solved.
* **SAT integration is not implemented.**  The architecture can be encoded
  for an SMT miter and the CEGIS loop already trains against counterexamples,
  but there is no SAT solver in the loop and no measured result.

---

## 7. What is *not* claimed

* That polynomial neurons are new.  Polynomial-threshold functions are a
  well-established area (Minsky–Papert; O'Donnell & Servedio), and
  differentiable logic networks (Petersen et al., NeurIPS 2022) already learn
  logic circuits.  The claim here is about a *combination* — higher-order
  units, learned wiring, shared intermediates, complexity-aware training and
  exact equivalence proof — and even that combination has not been checked
  against the most recent prior art.
* That the circuits are smaller than the best existing synthesis tools.
  ABC, Espresso and modern SAT-based synthesis are not yet in the comparison.
* That Neural Circuits is a Neural Computer.  There is no persistent state,
  no general runtime, and no learned execution over sequences of operations.

---

## 8. Method summary

```
                 ┌───────────────────────────────────────────┐
   spec  ──────▶│  train (random init, gradient descent)     │
                 │  · degree-weighted sparsity               │
                 │  · learned wiring (top-k / hard-concrete)  │
                 │  · input skip connections                 │
                 └───────────────┬───────────────────────────┘
                                 ▼
                 ┌───────────────────────────────────────────┐
                 │  discretise exactly (Z3 integer linear)  │
                 │  · smallest integer coefficients         │
                 │  · bottom-up, sign-preserving             │
                 └───────────────┬───────────────────────────┘
                                 ▼
                 ┌───────────────────────────────────────────┐
                 │  reduce exactly (verified removals)      │
                 │  · monomials · wires · dead neurons      │
                 └───────────────┬───────────────────────────┘
                                 ▼
                 ┌───────────────────────────────────────────┐
                 │  verify  · exhaustive  AND  Z3 miter     │
                 └───────────────────────────────────────────┘
```

Every arrow preserves a guarantee.  Nothing in the chain is "probably right".

---

## 9. References for the surrounding literature

* Minsky & Papert, *Perceptrons* (1969) — the linear separability barrier.
* O'Donnell & Servedio, *Extremal Properties of Polynomial Threshold
  Functions* (2003) and *New Degree Bounds for Polynomial Threshold
  Functions* (2003) — the mathematical foundation of the unit used here.
* Petersen, Bishara & Shukla, *Deep Differentiable Logic Gate Networks*
  (NeurIPS 2022) — the closest existing approach to learning logic circuits.
* Chen, Baranov, Yang, Karri & Pearce, *Neural Network as Boolean Circuit:
  a Bidirectional Perspective* (NEWCAS 2026) — extracting circuits from
  trained networks and comparing gate costs.
* Elser & Lal, *Learning with Boolean Threshold Functions* (2026 preprint) —
  constraint-based training of threshold networks.
* CryptoMiniSat and related work — algebraic (XOR/Gaussian) reasoning inside
  SAT solvers, the natural home for a future SAT integration.

---

## 10. License

See the repository for licensing information.
