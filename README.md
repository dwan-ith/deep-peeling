# Neural Circuits — exact learning of threshold-modular logic

Give it examples of a yes/no rule. If the rule mixes **threshold logic**
(AND, OR, votes, "at least k") with **modular logic** (parity, checksums,
"the weighted count is 0 mod 3"), it returns the **exact circuit** behind the
data and a **Z3 proof** that the circuit is right, at input widths where
neural networks, logic-gate networks and tree ensembles fail.

```
$ python -m neural_circuits.cli peel -f mod3_and_thr -n 200 -N 6000 --compare mlp,tree,gboost

  learned       : ([x5 + x25 + 2*x31 + 2*x107 + 2*x108 + x197 + 1 = 0 (mod 3)] AND [x47 + x75 + x81 + x87 + x101 + x131 + x187 >= 4])
  ground truth  : ([x5 + x25 + 2*x31 + 2*x107 + 2*x108 + x197 + 1 = 0 (mod 3)] AND [x47 + x75 + x81 + x87 + x101 + x131 + x187 >= 4])
  test accuracy : 1.0000
  Z3 proof      : equivalent over all 2^200 inputs (0.05s)

  baselines on the same examples (test accuracy):
    mlp       0.8082
    tree      0.7540
    gboost    0.8331
```

---

## 0. Deep peeling (the current headline)

The single-layer learner below is the foundation. **Deep peeling** stacks it:
each output is fitted by one exact neuron over a growing *pool* of signals, and
when no neuron fits, algebraic rules propose hidden signals (count digits such
as carries, multiplexer selects found by cofactoring, decision lists) that
become a new layer. Every result is then **proved** equal to the reference
circuit (Z3, or every input for small widths).

Method version **v4** (`neural_circuits/hybrid/deep.py`), 17 circuit families ×
3 seeds, random examples + membership queries
([results/hybrid/DEEP_V4.md](results/hybrid/DEEP_V4.md)):

| | result |
|---|---|
| adders 8 / 32 / **128** bits | all outputs proven, 0 counterexamples, **128-bit in 15 s from 8,000 examples** |
| multipliers 4 / 6 / 8 bits, subtractor | all proven on every seed |
| popcount, Hamming encoder, two-level vote, decoder | all proven |
| comparator, max, priority encoder, 8-bit shifter | all proven (these need membership queries) |
| 16-bit barrel shifter | **fails** (0/16 on every seed) |
| random examples only, no queries | all arithmetic families still proven; comparator, max, priority and 16-bit shifter fail |
| examples needed | 32-bit adder: 256 examples suffice on all seeds |

- **Ablations:** without the count rule or the pairwise products, the 6-bit
  multiplier drops to 3/12 outputs. Without decision lists, the comparator
  (1/2) and priority encoder (3/5) fail. A single layer gets 1/33 adder outputs.
  The count rule has a cost: on the comparator it *slows* learning (64 s with
  it, 7 s without).
- **Input order matters for speed:** with input positions shuffled, everything
  is still proven, but a 32-bit adder takes ~55 s instead of 1 s.
- **Real circuits (EPFL suite):** adder 129/129, cavlc 11/11, int2float 7/7,
  dec 256/256, ctrl 26/26, router 27/30. Most of the large arithmetic and
  control circuits are only partly solved or not at all
  ([EPFL_V4.md](results/hybrid/EPFL_V4.md)). EPFL is *seen* for v4: v4's fixes
  came from v3's EPFL failures ([V3_VS_V4.md](results/hybrid/V3_VS_V4.md)).
- **Theory:** exact identification of parity–count circuits (adders,
  multiplier columns) from uniform examples, with a sample bound
  ([docs/THEORY.md](docs/THEORY.md)). Everything else is heuristic and
  covered by experiments.
- **Still to come:** gradient baselines (MLP, DiffLogic, tree, RNN;
  `experiments/baselines.py`), the backprop-internals measurement, and an
  unseen benchmark.

```bash
python experiments/deep_v2.py --suite core --workers 2     # the tables above (v4 learner)
python -m uvicorn web.server:app --port 8765                # the studio (below)
```

**Studio** (`web/`): type a function of input words (`a + b`, `a < b`,
`s ? b : a`, `maj(a, b, c)`), watch deep peeling build the circuit from part
of the truth table, and poke the proven result. A second tab learns CNF
formulas the same way and reads the models (or a proof of unsatisfiability)
off the learned circuit. Up to 10 input bits, because every row is checked.

---

## 1. The idea

There are two classical "perceptrons", and each has an exact learning rule:

| | threshold unit `1[w·x ≥ θ]` | modular unit `1[a·x + b ≡ 0 (mod p)]` |
|---|---|---|
| computes | AND, OR, majority, comparisons | XOR, parity, mod-p counts, code checks |
| learned exactly by | linear programming / the perceptron rule | Gaussian elimination over Z_p |
| fails on | parity | anything with a threshold in it |

Real logic mixes them, and then **each rule fails on its own**. Gradient
descent doesn't rescue it either: finding a hidden parity is the textbook
statistical-query barrier, costing `n^Ω(k)` for a k-bit parity among n inputs.

**Peel-and-learn** combines the two exact rules:

1. **Peel.** If `f = (congruences mod p) AND (anything)`, every positive example
   satisfies the congruences. So Gaussian elimination over Z_p *on the positive
   examples only* recovers the modular part exactly. The other part cannot
   contaminate it.
2. **Learn.** Restricted to the examples inside that subspace, the label is the
   remaining part. A threshold there is fitted exactly by an L1-minimal integer LP.
3. **If nothing is exact, peel harder.**
   - *XOR peeling:* look for a parity of 1–2 inputs `x_S` such that `f ⊕ x_S`
     is peelable (a degree-3 Fourier screen ranks the candidates). A binary
     adder's sum bit has exactly this form: `a_k ⊕ b_k ⊕ carry`, and the carry
     is a threshold.
   - *Polynomial peeling* (`--degree d`): the same null-space step on monomials
     of degree ≤ d, for modular sides such as `a·x ≢ 0 (mod 3)`.
4. **Choose and prove.** Try `f`, `NOT f`, and no peeling, and keep the smallest
   circuit consistent with every example. Then prove it equal to the reference
   with a Z3 miter. That works at n = 1024 because it never enumerates the 2^n inputs.

Theory, proofs, assumptions and the honest boundary are in
**[docs/HYBRID.md](docs/HYBRID.md)**.

---

## 2. Results

Full tables: **[results/hybrid/REPORT.md](results/hybrid/REPORT.md)**.

- **Data:** about 6,800 runs, 3 seeds each, 20,000 fresh test examples.
- **"Solved":** at least 99% test accuracy on at least 2 of 3 seeds.
- **Baseline budgets:** MLP 3,000 Adam steps; logic-gate network 2,000 steps. Gradient-method failures are failures *at these budgets*.

**Every one of the hybrid's successful runs was proven exactly equal to the
ground truth by Z3** (678 of 678 in the width sweep).

### Examples needed vs input width — *parity of 6 bits AND majority of 7*

| method | n=16 | n=32 | n=64 | n=128 | n=256 | n=512 | n=1024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **peel-and-learn** | **256** | **256** | **512** | **1,024** | **2,048** | **4,096** | **8,192** |
| MLP | 8,192 | > 65,536 | > 65,536 | > 65,536 | | | |
| differentiable logic-gate net | > 16,384 | > 16,384 | > 16,384 | | | | |
| logistic regression | > 65,536 | > 65,536 | > 65,536 | > 65,536 | | | |

The hybrid's sample cost grows **linearly** (about 8n). The MLP stops working at n = 32.

### Examples needed vs parity size k (n = 64)

| method | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **peel-and-learn** | **256** | **512** | **512** | **512** | **512** | **512** | **512** |
| MLP | 4,096 | 8,192 | 16,384 | 65,536 | > 65,536 | > 65,536 | > 65,536 |
| gradient boosting | 4,096 | 16,384 | 65,536 | > 65,536 | > 65,536 | > 65,536 | > 65,536 |
| decision tree | 4,096 | > 65,536 | > 65,536 | > 65,536 | > 65,536 | > 65,536 | > 65,536 |

Flat for the hybrid, exponential-looking for everything else. This is the
statistical-query separation, measured directly.

![scaling](results/hybrid/fig_scaling.png)

### Real benchmark: IWLS 2020 *learning from examples* (100 functions)

Full table: **[results/hybrid/REAL_REPORT.md](results/hybrid/REAL_REPORT.md)**.
Fit on train + validation (12,800 rows), mean accuracy on the 6,400 held-out rows.

| method | adders | comparators | all 100 |
|---|---:|---:|---:|
| **peel front-end + boosting** | **99.17** | **99.51** | **88.69** |
| same, without XOR peeling (ablation) | 81.33 | 99.51 | 86.90 |
| MLP | 84.22 | 96.82 | 86.02 |
| gradient boosting | 81.39 | 99.34 | 85.92 |
| decision tree | 75.98 | 98.26 | 81.80 |
| differentiable logic-gate net | 67.46 | 87.35 | 77.45 |

The adder **sum** bits (ex00–ex08, 32–512 inputs) are where every baseline
collapses: 49–65% from n = 128 up. The MLP still gets 97–98.5% at n = 32–64. XOR peeling recovers them at 97.7–99.9%.
In every case it finds the right pair of top bits on its own (e.g.
`x255 ⊕ x511 ⊕ [threshold]` at n = 512). It also recovers:
- comparators as a single threshold unit;
- adder carries as thresholds;
- a 16-input parity exactly (ex74; trees and boosting reach 51%).

27 of 100 functions get an exact circuit consistent with all 12,800 training rows.

**How this compares to the 2020 contest** ([Rai et al. 2021, arXiv 2012.02530](https://arxiv.org/abs/2012.02530)):
- The winning team averaged 88.69%, the same number. The winner and the
  runner-up solved many arithmetic cases by matching against **hand-written
  adder/multiplier templates**. They report that their general learners sat at
  ~50% on exactly these adder cases.
- Peel-and-learn has no templates: the arithmetic structure is *learned*.
- Contest entries also had to fit in 5,000 AND gates. Our circuits have no size
  limit, so this is a comparison of accuracy only, not a valid contest entry.
- Multiplier middle bits, square roots and CIFAR stay at 50–75% for every
  method, including this one.

Two cautions:
- Most "congruences" found on MNIST, PicoJava and MCNC are trivial: inputs
  that are constant within one class. The report labels them `TRIVIAL`.
- Exact rules on adders and comparators are not exact on unseen inputs
  (98–99.9%). A carry's low-bit weights matter on only a `2^{-k}` fraction of
  inputs, so *no* learner can pin them down from random examples
  (docs/HYBRID.md §4c).

### XOR peeling at scale (experiment H, examples needed to reach 99%)

| family | method | n=32 | n=64 | n=128 | n=256 |
|---|---|---:|---:|---:|---:|
| parity of 2 XOR threshold of 15 | **peel-and-learn** | **512** | **1,024** | **2,048** | **4,096** |
| | MLP | 8,192 | 16,384 | 32,768 | > 32,768 |
| | boosting / tree / logistic | > 32,768 | > 32,768 | > 32,768 | > 32,768 |
| adder sum bit (16–24-bit adder) | **peel-and-learn** | **4,096** | **8,192** | **16,384** | **16,384** |
| | MLP / boosting / tree / logistic | > 32,768 | > 32,768 | > 32,768 | > 32,768 |

All 66 successful runs on the parity family were proven exactly correct by Z3.
None of the adder runs is proven, for the identifiability reason above.

### Ordinary logic: LogicSR-Core (2,556 outputs, 50% of each truth table to train)

Full table: [results/hybrid/REAL_LOGICSR.md](results/hybrid/REAL_LOGICSR.md).

| method | mean test accuracy | outputs recovered *exactly* (100% held-out) |
|---|---:|---:|
| **peel front-end + boosting** | **89.73** | 830 |
| decision tree | 88.45 | 738 |
| logistic regression | 87.33 | 483 |
| gradient boosting | 86.15 | 665 |

Peeling does not hurt on plain AND/OR/NOT logic. On the AN, ANO and BBM suites
it is within a point of the decision tree. It wins on the outputs LogicSR took
from IWLS: 202 of 478 recovered exactly, against 121 for the tree and 127 for
boosting. The noisy-label suites are run without noise mode.

### Polynomial peeling (experiment G, n = 16–48)

| family | peel, degree 1 | **peel, degree 2** | MLP | gradient boosting |
|---|---:|---:|---:|---:|
| mod-3 check OR majority, n = 48 | fails | **4,096** (3/3 proven) | 16,384 | 32,768 |
| mod-5 residue set AND majority, n = 48 | fails | **8,192** (3/3 proven) | 16,384 | 32,768 |

Examples needed to reach 99%. Here the MLP does eventually succeed: degree-2
peeling is 2–8× more sample-efficient and returns proven circuits, but this is
not the large separation of the parity families. Degree 4 learns
`parity-of-6 ⊕ majority-of-7` at n = 16 only to 99% accuracy, and none of
those runs is proven.

### Where it does **not** work (reported, not hidden)

- **`parity-of-6 XOR threshold`:** no side of the function is peelable. XOR
  peeling handles parities of ≤ 2 inputs only; this one would need `n^6`
  candidates. Every method fails beyond n = 16 (docs/HYBRID.md §5).
- **Polynomial peeling costs `n^d` features**, so it is practical for degree 2
  up to n ≈ 90 and degree 4 up to n ≈ 16.
- **Pure parity is Gaussian elimination's home turf.** With no threshold part,
  plain Gaussian elimination needs ≈ n examples (128 at n ≤ 128). The hybrid
  needs up to 4× more, because it peels from the positive half of the data and
  demands redundancy as evidence. The hybrid's value is on *mixed* functions,
  where Gaussian elimination fails outright.
- **Label noise** (parity AND threshold, n = 64, 16,384 examples): the exact mode
  needs clean labels and drops to about 74% at 0.1% noise. The RANSAC mode
  (`--noise`) stays at **100%, exactly recovered, up to 2% noise**, and falls to 80% at
  5%, as the `(1 − η)^n` analysis predicts. The MLP, trees and boosting stay at
  about 75% throughout.
- **Exactness needs either enough examples or counterexamples.** From random
  examples alone a consistent threshold can still differ from the true one on
  unseen inputs. `certify` uses Z3 counterexamples, and the number of rounds is
  always reported, because that is oracle access. Counterexamples do **not**
  rescue the algebra itself: the learner needs about n + 24 positive examples
  before any congruence can be peeled. Below that, certification fails
  immediately (REPORT.md, table E). Families with rare positives, like 3 parity
  checks AND a threshold (1 in 16 positive), need about 32n examples.
- **Prior work:** the ingredients are classical (learning affine subspaces from
  positives, LP halfspaces, Gaussian elimination). The contribution is the
  composition, the exact certification, and the measured separation. See
  docs/HYBRID.md §6 for what still has to be verified before claiming novelty.

---

## 3. Use it

```bash
pip install -r requirements.txt

# the task families and what the theory predicts for each
python -m neural_circuits.cli peel-families

# learn a hidden rule over n inputs from N random examples, then prove it
python -m neural_circuits.cli peel -f par_and_thr -n 512 -N 8192 --compare mlp,gboost

# counterexample-guided certification
python -m neural_circuits.cli peel -f code_and_weight -n 128 -N 4096 --certify

# your own data: a 0/1 CSV, last column is the label -> exact rule + Verilog
python -m neural_circuits.cli peel-data rules.csv --header --verilog rule.v -o rule.json

# reproduce every number in results/hybrid/
python experiments/hybrid_paper.py --exp all --workers 10
python experiments/hybrid_report.py
```

Python API:

```python
from neural_circuits.hybrid import PeelLearner, check_equivalence, make_task
import numpy as np

task = make_task("par_and_thr", n=256)
X, y = task.sample(4096, np.random.default_rng(0))
model = PeelLearner().fit(X, y)
print(model.describe())                               # the exact circuit
print(check_equivalence(model.circuit, task.truth))   # Z3 proof over 2^256 inputs
print(model.circuit.to_verilog("rule"))               # synthesisable Verilog
```

The Verilog export has been checked by reading it, not by simulation (no
simulator was available when it was written).

Tests: `python -m pytest tests/ -q`.

---

## 4. Code map

```
neural_circuits/hybrid/        <- the threshold-modular learner (current work)
├── deep.py        deep peeling (v4): pool, count rule, cofactoring, decision lists, queries, proofs
├── families.py    the 17 test circuit families and their exact checkers
├── aiger.py       AIGER reader (EPFL circuits, run by experiments/epfl.py)
├── zp.py          exact linear algebra over Z_p (streaming null space)
├── circuit.py     ThrUnit / ModUnit circuits, Z3 equivalence, Verilog export
├── learner.py     peel-and-learn, exact & soft halfspace fits, RANSAC, certify
├── tasks.py       ten ground-truth families at any width, each with a prediction
├── baselines.py   MLP, logic-gate net, logistic, tree, boosting, Gaussian elim.
└── bench.py       parallel, resumable experiment harness
experiments/hybrid_paper.py, hybrid_report.py    the experiment suite + report
docs/HYBRID.md                                   theory, assumptions, prior work
results/hybrid/                                  raw JSONL results, REPORT.md, figures

neural_circuits/{algebra,neurons,architecture,training,verification,synthesis,benchmarks}
                   the earlier polynomial-threshold pipeline (below)
neural_circuits/core/live_deep.py   deep peeling for the studio (frames, graph, proof on all rows)
web/               the studio: expression -> live deep peeling -> proven circuit; CNF tab
```

---

## 5. Earlier work in this repository

Before the threshold-modular learner, this repository explored **polynomial-threshold
neurons** (`1[P(x) > 0]` for a multilinear polynomial P), trained by gradient
descent on full truth tables, discretised exactly with Z3, reduced, and verified.
It still works (`python -m neural_circuits.cli train -p parity3`, `compose`, `minimal`,
`cegis`, `serve`), and its results stand: on small functions the learned
representation often matches the provably minimal one.

It was set aside for three measured reasons:
- **No generalisation question.** It always trained on the full truth table, so it
  never learned from examples.
- **Cost.** Compiled to gates, a polynomial-threshold unit cost 10–66× more than
  a Quine–McCluskey circuit (`experiments/structure_cost.py`).
- **Modular units weren't found.** The mixed-modulus extension never discovered
  modular units by gradient descent. The hybrid learner solves that by finding
  them with algebra instead.

---

## 6. References

- Minsky & Papert, *Perceptrons* (1969).
- Rosenblatt's perceptron convergence theorem; Novikoff (1962).
- Helmbold, Sloan & Warmuth, *Learning nested differences of intersection-closed
  concept classes* (1990) and *Learning integer lattices* (1992) [verify].
- Mossel, O'Donnell & Servedio, *Learning juntas* (STOC 2003).
- Barak, Edelman, Goel, Kakade, Malach & Zhang, *Hidden progress in deep learning:
  SGD learns parities near the computational limit* (NeurIPS 2022).
- Abbe, Boix-Adserà & Misiakiewicz, *The merged-staircase property* (COLT 2022);
  *SGD learning on neural networks: leap complexity* (COLT 2023).
- Abbe & Sandon, *Poly-time universality and limitations of deep learning* (2020).
- Petersen, Borgelt, Kuehne & Deussen, *Deep differentiable logic gate networks* (NeurIPS 2022).
- Mommen et al., *Fully trainable deep differentiable logic gate networks and lookup
  table networks* (arXiv 2607.09399, 2026).
- Rai et al., *Logic synthesis meets machine learning: trading exactness for
  generalization* (IWLS 2020 contest, DATE 2021).
- Zhang et al., *LogicSR: a unified benchmark for logical discovery from data* (NeurIPS 2026).
- Aizenberg, *Solving the XOR and parity N problems using a single universal binary neuron*.
- Elser & Lal, *Learning with Boolean threshold functions* (arXiv 2602.17493, 2026).
- O'Donnell & Servedio, polynomial threshold functions (2003).
