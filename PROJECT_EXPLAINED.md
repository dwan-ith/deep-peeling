# Neural Circuits — what this project is, in plain words

*Written for someone who knows basic programming and a little linear algebra,
and nothing else. Last updated 1 December 2026. The locked goal and success
criteria are in [GOAL.md](GOAL.md).*

---

## 0. The one-paragraph version

You give the program examples of a digital circuit: rows of on/off input
switches together with the output bits they produce. It learns the **exact
circuit** behind them, as a network of **perceptron (threshold) neurons and
modulus neurons**, and then **proves** with a solver that the circuit is right
on every possible input.

The neurons are the ones you started with. Each neuron is trained by the
perceptron rule, in its exact form. The new part is how the network learns
what its *hidden* neurons should compute: **algebra** instead of backprop.

With that change it has learned, for example, a **128-bit adder** (256 inputs)
exactly from 8,000 random examples, proven correct in about 10 seconds. A
normal deep network trained on the same 8-bit adder examples gets only 5 of
its 9 outputs right. Its hidden layer does contain the carries, but spread
across many neurons rather than held by single ones (§5.6).

---

## 1. Your original idea: what is true and what is not

**Your intuition:**

1. A perceptron can act as an AND or OR gate, and the perceptron convergence
   theorem says it learns that exactly.
2. Modulus neurons can do XOR, which one perceptron cannot.
3. So deep networks (many layers of these neurons) should learn *very large*
   circuits exactly, even better than single perceptrons.

**What is true:**

- **Representation.** A network of threshold neurons is called a *threshold
  circuit*. Any circuit can be built from them, roughly one neuron per gate.
  Modulus neurons make XOR-heavy circuits much smaller.
- **Single-neuron learning.** The perceptron convergence theorem really does
  make one neuron exact, *provided you know what that neuron should output on
  every example*.

**What breaks: credit assignment.** In a deep network you only see the final
outputs. Nobody tells you what each *hidden* neuron should output. Working
that out is called the **credit assignment problem**. Backprop solves it
approximately, using gradients, and that is exactly where things go wrong:

| wall | plain meaning | evidence |
|---|---|---|
| No deep convergence theorem | The perceptron theorem has no multi-layer version. Even training a 3-neuron threshold network exactly is NP-hard (Blum & Rivest 1992). | theorem |
| The parity wall | Gradients give hidden neurons almost no signal for XOR/odd-even structure, whatever activation you use (modulus and sine included). | theorem, plus our measurements: MLPs fail from 32 inputs |
| The crypto wall | Learning even 2-layer threshold networks from examples is, in general, as hard as breaking certain cryptography (Klivans & Sherstov; Kearns & Valiant). | theorem |
| The exactness wall | Gradient training gives approximate weights. "99.9% right" still means wrong on rare inputs, and in big circuits the rare inputs are exactly where carries matter. | our measurements |

**So:** "train a deep network normally and it learns big circuits exactly" is
**not possible** in general. More neurons or better activations do not fix it,
because the problem is *how hidden neurons get their targets*, not capacity.

**What this project does instead:** keep your network and your neurons, and
keep the perceptron rule for each neuron. Replace backprop's guess for the
hidden targets with **exact algebra** that discovers them (§3). We also measure
directly how much a normal backprop network discovers by itself (§5.6).

---

## 2. History of this repository

| stage | what it did | what we learned |
|---|---|---|
| **v1: polynomial-neuron studio** (the web frontend in `web/`) | Trains one "polynomial neuron" per output by gradient descent on the **full truth table** of small functions (≤ 10 inputs). Also has a "SAT" tab with a continuous energy-flow solver. | Works on small functions, but never learns from partial data and cannot scale. **The frontend still shows this old version.** |
| **v2: mixed-modulus networks** | Added modulus neurons, trained by gradient descent. | Gradient descent never found the modular neurons (the parity wall). |
| **v3: single-layer peeling** | Finds modular neurons by algebra and threshold neurons exactly, from examples; proves results with Z3. | Works up to 1,024 inputs and on real chip benchmarks. |
| **v4: deep peeling** (current) | Learns **multi-layer** circuits from examples, discovering hidden neurons layer by layer. | Exact, proven adders up to 128 bits, multipliers up to 6 bits, and more. |

---

## 3. How it works, with small examples

### 3.1 One layer: peel, then learn

Hidden rule: *YES if an odd number of switches {3, 8, 20} are on AND at least
2 of {1, 5, 9} are on.*

1. **Peel.** Every YES example satisfies "x3 + x8 + x20 is odd". That is a
   linear equation mod 2, so Gaussian elimination (linear algebra with
   1 + 1 = 0) finds it exactly from the YES examples alone. This is the
   modulus neuron.
2. **Learn.** Inside the examples that satisfy that equation, the answer is
   "at least 2 of {1, 5, 9}". An exact version of the perceptron rule (linear
   programming) fits it. This is the threshold neuron.
3. **Prove.** Z3 checks that the circuit equals the reference on *all* inputs,
   even for 1,024 inputs (2^1024 combinations), without trying them one by one.

**Two variants for harder rules:**

- **XOR peeling.** When the rule is "a small parity XOR a threshold". The top
  bit of an adder is exactly this: a XOR b XOR carry.
- **Polynomial peeling.** For rules like "the count is *not* divisible by 3".

### 3.2 Many layers: deep peeling (the headline)

Take an **adder** with all its outputs. The learner keeps a growing **pool of
signals**: the inputs, plus everything it has learned so far. It then:

1. Tries to explain each output as a small neuron over the pool.
2. Sum bit 0 is `a0 XOR b0`, a modulus neuron. Learned.
3. **Discovers a hidden neuron.** Whenever an output is "the parity of some
   signals S", the *other* binary digits of "how many of S are on" become new
   hidden neurons. For {a0, b0}, digit 1 of the count is `a0 AND b0`: the
   **carry**. Nobody told the learner this; the rule is generic.
4. Sum bit 1 is then `a1 XOR b1 XOR carry1`, which is easy now that carry1 is
   in the pool. Its count gives carry2 = majority(a1, b1, carry1), a
   3-input threshold neuron. And so on up the chain.

The result is a **deep network** (128 layers for a 128-bit adder). Every neuron
is tiny, and every neuron is learned exactly.

**Multipliers** work the same way. When stuck, the learner adds products of
input pairs (a_i AND b_j). The column sums of those products are parities, and
their count digits are the carries between columns.

**Counterexamples.** Some carries are almost never on: in an 8-bit multiplier
one fires on about 1 input in 100,000, so random examples never show it. Then
Z3 finds an input where the circuit is wrong, that example is added, and the
learner refits. The number of counterexamples is always reported, because they
count as extra information.

---

## 4. The goal (locked, see [GOAL.md](GOAL.md))

> *Build deep networks of perceptron and modulus neurons that learn large
> digital circuits exactly from input/output examples, with every neuron
> trained by the exact perceptron rule, and prove the learned circuit correct.*

The project has three parts:

1. **Deep peeling:** the headline.
2. **Single-layer peeling:** the foundation and the real benchmarks.
3. **The network-proposed hidden neurons measurement:** how much ordinary
   backprop supplies by itself.

---

## 5. Results so far (honest numbers)

### 5.1 Single layer, synthetic rules (we know the true answer)

| test | this method | neural network (MLP) |
|---|---|---|
| parity of 6 AND majority of 7, n inputs | ~8n examples, up to n = 1,024; every success proven exact | fails from n = 32 |
| hidden parity growing from 1 to 8 switches (n = 64) | flat at 512 examples | 4k → 65k → fails |
| parity of 2 XOR a threshold | 512–4,096 examples; 66/66 proven | needs 16× more; fails at n = 256 |
| polynomial peeling (mod-3 / mod-5 rules) | 2–8× fewer examples than the MLP; 21/24 proven | succeeds, but later |

### 5.2 Real chip functions: IWLS 2020 contest (100 functions)

| setting | our score | contest |
|---|---|---|
| no size limit | **88.69%** | equal to the winning team's 88.69% |
| contest rules (≤ 5,000 AND gates) | **86.70%** | 5th of 11; ahead of 6 of the 10 teams |

- **Adders:** every standard method scores about 50% on the large adder
  outputs. We score 97.7–99.4%.
- **Templates:** the winning teams used hand-written templates for adders and
  multipliers. We discover that structure from the data.
- **Unsolved by anyone:** multiplier middle bits, square roots, image tasks.

### 5.3 Ordinary logic (LogicSR, 2,556 functions)

Peeling does no harm: best average (89.7% vs 88.5% for decision trees), and it
recovers the whole function exactly more often (202 vs 121 on the
IWLS-derived functions).

### 5.4 Algebra + neural network together

On "parity AND (threshold A OR threshold B)":

| method | accuracy |
|---|---|
| MLP alone | 58–62% |
| boosting alone | 61–63% |
| peeling alone | 54–60% |
| **peeling + a learned leftover part** | **95–100%** |

The neural network is the better partner when the leftover part is a dense,
slanted boundary (up to 99.0% vs 95.5%); boosting is better on simple
majorities. On IWLS, algebra + MLP scores 87.80% vs 88.69% for algebra +
boosting.

### 5.5 Deep peeling: multi-layer circuits from random examples (the headline)

Every "proven" below means exact on **all** inputs (Z3 proof, or a check of
every input). Method v4, 3 random seeds each, random examples plus membership
queries (the learner may run the circuit on inputs it picks). Full tables:
[results/hybrid/DEEP_V4.md](results/hybrid/DEEP_V4.md).

| circuit | inputs | outputs proven (3 seeds) | counterexamples | queries | time per seed |
|---|---:|---|---:|---:|---:|
| 8-bit adder | 16 | 9/9 on all | 0 | 0 | < 1 s |
| 32-bit adder | 64 | 33/33 on all | 0 | 0 | 1 s |
| **128-bit adder** | **256** | **129/129 on all** | **0** | **0** | **15 s** |
| 8-bit subtraction | 16 | 9/9 on all | 0 | 7–13 | < 1 s |
| 4 / 6 / 8-bit multiplier | 8 / 12 / 16 | all proven on all | 0 | 0–43 | 3–6 s |
| popcount 16, Hamming, vote, decoder | — | all proven on all | 0 | 0–1 | < 8 s |
| 8-bit shifter | 11 | 8/8 on all | 0 | 2–8 | 24–47 s |
| 8-bit comparator | 16 | 2/2 on all | 0–2 | 780–1,080 | 48–80 s |
| 8-bit max(a, b) | 16 | 8/8 on all | 2–4 | 1,770–2,330 | 4–7 min |
| 16-bit priority encoder | 16 | 5/5 on all | 0 | 345–517 | 70–105 s |
| **16-bit barrel shifter** | 20 | **0/16 on all: fails** | 0 | ~1,700–2,100 | 9–24 min |

**What the supporting runs show:**

- **Without queries** (random examples only), every arithmetic circuit is
  still proven. The comparator (1/2), max (6/8), priority encoder (3/5) and
  16-bit shifter (0/16) fail. Queries are what make control logic work.
- **Few examples:** a 32-bit adder is proven from 256 random examples on all
  seeds; a 6-bit multiplier from 256 plus 1 query.
- **Ablations** (switch one rule off): no count rule or no pairwise products →
  6-bit multiplier 3/12; no decision lists → comparator 1/2, priority 3/5;
  a single layer → adder 1/33, multiplier 1/12. On the comparator the count
  rule *slows* learning (64 s with it, 7 s without).
- **Shuffled input positions:** still proven, but a 32-bit adder takes ~55 s
  instead of 1 s, and the comparator needs more queries.
- **Real circuits (EPFL suite, seen for v4):** adder 129/129, cavlc 11/11,
  int2float 7/7, dec 256/256, ctrl 26/26, router 27/30. Large arithmetic
  (div, hyp, log2, sin, multiplier) and large control (arbiter, mem_ctrl,
  i2c) are not solved or only partly ([EPFL_V4.md](results/hybrid/EPFL_V4.md)).
- **Theory:** Theorem 1 in [docs/THEORY.md](docs/THEORY.md) proves exact
  learning of parity–count circuits (adders, multiplier columns) from
  uniform examples. Cofactoring and decision lists have no guarantee.

**What this means:**

- The rules work beyond arithmetic: comparators, max, priority encoders and
  8-bit shifters are all proven, with membership queries.
- The clear failure is the 16-bit barrel shifter, and most large real
  circuits. Both are reported as limits.

### 5.6 Your original question, measured: what does a backprop network discover?

We train an ordinary deep network (3 hidden layers × 256 neurons) on the same
examples, then check whether any of its neurons computes a true hidden signal
(such as a carry). Then we turn off our algebra and let the network's neurons,
snapped to exact threshold neurons, supply the hidden signals instead.

| first result (8-bit adder) | value |
|---|---|
| outputs the network itself gets ≥ 99.9% right | 5 of 9 |
| true carries held by a *single* neuron (≥ 99.9% agreement) | 0 of 8 (best single neurons: 83–96%) |
| true carries readable from the *whole hidden layer* (linear probe) | **99.4–100% for all 8** |

**Correction (1 December).** An earlier version of this file said backprop
"does not find the carries". That was wrong; the test was flawed. The network
*does* encode every carry, spread across many neurons (a standard linear probe
reads them out at 99.4–100%). What it does **not** do is put each carry in one
neuron that could be snapped to an exact gate. Reading them out with a probe
also requires already knowing what to look for, which a learner from examples
does not. The direction 2 measurement is being redesigned around this (see
§9).

---

## 6. What is new and what is not (novelty checks done)

**Not new (we cite it):**

- Perceptrons as gates, threshold circuits, the parity limit (1940s–1990s).
- Gaussian elimination, linear programming, Z3.
- The *form* of carry logic: column compression is textbook hardware design.
  Tools that reverse-engineer adders and multipliers *from a circuit
  netlist* exist (RevSCA, Gröbner-basis verification, structural reverse
  engineering).
- Learning hierarchies of intermediate concepts from examples (HINT, 1997).
- Reusing outputs as inputs (classifier chains; Ashenhurst–Curtis
  decomposition).
- Extracting programs from trained networks (MIPS, 2024, which rediscovered a
  ripple-carry adder as a loop). Training networks of exact threshold units
  without gradients (Elser & Lal, 2026: 2–3-bit multipliers from complete
  tables).
- Neural networks executing addition and multiplication exactly from
  hand-designed training templates (NeurIPS 2025).

**What we could not find anywhere (≈ 20 targeted searches):** recovering
*exact, proven, multi-layer* arithmetic circuits **from random examples
alone**, without being told the function is arithmetic, at these sizes (a
128-bit adder; multipliers). That combination is the claim. Its novelty is
**moderate**, not revolutionary.

**What a reviewer will attack:** "the carry rule is arithmetic knowledge in
disguise". The non-arithmetic results answer this only partly (most are
shallow; the shifter fails).

---

## 7. What it is good for (applications)

1. **Recovering logic from a black box:** an undocumented chip block or
   legacy routine you can run but have no design for. You get a readable
   circuit back, plus a proof.
2. **Building verified circuits from examples:** an arithmetic or control
   block specified by examples, returned as Verilog that comes with a
   correctness proof.
3. **Recovering checksums and error-correcting codes:** parity checks are
   exactly the modulus neurons.
4. **Exact rules in 0/1 data:** configuration constraints, eligibility rules.
5. **Teaching and research:** a working demonstration of why backprop fails
   on circuits and what fixes it.

**Not for:** images, text, speech, noisy measurements. These have no exact
hidden circuit; use ordinary machine learning.

---

## 8. What we will have at the end

1. **A paper.** Message: *deep networks of perceptron and modulus neurons
   learn large circuits exactly from examples, if the hidden neurons are
   taught by algebra instead of backprop; every result is proven.*
   - The single-layer method and real benchmarks are the foundation.
   - Deep peeling is the headline.
   - The backprop measurement answers your original question with data.
   - The limits (the 16-bit barrel shifter, most large real circuits) are reported.
   - **Venue:** realistic for machine-learning-for-chip-design venues; a
     main ML conference is possible if the remaining results are clean. No
     acceptance is guaranteed.
2. **A tool.** Examples in (CSV or a function you can query); out comes the
   circuit layer by layer, a proof, and Verilog. One command.
3. **An honest answer to your idea.**
   - Deep perceptron networks *can be* large circuits: **yes**.
   - Backprop *learns* them exactly: **no** (proven, and measured here).
   - The same networks with algebraic credit assignment: **yes, for
     sum-structured circuits**, with proofs.

---

## 9. Still open (as of 9 December 2026)

| item | status |
|---|---|
| Gradient baselines (MLP, MLP 10× data, DiffLogic, decision tree, bit-serial RNN) | written (`experiments/baselines.py`), queued to run |
| Backprop-internals measurement on v4 (adders 8/16, multipliers 4/6) | queued; its first attempt hung on one case and needs a restart with a time limit |
| An **unseen** benchmark (ISCAS-85 proposed) | waiting for permission to download |
| Logic-synthesis baseline (ESPRESSO / ABC) | not installed; needs a download |
| 16-bit barrel shifter, most large EPFL circuits | fail; reported as limits |
| The web frontend | rebuilt around deep peeling (live learning, proofs, CNF tab) |

---

## 10. Where things are in the repo

| path | what |
|---|---|
| [GOAL.md](GOAL.md) | the locked goal, success criteria, claims we must not make, novelty status, must-cite list |
| `neural_circuits/hybrid/deep.py` | **deep peeling** (multi-layer learner, proofs, counterexample loop) |
| `neural_circuits/hybrid/families.py` | test circuits (adder, multiplier, shifter, …) and exact checkers |
| `neural_circuits/hybrid/learner.py` | single-layer peeling, XOR and polynomial peeling |
| `neural_circuits/hybrid/aig.py` | converts circuits to AND-gate form (AIG / `.aag`) for the contest rules |
| `docs/HYBRID.md` | the theory (more technical) |
| `results/hybrid/DEEP_V4.md` | deep peeling v4 results (core, ablations, order, examples needed, no queries) |
| `results/hybrid/EPFL_V4.md`, `V3_VS_V4.md` | real circuits, and what changed from v3 |
| `docs/THEORY.md` | Theorem 1: what is proved, and what is not |
| `results/hybrid/REAL_REPORT.md`, `REAL_CONTEST.md`, `REAL_LOGICSR.md` | real-benchmark results |
| `results/hybrid/REPORT.md` | all synthetic experiment tables |
| `experiments/` | scripts that regenerate every number |
| `web/` | the studio: write a function, watch deep peeling build and prove it |

---

## 11. Mini glossary

- **Perceptron / threshold neuron:** outputs 1 if a weighted sum of inputs
  reaches a threshold. Does AND, OR, majority, comparisons.
- **Modulus neuron:** outputs 1 if a weighted sum leaves a given remainder
  mod p. Does XOR, parity, checksums.
- **Hidden neuron:** a neuron inside the network whose correct output is not
  given by the data.
- **Credit assignment:** working out what each hidden neuron should compute.
  Backprop guesses it with gradients; we find it with algebra.
- **Carry:** the "1" passed to the next column when adding, e.g. 1 + 1 = 10 in
  binary.
- **Gaussian elimination mod 2:** solving linear equations where 1 + 1 = 0.
- **Linear programming:** an exact way to find weights satisfying linear
  inequalities. Here it is the exact form of the perceptron rule.
- **Z3:** a program that proves statements such as "these two circuits agree
  on every input".
- **Counterexample:** an input where the learned circuit is wrong, found by Z3
  and added to the examples.
- **Verilog / AIG:** formats for describing hardware circuits.
- **IWLS 2020:** a contest where teams learned 100 real chip functions from
  examples.
