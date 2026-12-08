# Project goal (locked 2026-11-30)

Every task in this repository is checked against this file. If a piece of
work does not move one of the success criteria below, it is out of scope.

## The goal in one sentence

**Build deep networks of perceptron (threshold) and modulus neurons that learn
large digital circuits exactly from input/output examples, with every neuron
trained by the exact perceptron rule, and prove the learned circuit correct.**

## Why this form (and not the original one)

The original idea: if one perceptron learns AND/OR exactly, deep networks should
learn very large circuits exactly. Two parts are true:

- **Representation.** A deep network of these neurons can be any circuit.
- **Single-neuron learning.** The perceptron convergence theorem makes one
  neuron exact when its targets are known.

What breaks is **credit assignment**: the targets of hidden neurons are
unknown. Gradient training approximates them, and then:

- exactness is lost;
- the parity barrier applies (no learning signal for XOR-type structure);
- the cryptographic hardness of learning threshold circuits applies in general.

So the project keeps the network and the perceptron rule, and replaces how
hidden targets are found:

1. **From algebra (deep peeling).** Discover hidden signals such as carries and
   parities exactly, layer by layer.
2. **From the trained network's internals (direction 2).** Train an ordinary
   network, read candidate gates out of its hidden neurons, snap them to exact
   gates, and retrain each neuron exactly. We measure how much of the credit
   assignment a normal neural network can supply, and where algebra must take
   over.

## Parts of the project

| part | what | status |
|---|---|---|
| **3. Single-layer peeling** | threshold + modulus neuron learned exactly; XOR / polynomial peeling; theory; IWLS 2020; LogicSR | ~85% (results in `results/hybrid/`) |
| **1. Deep peeling** | multi-layer, multi-output circuits learned exactly, layer by layer | ~80%: v4 proves 16 of 17 families on 3 seeds; ablations, sweeps, no-query runs and Theorem 1 done; baselines and an unseen benchmark pending (`neural_circuits/hybrid/deep.py`) |
| **2. Network-proposed hidden neurons** | backprop network → snap hidden units to gates → exact refit → proof | measurement on v4 queued (`experiments/nn_internals.py`) |

## Success criteria (all measurable)

1. **Exact deep learning of circuits.** From random examples (plus
   counterexamples, counted and reported), recover multi-output circuits
   exactly with a Z3 or exhaustive proof:
   - adders up to ≥ 128 bits;
   - multipliers up to ≥ 8 bits;
   - at least 3 **non-arithmetic** families with the *same* rules: popcount,
     sorting network, an error-correcting-code encoder, comparator chain.
2. **Real circuits.** EPFL arithmetic and control benchmarks, sampled as
   input/output examples, learned and proven, or the failures reported with
   reasons.
3. **Baselines.**
   - MLP, differentiable logic-gate networks, boosting and decision trees on
     the same examples;
   - a HINT-style decomposition baseline;
   - the single-layer learner.
4. **Direction 2 measured.** For each circuit family, the fraction of true
   hidden signals that a backprop-trained network's neurons recover (after
   snapping), and whether exact refitting then completes the circuit.
5. **Single-layer results kept honest:**
   - IWLS 2020: 88.69% unconstrained, 86.70% under the 5,000-gate contest rule;
   - LogicSR results;
   - the synthetic separation results.
6. **A usable tool.** Multi-output CSV (or a black-box function) in → proven
   circuit plus Verilog/AIG out, from one command.

## Out of scope

- Claiming gradient-trained networks alone learn large circuits exactly
  (contradicted by theorems and by our measurements).
- Neural SAT solving. (The studio's CNF tab learns a formula's circuit and
  reads its models off the proof; it makes no SAT-solving speed claim.)

## Claims we must not make

- That gradient descent *cannot* learn adders. No theorem says so, and
  bit-serial networks with weight sharing (Neural GPU, arithmetic
  transformers) do learn long addition when given the bit order. Our claim is
  empirical and specific: standard networks on random examples, and no
  proof of exactness.
- That deep peeling is the first multi-layer perceptron learner with a
  convergence guarantee (see constructive networks below).

- Beating the IWLS 2020 contest (we tie unconstrained; 5th of 11 under its rules).
- Exact recovery of carries from random examples alone. Rare carries need
  counterexamples, for any learner.
- That the count-bit (carry) rule is new. Column compression is textbook; the
  claim is discovering it from examples.

## Frozen method for unseen benchmarks

**Version 4 (current).** Merged at **dde3043** (8 December 2026). It includes two
late fixes that change no result on circuits that already worked: the exact
GF(2) fit refines its row sample on mismatches (**9a7ab62**, fixed the 8-bit
multiplier on seed 1) and a faster decision-list leaf search with identical
output (**5f0b601**). What changed from v3: lazy support detection, products
only among relevant inputs, a stage guard against fruitless re-runs, deadlines
inside stages, a complete-data rule. **EPFL is seen for v4**: its fixes came
from v3's EPFL failures, so v4's EPFL numbers are not an unseen-benchmark
result. An unseen benchmark must be run on frozen v4 before any further change.

**Version 3.** Frozen at the commit that adds decision-list neurons
(5 December 2026), before any v3 run on EPFL. What changed from v2:

- a *decision-list* unit for lexicographic logic (comparison, priority, max).
  Rivest's greedy algorithm, learned actively: rules backed by fewer than 24
  rows trigger membership queries in that region first;
- query inputs are diversified with unsat cores, instead of random
  assignments that mostly conflict with the region.

v2 failed on comparator 8 (1/2), max 8 (5/8) and priority 16 (3/5). Spot checks
of v3 on seed 0: all proven with zero reference counterexamples. Results of v2
are kept in `results/hybrid/*_method-v2.jsonl` and are not mixed with v3.

Version 2 was frozen at commit **6f96a9d** (2 December 2026). Under v2 only
three EPFL runs happened: two smoke tests (`ctrl`, `int2float`) and `adder`.
Nothing was tuned on EPFL circuits. Any later change to the learner must be
re-run on all EPFL circuits and reported as a new version.

## Novelty status

| component | checked | verdict |
|---|---|---|
| single-layer peeling | yes | moderate; ingredients classical |
| deep peeling | yes (2026-11-29) | moderate; nearest prior: HINT 1997, classifier chains, netlist reverse engineering, oracle-guided synthesis |
| decision-list neurons | yes (2026-12-05) | the unit is classical (Rivest 1987, k-decision lists are PAC-learnable; a 1-decision list is a threshold function with exponential weights). New only as a hidden/output unit inside deep peeling, learned with active region queries |
| "perceptron convergence for deep networks" framing | yes (2026-12-05) | **prior art exists**: constructive networks (tiling, upstart, tower/pyramid, cascade-correlation) build multi-layer perceptron networks with convergence guarantees, but only zero *training* error (hidden targets chosen to separate the sample, which memorises). Our claim must be the difference: structural hidden targets, exactness on all inputs with proof, generalisation from few examples |
| direction 2 | yes (2026-11-30) | **low–moderate on its own**. Nearest: MIPS (Michaud et al. 2024: train an RNN, discretise hidden states, symbolic regression; rediscovered a ripple-carry adder as a loop, failed on majority / mod / div tasks); Elser & Lal 2026 (networks of exact threshold units trained by projections, not gradients; 2–3-bit multipliers from full tables); rule extraction (KBANN, M-of-N, TREPAN, DeepRED); NullaNet / LogicNets (neurons as truth tables). Defensible only as a *measurement inside* the paper: how much credit assignment a backprop network supplies for feed-forward circuits learned from random examples, with exact per-neuron refitting, algebra as fallback, and Z3 proofs at scale. |

## Must cite (found in the novelty checks)

- **Decomposition and multi-output learning:**
  - HINT (Zupan, Bohanec, Bratko, ICML 1997);
  - classifier chains;
  - Ashenhurst–Curtis decomposition;
  - Chen & Jiang (IWLS 2025).
- **Reverse engineering and verification of arithmetic:**
  - RevSCA-2.0;
  - Kaufmann, Biere et al. (Gröbner, column-wise);
  - Berkeley structural reverse engineering (2017);
  - ReVEAL (2025).
- **Learning arithmetic or programs:**
  - oracle-guided synthesis (Jha, Gulwani, Seshia, Tiwari 2010);
  - Neural GPU (2015) and its limitations paper (2016);
  - Back de Luca et al. (NeurIPS 2025);
  - MIPS (2024);
  - Elser & Lal (2026).
- **Learning circuits from samples:**
  - MACCHIATO (Ghoukasian & Kratsios 2026);
  - ICCAD 2019 logic-regression contest;
  - IWLS 2020 contest (Rai et al.).
- **Constructive multi-layer perceptron networks:**
  - tiling algorithm (Mézard & Nadal 1989);
  - upstart (Frean 1990);
  - tower / pyramid / pocket algorithms (Gallant 1990);
  - cascade-correlation (Fahlman & Lebiere 1990).
- **Decision lists:** Rivest (1987).
- **Logic-gate networks and FPGA-mapped networks:**
  - differentiable logic-gate networks (Petersen et al., NeurIPS 2022);
  - LogicNets (2020), LUTNet (2019), NullaNet (2018), PolyLUT (2023).
- **Hardness:**
  - Blum & Rivest 1992;
  - Klivans & Sherstov;
  - Kearns & Valiant;
  - the SQ / parity literature (Barak et al. 2022; Abbe et al.).
