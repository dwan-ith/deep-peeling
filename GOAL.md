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
| **1. Deep peeling** | multi-layer, multi-output circuits learned exactly, layer by layer | ~40% (`neural_circuits/hybrid/deep.py`) |
| **2. Network-proposed hidden neurons** | backprop network → snap hidden units to gates → exact refit → proof | ~0%; novelty check first |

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
- Neural SAT solving.
- Changing the web frontend (`web/`), unless asked.

## Claims we must not make

- Beating the IWLS 2020 contest (we tie unconstrained; 5th of 11 under its rules).
- Exact recovery of carries from random examples alone. Rare carries need
  counterexamples, for any learner.
- That the count-bit (carry) rule is new. Column compression is textbook; the
  claim is discovering it from examples.

## Frozen method for unseen benchmarks

The deep learner was frozen at commit **6f96a9d** (2 December 2026), before any
EPFL circuit was run in bulk. Only two smoke tests (`ctrl`, `int2float`)
checked that the pipeline worked; nothing was tuned on them. Any later change
to the learner must be re-run on all EPFL circuits and reported as a new
version.

## Novelty status

| component | checked | verdict |
|---|---|---|
| single-layer peeling | yes | moderate; ingredients classical |
| deep peeling | yes (2026-11-29) | moderate; nearest prior: HINT 1997, classifier chains, netlist reverse engineering, oracle-guided synthesis |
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
- **Hardness:**
  - Blum & Rivest 1992;
  - Klivans & Sherstov;
  - Kearns & Valiant;
  - the SQ / parity literature (Barak et al. 2022; Abbe et al.).
