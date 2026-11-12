# Neural Circuits — Research Specification
### Collaboration contract: the mixed-modulus algebraic circuit programme

Status: **Active proposal.** Last revised with the repo state at commit `3ea475f` plus mixed-modulus extensions (this document covers both).

> *Disclaimer:* The novelty assessment below is based on a review of the public literature available to the authors. It names candidate areas where this work is likely to be differentiated. **Novelty has not been established**; before claiming it in any venue, collaborators must verify against the primary sources. Citations marked [verify] are flagged for venue-checking.

---

## 1. What this project is, in one sentence

**Neural Circuits synthesises compact, exact Boolean circuits by training a neural network whose computational units belong to different algebraic families, and then proving the result equivalent to the specification.**

The important words are *synthesises*, *compact*, *Boolean circuits*, *heterogeneous algebraic units*, and *proving*.

### What it is not

- Not a general-purpose neural network.
- Not a surrogate model.
- Not an approximation scheme.
- Not biological neural circuits.
- Not (yet) a demonstration that anything works better — that is the research question.

## 2. The corrected diagnosis

The GitHub repository has drifted from the title to a polynomial-threshold-only project. The drift is visible in the code:

| Claim | Truth |
|---|---|
| It learns polynomial-threshold Boolean networks | yes |
| It discretises them with an exact Z3 solve | yes |
| It verifies them | yes |
| It is a **mixed-modulus** algebraic network | no |
| It learns which algebraic system each unit uses | no |
| It produces smaller mapped circuits | unproven; current mapped cost is 10–66× worse than QM (`experiments/structure_cost.py`) |

The specification below restates the architecture so that **all of the above are properties we deliberately design and test** — or explicitly falsify and report.

---

## 3. Mathematical model

### 3.1 Unit semantics

A unit receives Boolean signals `x_1..x_k` from the original inputs or preceding units. It computes a sparse integer polynomial over its inputs:

    P_j(x) = b_j + Σ_{S} w_{j,S} · ∏_{i∈S} x_i        (w_{j,S} ∈ ℤ)

and applies **one** of the following predicates:

| Unit type | Signature | Indicator / semantics |
|---|---|---|
| Polynomial-threshold (THR) | `y = 1[P_j(x) > 0]` | threshold of an integer polynomial |
| Modular predicate (MOD-m, r) | `y = 1[P_j(x) ≡ r (mod m)]` | congruence of an integer polynomial |
| Boolean-ring (F₂) | `y = P_j(x) mod 2` | parity/AND/XOR structure via ANF |

`inputs` maps local positions to earlier signals. Coefficients are **integers**, so the discrete circuit is exact.

### 3.2 Network semantics

A **mixed-modulus circuit** is a topologically ordered list of units. Inputs occupy signals `0..n_inputs−1`; the k-th unit emits signal `n_inputs+k`. Every signal is Boolean. The network is a DAG — units may only reference strictly earlier signals.

The architecture allows units to share intermediate computations and to fan out residual inputs from any stage (so that a unit can combine a previously computed signal with raw operand bits). This "skip" mechanism is what makes an adder stage needing both its carry *and* its operands expressible.

### 3.3 The research hypothesis

> A learnable unit type (THR vs MOD-m vs F₂), chosen independently per unit, gives a smaller mapped circuit for Boolean functions whose specification couples modular-counting structure with threshold structure — relative to unit-type-restricted architectures and to single-representation baselines.

Falsifiable prediction. If the hypothesis is wrong, the mapped cost of mixed architectures will not beat THR-only networks on the targeted benchmark families.

### 3.4 Why the integer polynomial, not the real one

During training, we relax this: the polynomial is a differentiable object over ℝ, predicates use smooth indicators (`σ(β·P)` for THR; the exact Fourier series `(1/m) Σ_k cos(2πk(P−r)/m)` for MOD at integer points). At extraction, coefficients become integers via an **exact solve** (Z3/Presburger) such that the extracted circuit reproduces the trained hard predicates on all rows. Verification is independent of the training error signal.

---

## 4. Training pipeline

1. **Warm-up of wiring.** All candidate wires open; polynomial coefficients learn. The straight-through top-k gate decides which wires survive.
2. **Curriculum on unit type.** Units start pinned to THR (candidate 0) so the well-posed threshold representation is learned first. After a configured number of epochs, the softmax over unit-type scores is released and units may migrate to modular predicates.
3. **Beta annealing** sharpens the sigmoid relaxation.
4. **Class-imbalance correction** (optional positive weighting) for sparse-positive benchmarks.
5. **Exact discretisation** — weakening of relaxations: integer coefficients with minimal total absolute weight and minimal degree.
6. **Exactness-preserving reduction** — monomials, wires, then dead neurons removed only while the function remains provably correct.
7. **Verification** — exhaustive enumeration + Z3 miter equivalence proof against the spec.
8. **Mapped cost measurement** (Section 8) — drives the ablation instead of self-asserted "operatioonal count".

---

## 5. What exists today vs what is required

| Component | Status | Needed for a paper |
|---|---|---|
| IR (`architecture/topology.py`) | thr + mod ops implemented | ✓ |
| Learnable unit-type selection | implemented, curriculum works, *reliably not preferential* | needs stronger curricula/multiple seeds before any claimed advantage |
| Learned wiring (top-k + STE) | implemented | ✓ |
| Skip connections (input fan-out) | implemented | ✓ |
| Exact integer extraction | implemented (thr) | extend to mod-units (predicate-generic solve done; exact bottom-up works) |
| Exact structural reduction | implemented | ✓ |
| Z3 miter verification | extended to mod units | verify on full suite |
| Modular predicates (Fourier soft-indicators) | implemented | considered preliminary |
| Hardware-cost model (NAND2-equiv) | implemented | replaced by real mapped cost via ABC (Section 8) |
| Benchmark families | mixed + RNS consistency scaffolding | expand, verify on all seeds |
| Classical synthesis baselines | QM (small) | ABC, Espresso, DLGN/D3 |

---

## 6. Benchmark ladder

Order of difficulty. Target metrics: exact-equivalence rate (over seeds), mapped area & delay at fixed cell library, irreducible depth, table size.

| Rung | Function family | What it probes |
|---|---|---|
| 1 | Parity n ∈ {3,4,5} | whether a MOD-2 unit is discovered preferentially |
| 2 | Count ≥ k (mod m), m ∈ {2,3} | mixed threshold + modular-counting |
| 3 | Exactly-k | threshold + equality |
| 4 | CRC-3/CRC-8 residue | repeated modular structure |
| 5 | RNS redundancy check (5,7 // 8) | composition + modular structure |
| 6 | Multiplier factor / multiplier residue | modular arithmetic |
| 7 | Ripple-carry adder (4/8-bit) | compositional depth |
| 8 | RNS sign/magnitude comparison | the application anchor |

Application benchmark: **RNS consistency check** — 9-bit input (r₅[2:0], r₇[2:0], r₈[2:0]); output is 1 iff `CRT(r₅,r₇) mod 8 == r₈ ∧ r₅≤4 ∧ r₇≤6`; 35 valid of 512 rows (sparse positive — use class-balancing). Genuine hardware motivation: redundant-residue fault detection.

Rules:
- Every benchmark is evaluated on a fixed seed bank and reported as fraction of seeds reaching exact equivalence.
- Every result carries mapped-area and mapped-delay numbers at a fixed cell library (Nangate 45nm assumed).
- Every comparison against a hand-designed or classical baseline includes the mapping.

---

## 7. Baselines

1. **THR-only** — same architecture, modular units disabled (the primary baseline for "did mod ops help?").
2. **MOD-only** — same architecture, THR units disabled.
3. **Homogeneous modulus** — all units restricted to a single m ∈ {2, 3, 5, 7}.
4. **Heterogeneous** — the full architecture.
5. **Classical synthesis** — ABC + Espresso (technology mapping + exact equivalence via `cec` / `&cec`).
6. **DLGN** (differentiable gate networks) and **D3** (differentiable exact synthesis) — the closest learned-synthesis baselines.
7. **Hand-designed RNS** circuits — fault-detection benchmarks from the RNS literature.

Every claim of "smaller", "faster" or "simpler" in any venue must be against these baselines after mapping.

---

## 8. Evaluation protocol

Metrics, in priority order:

1. **Correctness** — exhaustive + Z3 miter + counterexample report (CEGIS) where SAT.
2. **Mapped cost** — technology-mapped area / delay at a fixed library; compare cell-by-cell.
3. **Success rate** — fraction of seeds reaching exact equivalence.
4. **Circuit size/depth** — unit count, wires, terms, depth.
5. **Representation efficiency** — terms-to-support vs the minimal-support reference (the minimality oracle).
6. **Training cost** — rows needed, epochs, time.

Gate-level cost must be structure-aware: a modular unit that checks `P(x) ≡ r (mod m)` is *not* a free operation; it materialises P(x) and then reduces mod m. A monomial count falsely implies cheapness when the polynomial uses large integer coefficients. `hardware_cost.py` documents the current model; it is intended to be replaced by real mapping via ABC.

---

## 9. Novelty positioning (to verify, not to assert)

- **ACC⁰ / CC⁰ modular circuits** establish that modular gates are computationally powerful. We are *not* claiming novel primitives.
- **RNS/CRT mixed-modulus circuits** (cryptographic computing) establish mixed-modulus hardware design. We are not claiming novel mixed-modulus hardware.
- **Fourier features for modular addition** (AISTATS 2025, NeurIPS 2025, etc.) [verify] establish that gradient descent can discover modular structure in transformers. Our angle is *unit-type discovery in an exact-circuit synthesis pipeline*, not a training-dynamics result.
- **DLGN / D3 / Libra** establish learned Boolean synthesis. Our angle is a *heterogeneous* primitive set with exact extraction and a *decidability* story (Section 10).
- **Polynomial threshold functions** establish the mathematics of threshold of polynomials over {0,1}ⁿ. Our angle is *learnable heterogeneous algebraic circuits*, not PTFs alone.
- **ModuloNET** and modular inference establish modular primitives in neural networks for security/inference. We learn Boolean circuits, not masked inference.

The claim we can aim for:

> A learnable architecture whose units are heterogeneous (threshold vs modular vs Boolean-ring), trained from examples and exactly extracted, discovers smaller mapped Boolean circuits for modular-coupled functions than single-family architectures and classical baselines — with a verification guarantee.

---

## 10. The decidability story (the most defensible theoretical piece)

Because every unit is discrete and integer, for a fixed shape budget (k units, degree ≤ d, fan-in ≤ p, moduli ≤ 7) the existence of an exact circuit is decidable — and often determinable by Z3. This lets us ask, not *"does the learner find it?"* but *"is this the smallest possible circuit of this shape?"*

The structure:

```
minimality oracle (min degree, min support, min coefficient size)
        │
        ▼
shape-class decider (units, wires, moduli, degree)
```

Compared against the learned circuit, this yields a measured optimality gap, not a claim of optimality.

Scope: decidability is for *small* n and *small shape classes*. This is normal for exact synthesis.

---

## 11. RNS case study (the application anchor)

The redundant-residue fault detector:

```
r5, r7 = information residues (mod 5, mod 7)
r8      = redundant modulus (mod 8)
output  = 1 iff (CRT(r5,r7) mod 8 == r8) ∧ r5≤4 ∧ r7≤6
```

- 512 rows, 35 positives (sparse). Use positive class weighting or strict balanced loss.
- Target: a modular-coupled benchmark where THR-only, MOD-only and hand-designed circuits can all be measured.
- If the mixed architecture discovers the CRT structure, that is a genuinely novel synthesis result. If it does not, we report that.
- RNS hardware motivation: redundant-residue fault detection exists in FPGA fault-tolerance literature; the comparator/checker is a real Boolean subproblem.

---

## 12. Collaboration protocol

1. **Two weeks** — novelty verification. Read: DLGN, D3, Libra/SAT synthesis, the modular-addition Fourier literature [verify], Elser & Lal (2026) [verify], ModuloNET, mixed-modulus RNS work.
2. **Decide in week 2** whether the contribution survives. If not, stop.
3. **Weeks 3–6** — compositional pipeline: CVG/consistency of training across seeds; class-imbalance handling; RNS benchmark; mapped cost via ABC.
4. **Weeks 7–10** — shape-class decider (decidability of the hypothesis class); comparisons against baselines.
5. **Weeks 11–12** — write-up of the negative/positive result either way.

Run every claim, in this order: (i) it survives verification, (ii) it survives mapping, (iii) it survives the ablation, (iv) it survives a reviewer's "so what".

## 13. Risk register

| Risk | Mitigation |
|---|---|
| Learner never preferentially discovers mod units | Strong curricula, multiple seeds, positive-class weighting; publish as characterization if so |
| Mapped cost worse than ABC | Accept and report honestly; restructure claims |
| MOD-7 oscillation in soft training | Restrict moduli candidate set; anneal temperature |
| "Just another custom neuron library" | Every unit must win on a benchmark, or be removed |
| Reviewers reject "we learn XOR" | Never lead with XOR |

---

## 14. Glossary

- **ANF** — algebraic normal form over F₂.
- **THR** — polynomial-threshold unit.
- **MOD-m** — `1[P(x) ≡ r (mod m)]`.
- **STE** — straight-through estimator.
- **CEGIS** — counterexample-guided inductive synthesis.
- **CWT/CRT** — Chinese Remainder Theorem.
- **Mapped cost** — cost after technology mapping to a fixed standard-cell library.

---

## 15. Immediate action items

1. Read the anchor literature (Section 12, step 1) — jointly, before code.
2. Agree the RNS benchmark encoding and expected properties — jointly.
3. Add `abc` to CI and produce mapped area/delay for every benchmark — one person.
4. Decide whether to keep MOD-2..MOD-7 or richen (e.g. MOD-9, MOD-11) — together.
5. Re-run `structure_cost.py` (now NAND2-equivalent mapped) and publish the number prominently — no exceptions.
