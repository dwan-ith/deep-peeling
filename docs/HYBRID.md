# Peel-and-learn: exact learning of threshold-modular circuits

This document states what the hybrid learner (`neural_circuits/hybrid/`) does,
what is proven, what is only conjectured, and how it relates to prior work.
It is written to survive a hostile reviewer, so claims are deliberately narrow.

---

## 1. The two perceptrons

| | threshold unit | modular unit |
|---|---|---|
| computes | `t(x) = 1[w·x ≥ θ]` | `m(x) = 1[a·x + b ≡ 0 (mod p)]` |
| decision region | a half-space | a union of parallel "stripes" (an affine hyperplane of Z_p^n intersected with the cube) |
| one unit computes | AND, OR, majority, comparisons | XOR, parity, mod-p counting, checksum / code checks |
| exact learning rule | linear programming, or Rosenblatt's perceptron (converges on separable data after ≤ (R/γ)² mistakes) | Gaussian elimination over Z_p (each positive example is one linear equation in (a, b)) |
| what breaks it | parity (not linearly separable) | anything non-linear over Z_p, e.g. a threshold |

The single-unit modular neuron is **not new** (Aizenberg's universal binary
neuron with a periodic activation learns XOR and parity-n and has a convergence
proof; a single sinusoidal neuron represents every parity, Barak et al. 2022).
This project does not claim it.

The question here is about **compositions**: real logic mixes the two
(a checksum *and* a range check, a parity *and* a vote), and then *both*
classical rules fail on their own.

---

## 2. The function classes

Inputs are uniform on {0,1}^n. For a prime p, a **congruence system** is
`M(x) = AND_j 1[a_j·x + b_j ≡ 0 (mod p)]` — the indicator of an affine subspace
of Z_p^n intersected with the cube.

* **Peelable class** `P(p, R)`: functions `f = M ∧ R`, or `f = ¬(M ∧ R)`, where
  `M` is a congruence system and `R` belongs to a residual class `R`
  (here: a single threshold unit, or a constant). For p = 2 the complemented
  form covers `parity ∨ threshold`.
* **Boundary examples**: `parity ⊕ threshold`, and `mod-3 check ∨ threshold`.
  Neither the positives nor the negatives lie in a proper affine subspace.

The benchmark families in `hybrid/tasks.py` instantiate these at arbitrary `n`
with a few hidden relevant inputs (6 in the parity, 7 in the threshold by default).

---

## 3. The algorithm

```
peel-and-learn(X, y):
  for polarity in (1, 0):                         # f, then NOT f
      P   = examples with label == polarity
      M   = AND of congruences in nullspace_Zp([P | 1])   for each prime p
            accepted only if  #P - rank([P | 1]) >= slack  (evidence test)
      in  = examples satisfying M
      R   = exact integer halfspace (L1-minimal LP) fitted to labels on `in`
            (or a constant)
      candidate = M ∧ R  (negated if polarity == 0)
  candidate = threshold unit on all data            # no peeling at all
  return the smallest candidate consistent with every example
         (an approximate decision tree if none is, flagged as non-exact)
```

Optionally `certify` proves the returned circuit equal to a reference circuit
with a Z3 miter, and adds any counterexample to the data (equivalence queries).

Implementation notes: elimination runs on a working set of ≈ n+32 rows and
only *checks* the remaining rows by one matrix product (`zp.nullspace_streaming`).
The exact LP uses a cutting-plane loop and is preceded by a linear-SVM screen
that only ever skips hopeless candidates (it cannot accept one).

---

## 4. What is proven (elementary, but exact)

**Proposition 1 (peeling is exact).** Let `f = M ∧ R` and let `H` be the affine
hull over Z_p of the positive points `f⁻¹(1)`. Then `H ⊆ M` and `f = 1_H ∧ R`.
For any sample of positives, the null space of `[X_pos | 1]` over Z_p is the
set of affine constraints satisfied by the affine hull of the sample; it equals
the constraint set of `H` as soon as the sampled positives affinely span `H`.

*Proof.* Positives satisfy every congruence of `M`, so their affine hull lies in
`M`. A vector `(a, b)` annihilates every sampled positive iff it annihilates
their affine span. Since `f⁻¹(1) ⊆ H ⊆ M`, we have `f = M ∧ R = 1_H ∧ R`. ∎

Consequences:
* the modular part is recovered **exactly, by algebra, with no gradient and no
  rounding**, regardless of what `R` is;
* labels of examples *inside* `H` equal `R(x)`, so `R` is learned on clean data
  — the threshold part cannot contaminate the algebra and vice versa.

**Proposition 2 (samples, under a stated assumption).** Suppose every proper
affine subspace of `H` carries at most a `1 − ε₀` fraction of the positive
distribution (a non-degeneracy assumption; it holds with ε₀ ≈ 1/2 for the
families here). Then `O((dim H + log 1/δ) / ε₀)` positives span `H` with
probability `1 − δ`, i.e. `N = O((n + log 1/δ) / (q ε₀))` examples where
`q = Pr[f = 1]`. The residual halfspace then needs `O(n/ε)` examples from `H`
for error ε (VC dimension n + 1). **Total: linear in n**, independent of the
parity size k.

**Proposition 3 (the gradient side; standard).** Let
`F = { χ_S ∧ t : |S| = k, S ∩ T = ∅ }` with a fixed threshold `t` on `T`.
Writing `f_S = t/2 + h_S` with `h_S = t·χ̃_S/2` (χ̃ the ±1 parity), the
`h_S` are pairwise orthogonal with equal norm. By the usual Bessel argument
any correlational statistical-query learner with tolerance τ needs
`Ω(C(n−|T|, k) · τ²)` queries to identify `S`. Mini-batch gradient training of
standard architectures falls under (C)SQ-type lower bounds in the regimes
analysed by Barak et al. (2022) and Abbe et al. (2022, 2023), giving
`n^Ω(k)` cost. *Caveat:* SGD with batch size 1 and unbounded precision can
simulate any polynomial-time algorithm, including Gaussian elimination
(Abbe & Sandon 2020); the lower bound is about the standard regime, not about
neural networks in principle.

Together: peelable compositions have an `O(n)`-sample exact learner, while
correlational learners need `n^Ω(k)` — a polynomial-vs-`n^k` separation that the
experiments in `results/hybrid/` measure directly.

**What is *not* proven.**
* The evidence test (`surplus ≥ slack`) is a heuristic test, not a theorem for
  arbitrary distributions. For i.i.d. uniform rows over GF(2), `n + 1 + s`
  rows are rank-deficient with probability ≤ 2⁻ˢ; positives of real functions
  are not uniform, and the test can in principle be fooled.
* Exact *identity* with the ground truth (not just consistency) is not
  guaranteed from random examples alone: a consistent halfspace may differ from
  the true one on unseen inputs. Exactness is certified separately by Z3, using
  counterexamples when available — the number of counterexample rounds is always
  reported, because it is oracle access.

---

## 4b. Polynomial peeling (degree d)

Lift every example to the vector of all multilinear monomials of degree ≤ d
(`N_d(n) = Σ_{j≤d} C(n, j)` features) and run the same Z_p null-space step.

**Proposition 4 (polynomial peeling is exact).** Let `I_d(S)` be the polynomials
of degree ≤ d over Z_p that vanish on a point set S ⊆ {0,1}^n, and
`V_d(S) = {x ∈ {0,1}^n : P(x) ≡ 0 ∀ P ∈ I_d(S)}` the cube points they cut out.
If `f = V ∧ R` for some cube-variety `V` defined by degree-≤d congruences, then
`f⁻¹(1) ⊆ V_d(f⁻¹(1)) ⊆ V` and `f = 1_{V_d(f⁻¹(1))} ∧ R`. The null space of the
lifted positives equals `I_d` of the sample, and it equals `I_d(f⁻¹(1))` once
the lifted positives span the lifted span of `f⁻¹(1)`. *Proof:* as for
Proposition 1, in the lifted coordinates. ∎

Examples of what each degree buys (all implemented and tested):

| target modular side | degree | why |
|---|---|---|
| `a·x + b ≡ 0 (mod p)` | 1 | linear |
| `a·x + b ≢ 0 (mod p)` | p − 1 | Fermat: `z ≢ 0 ⇔ z^{p−1} ≡ 1` |
| `(a·x + b) mod p ∈ {r_1..r_s}` | s | `∏ (a·x + b − r_i) ≡ 0` |
| any Boolean `g` of GF(2)-degree D, as a whole | D | `g + 1 ≡ 0 (mod 2)` |

**Proposition 5 (the cost is the degree of the *modular* part only).** For
`f = V ∧ t` with `V` of degree d and `t` a threshold unit, peeling uses
`O(N_d(n) / q)` examples (under the non-degeneracy assumption of Prop. 2, in
lifted space): `n^O(d)`, **independent of the threshold**. Compare:

* *pure algebra* — treating f as one GF(2) polynomial and solving for it on
  monomials — needs features up to `deg_2(f) ≥ deg_2(t)`. For `t` = majority of
  k bits, `deg_2(t) = 2^⌊log₂ k⌋ ≥ k/2`, so the monomial count grows like `n^{Ω(k)}`;
* *correlational / gradient* learners need `n^{Ω(k_mod)}` (Prop. 3).

So peeling is polynomial in n where each single-family method pays an exponent
set by the *other* family's part of the function. (The lower bound for "pure
algebra" is about that algorithm's feature count, not a general lower bound.)

**Corollary (the old boundary moves).** `mod-p check ∨ threshold` was outside
linear peeling. Its complement is `(a·x ≢ 0) ∧ ¬t`, which has degree p − 1, so
degree-2 peeling learns it for p = 3. Measured in experiment G (REPORT.md).
`parity ⊕ threshold` has *no* peelable decomposition with a threshold residual.
As a whole it has GF(2)-degree `deg_2(t)`, which is 4 for majority-of-7, so
degree-4 peeling learns it at `n^4` cost (feasible only for small n). This
matches the junta-style `n^O(|T|)` bound in §5. It is not a polynomial algorithm.

**Cost and scope.** Feature counts limit polynomial peeling to small or moderate
n (degree 2: n ≲ 90 at the default cap of 4,000 features; degree 4: n ≲ 16).
Finding the relevant variables first, which would make it practical at large n,
is not implemented.

## 4c. XOR peeling (a small parity on top)

Some functions have no peelable side, but become peelable once a small parity
is XORed off: `f = x_S ⊕ g` with `|S| ≤ s` and `g` linearly peelable (in
particular a halfspace). **This is exactly the shape of a binary adder's sum
bit:** `s_k = a_k ⊕ b_k ⊕ c_k`, where the carry `c_k = [Σ_{i<k} 2^i (a_i + b_i) ≥ 2^k]`
is a threshold unit.

*Algorithm.* For each candidate `S` with `|S| ≤ 2`, score
`W1(f ⊕ x_S) = Σ_m E[f̃ x̃_S x̃_m]²` (±1 encoding). These are the degree-2 and
degree-3 Fourier coefficients of f. All of them come from n matrix products,
`O(n³ · rows)` flops, under a minute at n = 512 on 4,096 rows. Try the top
candidates in order: run the full linear learner on `f ⊕ x_S`, and accept the
first that is **exactly consistent** with every training example. The score
only orders the search; it never decides acceptance.

**Proposition 6 (soundness).** Any circuit XOR peeling returns is exactly
consistent with the training set. Its hypothesis class is the linear class
enlarged by at most `n² + n` choices of S, so the Occam / VC sample bound grows
by an additive `O(log n)` bits. *Proof:* acceptance is by exact consistency,
and the candidate set is fixed in advance. ∎

**Why the screen finds S (heuristic, with the mechanism).** If `f = x_S ⊕ h`
with h a halfspace, then `f ⊕ x_S = h`, whose degree-≤1 Fourier weight is
large. Every LTF has `W^{≤1}[h] ≥ 1/2` [verify: O'Donnell, *Analysis of Boolean
Functions*, Ch. 5]. A wrong `S'` scores the weight of h on the shifted levels
`S Δ S' Δ {m}`, which for a halfspace is dominated by single coefficients. This
is a ranking argument, not a theorem. Empirically the true pair ranks first by
a margin of about 2.5× on every IWLS adder and on the `par2_xor_thr` family
(tested in `tests/test_hybrid.py::test_xor_screen_ranks_true_pair_first`).

**What it is not.** A size-2 parity XOR a threshold is *not* SQ-hard. Degree-3
correlations reveal it, so the §4 separation argument does not apply. What
the experiments show is that generic learners (MLP, boosting, trees, and the
general-purpose learners of the IWLS 2020 contest teams, whose winners solved
these cases only with hand-written adder templates) miss this composition at
realistic sample sizes, while the structured search finds it in seconds. `parity-of-6 ⊕ threshold`
(the `par_xor_thr` family) is still out of reach: the screen would need
degree-7 coefficients (`n⁶` candidates).

**Exactness limit for adders (any learner).** The carry's weight on input bit i
matters only on inputs whose higher bits tie, a `2^{-(k-i)}` fraction. With N
random examples, bits below `k − log₂ N` are invisible to every learner, so an
exact adder is not identifiable from random examples. What is identifiable,
and what XOR peeling recovers, is the *structure*: which two inputs form the
top parity, and a threshold over the rest. Measured on IWLS ex00–ex08:
99.9 / 99.8 / 99.4 / 98.9 / 97.7% at n = 32 … 512.
Counterexample-guided certification does not close the gap within 80 rounds
(exact learning of halfspaces over {0,1}^n from equivalence queries needs on
the order of n² queries in general; Maass & Turán 1994 [verify]).

---

## 4d. Deep peeling: multi-output circuits, layer by layer (`hybrid/deep.py`)

**Setting.** Examples `(x, y)` with `y ∈ {0,1}^m` (all outputs of a circuit).
Optionally, **membership queries**: the learner may run the black box on
inputs it chooses. A reference circuit is used *only* to evaluate the result
(one final proof); it is never consulted during learning.

**Representation.** A growing *pool* of signals, each with an exact symbolic
definition over earlier signals: inputs, constants, pairwise products, ANDs
of literals, parities, count bits, and single threshold-modular circuits. Every
output is assigned one pool signal. The pool is a layered network of threshold
and modulus neurons (depth = longest definition chain).

**Each round**, for every unsolved output, in order of cost:
1. the output equals a pool signal or its complement;
2. **affine step:** `y = b ⊕ parity(S)` over the pool, by Gaussian elimination
   over GF(2), accepted only if consistent with *every* row and
   over-determined by `slack` extra rows;
3. **small neuron:** one threshold-modular circuit over the pool with total
   |weight| ≤ `max_weight`.

**Sources of hidden signals** (proposed, never accepted without an exact fit):
- **Count rule (datapath).** When `y = parity(S)` is accepted, add bits
  `1 … ⌊log₂|S|⌋` of `Σ_{s∈S} s`. Bit 0 of a count is its parity; the higher
  bits are carries. Each is a modular-threshold neuron
  `[(Σ_S s) mod 2^{k+1} ≥ 2^k]`.
- **Spectral cofactoring (control).** When stuck, split the rows on the pool
  signal `p` maximising
  `ΔE(p) = Σ_i [½E(y_i | p=1) + ½E(y_i | p=0) − E(y_i)]`, where
  `E(y) = E[ỹ]² + Σ_j E[ỹ f̃_j]²` is the degree-≤1 Fourier energy (±1
  encoding). Recurse until in every branch each unsolved output is a pool
  signal, its complement or a constant. Propose each branch's condition
  `sel = AND(path)` and `sel AND q` for the branch value `q`. Every output is
  then `⊕_branches (sel ∧ q)`, which step 2 solves exactly (branches
  partition the input space). This is Shannon expansion guided by the gain.
- **Pairwise products** of inputs, once, when nothing else progresses.
- **Wide fits** (one neuron with large weights) only as a flagged last resort.

**Solver-checked identity.** When a proposed signal coincides with an existing
one, or with a constant, on every sampled row, Z3 decides whether the two
*definitions* are equal. If equal, it is dropped. If different, it is kept as
a *rare* signal, and Z3's distinguishing inputs become membership queries.
Signals active on fewer than `rare_rate` of rows are also exercised by queries.

**Proposition 7 (soundness).** Every accepted output signal is consistent with
every labelled row, including all membership-query rows. Every pool signal has
an exact definition, so the learned network computes a well-defined Boolean
function, which Z3 (or exhaustive simulation) can compare against a reference.
*Proof:* acceptance tests consistency on all rows; queries that refute an
accepted output revoke it. ∎

This is soundness *on the data*, not exactness on unseen inputs. Exactness is
established only by the final proof against a reference.

**Proposition 8 (count bits recover ripple and column-compression carries).**
If output `y_k = a_k ⊕ b_k ⊕ c_k` with `c_{k+1} = MAJ(a_k, b_k, c_k)` (an
adder), then once `y_k` is accepted as `parity({a_k, b_k, c_k})`, its count
bit 1 *is* `c_{k+1}`. By induction the count rule produces every carry, and
each `y_k` is an affine function of the pool after `k` rounds. The same
argument applies column by column to a schoolbook multiplier: products as
inputs, a column's parity as the output bit, its count bits as the carries
into the next columns. *Proof:* bit 1 of `a + b + c` for bits a, b, c is
`MAJ(a, b, c)`. ∎ The learner is not told this structure; it follows from the
rule.

**Proposition 9 (spectral gain separates select from data bits in a
multiplexer).** For `y_i = d_{(i − s) mod 2^r}` (a rotator with `2^r` data bits
`d` and `r` select bits `s`, uniform inputs): `E(y_i) = 2^{−r}`. Splitting on
any data bit leaves it unchanged (gain 0). Splitting on any select bit
doubles it (gain `2^{−r}` per output, `1` in total over `2^r` outputs). So the
greedy split picks select bits, and after `r` splits every branch has
`E = 1` (each output is one data bit). *Proof:* direct computation of the
degree-1 coefficients. ∎ For `max(a, b)` the gain on the most significant bits
is `1/8` per lower output and `≈ 0` on low bits. But the comparison cascade
needs about `2n` splits, and every split halves the rows per branch, so random
examples alone run out; membership queries supply the starved branches.

**What is not claimed.**
- The count rule encodes the arithmetic fact that sums produce carries. It is
  generic (no circuit templates), but it *is* a prior about sum-structured
  logic.
- Spectral cofactoring is Shannon expansion with a Fourier split criterion;
  related criteria exist in decision-tree and decision-diagram learning
  (e.g. Chen & Jiang, IWLS 2025).
- Learning general deep circuits from random examples is cryptographically
  hard (Klivans & Sherstov; Kearns & Valiant). Deep peeling succeeds exactly
  where the hidden signals are reachable by one of the generic rules above.

---

## 5. The boundary (honest negative results)

* `parity ⊕ threshold`. Every non-constant Fourier coefficient has degree > k,
  so all low-degree statistics are uninformative and SQ learners need `n^Ω(k)`.
  Peeling also fails (no peelable side). This is **not** learning-parity-with-noise:
  the "noise" is a function of the visible inputs `x_T`. Guessing `T` and then
  solving gives an `n^O(|T|)` algorithm, and junta-learning methods
  (Mossel–O'Donnell–Servedio) apply; whether a polynomial algorithm exists for
  `|T| = Θ(n)` is open here. The benchmark records that every method fails.
* `mod-p check ∨ threshold` for p > 2 is outside *linear* peeling. The
  complement's modular side `a·x ≢ 0 (mod p)` is not affine. It is handled by
  degree-(p−1) polynomial peeling (§4b), at `n^{p−1}` cost.
* **Label noise.** Gaussian elimination is intolerant of label noise. The RANSAC
  mode solves on random subsets and needs a noise-free subset of ≈ n positives,
  probability `(1 − η)^n`: it works for η ≪ 1/n and degrades beyond.
  Experiment C measures where.

---

## 6. Relation to prior work (to verify before any submission)

* **Learning parities / affine subspaces from positive examples** is classical
  (intersection-closed concept classes; Helmbold, Sloan & Warmuth, *Learning
  nested differences of intersection-closed concept classes*, 1990, and
  *Learning integer lattices*, 1992) [verify]. Proposition 1 is an application
  of this idea, not a new technique.
* **Halfspaces by LP / perceptron** — textbook.
* **Junta learning** (Mossel, O'Donnell & Servedio 2003) already combines
  correlation (Fourier) steps with GF(2) algebra, for functions of few variables.
* **Parity and SGD**: Barak et al. 2022; Abbe, Boix-Adserà & Misiakiewicz
  2022/2023 (merged-staircase, leap complexity); Abbe & Sandon 2020.
* **Learned logic circuits**: differentiable logic gate networks
  (Petersen et al. 2022 and 2024–2026 follow-ups); LUT networks (Mommen et al.
  2026); IWLS 2020 *learning from examples* contest; LogicSR (NeurIPS 2026).
* **Single modular/periodic neurons**: Aizenberg (universal binary / multi-valued
  neurons); Huang & Li 2025 (sine activations for modular addition).

**Positioning (refined after the real benchmarks).** The individual ingredients
are known. The paper's claim is a *thesis plus evidence*:

> Real digital logic is built from threshold units and small modular units, so
> structured peeling (linear, XOR, polynomial) discovers its arithmetic
> structure from examples, where gradient-trained networks, logic-gate
> networks and tree ensembles do not.

1. *Theory:* exactness of each peeling step (Props. 1, 4, 6); the cost depends
   only on the degree of the modular part (Prop. 5); an SQ separation for the
   parity families (Prop. 3).
2. *Synthetic separation:* linear sample cost up to n = 1024 with every
   success Z3-proven, while the MLP fails from n = 32.
3. *Real benchmark:* on IWLS 2020 it reaches the winning team's average
   (88.69%) without any hand-written templates. The ablation without XOR
   peeling scores 86.90%, and the gain is entirely the adder sum bits, where
   every baseline sits at ~50% from n = 128 up.

What the paper must *not* claim:
- that it beats the contest (it ties, with no gate limit);
- that the adders are learned exactly (they cannot be, by any learner, from
  random examples);
- that the MNIST / PicoJava "congruences" are structure (they are constant
  inputs);
- that XOR peeling is an SQ separation (it is not; §4c).
