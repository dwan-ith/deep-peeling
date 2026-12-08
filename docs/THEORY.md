# Deep peeling: what is proved, and what is not

This note states the one guarantee we can prove for deep peeling: exact
identification of *parity–count circuits* (the arithmetic part: adders,
subtractors, multiplier columns) from uniform random examples. Everything else
the method does (cofactoring, decision lists, shallow threshold–modular fits)
is heuristic. Those parts are covered by experiments, not by this note.

## Setting

Inputs are uniform on {0,1}ⁿ. All functions are Boolean functions on {0,1}ⁿ,
and "=" means equal as functions (on every input). The GF(2) span of a set of
functions P is span(P) = { ⊕_{s∈T} s : T ⊆ P }.

**Pool generation (the algorithm's own rules).** Start from
P₀ = {1, x₁, …, xₙ} ∪ {xᵢxⱼ : i < j} (constant, inputs, pairwise products).
When an output is fitted as y = b ⊕ ⊕_{s∈S} s, the *count rule* adds the
binary digits 1, 2, … ⌊log₂|S'|⌋ of the count Σ_{s∈S'} s, where S' = S, or
S ∪ {1} if b = 1.

**Definition (parity–count circuit).** A multi-output function (y₁, …, y_k)
is a parity–count circuit if there is an order of its outputs, here
y₁, …, y_k, and sets S_j such that y_j = ⊕_{s∈S_j} s with S_j ⊆ P_{j−1}, where
P_j is P_{j−1} plus the count digits of S_j. Every n-bit adder and subtractor
is one, with |S_j| ≤ 3: the carry into bit j is count digit 1 of
{a_{j−1}, b_{j−1}, c_{j−1}}. So is the column structure of array multipliers,
with larger S_j.

Two quantities of the final pool P = P_k govern the guarantee:

* **Independence.** P is linearly independent over GF(2) as functions, after
  removing exact duplicates. (The algorithm removes duplicates: two signals
  with the same column on the data are merged.)
* **Minimum density** ρ = min { Pr_x[g(x) = 1] : g ∈ span(P ∪ {y₁…y_k}), g ≠ 0 }.
  This is the relative minimum distance of the code spanned by the pool and
  the outputs.

## Theorem 1 (exact identification of parity–count circuits)

Let (y₁, …, y_k) be a parity–count circuit whose final pool P is independent.
Let N uniform random examples satisfy

    N ≥ ( (|P| + k) · ln 2 + ln(1/δ) ) / ρ .

Then, with probability at least 1 − δ over the examples, deep peeling's
affine stage with the count rule outputs every y_j exactly, and recovers the
true set S_j. It needs no queries, and its running time is polynomial:
O(k · N · |P|²) for the Gaussian eliminations.

**Proof.** Let V = span(P ∪ {y₁…y_k}), a GF(2) space of dimension at most
|P| + k. Call the sample *good* if no nonzero g ∈ V vanishes on all N
examples. For a fixed nonzero g, Pr[g vanishes on all N] = (1 − Pr[g=1])^N ≤
(1 − ρ)^N ≤ e^{−ρN}. A union bound over at most 2^{|P|+k} elements gives
Pr[not good] ≤ 2^{|P|+k} e^{−ρN} ≤ δ under the assumption on N. Assume from
now on that the sample is good.

1. *Duplicates are exact.* Two pool signals with equal columns on the sample
   differ by an element of V that vanishes on the sample, so they are equal
   functions. Merging duplicate columns therefore merges equal functions only.
2. *Every fit is exact.* Suppose the affine stage returns T with
   ⊕_{s∈T} s = y_j on every example (the fit is checked on all N rows; see
   the note below). Then g = y_j ⊕ ⊕_{s∈T} s is in V and vanishes on the
   sample, so g = 0 and the fit is exact on every input.
3. *The recovered set is the true one.* If the pool at that moment holds the
   true S_j and the fit returns T, then ⊕_{s∈S_j ∆ T} s = 0 as a function.
   By independence S_j ∆ T = ∅, so T = S_j. The count rule then adds exactly
   the true count digits of S_j, and the pool grows as in the definition.
4. *Every output is fitted.* By induction on j: once y₁…y_{j−1} are fitted,
   the pool contains P_{j−1}, so y_j is in the span of the pool and Gaussian
   elimination over the N rows finds a solution. An output tried earlier,
   before its pool is complete, either has no solution (and is retried later)
   or, by step 2, is fitted exactly. In that case, by step 3, it is fitted with
   its true set whenever that set is in the pool, and otherwise with a set
   that is equal as a function. The induction then needs the true count
   digits. The order-free statement holds when each y_j has a unique
   representation in every intermediate pool, which independence of P gives. ∎

**Note on the implementation.** Step 2 needs the fitted parity to agree with y
on *all N* rows. Until v4 (commit 9a7ab62), the affine fit solved on a random
subsample of about |P| + 1 + 4·slack rows and gave up if the result failed on
the full data. When the sample missed the few rows where a rare count digit
is set, the fit failed even though a solution existed (8-bit multiplier,
seed 1). The fit now adds the rows it gets wrong and solves again, which is
exactly the Gaussian elimination over all rows that the proof assumes.

## Corollaries and what they say

* **Degree bound.** A nonzero GF(2) polynomial of degree d is 1 on at least a
  2^{−d} fraction of inputs. So if every pool signal has algebraic degree ≤ D,
  then ρ ≥ 2^{−D}, and N = O(2^D (|P| + k + log(1/δ))) examples suffice.
* **Adders.** The carry into bit j has degree j + 1 (it contains the
  propagate chain a_{j−1}⋯a₁a₀b₀), so the degree bound is exponential in the
  word length and says nothing useful for 128-bit adders. The same top
  monomials show that the adder pool is independent: each carry has a highest
  monomial that no other pool signal has. Theorem 1 therefore applies to
  adders, with a sample bound governed by ρ, not by degree. Empirically,
  4,000–8,000 examples suffice for 32- and 128-bit adders (deep_v4 core and
  sweep results). That suggests ρ for the adder pool is far above 2^{−D}, but
  we have **not proved** a lower bound on ρ for adders. Computing the minimum
  density of a code is NP-hard in general.
* **When independence fails.** If the pool has a linear dependency, the
  recovered set can differ from the true one while computing the same
  function. The count rule then proposes different, less useful count digits.
  We observed this on 8-bit multipliers (several equivalent parity sets for a
  column). It is why v4 fits over the whole pool when the data allow it.

## What is not covered by any guarantee

* **Cofactoring** (select signals for multiplexers, shifters): a heuristic
  ranking. No identification theorem.
* **Decision-list neurons** (comparators, max, priority): Rivest (1987) gives
  a PAC guarantee for k-decision lists from random examples. That is
  approximate, not exact identification. Our region queries and solver checks
  are heuristics on top of it.
* **Shallow threshold–modular fits:** exact on the data, with no
  generalisation guarantee beyond the evidence test.
* **Membership queries** are used by the implementation (support detection,
  region enrichment). Theorem 1 does not need them, and they do not change it.

Every learned circuit is *proved* exact by Z3 or by exhaustive check before a
result is reported. The theorem explains *why* the arithmetic part works from
few examples. The final proof certifies each result regardless.

## Related guarantees (to cite)

* Gaussian elimination learns GF(2)-linear functions (parities) exactly from
  O(n) uniform examples (folklore; the exact reference is still to be chosen
  and checked before citing).
* Rivest 1987: k-decision lists are PAC-learnable.
* Angluin 1987/1988: exact learning with membership and equivalence queries.
* Constructive networks (tiling, Mézard & Nadal 1989; upstart, Frean 1990;
  cascade-correlation, Fahlman & Lebiere 1990) converge to zero *training*
  error. Theorem 1 is about exactness on *all* inputs, from a sample whose size
  does not depend on 2ⁿ.
