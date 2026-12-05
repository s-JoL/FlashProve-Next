/-
v2.1 stratified daily tier: per-tensor strata, the sampling term of its soundness bound, and the
bounds that keep the tier from being described as full coverage.

A stratum is one weight tensor of one layer; its units are `(token, 8-row slice)` pairs. Every
stratum is sampled independently with `k s` draws, mapped from a seed in `[0, 2^h)` to a unit index
by `x ↦ ⌊x · C s / 2^h⌋`.

1. `stratified_miss_le`     : if some non-empty stratum has a bad-unit fraction `≥ β s`, the seeds
                              whose draws all land on good units have density
                              `≤ (1 - β s)^(k s) + k s · Cmax s / 2^h` (`RoundByRound.multi_pool_map_le`
                              with strata = tensors, empty strata bypassed);
2. `k64_covers`,
   `k192_covers`            : `(41/64)^64 ≤ 2^-41` and `(55/64)^192 ≤ 2^-41`, the two anchors of the
                              sample-count table (`k = 64` covers `β ≥ 23/64`, `k = 192` covers `β ≥ 9/64`);
3. `kReq_strat_iff`         : `(1 - β)^k ≤ ε ↔ ⌈ln ε / ln (1 - β)⌉ ≤ k`, the exact least sufficient `k`;
4. `token_local_miss_ge`,
   `pooled_dilution`        : `1 - k φ ≤ (1 - φ)^k`. When only a fraction `φ` of the units is bad the
                              miss probability cannot be small, so the daily tier is never a full
                              check; with `φ = 1/L` this is the dilution of a pool shared by `L` layers;
5. `cumulative_miss`        : `((1 - β)^k)^N = (1 - β)^(k N)` over `N` independent requests;
6. `unit_bad_of_cell_bad`   : a unit containing a bad cell is bad (the converse direction, from a cell
                              fraction to a unit fraction, needs independence and is not claimed);
7. `daily_tier_soundness`   : bad-accept density `≤ Δ + δ + Q · ε̄`, where `δ` bounds the density of
                              the sampling-miss set (item 1), `Δ` the extraction / binding failures and
                              `ε̄` the per-round escape probability (`RoundByRound.rbr_lifetime_soundness`
                              applied to `Fail ∪ Miss`).

The bad-unit fraction `β` is a measured quantity of a cheat and never enters Lean: every statement
quantifies over it. The hypotheses `hFail`, `hMiss`, `hpath` of `daily_tier_soundness` (commitment
binding, seed freshness, and "a sampled bad unit dooms the typed verification predicate") are
premises, listed in `THEOREM.md` §2.6.
-/
import Mathlib
import FlashProveNext.RoundByRound

namespace FlashProveNext

open Finset

set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

namespace StratifiedDaily

/-- Sampling term of the daily tier. `Good s ⊆ [0, C s)` are the good units of stratum `s`; if a
non-empty stratum has `|Good s| ≤ (1 - β s) · C s`, at most a `b` fraction of the seeds
`x : (s : ι) → Fin (k s) → Fin (2^h)` send every draw of every non-empty stratum to a good unit. -/
theorem stratified_miss_le {ι : Type*} [Fintype ι] [DecidableEq ι] (h : ℕ) (k C Cmax : ι → ℕ)
    (Good : ι → Finset ℕ) (hG : ∀ s, Good s ⊆ Finset.range (C s)) (hCm : ∀ s, C s ≤ Cmax s)
    (β : ι → ℝ) (hβ0 : ∀ s, 0 ≤ β s) (hβ1 : ∀ s, β s ≤ 1) (b : ℝ)
    (hb : ∀ s, (1 - β s) ^ k s + k s * (Cmax s : ℝ) / 2 ^ h ≤ b)
    (hbad : ∃ s, 0 < C s ∧ ((Good s).card : ℝ) ≤ (1 - β s) * C s) :
    ((Finset.univ.filter fun x : (s : ι) → Fin (k s) → Fin (2 ^ h) =>
        ∀ s, C s = 0 ∨ ∀ l, (x s l : ℕ) * C s / 2 ^ h ∈ Good s).card : ℝ)
      ≤ b * Fintype.card ((s : ι) → Fin (k s) → Fin (2 ^ h)) :=
  multi_pool_map_le h k C Cmax Good hG hCm β hβ0 hβ1 b hb hbad

/-- `k = 64` draws cover a bad-unit fraction `β ≥ 23/64` at `2^-41`. -/
theorem k64_covers : ((41 : ℝ) / 64) ^ 64 ≤ (2 ^ 41)⁻¹ := by norm_num

/-- `k = 192` draws cover a bad-unit fraction `β ≥ 9/64` at `2^-41`. -/
theorem k192_covers : ((55 : ℝ) / 64) ^ 192 ≤ (2 ^ 41)⁻¹ := by norm_num

/-- The least sufficient number of draws: `(1 - β)^k ≤ ε` exactly when `k ≥ ⌈ln ε / ln (1 - β)⌉`. -/
theorem kReq_strat_iff (β ε : ℝ) (hβ : 0 < β) (hβ1 : β < 1) (hε : 0 < ε) (hε1 : ε < 1) (k : ℕ) :
    (1 - β) ^ k ≤ ε ↔ ⌈Real.log ε / Real.log (1 - β)⌉₊ ≤ k := by
  have h1 : 0 < 1 - β := by linarith
  have hL : 0 < -Real.log (1 - β) := by
    have := Real.log_neg h1 (by linarith)
    linarith
  have hpow : Real.log ((1 - β) ^ k) = k * Real.log (1 - β) := Real.log_pow _ _
  have hiff : (1 - β) ^ k ≤ ε ↔ Real.log ((1 - β) ^ k) ≤ Real.log ε :=
    (Real.log_le_log_iff (pow_pos h1 k) hε).symm
  have e : Real.log ε / Real.log (1 - β) = -Real.log ε / -Real.log (1 - β) :=
    (neg_div_neg_eq _ _).symm
  rw [e, Nat.ceil_le, div_le_iff₀ hL, hiff, hpow]
  constructor <;> intro h <;> linarith

/-- Bernoulli: if only a fraction `φ` of the units is bad, `k` draws miss all of them with
probability at least `1 - k φ`. -/
theorem token_local_miss_ge (φ : ℝ) (hφ0 : 0 ≤ φ) (hφ1 : φ ≤ 1) (k : ℕ) :
    1 - k * φ ≤ (1 - φ) ^ k := by
  have h := one_add_mul_le_pow (a := -φ) (by linarith) k
  have e1 : (1 : ℝ) + (k : ℝ) * -φ = 1 - k * φ := by ring
  have e2 : (1 : ℝ) + -φ = 1 - φ := by ring
  rw [e1, e2] at h
  exact h

/-- Miss probability over `N` independent requests. -/
theorem cumulative_miss (β : ℝ) (k N : ℕ) : ((1 - β) ^ k) ^ N = (1 - β) ^ (k * N) :=
  (pow_mul _ _ _).symm

/-- Dilution of a pooled spot check: with one bad layer out of `L` in a shared pool, `m` draws miss
it with probability at least `1 - m / L`. -/
theorem pooled_dilution (L m : ℕ) (hL : 0 < L) : 1 - (m : ℝ) / L ≤ (1 - 1 / (L : ℝ)) ^ m := by
  have hLr : (1 : ℝ) ≤ L := by exact_mod_cast hL
  have h := token_local_miss_ge (1 / (L : ℝ)) (by positivity)
    (by rw [div_le_one (by linarith)]; exact hLr) m
  have e : (m : ℝ) * (1 / (L : ℝ)) = (m : ℝ) / L := by ring
  rw [e] at h
  exact h

/-- A unit that contains a bad cell is a bad unit. -/
theorem unit_bad_of_cell_bad {U Cell : Type*} [DecidableEq Cell] (cells : U → Finset Cell)
    (BadCell : Finset Cell) (u : U) (c : Cell) (hc : c ∈ cells u) (hb : c ∈ BadCell) :
    (cells u ∩ BadCell).Nonempty :=
  ⟨c, Finset.mem_inter.mpr ⟨hc, hb⟩⟩

/-- Daily-tier soundness in round-by-round form. Every bad acceptance is an extraction / binding
failure (`Fail`, density `≤ Δ`), a sampling miss (`Miss`, density `≤ δ`), or enters the escape set
of a doomed state at some query (`≤ ε̄` per query). Then the bad-accept density is
`≤ Δ + δ + Q · ε̄`. -/
theorem daily_tier_soundness {Ω S ρ : Type*} [Fintype Ω] [DecidableEq Ω] [Nonempty Ω] {Qn : ℕ}
    (st : Fin Qn → (Fin Qn → Ω) → S) (hst : ∀ j a x, st j (Function.update a j x) = st j a)
    (Doomed : S → Prop) (Esc : S → Finset Ω) (round : S → ρ) (ε : ρ → ℝ) (εbar : ℝ)
    (hε0 : 0 ≤ εbar) (hεbar : ∀ r, ε r ≤ εbar)
    (hEsc : ∀ s, Doomed s → ((Esc s).card : ℝ) ≤ ε (round s) * Fintype.card Ω)
    (BadAcc Fail Miss : Finset (Fin Qn → Ω)) (Δ δ : ℝ)
    (hFail : (Fail.card : ℝ) ≤ Δ * (Fintype.card Ω : ℝ) ^ Qn)
    (hMiss : (Miss.card : ℝ) ≤ δ * (Fintype.card Ω : ℝ) ^ Qn)
    (hpath : ∀ a ∈ BadAcc, a ∈ Fail ∨ a ∈ Miss ∨ ∃ j, Doomed (st j a) ∧ a j ∈ Esc (st j a)) :
    (BadAcc.card : ℝ) ≤ (Δ + δ + Qn * εbar) * (Fintype.card Ω : ℝ) ^ Qn := by
  classical
  have hU : (((Fail ∪ Miss).card : ℕ) : ℝ) ≤ (Δ + δ) * (Fintype.card Ω : ℝ) ^ Qn := by
    have h1 : (((Fail ∪ Miss).card : ℕ) : ℝ) ≤ (Fail.card : ℝ) + (Miss.card : ℝ) := by
      exact_mod_cast Finset.card_union_le Fail Miss
    rw [add_mul]
    linarith
  exact rbr_lifetime_soundness st hst Doomed Esc round ε εbar hε0 hεbar hEsc BadAcc (Fail ∪ Miss)
    (Δ + δ) hU (fun a ha => by
      rcases hpath a ha with h | h | h
      · exact Or.inl (Finset.mem_union_left _ h)
      · exact Or.inl (Finset.mem_union_right _ h)
      · exact Or.inr h)

end StratifiedDaily

end FlashProveNext

#print axioms FlashProveNext.StratifiedDaily.stratified_miss_le
#print axioms FlashProveNext.StratifiedDaily.k64_covers
#print axioms FlashProveNext.StratifiedDaily.k192_covers
#print axioms FlashProveNext.StratifiedDaily.kReq_strat_iff
#print axioms FlashProveNext.StratifiedDaily.token_local_miss_ge
#print axioms FlashProveNext.StratifiedDaily.cumulative_miss
#print axioms FlashProveNext.StratifiedDaily.pooled_dilution
#print axioms FlashProveNext.StratifiedDaily.unit_bad_of_cell_bad
#print axioms FlashProveNext.StratifiedDaily.daily_tier_soundness
