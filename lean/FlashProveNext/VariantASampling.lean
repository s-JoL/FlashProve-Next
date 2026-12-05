/-
v2.1 variant A: the sampling layer on canonical integer logits.

The served engine and the circuit use the same integer logits `z[v] = ⟨W_U[v], X⟩`. A1 proves the
emitted token is the exact argmax (or lies in the exact top-`k` core); A2 proves it is the value of
the bucketed keyed sampler of `BucketSampling` at equal engine and reference weights.

1. `argmax_of_selected_row`       : `z_sel = z u` and `z_sel - z v ≥ 0` for all `v` make `u` a maximiser;
                                    no separate witness of the maximum is needed;
2. `topk_member_of_count`         : if at most `k - 1` tokens are left unmarked and every marked token
                                    has `z v ≤ z u`, at most `k - 1` tokens strictly exceed `u`;
3. `sign_of_offset_range`         : an offset range check `e = d + M ∈ [0, 2M)` reads the sign of `d`
                                    and bounds `|d| ≤ M`;
4. `sure_exact_iff`,
   `poss_exact_iff`               : at `w^lo = w^hi = w` both witness-free envelopes of `BucketSampling`
                                    equal the per-token nucleus of `w` (`sureAbove_self`,
                                    `sureRest_self`);
5. `ExactChecks`,
   `exact_bucket_sample_exists`,
   `exact_bucket_sample_unique`   : the four sampling checks at equal weights. The bucket with the
                                    maximal score passes them for some in-bucket index
                                    (`BucketSampling.invCDF_exists`), and when the bucket scores are
                                    pairwise distinct on positive-mass buckets the passing pair
                                    `(b, k)` is unique: the emitted token is a function of the
                                    logits, the key and the position;
6. `band_accept_iff`              : the tolerance-band fallback accepts `w` exactly when
                                    `z v - r v ≤ z w + r w` for every other `v`
                                    (`Gadgets.IsPairwiseApproxTopK` with `K = 1`);
7. `canonical_logit_lift`         : canonical logits do not wrap: with `|x| ≤ 2^19`, `|w| ≤ 2^15`,
                                    `d ≤ 2^13`, `|z| ≤ 2^47` and `p > 2^49` the field equation of a
                                    logit is an integer equation (`FoldGemm.gemm_int_of_field`).

Premises that stay outside this module (`THEOREM.md` §2.6): the served engine emits the choice of
the canonical integer head (completeness only), the sampling PRF is pseudorandom with its key bound
before generation, and the bucket scores are distinct (hypothesis `hinj`; on a tie the circuit
accepts either tied bucket).
-/
import Mathlib
import FlashProveNext.BucketSampling
import FlashProveNext.Gadgets
import FlashProveNext.FoldGemmSoundness

namespace FlashProveNext

open Finset

set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

namespace VariantA

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- Exact argmax from the selected-row check and the non-negativity of every difference. -/
theorem argmax_of_selected_row (z : V → ℤ) (u : V) (zsel : ℤ) (hsel : zsel = z u)
    (hD : ∀ v, 0 ≤ zsel - z v) : ∀ v, z v ≤ z u := fun v => by
  have := hD v
  omega

/-- Exact top-`k` membership from a Boolean marking with at most `k - 1` unmarked tokens. -/
theorem topk_member_of_count (z : V → ℤ) (u : V) (a : V → Bool) (k : ℕ)
    (hcount : (Finset.univ.filter fun v => a v = false).card ≤ k - 1)
    (ha : ∀ v, a v = true → z v ≤ z u) :
    (Finset.univ.filter fun v => z u < z v).card ≤ k - 1 := by
  refine le_trans (Finset.card_le_card ?_) hcount
  intro v hv
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hv ⊢
  by_contra hne
  have hav : a v = true := by simpa using hne
  exact absurd (ha v hav) (not_le.mpr hv)

/-- An offset range check reads the sign bit of the difference and bounds its magnitude. -/
theorem sign_of_offset_range {d M e : ℤ} (hM : 0 < M) (he : e = d + M) (h0 : 0 ≤ e) (h1 : e < 2 * M) :
    (M ≤ e ↔ 0 ≤ d) ∧ |d| ≤ M := by
  subst he
  exact ⟨⟨fun h => by linarith, fun h => by linarith⟩, abs_le.mpr ⟨by linarith, by linarith⟩⟩

/-- At equal weights the "surely above" mass is the strict-above mass. -/
theorem sureAbove_self (w : V → ℕ) (v : V) : sureAbove w w v = strictAbove w v := by
  unfold sureAbove strictAbove
  refine Finset.sum_congr ?_ fun _ _ => rfl
  ext u
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · exact fun h => h.2
  · intro h
    refine ⟨fun huv => ?_, h⟩
    rw [huv] at h
    exact lt_irrefl _ h

/-- At equal weights the "surely rest" mass is the at-or-below mass. -/
theorem sureRest_self (w : V → ℕ) (v : V) : sureRest w w v = restAtOrBelow w v := by
  unfold sureRest restAtOrBelow
  have hv : v ∈ Finset.univ.filter (fun u => w u ≤ w v) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ v, le_rfl⟩
  rw [← Finset.add_sum_erase _ _ hv]
  refine congrArg (w v + ·) ?_
  refine Finset.sum_congr ?_ fun _ _ => rfl
  ext u
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_erase]

/-- With exact weights the lower envelope is the per-token nucleus. -/
theorem sure_exact_iff (w : V → ℕ) (P16 : ℕ) (v : V) :
    sure w w P16 v ↔ inPerTokenNucleus w P16 v := by
  unfold sure inPerTokenNucleus
  rw [sureAbove_self, sureRest_self]

/-- With exact weights the upper envelope is the per-token nucleus. -/
theorem poss_exact_iff (w : V → ℕ) (P16 : ℕ) (v : V) :
    poss w w P16 v ↔ inPerTokenNucleus w P16 v :=
  Iff.rfl

/-- The four checks of `bucket_sampling_complete` when the engine and reference weights coincide. -/
def ExactChecks {B β : ℕ} (X : Fin B → Fin β → ℕ) (score : Fin B → ℤ) (u48 : ℕ)
    (b : Fin B) (k : Fin β) : Prop :=
  0 < X b k ∧
  (∀ b' : Fin B, 0 < bucketMass (X b') → score b' ≤ score b) ∧
  bucketStrictPrefix (X b) k * U48Scale ≤ u48 * bucketMass (X b) ∧
  u48 * bucketMass (X b) < bucketPrefix (X b) k * U48Scale

theorem bucketMass_pos_of_pos {β : ℕ} (X : Fin β → ℕ) (k : Fin β) (h : 0 < X k) :
    0 < bucketMass X :=
  lt_of_lt_of_le h (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ k))

theorem bucketPrefix_le_strictPrefix_of_lt {β : ℕ} (X : Fin β → ℕ) {k₁ k₂ : Fin β} (h : k₁ < k₂) :
    bucketPrefix X k₁ ≤ bucketStrictPrefix X k₂ := by
  unfold bucketPrefix bucketStrictPrefix
  refine Finset.sum_le_sum_of_subset fun j hj => ?_
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
  exact lt_of_le_of_lt hj h

/-- The honest sampler passes the exact checks: the best-scoring positive-mass bucket `b` has an
in-bucket index `k` at the 48-bit inverse-CDF position. -/
theorem exact_bucket_sample_exists {B β : ℕ} (X : Fin B → Fin β → ℕ) (score : Fin B → ℤ)
    (u48 : ℕ) (hu : u48 < U48Scale) (b : Fin B) (hpos : 0 < bucketMass (X b))
    (hmax : ∀ b' : Fin B, 0 < bucketMass (X b') → score b' ≤ score b) :
    ∃ k : Fin β, ExactChecks X score u48 b k := by
  have hU : 0 < U48Scale := Nat.two_pow_pos 48
  have htau : u48 * bucketMass (X b) / U48Scale < bucketMass (X b) :=
    Nat.div_lt_of_lt_mul (Nat.mul_lt_mul_of_pos_right hu hpos)
  obtain ⟨k, hk, hlo, hhi⟩ := invCDF_exists (X b) _ htau
  exact ⟨k, hk, hmax, (Nat.le_div_iff_mul_le hU).mp hlo, (Nat.div_lt_iff_lt_mul hU).mp hhi⟩

/-- With exact weights and pairwise distinct scores on positive-mass buckets, the pair `(b, k)`
accepted by the four checks is unique. -/
theorem exact_bucket_sample_unique {B β : ℕ} (X : Fin B → Fin β → ℕ) (score : Fin B → ℤ)
    (hinj : ∀ b b', 0 < bucketMass (X b) → 0 < bucketMass (X b') → score b = score b' → b = b')
    (u48 : ℕ) (hu : u48 < U48Scale) (b₁ b₂ : Fin B) (k₁ k₂ : Fin β)
    (h₁ : ExactChecks X score u48 b₁ k₁) (h₂ : ExactChecks X score u48 b₂ k₂) :
    b₁ = b₂ ∧ k₁ = k₂ := by
  obtain ⟨hpos₁, hmax₁, hlo₁, hhi₁⟩ := h₁
  obtain ⟨hpos₂, hmax₂, hlo₂, hhi₂⟩ := h₂
  have hm₁ : 0 < bucketMass (X b₁) := bucketMass_pos_of_pos (X b₁) k₁ hpos₁
  have hm₂ : 0 < bucketMass (X b₂) := bucketMass_pos_of_pos (X b₂) k₂ hpos₂
  have hb : b₁ = b₂ := hinj b₁ b₂ hm₁ hm₂ (le_antisymm (hmax₂ b₁ hm₁) (hmax₁ b₂ hm₂))
  subst hb
  refine ⟨rfl, ?_⟩
  rcases lt_trichotomy k₁ k₂ with h | h | h
  · exfalso
    have hle := Nat.mul_le_mul_right U48Scale (bucketPrefix_le_strictPrefix_of_lt (X b₁) h)
    exact absurd (lt_of_le_of_lt (le_trans hle hlo₂) hhi₁) (lt_irrefl _)
  · exact h
  · exfalso
    have hle := Nat.mul_le_mul_right U48Scale (bucketPrefix_le_strictPrefix_of_lt (X b₁) h)
    exact absurd (lt_of_le_of_lt (le_trans hle hlo₁) hhi₂) (lt_irrefl _)

/-- The tolerance-band argmax check, `K = 1`: `{w}` is accepted exactly when no other token's
lower end exceeds the upper end of `w`. -/
theorem band_accept_iff {E : ℕ} (z r : Fin E → ℤ) (w : Fin E) :
    IsPairwiseApproxTopK z r 1 {w} ↔ ∀ v, v ≠ w → z v - r v ≤ z w + r w := by
  unfold IsPairwiseApproxTopK
  constructor
  · rintro ⟨-, h⟩ v hv
    exact h w (Finset.mem_singleton_self w) v (by simpa using hv)
  · intro h
    refine ⟨Finset.card_singleton w, fun e he e' he' => ?_⟩
    rw [Finset.mem_singleton] at he
    subst he
    exact h e' (by simpa using he')

/-- Canonical integer logits do not wrap modulo `p`. -/
theorem canonical_logit_lift {p : ℕ} [Fact p.Prime] {d : ℕ} (x w : Fin d → ℤ) (z : ℤ)
    (hx : ∀ k, |x k| ≤ 2 ^ 19) (hw : ∀ k, |w k| ≤ 2 ^ 15) (hz : |z| ≤ 2 ^ 47)
    (hd : (d : ℤ) ≤ 2 ^ 13) (hp : (2 : ℤ) ^ 49 < p)
    (h : ((z : ℤ) : ZMod p) = ((∑ k, w k * x k : ℤ) : ZMod p)) : z = ∑ k, w k * x k := by
  refine FoldGemm.gemm_int_of_field (BX := 2 ^ 19) (BW := 2 ^ 15) (BY := 2 ^ 47) x w z
    (by norm_num) hx hw hz ?_ h
  have : (d : ℤ) * (2 ^ 15 * 2 ^ 19) ≤ 2 ^ 13 * (2 ^ 15 * 2 ^ 19) := by nlinarith
  have e : (2 : ℤ) * (2 ^ 13 * (2 ^ 15 * 2 ^ 19) + 2 ^ 47) = 2 ^ 49 := by norm_num
  linarith

end VariantA

end FlashProveNext

#print axioms FlashProveNext.VariantA.argmax_of_selected_row
#print axioms FlashProveNext.VariantA.topk_member_of_count
#print axioms FlashProveNext.VariantA.sign_of_offset_range
#print axioms FlashProveNext.VariantA.sureAbove_self
#print axioms FlashProveNext.VariantA.sureRest_self
#print axioms FlashProveNext.VariantA.sure_exact_iff
#print axioms FlashProveNext.VariantA.poss_exact_iff
#print axioms FlashProveNext.VariantA.bucketMass_pos_of_pos
#print axioms FlashProveNext.VariantA.bucketPrefix_le_strictPrefix_of_lt
#print axioms FlashProveNext.VariantA.exact_bucket_sample_exists
#print axioms FlashProveNext.VariantA.exact_bucket_sample_unique
#print axioms FlashProveNext.VariantA.band_accept_iff
#print axioms FlashProveNext.VariantA.canonical_logit_lift
