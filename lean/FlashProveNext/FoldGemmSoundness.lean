/-
v2.1 folded GEMM: algebraic soundness of the field-random Freivalds fold and the modular lift
that turns its field equation into an integer equation.

A GEMM instance is `Y = W Xᵀ + E` with `W : n × K`, `X : T × K`. The verifier draws `(α, β)` after
`W`, `X` and the box limbs are committed, folds rows with `pa_i = α^i` and columns with `pb_j = β^j`,
and checks `∑_{i,j} α^i β^j (Y - E)_{ij} = ⟨Wᵀ pa, Xᵀ pb⟩` through the committed vectors
`u = Wᵀ pa`, `v = Xᵀ pb`, which are themselves checked with a third challenge `γ`.

1. `fold_power_zero_card_le`   : for `D ≠ 0`, at most `((n - 1) + (T - 1)) · |F|` pairs `(α, β)`
                                 satisfy `∑_{i,j} α^i β^j D_{ij} = 0`;
2. `power_combo_zero_card_le`  : for `d ≠ 0`, at most `K - 1` values `γ` satisfy `∑_k γ^k d_k = 0`
                                 (the `u` and `v` checks);
3. `geometric_iff`             : the power-vector gates `pa_0 = 1`, `pa_{i+1} = α · pa_i` hold exactly
                                 when `pa_i = α^i`;
4. `main_identity`             : with `u = Wᵀ pa` and `v = Xᵀ pb` the `main` equation holds exactly
                                 when `∑_{i,j} α^i β^j (Y - W Xᵀ)_{ij} = 0`;
5. `gemm_int_of_field`         : inside the committed ranges, `y ≡ ∑_k w_k x_k (mod p)` is an
                                 equation of integers (`BoundedLift.inner_prod_abs_le`,
                                 `StdAlgOps.intCast_inj_small`);
6. `wraparound_witness_exists` : without a range check on `x` there is no soundness: for `w ≠ 0`
                                 every field target is `⟨w, x⟩` for some field vector `x`.

Helper lemmas: `powPoly` (`∑_k d_k X^k`), its evaluation, coefficients and degree, and
`eval_zero_card_le` (`Sumcheck.agree_card_le` against the zero polynomial).

Premises that stay outside this module (`THEOREM.md` §2.6): that the typed verification predicate
of the `fold_gemm` circuit implies the `main` / `u` / `v` sum identities, the multilinear-extension
semantics of the executable weight functions, the binding of `W` to `model_id`, and PCS proximity.
-/
import Mathlib
import FlashProveNext.SumcheckSound
import FlashProveNext.BoundedLift
import FlashProveNext.StdAlgOps

namespace FlashProveNext

open Finset

set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

namespace FoldGemm

variable {F : Type*} [Field F] [Fintype F] [DecidableEq F]

/-- The polynomial `∑_k d_k X^k` of a coefficient vector. -/
noncomputable def powPoly {K : ℕ} (d : Fin K → F) : Polynomial F :=
  ∑ k : Fin K, Polynomial.C (d k) * Polynomial.X ^ (k : ℕ)

theorem powPoly_eval {K : ℕ} (d : Fin K → F) (γ : F) :
    (powPoly d).eval γ = ∑ k : Fin K, γ ^ (k : ℕ) * d k := by
  unfold powPoly
  rw [Polynomial.eval_finset_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow, Polynomial.eval_X, mul_comm]

theorem powPoly_coeff {K : ℕ} (d : Fin K → F) (k : Fin K) : (powPoly d).coeff (k : ℕ) = d k := by
  unfold powPoly
  rw [Polynomial.finset_sum_coeff, Finset.sum_eq_single k]
  · rw [Polynomial.coeff_C_mul_X_pow, if_pos rfl]
  · intro j _ hj
    rw [Polynomial.coeff_C_mul_X_pow, if_neg]
    intro h
    exact hj (Fin.ext h.symm)
  · intro h
    exact absurd (Finset.mem_univ k) h

theorem powPoly_natDegree_le {K : ℕ} (d : Fin K → F) : (powPoly d).natDegree ≤ K - 1 := by
  unfold powPoly
  refine Polynomial.natDegree_sum_le_of_forall_le _ _ fun k _ => ?_
  refine (Polynomial.natDegree_C_mul_X_pow_le (d k) (k : ℕ)).trans ?_
  have := k.isLt
  omega

theorem powPoly_ne_zero {K : ℕ} (d : Fin K → F) (hd : d ≠ 0) : powPoly d ≠ 0 := by
  intro h0
  apply hd
  funext k
  have h := powPoly_coeff d k
  rw [h0, Polynomial.coeff_zero] at h
  exact h.symm

/-- A nonzero polynomial of degree `≤ d` has at most `d` zeros in `F`. -/
theorem eval_zero_card_le (p : Polynomial F) (hp : p ≠ 0) (d : ℕ) (hd : p.natDegree ≤ d) :
    (Finset.univ.filter fun r : F => p.eval r = 0).card ≤ d := by
  have h := agree_card_le p 0 hp d hd (by simp)
  simpa using h

/-- The `γ` check of `u` and `v`: a nonzero difference vector `d` passes `∑_k γ^k d_k = 0` for at
most `K - 1` challenges. -/
theorem power_combo_zero_card_le {K : ℕ} (d : Fin K → F) (hd : d ≠ 0) :
    (Finset.univ.filter fun γ : F => ∑ k : Fin K, γ ^ (k : ℕ) * d k = 0).card ≤ K - 1 := by
  have h := eval_zero_card_le (powPoly d) (powPoly_ne_zero d hd) (K - 1) (powPoly_natDegree_le d)
  simp only [powPoly_eval] at h
  exact h

/-- Folded GEMM: a nonzero difference matrix `D` passes the two-challenge fold
`∑_{i,j} α^i β^j D_{ij} = 0` for at most `((n - 1) + (T - 1)) · |F|` of the `|F|^2` pairs `(α, β)`. -/
theorem fold_power_zero_card_le {n T : ℕ} (D : Fin n → Fin T → F) (hD : D ≠ 0) :
    (Finset.univ.filter fun ab : F × F =>
        ∑ i : Fin n, ∑ j : Fin T, ab.1 ^ (i : ℕ) * ab.2 ^ (j : ℕ) * D i j = 0).card
      ≤ ((n - 1) + (T - 1)) * Fintype.card F := by
  classical
  obtain ⟨i0, j0, hij⟩ : ∃ i j, D i j ≠ 0 := by
    by_contra h
    refine hD (funext fun i => funext fun j => ?_)
    by_contra hne
    exact h ⟨i, j, hne⟩
  -- regroup the double sum by columns: `∑_j β^j c_j(α)` with `c_j(α) = ∑_i α^i D_{ij}`
  have hsum : ∀ α β : F, ∑ i : Fin n, ∑ j : Fin T, α ^ (i : ℕ) * β ^ (j : ℕ) * D i j
      = ∑ j : Fin T, β ^ (j : ℕ) * ∑ i : Fin n, α ^ (i : ℕ) * D i j := by
    intro α β
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  -- the `α` for which column `j0` folds to zero
  have hBadA : (Finset.univ.filter fun α : F => ∑ i : Fin n, α ^ (i : ℕ) * D i j0 = 0).card
      ≤ n - 1 :=
    power_combo_zero_card_le (fun i => D i j0) (fun h0 => hij (congrFun h0 i0))
  -- for every other `α` the folded column vector is nonzero
  have hrow : ∀ α : F, α ∉ (Finset.univ.filter fun α : F => ∑ i : Fin n, α ^ (i : ℕ) * D i j0 = 0) →
      (Finset.univ.filter fun β : F =>
        ∑ j : Fin T, β ^ (j : ℕ) * ∑ i : Fin n, α ^ (i : ℕ) * D i j = 0).card ≤ T - 1 := by
    intro α hα
    refine power_combo_zero_card_le (fun j => ∑ i : Fin n, α ^ (i : ℕ) * D i j) (fun h0 => hα ?_)
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, congrFun h0 j0⟩
  have hsub : (Finset.univ.filter fun ab : F × F =>
        ∑ i : Fin n, ∑ j : Fin T, ab.1 ^ (i : ℕ) * ab.2 ^ (j : ℕ) * D i j = 0)
      ⊆ ((Finset.univ.filter fun α : F => ∑ i : Fin n, α ^ (i : ℕ) * D i j0 = 0) ×ˢ
            (Finset.univ : Finset F)) ∪
        ((Finset.univ : Finset F) \
            (Finset.univ.filter fun α : F => ∑ i : Fin n, α ^ (i : ℕ) * D i j0 = 0)).biUnion
          (fun α => (Finset.univ.filter fun β : F =>
            ∑ j : Fin T, β ^ (j : ℕ) * ∑ i : Fin n, α ^ (i : ℕ) * D i j = 0).image
              fun β => (α, β)) := by
    intro ab hab
    have h0 := (Finset.mem_filter.mp hab).2
    rw [hsum] at h0
    by_cases hα : ab.1 ∈ (Finset.univ.filter fun α : F => ∑ i : Fin n, α ^ (i : ℕ) * D i j0 = 0)
    · exact Finset.mem_union_left _ (Finset.mem_product.mpr ⟨hα, Finset.mem_univ _⟩)
    · refine Finset.mem_union_right _ (Finset.mem_biUnion.mpr
        ⟨ab.1, Finset.mem_sdiff.mpr ⟨Finset.mem_univ _, hα⟩, ?_⟩)
      exact Finset.mem_image.mpr ⟨ab.2, Finset.mem_filter.mpr ⟨Finset.mem_univ _, h0⟩, rfl⟩
  refine (Finset.card_le_card hsub).trans ((Finset.card_union_le _ _).trans ?_)
  rw [Nat.add_mul]
  refine Nat.add_le_add ?_ ?_
  · rw [Finset.card_product, Finset.card_univ]
    exact Nat.mul_le_mul_right _ hBadA
  · refine Finset.card_biUnion_le.trans ?_
    calc ∑ α ∈ (Finset.univ : Finset F) \
            (Finset.univ.filter fun α : F => ∑ i : Fin n, α ^ (i : ℕ) * D i j0 = 0),
          ((Finset.univ.filter fun β : F =>
            ∑ j : Fin T, β ^ (j : ℕ) * ∑ i : Fin n, α ^ (i : ℕ) * D i j = 0).image
              fun β => (α, β)).card
        ≤ ∑ _α ∈ (Finset.univ : Finset F) \
            (Finset.univ.filter fun α : F => ∑ i : Fin n, α ^ (i : ℕ) * D i j0 = 0), (T - 1) :=
          Finset.sum_le_sum fun α hα =>
            Finset.card_image_le.trans (hrow α (Finset.mem_sdiff.mp hα).2)
      _ = ((Finset.univ : Finset F) \
            (Finset.univ.filter fun α : F => ∑ i : Fin n, α ^ (i : ℕ) * D i j0 = 0)).card * (T - 1) := by
          rw [Finset.sum_const, smul_eq_mul]
      _ ≤ Fintype.card F * (T - 1) :=
          Nat.mul_le_mul_right _ (by
            rw [← Finset.card_univ]
            exact Finset.card_le_card Finset.sdiff_subset)
      _ = (T - 1) * Fintype.card F := Nat.mul_comm _ _

/-- The power-vector gates pin `pa` to the powers of `α`. -/
theorem geometric_iff {n : ℕ} (α : F) (pa : Fin (n + 1) → F) :
    (pa 0 = 1 ∧ ∀ i : Fin n, pa i.succ = α * pa i.castSucc) ↔ ∀ i : Fin (n + 1), pa i = α ^ (i : ℕ) := by
  constructor
  · rintro ⟨h0, hstep⟩ i
    induction i using Fin.induction with
    | zero => simpa using h0
    | succ i ih =>
      rw [hstep i, ih]
      simp [pow_succ, mul_comm]
  · intro h
    refine ⟨by simpa using h 0, fun i => ?_⟩
    rw [h i.succ, h i.castSucc]
    simp [pow_succ, mul_comm]

/-- With `u = Wᵀ pa` and `v = Xᵀ pb` substituted, the `main` equation of the fold is the vanishing
of the folded difference `Y - W Xᵀ`. -/
theorem main_identity {n T K : ℕ} (W : Fin n → Fin K → F) (X : Fin T → Fin K → F)
    (Y : Fin n → Fin T → F) (α β : F) :
    (∑ i : Fin n, ∑ j : Fin T, α ^ (i : ℕ) * β ^ (j : ℕ) * Y i j
        = ∑ k : Fin K, (∑ i : Fin n, α ^ (i : ℕ) * W i k) * (∑ j : Fin T, β ^ (j : ℕ) * X j k))
      ↔ ∑ i : Fin n, ∑ j : Fin T, α ^ (i : ℕ) * β ^ (j : ℕ) * (Y i j - ∑ k : Fin K, W i k * X j k) = 0 := by
  have key : ∑ k : Fin K, (∑ i : Fin n, α ^ (i : ℕ) * W i k) * (∑ j : Fin T, β ^ (j : ℕ) * X j k)
      = ∑ i : Fin n, ∑ j : Fin T, α ^ (i : ℕ) * β ^ (j : ℕ) * ∑ k : Fin K, W i k * X j k := by
    have h1 : ∀ k : Fin K, (∑ i : Fin n, α ^ (i : ℕ) * W i k) * (∑ j : Fin T, β ^ (j : ℕ) * X j k)
        = ∑ i : Fin n, ∑ j : Fin T, α ^ (i : ℕ) * β ^ (j : ℕ) * (W i k * X j k) := by
      intro k
      rw [Finset.sum_mul_sum]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      ring
    calc ∑ k : Fin K, (∑ i : Fin n, α ^ (i : ℕ) * W i k) * (∑ j : Fin T, β ^ (j : ℕ) * X j k)
        = ∑ k : Fin K, ∑ i : Fin n, ∑ j : Fin T, α ^ (i : ℕ) * β ^ (j : ℕ) * (W i k * X j k) :=
          Finset.sum_congr rfl fun k _ => h1 k
      _ = ∑ i : Fin n, ∑ k : Fin K, ∑ j : Fin T, α ^ (i : ℕ) * β ^ (j : ℕ) * (W i k * X j k) :=
          Finset.sum_comm
      _ = ∑ i : Fin n, ∑ j : Fin T, α ^ (i : ℕ) * β ^ (j : ℕ) * ∑ k : Fin K, W i k * X j k :=
          Finset.sum_congr rfl fun i _ => by
            rw [Finset.sum_comm]
            exact Finset.sum_congr rfl fun j _ => (Finset.mul_sum _ _ _).symm
  have hsplit : ∑ i : Fin n, ∑ j : Fin T,
        α ^ (i : ℕ) * β ^ (j : ℕ) * (Y i j - ∑ k : Fin K, W i k * X j k)
      = ∑ i : Fin n, ∑ j : Fin T, α ^ (i : ℕ) * β ^ (j : ℕ) * Y i j
        - ∑ i : Fin n, ∑ j : Fin T, α ^ (i : ℕ) * β ^ (j : ℕ) * ∑ k : Fin K, W i k * X j k := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [key, hsplit, sub_eq_zero]

/-- Modular lift of one GEMM cell: inside the committed ranges the field equation is an equation of
integers. -/
theorem gemm_int_of_field {p : ℕ} [Fact p.Prime] {K : ℕ} (x w : Fin K → ℤ) (y : ℤ) {BX BW BY : ℤ}
    (hBW : 0 ≤ BW) (hx : ∀ k, |x k| ≤ BX) (hw : ∀ k, |w k| ≤ BW) (hy : |y| ≤ BY)
    (hp : 2 * ((K : ℤ) * (BW * BX) + BY) < p)
    (h : ((y : ℤ) : ZMod p) = ((∑ k, w k * x k : ℤ) : ZMod p)) :
    y = ∑ k, w k * x k := by
  have hs := inner_prod_abs_le w x hBW hw hx
  have hBY : 0 ≤ BY := le_trans (abs_nonneg y) hy
  have hKB : 0 ≤ (K : ℤ) * (BW * BX) := le_trans (abs_nonneg _) hs
  refine intCast_inj_small p ?_ h
  have h1 : |y - ∑ k, w k * x k| ≤ |y| + |∑ k, w k * x k| := abs_sub _ _
  linarith

/-- Without a range check on the input row there is no soundness: a nonzero weight row reaches
every field target. -/
theorem wraparound_witness_exists {p : ℕ} [Fact p.Prime] {K : ℕ} (w : Fin K → ZMod p)
    (hw : w ≠ 0) (target : ZMod p) : ∃ x : Fin K → ZMod p, ∑ k, w k * x k = target := by
  obtain ⟨k0, hk0⟩ : ∃ k, w k ≠ 0 := by
    by_contra h
    refine hw (funext fun k => ?_)
    by_contra hne
    exact h ⟨k, hne⟩
  refine ⟨fun k => if k = k0 then (w k0)⁻¹ * target else 0, ?_⟩
  rw [Finset.sum_eq_single k0]
  · show w k0 * (if k0 = k0 then (w k0)⁻¹ * target else 0) = target
    rw [if_pos rfl, mul_inv_cancel_left₀ hk0]
  · intro k _ hk
    show w k * (if k = k0 then (w k0)⁻¹ * target else 0) = 0
    rw [if_neg hk, mul_zero]
  · intro h
    exact absurd (Finset.mem_univ k0) h

end FoldGemm

end FlashProveNext

#print axioms FlashProveNext.FoldGemm.powPoly_eval
#print axioms FlashProveNext.FoldGemm.powPoly_coeff
#print axioms FlashProveNext.FoldGemm.powPoly_natDegree_le
#print axioms FlashProveNext.FoldGemm.powPoly_ne_zero
#print axioms FlashProveNext.FoldGemm.eval_zero_card_le
#print axioms FlashProveNext.FoldGemm.power_combo_zero_card_le
#print axioms FlashProveNext.FoldGemm.fold_power_zero_card_le
#print axioms FlashProveNext.FoldGemm.geometric_iff
#print axioms FlashProveNext.FoldGemm.main_identity
#print axioms FlashProveNext.FoldGemm.gemm_int_of_field
#print axioms FlashProveNext.FoldGemm.wraparound_witness_exists
