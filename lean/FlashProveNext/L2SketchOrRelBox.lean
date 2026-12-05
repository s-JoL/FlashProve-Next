/-
v2.1 GEMM tolerance: the per-cell relative box that the circuit enforces, and what an `ℓ2` sketch
with rows in `{0, ±1}` does and does not guarantee.

Per-cell box (`RelBox`, load-bearing). A cell is `Y = ⟨x, w⟩ + E` with slope `S = 2^s`; the circuit
commits non-negative limbs `s⁺, s⁻` and a sign bit.

1. `relbox_of_limbs`          : the limb encoding implies `S · |E| ≤ |Y| + S · (c + 2)`; a wrong sign bit
                                only tightens the box;
2. `limbs_of_relbox`          : conversely every cell inside the box has a limb witness;
3. `relbox_gemm_cell_sound`   : items 1 and `FoldGemm.gemm_int_of_field` composed: a satisfied limb
                                encoding and the field equation of the cell put the integer cell
                                inside the box of the exact integer inner product;
4. `requant_error_le`         : the static box constant bounds the requantization error:
                                `|∑ w x - ∑ W X| ≤ ½ ∑ |W| + X_M ∑ |w - W|`;
5. `rne8_rel_error`           : rounding to 8 significant bits has relative error `≤ 2^-8`.

`ℓ2` sketch (`L2Sketch`, not load-bearing: the design does not use the sketch). One row of the
sketch is `π ∈ {0, 0, +1, -1}^n` uniform (`sym`), i.e. each entry is `0` with probability `1/2` and
`±1` with probability `1/4` each; `proj π w = ⟨π, w⟩`.

6. `fourth_moment_eq`,
   `fourth_moment_le`         : `E ⟨π, w⟩^4 = ¾ ‖w‖₂⁴ - ¼ ‖w‖₄⁴ ≤ ¾ ‖w‖₂⁴`, stated as counts over the `4^n`
                                sign patterns (`second_moment_eq`: `E ⟨π, w⟩^2 = ½ ‖w‖₂²`);
7. `l2_ball_admits_any_direction` : `‖E‖ + ‖δ‖ ≤ B` implies `‖E + δ‖ ≤ B`, for every direction of `δ`;
8. `l2_vs_box_gap`            : an `ℓ2` ball of radius `√n · r` contains a vector with one cell equal
                                to `√n · r`.

Two-coordinate counterexample (`L2Sketch`). For a 1-hot `w` the statistic `‖Θ w‖² / ‖w‖²` of a
`τ`-row sketch is `Bin(τ, 1/2)`, and `c_lo = 73` is the largest integer with
`Pr[Bin(256, 1/2) < c_lo] ≤ 2^-40` (`oneHot_lower_tail_le`, `oneHot_lower_tail_gt_74`). That constant
is not a lower-tail bound for general `w`:

9.  `twoHot_single_dist`,
    `oneHot_single_dist`      : for `w = (1, 1, 0, …, 0)` in any dimension `n ≥ 2`, the single-row
                                ratio `⟨π, w⟩² / ‖w‖²` takes the values `0`, `1/2`, `2` with
                                probabilities `3/8`, `1/2`, `1/8`; for a 1-hot vector it is `0` or `1`
                                with probability `1/2` each;
10. `oneHot_lower_tail_le`    : `Pr[‖Θ w‖² < 73 ‖w‖²] ≤ 2^-40` for 1-hot `w` (`τ = 256`);
11. `twoHot_lower_tail_gt`    : `Pr[‖Θ w‖² < 73 ‖w‖²] > 2^-34` for `w = (1, 1, 0, …, 0)` (`τ = 256`);
12. `oneHot_bound_not_universal` : hence, in every dimension `n ≥ 2`, "every nonzero integer vector
                                has lower-tail probability `≤ 2^-40` at `(τ, c_lo) = (256, 73)`" is false;
13. `oneHot_lower_tail_le_1024`,
    `twoHot_lower_tail_gt_1024`,
    `oneHot_bound_not_universal_1024` : the same at `(τ, c_lo) = (1024, 306)`: `≤ 2^-128` for 1-hot
                                (and `> 2^-128` at `307`, `oneHot_lower_tail_gt_307_1024`),
                                `> 2^-106` for two equal coordinates.

Items 10–13 count sketch matrices exactly. `kronecker_count` reads the number of row sequences with
`∑_t X(x_t) < s` off the base-`b` digits of the generating value `(∑_a b^{X a})^τ`
(`gf_pow`), for any base `b > |A|^τ + 1`; `card_pushforward` removes the coordinates of `Θ` that
`w` does not touch. The remaining closed inequalities between natural-number literals are checked
by the kernel (`decide +kernel`, no `native_decide`).

Premises that stay outside this module (`THEOREM.md` §2.6): the calibration facts (honest kernels
stay inside the box; the glue between GEMMs is exactly rounded) enter completeness only, and no
hardware-independent bound on accumulated rounding error is claimed.
-/
import Mathlib
import FlashProveNext.FoldGemmSoundness

namespace FlashProveNext

open Finset

set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

namespace RelBox

/-- Box encoding, soundness: the limbs `sp, sm ≥ 0` with `2A = sp + sm - 2S(c + 2)`,
`2S·E = sm - sp` and `Y = (1 - 2·sgn)·A` force `S·|E| ≤ |Y| + S·(c + 2)`. -/
theorem relbox_of_limbs {sp sm A c E Y sgn S : ℤ} (hS : 0 < S) (hsgn : sgn = 0 ∨ sgn = 1)
    (hsp : 0 ≤ sp) (hsm : 0 ≤ sm)
    (hA : 2 * A = sp + sm - 2 * S * (c + 2)) (hE : 2 * S * E = sm - sp) (hY : Y = (1 - 2 * sgn) * A) :
    S * |E| ≤ |Y| + S * (c + 2) := by
  have hYA : |Y| = |A| := by
    rcases hsgn with h | h <;> subst h <;> simp [hY]
  have h1 : S * E ≤ A + S * (c + 2) := by linarith
  have h2 : -(S * E) ≤ A + S * (c + 2) := by linarith
  have h3 : S * |E| = |S * E| := by rw [abs_mul, abs_of_pos hS]
  have h4 : A ≤ |A| := le_abs_self A
  rw [h3, hYA]
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- Box encoding, completeness: a cell inside the box has a limb witness with the honest sign bit. -/
theorem limbs_of_relbox {c E Y S : ℤ} (hS : 0 < S) (hbox : S * |E| ≤ |Y| + S * (c + 2)) :
    ∃ sp sm sgn : ℤ, (sgn = 0 ∨ sgn = 1) ∧ 0 ≤ sp ∧ 0 ≤ sm ∧
      sp + sm = 2 * |Y| + 2 * S * (c + 2) ∧ 2 * S * E = sm - sp ∧ Y = (1 - 2 * sgn) * |Y| := by
  have h3 : |S * E| = S * |E| := by rw [abs_mul, abs_of_pos hS]
  have h12 := abs_le.mp ((le_of_eq h3).trans hbox)
  rcases lt_or_ge Y 0 with hY | hY
  · refine ⟨|Y| + S * (c + 2) - S * E, |Y| + S * (c + 2) + S * E, 1, Or.inr rfl,
      by linarith [h12.2], by linarith [h12.1], by ring, by ring, ?_⟩
    rw [abs_of_neg hY]
    ring
  · refine ⟨|Y| + S * (c + 2) - S * E, |Y| + S * (c + 2) + S * E, 0, Or.inl rfl,
      by linarith [h12.2], by linarith [h12.1], by ring, by ring, ?_⟩
    rw [abs_of_nonneg hY]
    ring

/-- One GEMM cell end to end: the limb encoding of `(Y, E)` together with the range-checked field
equation `Y - E ≡ ∑_k w_k x_k (mod p)` puts `Y` inside the box of the exact integer inner product. -/
theorem relbox_gemm_cell_sound {p : ℕ} [Fact p.Prime] {K : ℕ} (x w : Fin K → ℤ)
    {sp sm A c E Y sgn S BX BW BY : ℤ} (hS : 0 < S) (hsgn : sgn = 0 ∨ sgn = 1)
    (hsp : 0 ≤ sp) (hsm : 0 ≤ sm)
    (hA : 2 * A = sp + sm - 2 * S * (c + 2)) (hE : 2 * S * E = sm - sp) (hY : Y = (1 - 2 * sgn) * A)
    (hBW : 0 ≤ BW) (hx : ∀ k, |x k| ≤ BX) (hw : ∀ k, |w k| ≤ BW) (hYE : |Y - E| ≤ BY)
    (hp : 2 * ((K : ℤ) * (BW * BX) + BY) < p)
    (hfield : ((Y - E : ℤ) : ZMod p) = ((∑ k, w k * x k : ℤ) : ZMod p)) :
    S * |Y - ∑ k, w k * x k| ≤ |Y| + S * (c + 2) := by
  have hint := FoldGemm.gemm_int_of_field x w (Y - E) hBW hx hw hYE hp hfield
  have hbox := relbox_of_limbs hS hsgn hsp hsm hA hE hY
  have hEq : Y - ∑ k, w k * x k = E := by linarith
  rw [hEq]
  exact hbox

/-- The static box constant bounds the requantization error of a row: with integer grids `W`, `X`
for real `wr`, `xr`, `|xr - X| ≤ 1/2` and `|xr| ≤ XM`. -/
theorem requant_error_le {K : ℕ} (wr xr : Fin K → ℝ) (W X : Fin K → ℤ) {XM : ℝ}
    (hX : ∀ k, |xr k - X k| ≤ 1 / 2) (hXM : ∀ k, |xr k| ≤ XM) :
    |∑ k, wr k * xr k - ∑ k, (W k : ℝ) * (X k : ℝ)|
      ≤ (∑ k, |(W k : ℝ)|) / 2 + XM * ∑ k, |wr k - W k| := by
  rw [← Finset.sum_sub_distrib]
  calc |∑ k, (wr k * xr k - (W k : ℝ) * (X k : ℝ))|
      ≤ ∑ k, |wr k * xr k - (W k : ℝ) * (X k : ℝ)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k, (|(W k : ℝ)| / 2 + XM * |wr k - W k|) := by
        refine Finset.sum_le_sum fun k _ => ?_
        have e : wr k * xr k - (W k : ℝ) * (X k : ℝ)
            = (wr k - W k) * xr k + (W k : ℝ) * (xr k - X k) := by ring
        rw [e]
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul]
        have h1 : |wr k - W k| * |xr k| ≤ |wr k - W k| * XM :=
          mul_le_mul_of_nonneg_left (hXM k) (abs_nonneg _)
        have h2 : |(W k : ℝ)| * |xr k - X k| ≤ |(W k : ℝ)| * (1 / 2) :=
          mul_le_mul_of_nonneg_left (hX k) (abs_nonneg _)
        linarith
    _ = (∑ k, |(W k : ℝ)|) / 2 + XM * ∑ k, |wr k - W k| := by
        rw [Finset.sum_add_distrib, Finset.sum_div, Finset.mul_sum]

/-- Rounding to 8 significant bits: for a significand `|m| ≥ 128` and `|y - m 2^e| ≤ 2^(e-1)`, the
relative error is at most `2^-8`. -/
theorem rne8_rel_error (y m : ℝ) (e : ℤ) (hm : 128 ≤ |m|)
    (hnear : |y - m * 2 ^ e| ≤ 2 ^ e / 2) : |y - m * 2 ^ e| ≤ |m * 2 ^ e| / 256 := by
  have hpos : (0 : ℝ) < 2 ^ e := by positivity
  have h1 : |m * (2 : ℝ) ^ e| = |m| * 2 ^ e := by rw [abs_mul, abs_of_pos hpos]
  rw [h1]
  have h2 : (2 : ℝ) ^ e / 2 ≤ |m| * 2 ^ e / 256 := by
    have : (128 : ℝ) * 2 ^ e ≤ |m| * 2 ^ e := mul_le_mul_of_nonneg_right hm hpos.le
    linarith
  linarith

end RelBox

namespace L2Sketch

/-- The sketch alphabet as a uniform distribution on four symbols: `0, 0, +1, -1`. -/
def sym (a : Fin 4) : ℤ := if a.val = 2 then 1 else if a.val = 3 then -1 else 0

/-! ### Sums and counts over tuples -/

/-- Split off the first coordinate of a sum over `Fin (n + 1) → α`. -/
theorem sum_pi_fin_succ {α M : Type*} [Fintype α] [AddCommMonoid M] {n : ℕ}
    (f : (Fin (n + 1) → α) → M) :
    ∑ π : Fin (n + 1) → α, f π = ∑ a : α, ∑ π' : Fin n → α, f (Fin.cons a π') :=
  (Fintype.sum_equiv
    ({ toFun := fun p => Fin.cons p.1 p.2
       invFun := fun g => (g 0, Fin.tail g)
       left_inv := fun p => by simp
       right_inv := fun g => by simp } : α × (Fin n → α) ≃ (Fin (n + 1) → α))
    (fun p => f (Fin.cons p.1 p.2)) f (fun _ => rfl)).symm.trans
    (Fintype.sum_prod_type' fun a π' => f (Fin.cons a π'))

/-- Split off the first coordinate of a count over `Fin (n + 1) → α`. -/
theorem card_filter_cons {α : Type*} [Fintype α] {n : ℕ} (P : (Fin (n + 1) → α) → Prop)
    [DecidablePred P] :
    (Finset.univ.filter P).card
      = ∑ a : α, (Finset.univ.filter fun π' : Fin n → α => P (Fin.cons a π')).card := by
  simp only [Finset.card_filter]
  exact sum_pi_fin_succ _

theorem card_pi_fin4 (n : ℕ) : Fintype.card (Fin n → Fin 4) = 4 ^ n := by simp

/-- Counting through a map with uniform fibres. -/
theorem card_filter_comp {A A₀ : Type*} [Fintype A] [Fintype A₀] [DecidableEq A₀] (φ : A → A₀)
    (c0 : ℕ) (hφ : ∀ a₀, (Finset.univ.filter fun a => φ a = a₀).card = c0)
    (Q : A₀ → Prop) [DecidablePred Q] :
    (Finset.univ.filter fun a => Q (φ a)).card = c0 * (Finset.univ.filter Q).card := by
  classical
  have hmaps : ∀ a ∈ (Finset.univ.filter fun a => Q (φ a)), φ a ∈ Finset.univ.filter Q := by
    intro a ha
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp ha).2⟩
  rw [Finset.card_eq_sum_card_fiberwise hmaps]
  have hfib : ∀ a₀ ∈ Finset.univ.filter Q,
      ((Finset.univ.filter fun a => Q (φ a)).filter fun a => φ a = a₀).card = c0 := by
    intro a₀ ha₀
    have hQ : Q a₀ := (Finset.mem_filter.mp ha₀).2
    rw [← hφ a₀]
    refine congrArg Finset.card ?_
    ext a
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · exact fun h => h.2
    · intro h
      refine ⟨?_, h⟩
      rw [h]
      exact hQ
  rw [Finset.sum_congr rfl hfib, Finset.sum_const, smul_eq_mul, Nat.mul_comm]

/-- Fibres of a coordinatewise map on `τ`-tuples. -/
theorem pi_fiber_card {A A₀ : Type*} [Fintype A] [DecidableEq A₀] (φ : A → A₀) (c0 : ℕ)
    (hφ : ∀ a₀, (Finset.univ.filter fun a => φ a = a₀).card = c0) (τ : ℕ) (x₀ : Fin τ → A₀) :
    (Finset.univ.filter fun x : Fin τ → A => (fun t => φ (x t)) = x₀).card = c0 ^ τ := by
  have h : (Finset.univ.filter fun x : Fin τ → A => (fun t => φ (x t)) = x₀)
      = Fintype.piFinset fun t => Finset.univ.filter fun a => φ a = x₀ t := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fintype.mem_piFinset]
    exact funext_iff
  rw [h, Fintype.card_piFinset]
  simp only [hφ, Finset.prod_const, Finset.card_univ, Fintype.card_fin]

/-- Coordinates that the statistic does not read only multiply the count: if `φ` has fibres of
size `c0`, the `τ`-tuples over `A` whose image satisfies `P` number `c0^τ` times the `τ`-tuples
over `A₀` satisfying `P`. -/
theorem card_pushforward {A A₀ : Type*} [Fintype A] [Fintype A₀] [DecidableEq A₀] (φ : A → A₀)
    (c0 : ℕ) (hφ : ∀ a₀, (Finset.univ.filter fun a => φ a = a₀).card = c0) (τ : ℕ)
    (P : (Fin τ → A₀) → Prop) [DecidablePred P] :
    (Finset.univ.filter fun x : Fin τ → A => P fun t => φ (x t)).card
      = c0 ^ τ * (Finset.univ.filter P).card :=
  card_filter_comp (fun (x : Fin τ → A) t => φ (x t)) (c0 ^ τ) (pi_fiber_card φ c0 hφ τ) P

/-- Generating value of `τ` i.i.d. rows: `(∑_a b^{X a})^τ = ∑_{x ∈ A^τ} b^{∑_t X (x_t)}`. -/
theorem gf_pow {A : Type*} [Fintype A] (X : A → ℕ) (τ b : ℕ) :
    (∑ a, b ^ X a) ^ τ = ∑ x : Fin τ → A, b ^ ∑ t, X (x t) := by
  rw [Fintype.sum_pow]
  exact Finset.sum_congr rfl fun x _ => Finset.prod_pow_eq_pow_sum _ _ _

/-- Exact count by digit extraction. For a base `b > |A|^τ + 1`, the number of row sequences
`x ∈ A^τ` with `∑_t X (x_t) < s` is the digit sum of the `s` lowest base-`b` digits of
`(∑_a b^{X a})^τ`, and the digit sum is the residue modulo `b - 1`. -/
theorem kronecker_count {A : Type*} [Fintype A] (X : A → ℕ) (τ s b : ℕ)
    (hb : Fintype.card A ^ τ + 1 < b) :
    (Finset.univ.filter fun x : Fin τ → A => ∑ t, X (x t) < s).card
      = (∑ a, b ^ X a) ^ τ % b ^ s % (b - 1) := by
  classical
  have hb1 : 1 ≤ b := le_trans (Nat.le_add_left 1 _) hb.le
  have hbpos : 0 < b := hb1
  have hcard : (Finset.univ.filter fun x : Fin τ → A => ∑ t, X (x t) < s).card
      ≤ Fintype.card A ^ τ := by
    refine (Finset.card_le_univ _).trans ?_
    rw [Fintype.card_fun, Fintype.card_fin]
  -- the terms with `∑ X < s` sum to less than `b^s`
  have hlow : ∑ x ∈ Finset.univ.filter (fun x : Fin τ → A => ∑ t, X (x t) < s), b ^ ∑ t, X (x t)
      < b ^ s := by
    have h1 : (∑ x ∈ Finset.univ.filter (fun x : Fin τ → A => ∑ t, X (x t) < s),
          b ^ ∑ t, X (x t)) * b
        ≤ (Finset.univ.filter fun x : Fin τ → A => ∑ t, X (x t) < s).card * b ^ s := by
      rw [Finset.sum_mul, ← smul_eq_mul, ← Finset.sum_const]
      refine Finset.sum_le_sum fun x hx => ?_
      rw [← pow_succ]
      exact Nat.pow_le_pow_right hbpos (Nat.succ_le_of_lt (Finset.mem_filter.mp hx).2)
    have h2 : (Finset.univ.filter fun x : Fin τ → A => ∑ t, X (x t) < s).card * b ^ s
        < b ^ s * b := by
      rw [Nat.mul_comm (b ^ s) b]
      exact mul_lt_mul_of_pos_right
        (lt_of_le_of_lt hcard (lt_of_le_of_lt (Nat.le_succ _) hb)) (pow_pos hbpos s)
    exact lt_of_mul_lt_mul_right (lt_of_le_of_lt h1 h2) (Nat.zero_le b)
  -- the other terms are multiples of `b^s`
  have hhigh : b ^ s ∣ ∑ x ∈ Finset.univ.filter (fun x : Fin τ → A => ¬ ∑ t, X (x t) < s),
      b ^ ∑ t, X (x t) :=
    Finset.dvd_sum fun x hx => pow_dvd_pow b (Nat.le_of_not_lt (Finset.mem_filter.mp hx).2)
  obtain ⟨q, hq⟩ := hhigh
  have hsplit : (∑ a, b ^ X a) ^ τ
      = ∑ x ∈ Finset.univ.filter (fun x : Fin τ → A => ∑ t, X (x t) < s), b ^ ∑ t, X (x t)
        + b ^ s * q := by
    rw [gf_pow, ← hq]
    exact (Finset.sum_filter_add_sum_filter_not _ _ _).symm
  rw [hsplit, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlow]
  -- modulo `b - 1` every power of `b` is `1`
  have hone : ∀ k : ℕ, b ^ k % (b - 1) = 1 % (b - 1) := by
    intro k
    have hb' : b ≡ 1 [MOD b - 1] := ((Nat.modEq_iff_dvd' hb1).mpr (dvd_refl _)).symm
    have h := hb'.pow k
    rw [one_pow] at h
    exact h
  rw [Finset.sum_nat_mod, Finset.sum_congr rfl (fun x _ => hone (∑ t, X (x t))),
    ← Finset.sum_nat_mod, Finset.sum_const, smul_eq_mul, mul_one]
  exact (Nat.mod_eq_of_lt (Nat.lt_sub_of_add_lt (lt_of_le_of_lt (Nat.succ_le_succ hcard) hb))).symm

/-! ### Moments of one sketch row -/

theorem sym_sum_sq (x s : ℤ) : ∑ a : Fin 4, (sym a * x + s) ^ 2 = 4 * s ^ 2 + 2 * x ^ 2 := by
  have h0 : sym 0 = 0 := rfl
  have h1 : sym 1 = 0 := rfl
  have h2 : sym 2 = 1 := rfl
  have h3 : sym 3 = -1 := rfl
  rw [Fin.sum_univ_four, h0, h1, h2, h3]
  ring

theorem sym_sum_pow4 (x s : ℤ) :
    ∑ a : Fin 4, (sym a * x + s) ^ 4 = 4 * s ^ 4 + 12 * x ^ 2 * s ^ 2 + 2 * x ^ 4 := by
  have h0 : sym 0 = 0 := rfl
  have h1 : sym 1 = 0 := rfl
  have h2 : sym 2 = 1 := rfl
  have h3 : sym 3 = -1 := rfl
  rw [Fin.sum_univ_four, h0, h1, h2, h3]
  ring

/-- Second and fourth moment of `⟨π, w⟩` as exact counts over the `4^n` sign patterns. -/
theorem sketch_moments {n : ℕ} (w : Fin n → ℤ) :
    2 * ∑ π : Fin n → Fin 4, (∑ i, sym (π i) * w i) ^ 2 = 4 ^ n * ∑ i, w i ^ 2 ∧
    4 * ∑ π : Fin n → Fin 4, (∑ i, sym (π i) * w i) ^ 4 + 4 ^ n * ∑ i, w i ^ 4
      = 3 * 4 ^ n * (∑ i, w i ^ 2) ^ 2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    obtain ⟨ih2, ih4⟩ := ih (fun i => w i.succ)
    have hS : ∀ (a : Fin 4) (π' : Fin n → Fin 4),
        ∑ i : Fin (n + 1), sym ((Fin.cons a π' : Fin (n + 1) → Fin 4) i) * w i
          = sym a * w 0 + ∑ i : Fin n, sym (π' i) * w i.succ := by
      intro a π'
      rw [Fin.sum_univ_succ]
      simp only [Fin.cons_zero, Fin.cons_succ]
    have hconst : ∀ c : ℤ, ∑ _π' : Fin n → Fin 4, c = 4 ^ n * c := by
      intro c
      rw [Finset.sum_const, Finset.card_univ, card_pi_fin4, nsmul_eq_mul]
      push_cast
      ring
    have h2 : ∑ π : Fin (n + 1) → Fin 4, (∑ i, sym (π i) * w i) ^ 2
        = 4 * ∑ π' : Fin n → Fin 4, (∑ i, sym (π' i) * w i.succ) ^ 2 + 4 ^ n * (2 * w 0 ^ 2) := by
      rw [sum_pi_fin_succ, Finset.sum_comm]
      have hterm : ∀ π' : Fin n → Fin 4,
          ∑ a : Fin 4, (∑ i : Fin (n + 1), sym ((Fin.cons a π' : Fin (n + 1) → Fin 4) i) * w i) ^ 2
            = 4 * (∑ i : Fin n, sym (π' i) * w i.succ) ^ 2 + 2 * w 0 ^ 2 := by
        intro π'
        simp only [hS, sym_sum_sq]
      rw [Finset.sum_congr rfl fun π' _ => hterm π', Finset.sum_add_distrib, hconst,
        ← Finset.mul_sum]
    have h4 : ∑ π : Fin (n + 1) → Fin 4, (∑ i, sym (π i) * w i) ^ 4
        = 4 * ∑ π' : Fin n → Fin 4, (∑ i, sym (π' i) * w i.succ) ^ 4
          + 12 * w 0 ^ 2 * ∑ π' : Fin n → Fin 4, (∑ i, sym (π' i) * w i.succ) ^ 2
          + 4 ^ n * (2 * w 0 ^ 4) := by
      rw [sum_pi_fin_succ, Finset.sum_comm]
      have hterm : ∀ π' : Fin n → Fin 4,
          ∑ a : Fin 4, (∑ i : Fin (n + 1), sym ((Fin.cons a π' : Fin (n + 1) → Fin 4) i) * w i) ^ 4
            = 4 * (∑ i : Fin n, sym (π' i) * w i.succ) ^ 4
              + 12 * w 0 ^ 2 * (∑ i : Fin n, sym (π' i) * w i.succ) ^ 2 + 2 * w 0 ^ 4 := by
        intro π'
        simp only [hS, sym_sum_pow4]
      rw [Finset.sum_congr rfl fun π' _ => hterm π', Finset.sum_add_distrib,
        Finset.sum_add_distrib, hconst, ← Finset.mul_sum, ← Finset.mul_sum]
    have hw2 : ∑ i : Fin (n + 1), w i ^ 2 = w 0 ^ 2 + ∑ i : Fin n, w i.succ ^ 2 :=
      Fin.sum_univ_succ _
    have hw4 : ∑ i : Fin (n + 1), w i ^ 4 = w 0 ^ 4 + ∑ i : Fin n, w i.succ ^ 4 :=
      Fin.sum_univ_succ _
    refine ⟨?_, ?_⟩
    · rw [h2, hw2]
      linear_combination 4 * ih2
    · rw [h4, hw4, hw2]
      linear_combination 4 * ih4 + 24 * w 0 ^ 2 * ih2

/-- `E ⟨π, w⟩^2 = ½ ‖w‖₂²`, as a count. -/
theorem second_moment_eq {n : ℕ} (w : Fin n → ℤ) :
    2 * ∑ π : Fin n → Fin 4, (∑ i, sym (π i) * w i) ^ 2 = 4 ^ n * ∑ i, w i ^ 2 :=
  (sketch_moments w).1

/-- `E ⟨π, w⟩^4 = ¾ ‖w‖₂⁴ - ¼ ‖w‖₄⁴`, as a count. -/
theorem fourth_moment_eq {n : ℕ} (w : Fin n → ℤ) :
    4 * ∑ π : Fin n → Fin 4, (∑ i, sym (π i) * w i) ^ 4
      = 4 ^ n * (3 * (∑ i, w i ^ 2) ^ 2 - ∑ i, w i ^ 4) := by
  linear_combination (sketch_moments w).2

/-- `E ⟨π, w⟩^4 ≤ ¾ ‖w‖₂⁴`, as a count over the `4^n` sign patterns. -/
theorem fourth_moment_le {n : ℕ} (w : Fin n → ℤ) :
    4 * ∑ π : Fin n → Fin 4, (∑ i, sym (π i) * w i) ^ 4 ≤ 3 * 4 ^ n * (∑ i, w i ^ 2) ^ 2 := by
  have h := (sketch_moments w).2
  have hq : 0 ≤ (4 : ℤ) ^ n * ∑ i, w i ^ 4 :=
    mul_nonneg (by positivity) (Finset.sum_nonneg fun i _ => by positivity)
  linarith

/-! ### What an `ℓ2` ball admits -/

/-- An `ℓ2` budget is direction-blind: any `δ` with `‖E‖ + ‖δ‖ ≤ B` keeps `‖E + δ‖ ≤ B`. -/
theorem l2_ball_admits_any_direction {n : ℕ} (E δ : Fin n → ℝ) {B : ℝ}
    (h : Real.sqrt (∑ i, E i ^ 2) + Real.sqrt (∑ i, δ i ^ 2) ≤ B) :
    Real.sqrt (∑ i, (E i + δ i) ^ 2) ≤ B := by
  have ha : 0 ≤ ∑ i, E i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hb : 0 ≤ ∑ i, δ i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hcs : (∑ i, E i * δ i) ^ 2 ≤ (∑ i, E i ^ 2) * ∑ i, δ i ^ 2 :=
    Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  have hc : ∑ i, E i * δ i ≤ Real.sqrt (∑ i, E i ^ 2) * Real.sqrt (∑ i, δ i ^ 2) := by
    rw [← Real.sqrt_mul ha]
    exact (le_abs_self _).trans (Real.abs_le_sqrt hcs)
  have hexp : ∑ i, (E i + δ i) ^ 2 = ∑ i, E i ^ 2 + 2 * ∑ i, E i * δ i + ∑ i, δ i ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  refine le_trans ?_ h
  rw [Real.sqrt_le_iff]
  refine ⟨add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _), ?_⟩
  rw [hexp, add_sq, Real.sq_sqrt ha, Real.sq_sqrt hb]
  linarith

/-- The `ℓ2` ball of radius `√n · r` contains a vector that puts the whole radius on one cell. -/
theorem l2_vs_box_gap (n : ℕ) (hn : 0 < n) (r : ℝ) (hr : 0 < r) :
    ∃ δ : Fin n → ℝ, Real.sqrt (∑ i, δ i ^ 2) ≤ Real.sqrt n * r ∧ ∃ i, |δ i| = Real.sqrt n * r := by
  have hpos : 0 ≤ Real.sqrt n * r := mul_nonneg (Real.sqrt_nonneg _) hr.le
  refine ⟨fun i => if i = ⟨0, hn⟩ then Real.sqrt n * r else 0, ?_, ⟨0, hn⟩, ?_⟩
  · have hs : ∑ i : Fin n, (if i = (⟨0, hn⟩ : Fin n) then Real.sqrt n * r else 0) ^ 2
        = (Real.sqrt n * r) ^ 2 := by
      rw [Finset.sum_eq_single (⟨0, hn⟩ : Fin n)]
      · rw [if_pos rfl]
      · intro i _ hi
        rw [if_neg hi]
        norm_num
      · intro h
        exact absurd (Finset.mem_univ _) h
    show Real.sqrt (∑ i : Fin n, (if i = (⟨0, hn⟩ : Fin n) then Real.sqrt n * r else 0) ^ 2)
      ≤ Real.sqrt n * r
    rw [hs, Real.sqrt_sq hpos]
  · show |if (⟨0, hn⟩ : Fin n) = ⟨0, hn⟩ then Real.sqrt n * r else 0| = Real.sqrt n * r
    rw [if_pos rfl, abs_of_nonneg hpos]

/-! ### The sketch statistic and its lower tail -/

/-- One sketch row applied to `w`: `⟨π, w⟩`. -/
def proj {n : ℕ} (π : Fin n → Fin 4) (w : Fin n → ℤ) : ℤ := ∑ i, sym (π i) * w i

/-- `‖Θ w‖²` for a sketch matrix with `τ` rows. -/
def sketchSq {τ n : ℕ} (Θ : Fin τ → Fin n → Fin 4) (w : Fin n → ℤ) : ℤ := ∑ t, proj (Θ t) w ^ 2

/-- Number of sketch matrices `Θ` (out of `4^(τ·n)`, all equally likely) with `‖Θ w‖² < c · ‖w‖²`. -/
def lowTailCount (τ : ℕ) {n : ℕ} (w : Fin n → ℤ) (c : ℤ) : ℕ :=
  (Finset.univ.filter fun Θ : Fin τ → Fin n → Fin 4 => sketchSq Θ w < c * ∑ i, w i ^ 2).card

/-- `Pr_Θ[‖Θ w‖² < c · ‖w‖²]` for a uniform `τ × n` sketch matrix. -/
def lowTailProb (τ : ℕ) {n : ℕ} (w : Fin n → ℤ) (c : ℤ) : ℚ :=
  (lowTailCount τ w c : ℚ) / 4 ^ (τ * n)

/-- `(1, 0, …, 0)` in dimension `m + 1`. -/
def oneHot (m : ℕ) : Fin (m + 1) → ℤ := fun i => if (i : ℕ) = 0 then 1 else 0

/-- `(1, 1, 0, …, 0)` in dimension `m + 2`. -/
def twoHot (m : ℕ) : Fin (m + 2) → ℤ := fun i => if (i : ℕ) < 2 then 1 else 0

/-- `⟨π, w⟩²` of a 1-hot `w` as a function of the one entry of `π` it reads. -/
def oneSq (p : Fin 4) : ℕ := (sym p).natAbs ^ 2

/-- `⟨π, w⟩²` of `w = (1, 1, 0, …, 0)` as a function of the two entries of `π` it reads. -/
def twoSq (pq : Fin 4 × Fin 4) : ℕ := (sym pq.1 + sym pq.2).natAbs ^ 2

theorem oneHot_zero (m : ℕ) : oneHot m 0 = 1 := by simp [oneHot]

theorem oneHot_succ (m : ℕ) (i : Fin m) : oneHot m i.succ = 0 := by simp [oneHot]

theorem twoHot_zero (m : ℕ) : twoHot m 0 = 1 := by simp [twoHot]

theorem twoHot_one (m : ℕ) : twoHot m (Fin.succ 0) = 1 := by simp [twoHot]

theorem twoHot_rest (m : ℕ) (i : Fin m) : twoHot m i.succ.succ = 0 := by
  show (if ((i.succ.succ : Fin (m + 2)) : ℕ) < 2 then (1 : ℤ) else 0) = 0
  rw [if_neg]
  simp only [Fin.val_succ]
  omega

theorem oneHot_norm_sq (m : ℕ) : ∑ i, oneHot m i ^ 2 = 1 := by
  rw [Fin.sum_univ_succ, oneHot_zero]
  simp only [oneHot_succ]
  norm_num

theorem twoHot_norm_sq (m : ℕ) : ∑ i, twoHot m i ^ 2 = 2 := by
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, twoHot_zero, twoHot_one]
  simp only [twoHot_rest]
  norm_num

theorem twoHot_ne_zero (m : ℕ) : twoHot m ≠ 0 := by
  intro h
  have h0 := twoHot_zero m
  rw [h] at h0
  simp at h0

theorem proj_oneHot (m : ℕ) (a : Fin (m + 1) → Fin 4) : proj a (oneHot m) = sym (a 0) := by
  unfold proj
  rw [Fin.sum_univ_succ, oneHot_zero, mul_one]
  simp only [oneHot_succ, mul_zero, Finset.sum_const_zero, add_zero]

theorem proj_twoHot (m : ℕ) (a : Fin (m + 2) → Fin 4) :
    proj a (twoHot m) = sym (a 0) + sym (a (Fin.succ 0)) := by
  unfold proj
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, twoHot_zero, twoHot_one, mul_one, mul_one]
  simp only [twoHot_rest, mul_zero, Finset.sum_const_zero, add_zero]

theorem proj_oneHot_sq (m : ℕ) (a : Fin (m + 1) → Fin 4) :
    proj a (oneHot m) ^ 2 = (oneSq (a 0) : ℤ) := by
  rw [proj_oneHot]
  unfold oneSq
  rw [Nat.cast_pow, Int.natAbs_sq]

theorem proj_twoHot_sq (m : ℕ) (a : Fin (m + 2) → Fin 4) :
    proj a (twoHot m) ^ 2 = (twoSq (a 0, a (Fin.succ 0)) : ℤ) := by
  rw [proj_twoHot]
  unfold twoSq
  rw [Nat.cast_pow, Int.natAbs_sq]

/-- The rows `π` with a prescribed first entry: `4^m` of them. -/
theorem oneHot_fiber_card (m : ℕ) (p : Fin 4) :
    (Finset.univ.filter fun a : Fin (m + 1) → Fin 4 => a 0 = p).card = 4 ^ m := by
  rw [card_filter_cons, Finset.sum_eq_single p]
  · simp
  · intro p' _ hp'
    simp [hp']
  · intro h
    exact absurd (Finset.mem_univ p) h

/-- The rows `π` with prescribed first two entries: `4^m` of them. -/
theorem twoHot_fiber_card (m : ℕ) (pq : Fin 4 × Fin 4) :
    (Finset.univ.filter fun a : Fin (m + 2) → Fin 4 => (a 0, a (Fin.succ 0)) = pq).card = 4 ^ m := by
  obtain ⟨p, q⟩ := pq
  rw [card_filter_cons, Finset.sum_eq_single p]
  · rw [card_filter_cons, Finset.sum_eq_single q]
    · simp
    · intro q' _ hq'
      simp [hq']
    · intro h
      exact absurd (Finset.mem_univ q) h
  · intro p' _ hp'
    simp [hp']
  · intro h
    exact absurd (Finset.mem_univ p) h

/-- Generating value of one row for a 1-hot vector: two symbols give `0`, two give `1`. -/
theorem oneSq_gf (b : ℕ) : ∑ p : Fin 4, b ^ oneSq p = 2 + 2 * b := by
  have h : oneSq 0 = 0 ∧ oneSq 1 = 0 ∧ oneSq 2 = 1 ∧ oneSq 3 = 1 := by decide
  obtain ⟨h0, h1, h2, h3⟩ := h
  rw [Fin.sum_univ_four, h0, h1, h2, h3]
  ring

/-- Generating value of one row for two equal coordinates: of the 16 symbol pairs, 6 give `0`,
8 give `1` and 2 give `4`. -/
theorem twoSq_gf (b : ℕ) : ∑ pq : Fin 4 × Fin 4, b ^ twoSq pq = 6 + 8 * b + 2 * b ^ 4 := by
  have h : (twoSq (0, 0) = 0 ∧ twoSq (0, 1) = 0 ∧ twoSq (0, 2) = 1 ∧ twoSq (0, 3) = 1) ∧
      (twoSq (1, 0) = 0 ∧ twoSq (1, 1) = 0 ∧ twoSq (1, 2) = 1 ∧ twoSq (1, 3) = 1) ∧
      (twoSq (2, 0) = 1 ∧ twoSq (2, 1) = 1 ∧ twoSq (2, 2) = 4 ∧ twoSq (2, 3) = 0) ∧
      (twoSq (3, 0) = 1 ∧ twoSq (3, 1) = 1 ∧ twoSq (3, 2) = 0 ∧ twoSq (3, 3) = 4) := by decide
  obtain ⟨⟨a0, a1, a2, a3⟩, ⟨b0, b1, b2, b3⟩, ⟨c0, c1, c2, c3⟩, ⟨d0, d1, d2, d3⟩⟩ := h
  rw [Fintype.sum_prod_type]
  simp only [Fin.sum_univ_four, a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3]
  ring

/-- Single-row law for a 1-hot vector: `⟨π, w⟩² / ‖w‖²` is `0` or `1`, each with probability `1/2`
(counts out of the `4^(m+1)` rows). -/
theorem oneHot_single_dist (m : ℕ) :
    2 * (Finset.univ.filter fun π : Fin (m + 1) → Fin 4 => proj π (oneHot m) ^ 2 = 0).card
      = 4 ^ (m + 1) ∧
    2 * (Finset.univ.filter fun π : Fin (m + 1) → Fin 4 =>
        proj π (oneHot m) ^ 2 = ∑ i, oneHot m i ^ 2).card = 4 ^ (m + 1) := by
  have key : ∀ (Q : ℤ → Prop) [DecidablePred Q],
      (Finset.univ.filter fun π : Fin (m + 1) → Fin 4 => Q (proj π (oneHot m) ^ 2)).card
        = 4 ^ m * (Finset.univ.filter fun p : Fin 4 => Q (oneSq p : ℤ)).card := by
    intro Q _
    rw [← card_filter_comp (fun a : Fin (m + 1) → Fin 4 => a 0) (4 ^ m) (oneHot_fiber_card m)
      (fun p => Q (oneSq p : ℤ))]
    refine congrArg Finset.card (Finset.filter_congr fun π _ => ?_)
    rw [proj_oneHot_sq]
  have c0 : (Finset.univ.filter fun p : Fin 4 => (oneSq p : ℤ) = 0).card = 2 := by decide
  have c1 : (Finset.univ.filter fun p : Fin 4 => (oneSq p : ℤ) = 1).card = 2 := by decide
  simp only [oneHot_norm_sq]
  refine ⟨?_, ?_⟩
  · rw [key (fun z => z = 0), c0]
    ring
  · rw [key (fun z => z = 1), c1]
    ring

/-- Single-row law for two equal coordinates, `w = (1, 1, 0, …, 0)` with `‖w‖² = 2`: the ratio
`⟨π, w⟩² / ‖w‖²` is `0` with probability `3/8`, `1/2` with probability `1/2` and `2` with
probability `1/8` (counts out of the `4^(m+2)` rows). -/
theorem twoHot_single_dist (m : ℕ) :
    8 * (Finset.univ.filter fun π : Fin (m + 2) → Fin 4 => proj π (twoHot m) ^ 2 = 0).card
      = 3 * 4 ^ (m + 2) ∧
    8 * (Finset.univ.filter fun π : Fin (m + 2) → Fin 4 =>
        2 * proj π (twoHot m) ^ 2 = ∑ i, twoHot m i ^ 2).card = 4 * 4 ^ (m + 2) ∧
    8 * (Finset.univ.filter fun π : Fin (m + 2) → Fin 4 =>
        proj π (twoHot m) ^ 2 = 2 * ∑ i, twoHot m i ^ 2).card = 1 * 4 ^ (m + 2) := by
  have key : ∀ (Q : ℤ → Prop) [DecidablePred Q],
      (Finset.univ.filter fun π : Fin (m + 2) → Fin 4 => Q (proj π (twoHot m) ^ 2)).card
        = 4 ^ m * (Finset.univ.filter fun pq : Fin 4 × Fin 4 => Q (twoSq pq : ℤ)).card := by
    intro Q _
    rw [← card_filter_comp (fun a : Fin (m + 2) → Fin 4 => (a 0, a (Fin.succ 0))) (4 ^ m)
      (twoHot_fiber_card m) (fun pq => Q (twoSq pq : ℤ))]
    refine congrArg Finset.card (Finset.filter_congr fun π _ => ?_)
    rw [proj_twoHot_sq]
  have c0 : (Finset.univ.filter fun pq : Fin 4 × Fin 4 => (twoSq pq : ℤ) = 0).card = 6 := by
    decide
  have c1 : (Finset.univ.filter fun pq : Fin 4 × Fin 4 => 2 * (twoSq pq : ℤ) = 2).card = 8 := by
    decide
  have c4 : (Finset.univ.filter fun pq : Fin 4 × Fin 4 => (twoSq pq : ℤ) = 2 * 2).card = 2 := by
    decide
  simp only [twoHot_norm_sq]
  refine ⟨?_, ?_, ?_⟩
  · rw [key (fun z => z = 0), c0]
    ring
  · rw [key (fun z => 2 * z = 2), c1]
    ring
  · rw [key (fun z => z = 2 * 2), c4]
    ring

/-- The lower-tail count of a vector whose row statistic factors through a map `φ` with uniform
fibres, by digit extraction from the generating value. -/
theorem lowTailCount_eq {A₀ : Type*} [Fintype A₀] [DecidableEq A₀] {n : ℕ} (w : Fin n → ℤ)
    (φ : (Fin n → Fin 4) → A₀) (X : A₀ → ℕ) (c0 : ℕ)
    (hφ : ∀ a₀, (Finset.univ.filter fun a : Fin n → Fin 4 => φ a = a₀).card = c0)
    (hX : ∀ a, proj a w ^ 2 = (X (φ a) : ℤ))
    (τ s b : ℕ) (c : ℤ) (hc : c * ∑ i, w i ^ 2 = (s : ℤ))
    (hb : Fintype.card A₀ ^ τ + 1 < b) :
    lowTailCount τ w c = c0 ^ τ * ((∑ a₀, b ^ X a₀) ^ τ % b ^ s % (b - 1)) := by
  have hsk : ∀ Θ : Fin τ → Fin n → Fin 4, sketchSq Θ w = ((∑ t, X (φ (Θ t)) : ℕ) : ℤ) := by
    intro Θ
    unfold sketchSq
    rw [Nat.cast_sum]
    exact Finset.sum_congr rfl fun t _ => hX (Θ t)
  unfold lowTailCount
  rw [← kronecker_count X τ s b hb,
    ← card_pushforward φ c0 hφ τ (fun x₀ : Fin τ → A₀ => ∑ t, X (x₀ t) < s)]
  refine congrArg Finset.card (Finset.filter_congr fun Θ _ => ?_)
  rw [hsk Θ, hc, Nat.cast_lt]

/-- Lower-tail count of a 1-hot vector in closed form, for any base `b > 4^τ + 1`. -/
theorem oneHot_lowTailCount (m τ s b : ℕ) (c : ℤ) (hc : c = (s : ℤ)) (hb : 4 ^ τ + 1 < b) :
    lowTailCount τ (oneHot m) c = (4 ^ m) ^ τ * ((2 + 2 * b) ^ τ % b ^ s % (b - 1)) := by
  have h := lowTailCount_eq (oneHot m) (fun a : Fin (m + 1) → Fin 4 => a 0) oneSq (4 ^ m)
    (oneHot_fiber_card m) (proj_oneHot_sq m) τ s b c
    (by rw [oneHot_norm_sq, mul_one]; exact hc)
    (by simpa [Fintype.card_fin] using hb)
  rw [oneSq_gf] at h
  exact h

/-- Lower-tail count of `(1, 1, 0, …, 0)` in closed form, for any base `b > 16^τ + 1`. -/
theorem twoHot_lowTailCount (m τ s b : ℕ) (c : ℤ) (hc : c * 2 = (s : ℤ)) (hb : 16 ^ τ + 1 < b) :
    lowTailCount τ (twoHot m) c
      = (4 ^ m) ^ τ * ((6 + 8 * b + 2 * b ^ 4) ^ τ % b ^ s % (b - 1)) := by
  have h := lowTailCount_eq (twoHot m) (fun a : Fin (m + 2) → Fin 4 => (a 0, a (Fin.succ 0)))
    twoSq (4 ^ m) (twoHot_fiber_card m) (proj_twoHot_sq m) τ s b c
    (by rw [twoHot_norm_sq]; exact hc)
    (by simpa [Fintype.card_prod, Fintype.card_fin] using hb)
  rw [twoSq_gf] at h
  exact h

/-! ### `(τ, c_lo) = (256, 73)` -/

/-- `Pr[Bin(256, 1/2) < 73] ≤ 2^-40`, in the digit-extraction form of `oneHot_lowTailCount`
(base `2^514`). Closed arithmetic on literals, evaluated by the kernel. -/
theorem oneHot_numeric_256 :
    2 ^ 40 * ((2 + 2 * 2 ^ 514) ^ 256 % (2 ^ 514) ^ 73 % (2 ^ 514 - 1)) ≤ 4 ^ 256 := by
  decide +kernel

/-- The two-coordinate lower tail at `(256, 73)` exceeds `2^-34`, in the digit-extraction form of
`twoHot_lowTailCount` (base `2^1026`). Closed arithmetic on literals, evaluated by the kernel. -/
theorem twoHot_numeric_256 :
    4 ^ 512 < 2 ^ 34 *
      ((6 + 8 * 2 ^ 1026 + 2 * (2 ^ 1026) ^ 4) ^ 256 % (2 ^ 1026) ^ 146 % (2 ^ 1026 - 1)) := by
  decide +kernel

/-- 1-hot vector, `τ = 256`: at most a `2^-40` fraction of the `4^(256·(m+1))` sketch matrices has
`‖Θ w‖² < 73 · ‖w‖²`. This is the binomial bound that defines `c_lo = 73`. -/
theorem oneHot_lower_tail_le (m : ℕ) :
    2 ^ 40 * lowTailCount 256 (oneHot m) 73 ≤ 4 ^ (256 * (m + 1)) := by
  have hb : 4 ^ 256 + 1 < 2 ^ 514 := by decide +kernel
  rw [oneHot_lowTailCount m 256 73 (2 ^ 514) 73 (by norm_num) hb]
  have e : 4 ^ (256 * (m + 1)) = (4 ^ m) ^ 256 * 4 ^ 256 := by
    rw [← pow_mul, ← pow_add]
    congr 1
    ring
  rw [e, ← mul_assoc, mul_comm (2 ^ 40) ((4 ^ m) ^ 256), mul_assoc]
  exact Nat.mul_le_mul_left _ oneHot_numeric_256

/-- `Pr[Bin(256, 1/2) < 74] > 2^-40`: with `oneHot_numeric_256`, `73` is the largest constant that
the 1-hot calibration admits at level `2^-40`. Evaluated by the kernel. -/
theorem oneHot_numeric_256_next :
    4 ^ 256 < 2 ^ 40 * ((2 + 2 * 2 ^ 514) ^ 256 % (2 ^ 514) ^ 74 % (2 ^ 514 - 1)) := by
  decide +kernel

/-- 1-hot vector, `τ = 256`: the next constant fails, `Pr[‖Θ w‖² < 74 · ‖w‖²] > 2^-40`. -/
theorem oneHot_lower_tail_gt_74 (m : ℕ) :
    4 ^ (256 * (m + 1)) < 2 ^ 40 * lowTailCount 256 (oneHot m) 74 := by
  have hb : 4 ^ 256 + 1 < 2 ^ 514 := by decide +kernel
  rw [oneHot_lowTailCount m 256 74 (2 ^ 514) 74 (by norm_num) hb]
  have e : 4 ^ (256 * (m + 1)) = (4 ^ m) ^ 256 * 4 ^ 256 := by
    rw [← pow_mul, ← pow_add]
    congr 1
    ring
  rw [e, ← mul_assoc, mul_comm (2 ^ 40) ((4 ^ m) ^ 256), mul_assoc]
  exact mul_lt_mul_of_pos_left oneHot_numeric_256_next (by positivity)

/-- Two equal coordinates, `τ = 256`: more than a `2^-34` fraction of the `4^(256·(m+2))` sketch
matrices has `‖Θ w‖² < 73 · ‖w‖²` for `w = (1, 1, 0, …, 0)`. -/
theorem twoHot_lower_tail_gt (m : ℕ) :
    4 ^ (256 * (m + 2)) < 2 ^ 34 * lowTailCount 256 (twoHot m) 73 := by
  have hb : 16 ^ 256 + 1 < 2 ^ 1026 := by decide +kernel
  rw [twoHot_lowTailCount m 256 146 (2 ^ 1026) 73 (by norm_num) hb]
  have e : 4 ^ (256 * (m + 2)) = (4 ^ m) ^ 256 * 4 ^ 512 := by
    rw [← pow_mul, ← pow_add]
    congr 1
    ring
  rw [e, ← mul_assoc, mul_comm (2 ^ 34) ((4 ^ m) ^ 256), mul_assoc]
  exact mul_lt_mul_of_pos_left twoHot_numeric_256 (by positivity)

/-- From a count to a probability bound: `2^e · #{Θ : ‖Θ w‖² < c ‖w‖²} ≤ 4^(τ n)` says the lower-tail
probability is at most `2^-e`. -/
theorem lowTailProb_le_of_count {n : ℕ} (τ : ℕ) (w : Fin n → ℤ) (c : ℤ) (e : ℕ)
    (h : 2 ^ e * lowTailCount τ w c ≤ 4 ^ (τ * n)) : lowTailProb τ w c ≤ 1 / 2 ^ e := by
  unfold lowTailProb
  rw [div_le_div_iff₀ (by positivity) (by positivity), one_mul,
    mul_comm (lowTailCount τ w c : ℚ)]
  exact_mod_cast h

/-- From a count to a probability bound: `4^(τ n) < 2^e · #{Θ : ‖Θ w‖² < c ‖w‖²}` says the
lower-tail probability exceeds `2^-e`. -/
theorem lt_lowTailProb_of_count {n : ℕ} (τ : ℕ) (w : Fin n → ℤ) (c : ℤ) (e : ℕ)
    (h : 4 ^ (τ * n) < 2 ^ e * lowTailCount τ w c) : 1 / 2 ^ e < lowTailProb τ w c := by
  unfold lowTailProb
  rw [div_lt_div_iff₀ (by positivity) (by positivity), one_mul,
    mul_comm (lowTailCount τ w c : ℚ)]
  exact_mod_cast h

/-- `Pr[‖Θ w‖² < 73 ‖w‖²] ≤ 2^-40` for a 1-hot `w` and a `256`-row sketch. -/
theorem oneHot_lower_tail_prob (m : ℕ) : lowTailProb 256 (oneHot m) 73 ≤ 1 / 2 ^ 40 :=
  lowTailProb_le_of_count 256 (oneHot m) 73 40 (oneHot_lower_tail_le m)

/-- `Pr[‖Θ w‖² < 73 ‖w‖²] > 2^-34` for `w = (1, 1, 0, …, 0)` and a `256`-row sketch. -/
theorem twoHot_lower_tail_prob (m : ℕ) : 1 / 2 ^ 34 < lowTailProb 256 (twoHot m) 73 :=
  lt_lowTailProb_of_count 256 (twoHot m) 73 34 (twoHot_lower_tail_gt m)

/-- The 1-hot binomial constant is not a lower-tail bound for general vectors: in every dimension
`n ≥ 2` some nonzero integer vector has `Pr[‖Θ w‖² < 73 ‖w‖²] > 2^-40` at `τ = 256`. -/
theorem oneHot_bound_not_universal (n : ℕ) (hn : 2 ≤ n) :
    ¬ ∀ w : Fin n → ℤ, w ≠ 0 → lowTailProb 256 w 73 ≤ 1 / 2 ^ 40 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 2 := ⟨n - 2, by omega⟩
  intro h
  have h1 := h (twoHot m) (twoHot_ne_zero m)
  have h2 := twoHot_lower_tail_prob m
  have h3 : (1 : ℚ) / 2 ^ 40 ≤ 1 / 2 ^ 34 := by norm_num
  linarith

/-! ### `(τ, c_lo) = (1024, 306)` -/

/-- `Pr[Bin(1024, 1/2) < 306] ≤ 2^-128`, in the digit-extraction form of `oneHot_lowTailCount`
(base `2^2050`). Closed arithmetic on literals, evaluated by the kernel. -/
theorem oneHot_numeric_1024 :
    2 ^ 128 * ((2 + 2 * 2 ^ 2050) ^ 1024 % (2 ^ 2050) ^ 306 % (2 ^ 2050 - 1)) ≤ 4 ^ 1024 := by
  decide +kernel

/-- The two-coordinate lower tail at `(1024, 306)` exceeds `2^-106`, in the digit-extraction form of
`twoHot_lowTailCount` (base `2^4098`). Closed arithmetic on literals, evaluated by the kernel. -/
theorem twoHot_numeric_1024 :
    4 ^ 2048 < 2 ^ 106 *
      ((6 + 8 * 2 ^ 4098 + 2 * (2 ^ 4098) ^ 4) ^ 1024 % (2 ^ 4098) ^ 612 % (2 ^ 4098 - 1)) := by
  decide +kernel

/-- 1-hot vector, `τ = 1024`: at most a `2^-128` fraction of the sketch matrices has
`‖Θ w‖² < 306 · ‖w‖²`. -/
theorem oneHot_lower_tail_le_1024 (m : ℕ) :
    2 ^ 128 * lowTailCount 1024 (oneHot m) 306 ≤ 4 ^ (1024 * (m + 1)) := by
  have hb : 4 ^ 1024 + 1 < 2 ^ 2050 := by decide +kernel
  rw [oneHot_lowTailCount m 1024 306 (2 ^ 2050) 306 (by norm_num) hb]
  have e : 4 ^ (1024 * (m + 1)) = (4 ^ m) ^ 1024 * 4 ^ 1024 := by
    rw [← pow_mul, ← pow_add]
    congr 1
    ring
  rw [e, ← mul_assoc, mul_comm (2 ^ 128) ((4 ^ m) ^ 1024), mul_assoc]
  exact Nat.mul_le_mul_left _ oneHot_numeric_1024

/-- `Pr[Bin(1024, 1/2) < 307] > 2^-128`: with `oneHot_numeric_1024`, `306` is the largest constant
that the 1-hot calibration admits at level `2^-128`. Evaluated by the kernel. -/
theorem oneHot_numeric_1024_next :
    4 ^ 1024 < 2 ^ 128 * ((2 + 2 * 2 ^ 2050) ^ 1024 % (2 ^ 2050) ^ 307 % (2 ^ 2050 - 1)) := by
  decide +kernel

/-- 1-hot vector, `τ = 1024`: the next constant fails, `Pr[‖Θ w‖² < 307 · ‖w‖²] > 2^-128`. -/
theorem oneHot_lower_tail_gt_307_1024 (m : ℕ) :
    4 ^ (1024 * (m + 1)) < 2 ^ 128 * lowTailCount 1024 (oneHot m) 307 := by
  have hb : 4 ^ 1024 + 1 < 2 ^ 2050 := by decide +kernel
  rw [oneHot_lowTailCount m 1024 307 (2 ^ 2050) 307 (by norm_num) hb]
  have e : 4 ^ (1024 * (m + 1)) = (4 ^ m) ^ 1024 * 4 ^ 1024 := by
    rw [← pow_mul, ← pow_add]
    congr 1
    ring
  rw [e, ← mul_assoc, mul_comm (2 ^ 128) ((4 ^ m) ^ 1024), mul_assoc]
  exact mul_lt_mul_of_pos_left oneHot_numeric_1024_next (by positivity)

/-- Two equal coordinates, `τ = 1024`: more than a `2^-106` fraction of the sketch matrices has
`‖Θ w‖² < 306 · ‖w‖²` for `w = (1, 1, 0, …, 0)`. -/
theorem twoHot_lower_tail_gt_1024 (m : ℕ) :
    4 ^ (1024 * (m + 2)) < 2 ^ 106 * lowTailCount 1024 (twoHot m) 306 := by
  have hb : 16 ^ 1024 + 1 < 2 ^ 4098 := by decide +kernel
  rw [twoHot_lowTailCount m 1024 612 (2 ^ 4098) 306 (by norm_num) hb]
  have e : 4 ^ (1024 * (m + 2)) = (4 ^ m) ^ 1024 * 4 ^ 2048 := by
    rw [← pow_mul, ← pow_add]
    congr 1
    ring
  rw [e, ← mul_assoc, mul_comm (2 ^ 106) ((4 ^ m) ^ 1024), mul_assoc]
  exact mul_lt_mul_of_pos_left twoHot_numeric_1024 (by positivity)

/-- `Pr[‖Θ w‖² < 306 ‖w‖²] ≤ 2^-128` for a 1-hot `w` and a `1024`-row sketch. -/
theorem oneHot_lower_tail_prob_1024 (m : ℕ) : lowTailProb 1024 (oneHot m) 306 ≤ 1 / 2 ^ 128 :=
  lowTailProb_le_of_count 1024 (oneHot m) 306 128 (oneHot_lower_tail_le_1024 m)

/-- `Pr[‖Θ w‖² < 306 ‖w‖²] > 2^-106` for `w = (1, 1, 0, …, 0)` and a `1024`-row sketch. -/
theorem twoHot_lower_tail_prob_1024 (m : ℕ) : 1 / 2 ^ 106 < lowTailProb 1024 (twoHot m) 306 :=
  lt_lowTailProb_of_count 1024 (twoHot m) 306 106 (twoHot_lower_tail_gt_1024 m)

/-- The same failure at `(τ, c_lo) = (1024, 306)`: in every dimension `n ≥ 2` some nonzero integer
vector has `Pr[‖Θ w‖² < 306 ‖w‖²] > 2^-128`. -/
theorem oneHot_bound_not_universal_1024 (n : ℕ) (hn : 2 ≤ n) :
    ¬ ∀ w : Fin n → ℤ, w ≠ 0 → lowTailProb 1024 w 306 ≤ 1 / 2 ^ 128 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 2 := ⟨n - 2, by omega⟩
  intro h
  have h1 := h (twoHot m) (twoHot_ne_zero m)
  have h2 := twoHot_lower_tail_prob_1024 m
  have h3 : (1 : ℚ) / 2 ^ 128 ≤ 1 / 2 ^ 106 := by norm_num
  linarith

end L2Sketch

end FlashProveNext

#print axioms FlashProveNext.RelBox.relbox_of_limbs
#print axioms FlashProveNext.RelBox.limbs_of_relbox
#print axioms FlashProveNext.RelBox.relbox_gemm_cell_sound
#print axioms FlashProveNext.RelBox.requant_error_le
#print axioms FlashProveNext.RelBox.rne8_rel_error
#print axioms FlashProveNext.L2Sketch.sum_pi_fin_succ
#print axioms FlashProveNext.L2Sketch.card_filter_cons
#print axioms FlashProveNext.L2Sketch.card_pi_fin4
#print axioms FlashProveNext.L2Sketch.card_filter_comp
#print axioms FlashProveNext.L2Sketch.pi_fiber_card
#print axioms FlashProveNext.L2Sketch.card_pushforward
#print axioms FlashProveNext.L2Sketch.gf_pow
#print axioms FlashProveNext.L2Sketch.kronecker_count
#print axioms FlashProveNext.L2Sketch.sym_sum_sq
#print axioms FlashProveNext.L2Sketch.sym_sum_pow4
#print axioms FlashProveNext.L2Sketch.sketch_moments
#print axioms FlashProveNext.L2Sketch.second_moment_eq
#print axioms FlashProveNext.L2Sketch.fourth_moment_eq
#print axioms FlashProveNext.L2Sketch.fourth_moment_le
#print axioms FlashProveNext.L2Sketch.l2_ball_admits_any_direction
#print axioms FlashProveNext.L2Sketch.l2_vs_box_gap
#print axioms FlashProveNext.L2Sketch.oneHot_zero
#print axioms FlashProveNext.L2Sketch.oneHot_succ
#print axioms FlashProveNext.L2Sketch.twoHot_zero
#print axioms FlashProveNext.L2Sketch.twoHot_one
#print axioms FlashProveNext.L2Sketch.twoHot_rest
#print axioms FlashProveNext.L2Sketch.oneHot_norm_sq
#print axioms FlashProveNext.L2Sketch.twoHot_norm_sq
#print axioms FlashProveNext.L2Sketch.twoHot_ne_zero
#print axioms FlashProveNext.L2Sketch.proj_oneHot
#print axioms FlashProveNext.L2Sketch.proj_twoHot
#print axioms FlashProveNext.L2Sketch.proj_oneHot_sq
#print axioms FlashProveNext.L2Sketch.proj_twoHot_sq
#print axioms FlashProveNext.L2Sketch.oneHot_fiber_card
#print axioms FlashProveNext.L2Sketch.twoHot_fiber_card
#print axioms FlashProveNext.L2Sketch.oneSq_gf
#print axioms FlashProveNext.L2Sketch.twoSq_gf
#print axioms FlashProveNext.L2Sketch.oneHot_single_dist
#print axioms FlashProveNext.L2Sketch.twoHot_single_dist
#print axioms FlashProveNext.L2Sketch.lowTailCount_eq
#print axioms FlashProveNext.L2Sketch.oneHot_lowTailCount
#print axioms FlashProveNext.L2Sketch.twoHot_lowTailCount
#print axioms FlashProveNext.L2Sketch.oneHot_numeric_256
#print axioms FlashProveNext.L2Sketch.twoHot_numeric_256
#print axioms FlashProveNext.L2Sketch.oneHot_lower_tail_le
#print axioms FlashProveNext.L2Sketch.oneHot_numeric_256_next
#print axioms FlashProveNext.L2Sketch.oneHot_lower_tail_gt_74
#print axioms FlashProveNext.L2Sketch.twoHot_lower_tail_gt
#print axioms FlashProveNext.L2Sketch.lowTailProb_le_of_count
#print axioms FlashProveNext.L2Sketch.lt_lowTailProb_of_count
#print axioms FlashProveNext.L2Sketch.oneHot_lower_tail_prob
#print axioms FlashProveNext.L2Sketch.twoHot_lower_tail_prob
#print axioms FlashProveNext.L2Sketch.oneHot_bound_not_universal
#print axioms FlashProveNext.L2Sketch.oneHot_numeric_1024
#print axioms FlashProveNext.L2Sketch.twoHot_numeric_1024
#print axioms FlashProveNext.L2Sketch.oneHot_lower_tail_le_1024
#print axioms FlashProveNext.L2Sketch.oneHot_numeric_1024_next
#print axioms FlashProveNext.L2Sketch.oneHot_lower_tail_gt_307_1024
#print axioms FlashProveNext.L2Sketch.twoHot_lower_tail_gt_1024
#print axioms FlashProveNext.L2Sketch.oneHot_lower_tail_prob_1024
#print axioms FlashProveNext.L2Sketch.twoHot_lower_tail_prob_1024
#print axioms FlashProveNext.L2Sketch.oneHot_bound_not_universal_1024
