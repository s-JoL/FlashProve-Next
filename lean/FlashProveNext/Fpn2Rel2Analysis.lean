/-
Relation-2 local algebra and counting for the deployed coset-four fold, transcript
squeezes and trace draws. The lemmas take explicit words and field equations.
-/
import FlashProveNext.Fpn2Rel2Semantics
import FlashProveNext.Fpn2Gadgets

set_option autoImplicit false

namespace FlashProveNext.Rel2

open Finset Polynomial

/-- The residue class of coefficients with exponent congruent to `e` modulo four. -/
noncomputable def foldResidue (p : Polynomial Fp3Field) (m e : Nat) : Polynomial Fp3Field :=
  ∑ i ∈ range m, C (p.coeff (4 * i + e)) * X ^ i

/-- The next polynomial after the verifier's two binary folds. -/
noncomputable def foldPolynomial (p : Polynomial Fp3Field) (m : Nat) (ra rb : Fp3Field) :
    Polynomial Fp3Field :=
  foldResidue p m 0 + C ra * foldResidue p m 1 +
    C rb * foldResidue p m 2 + C (ra * rb) * foldResidue p m 3

theorem foldResidue_degree (p : Polynomial Fp3Field) {m : Nat} (hm : 0 < m) (e : Nat) :
    (foldResidue p m e).natDegree < m := by
  apply Nat.lt_of_le_pred hm
  apply natDegree_sum_le_of_forall_le
  intro i hi
  exact (natDegree_C_mul_le _ _).trans (by simpa using Nat.le_pred_of_lt (mem_range.mp hi))

theorem foldPolynomial_degree (p : Polynomial Fp3Field) {m : Nat} (hm : 0 < m)
    (ra rb : Fp3Field) : (foldPolynomial p m ra rb).natDegree < m := by
  apply Nat.lt_of_le_pred hm
  unfold foldPolynomial
  apply (natDegree_add_le _ _).trans
  apply max_le
  · apply (natDegree_add_le _ _).trans
    apply max_le
    · apply (natDegree_add_le _ _).trans
      apply max_le
      · exact Nat.le_pred_of_lt (foldResidue_degree p hm 0)
      · exact (natDegree_C_mul_le _ _).trans (Nat.le_pred_of_lt (foldResidue_degree p hm 1))
    · exact (natDegree_C_mul_le _ _).trans (Nat.le_pred_of_lt (foldResidue_degree p hm 2))
  · exact (natDegree_C_mul_le _ _).trans (Nat.le_pred_of_lt (foldResidue_degree p hm 3))

private theorem sum_range_four (m : Nat) (f : Nat → Fp3Field) :
    ∑ i ∈ range (4 * m), f i =
      ∑ i ∈ range m, (f (4*i) + f (4*i+1) + f (4*i+2) + f (4*i+3)) := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [show 4 * (m+1) = 4*m+3+1 by omega, sum_range_succ, sum_range_succ,
      sum_range_succ, sum_range_succ, ih, sum_range_succ]
    ring

theorem eval_foldResidues (p : Polynomial Fp3Field) {m : Nat} (hp : p.natDegree < 4*m)
    (x : Fp3Field) :
    p.eval x = (foldResidue p m 0).eval (x^4) + (foldResidue p m 1).eval (x^4) * x +
      (foldResidue p m 2).eval (x^4) * x^2 + (foldResidue p m 3).eval (x^4) * x^3 := by
  rw [eval_eq_sum_range' hp, sum_range_four]
  simp only [foldResidue, eval_finset_sum, eval_mul, eval_C, eval_pow, eval_X, sum_mul,
    ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  simp only [Nat.add_zero, ← pow_mul, pow_add, pow_one]
  ring

/-- Exact action of `fold4Field` on a rate-1/8 codeword, on the verifier's native domain.
The input may already include an arbitrary linear combination of injected polynomials. -/
theorem fold4_codeword (lay : Rel3Layout) (t j m : Nat) (hn : lay.nVars ≤ 28)
    (ht : 2*t+2 ≤ lay.nVars+3) (hj : j < goldilocks) {iotaInv : UInt64}
    (hi : rel3IotaInv = some iotaInv) (p : Polynomial Fp3Field) (hp : p.natDegree < 4*m)
    (ra rb : Fp3Field) :
    fold4Field (p.eval (fpEmbed (foldDomainPoint lay t j)))
      (p.eval (fpEmbed (foldDomainPoint lay t (j + 1 * lay.quarterAt t))))
      (p.eval (fpEmbed (foldDomainPoint lay t (j + 2 * lay.quarterAt t))))
      (p.eval (fpEmbed (foldDomainPoint lay t (j + 3 * lay.quarterAt t))))
      (fpToField (foldXInv lay t j)) (fpToField iotaInv) ra rb =
      (foldPolynomial p m ra rb).eval (fpEmbed (foldDomainPoint lay (t+1) j)) := by
  let x := fpEmbed (foldDomainPoint lay t j)
  let c := fun e => (foldResidue p m e).eval (x ^ 4)
  have hstep : fpEmbed (foldDomainPoint lay (t+1) j) = x ^ 4 := by
    rw [foldDomainPoint_succ, map_pow]
  have hcoset (k : Nat) :
      (fpEmbed (foldDomainPoint lay t (j + k * lay.quarterAt t))) ^ 4 = x ^ 4 := by
    rw [foldDomainPoint_add_quarter lay t j k hn ht, map_mul, map_pow, mul_pow, ← pow_mul,
      Nat.mul_comm k 4, pow_mul, ← map_pow]
    have ho : ((((7 : Nat) : GoldilocksField) ^ ((goldilocks - 1) / 4))) ^ 4 = 1 := by
      rw [← pow_mul, show (goldilocks - 1) / 4 * 4 = goldilocks - 1 by
        rw [goldilocks_eq]]
      exact ZMod.pow_card_sub_one_eq_one goldilocks_seven_ne_zero
    rw [← map_pow, ho, map_one, one_pow, mul_one]
  have he (k : Nat) : p.eval (fpEmbed (foldDomainPoint lay t (j + k * lay.quarterAt t))) =
      cubicAt lay t (c 0) (c 1) (c 2) (c 3) (j + k * lay.quarterAt t) := by
    rw [eval_foldResidues p hp, hcoset k]
    rfl
  have he0 := he 0
  rw [zero_mul, add_zero] at he0
  rw [he0, he 1, he 2, he 3, fold4_foldXInv_interpolates lay t j hn ht hj hi,
    hstep]
  simp only [foldPolynomial, eval_add, eval_mul, eval_C, c]

open Classical in
/-- A nonzero bilinear coefficient difference vanishes on at most two field
slices of the pair of fold challenges. -/
theorem fold_pair_escape (a b c d : Fp3Field) (h : a ≠ 0 ∨ b ≠ 0 ∨ c ≠ 0 ∨ d ≠ 0) :
    (univ.filter fun r : Fp3Field × Fp3Field =>
      a + r.1*b + r.2*c + r.1*r.2*d = 0).card ≤ 2 * Fintype.card Fp3Field := by
  let left := univ.filter fun x : Fp3Field => c + x*d = 0
  let right := univ.filter fun x : Fp3Field => a + x*b = 0
  by_cases hcd : c ≠ 0 ∨ d ≠ 0
  · have hl : left.card ≤ 1 := fp3_linear_root_card_le c d hcd
    let roots := fun x : Fp3Field =>
      if x ∈ left then ∅ else
        ({x} : Finset Fp3Field) ×ˢ (univ.filter fun y => (a + x*b) + y*(c + x*d) = 0)
    have hr (x : Fp3Field) : (roots x).card ≤ 1 := by
      by_cases hx : x ∈ left
      · simp [roots, hx]
      · have hne : c + x*d ≠ 0 := fun hz => hx (mem_filter.mpr ⟨mem_univ _, hz⟩)
        simpa [roots, hx] using fp3_linear_root_card_le (a+x*b) (c+x*d) (Or.inr hne)
    have hcover : (univ.filter fun r : Fp3Field × Fp3Field =>
        a + r.1*b + r.2*c + r.1*r.2*d = 0) ⊆ (left ×ˢ univ) ∪ univ.biUnion roots := by
      intro r hmem
      by_cases hx : r.1 ∈ left
      · exact mem_union_left _ (mem_product.mpr ⟨hx, mem_univ _⟩)
      · apply mem_union_right
        apply mem_biUnion.mpr
        refine ⟨r.1, mem_univ _, ?_⟩
        simp only [roots, if_neg hx, mem_product, mem_singleton, mem_filter, mem_univ, true_and]
        linear_combination (mem_filter.mp hmem).2
    have hL : (left ×ˢ (univ : Finset Fp3Field)).card ≤ Fintype.card Fp3Field := by
      rw [card_product, card_univ]
      simpa using Nat.mul_le_mul_right (Fintype.card Fp3Field) hl
    have hR : (univ.biUnion roots).card ≤ Fintype.card Fp3Field := by
      refine (card_biUnion_le).trans ((sum_le_sum (fun x _ => hr x)).trans_eq ?_)
      simp
    exact (card_le_card hcover).trans ((card_union_le _ _).trans
      (by simpa only [two_mul] using Nat.add_le_add hL hR))
  · push Not at hcd
    obtain ⟨hc, hd⟩ := hcd
    have hr : right.card ≤ 1 := fp3_linear_root_card_le a b (by simpa [hc, hd] using h)
    have hcover : (univ.filter fun r : Fp3Field × Fp3Field =>
        a + r.1*b + r.2*c + r.1*r.2*d = 0) ⊆ right ×ˢ univ := by
      intro r hm
      have he := (mem_filter.mp hm).2
      exact mem_product.mpr ⟨mem_filter.mpr ⟨mem_univ _, by
        simpa [hc, hd, mul_comm] using he⟩, mem_univ _⟩
    refine (card_le_card hcover).trans ?_
    rw [card_product, card_univ]
    exact Nat.mul_le_mul_right _ (hr.trans (by decide : 1 ≤ 2))

open Classical in
/-- With the candidate fixed before the challenges, weighted agreement with its
folded cubic at the surviving cosets implies the same weighted agreement with
its four coefficients, outside a set of at most `2·N/|E|` of challenge pairs.
Weights can count surviving original query paths into each coset. -/
theorem weighted_fold_agreement {ι : Type*} [Fintype ι]
    (cosets : Finset ι) (w : ι → Nat) (a b c d : ι → Fp3Field) :
    (univ.filter fun r : Fp3Field × Fp3Field =>
      (∑ i ∈ cosets.filter (fun i => a i + r.1*b i + r.2*c i + r.1*r.2*d i = 0), w i)
        > ∑ i ∈ cosets.filter (fun i => a i = 0 ∧ b i = 0 ∧ c i = 0 ∧ d i = 0), w i).card ≤
      2 * cosets.card * Fintype.card Fp3Field := by
  let same := cosets.filter fun i => a i = 0 ∧ b i = 0 ∧ c i = 0 ∧ d i = 0
  let roots := fun i => univ.filter fun r : Fp3Field × Fp3Field =>
    a i + r.1*b i + r.2*c i + r.1*r.2*d i = 0
  have hcover : (univ.filter fun r : Fp3Field × Fp3Field =>
      (∑ i ∈ cosets.filter (fun i => a i + r.1*b i + r.2*c i + r.1*r.2*d i = 0), w i)
        > ∑ i ∈ same, w i) ⊆ (cosets \ same).biUnion roots := by
    intro r hr
    by_contra h
    have hsub : cosets.filter (fun i => a i + r.1*b i + r.2*c i + r.1*r.2*d i = 0) ⊆ same := by
      intro i hi
      by_contra hn
      obtain ⟨hm, he⟩ := mem_filter.mp hi
      exact h (mem_biUnion.mpr ⟨i, mem_sdiff.mpr ⟨hm, hn⟩, mem_filter.mpr ⟨mem_univ _, he⟩⟩)
    exact (not_lt_of_ge (sum_le_sum_of_subset_of_nonneg hsub (fun _ _ _ => Nat.zero_le _)))
      (mem_filter.mp hr).2
  refine (card_le_card hcover).trans ((card_biUnion_le).trans ?_)
  calc
    _ ≤ ∑ i ∈ cosets \ same, 2 * Fintype.card Fp3Field := by
      apply sum_le_sum
      intro i hi
      have hn := (mem_sdiff.mp hi).2
      apply fold_pair_escape
      by_contra h
      push Not at h
      exact hn (mem_filter.mpr ⟨(mem_sdiff.mp hi).1, h⟩)
    _ ≤ _ := by
      simp only [sum_const, nsmul_eq_mul]
      calc
        _ ≤ cosets.card * (2 * Fintype.card Fp3Field) :=
          Nat.mul_le_mul_right _ (card_le_card sdiff_subset)
        _ = _ := by ring

/-- The injected group's own evaluation domain is the current main-chain domain. The
verifier can therefore add its cells entry by entry at the injection layer. -/
theorem injectionDomain_eq {n ng q : Nat} (hn : n ≤ 28) (hng : ng ≤ n)
    (halign : (n-ng) % 2 = 0) (pos : Nat) :
    foldDomainPoint ⟨n,q⟩ (injectLayer n ng) pos = foldDomainPoint ⟨ng,q⟩ 0 pos := by
  let large : Rel3Layout := ⟨n,q⟩
  let small : Rel3Layout := ⟨ng,q⟩
  let t := injectLayer n ng
  have ht : n = ng + 2*t := by unfold t injectLayer; omega
  have hlen : large.codeLen = small.codeLen * 4^t := by
    rw [Rel3Layout.codeLen_eq, Rel3Layout.codeLen_eq]
    change 2^(n+3) = 2^(ng+3) * 4^t
    rw [show (4 : Nat) = 2^2 by decide, ← pow_mul, ← pow_add]
    congr 1
    omega
  have hd := large.codeLen_dvd hn
  have he : (goldilocks - 1) / large.codeLen * 4^t = (goldilocks - 1) / small.codeLen := by
    apply Eq.symm
    apply Nat.div_eq_of_eq_mul_left (by simp [Rel3Layout.codeLen_eq])
    rw [mul_assoc, mul_comm (4^t), ← hlen, Nat.div_mul_cancel hd]
  change foldDomainPoint large t pos = foldDomainPoint small 0 pos
  rw [foldDomainPoint, foldDomainPoint, rel3Omega_toField, rel3Omega_toField,
    pow_zero, pow_one, ← pow_mul (((7 : Nat) : GoldilocksField)), he]

/-- All four slots of a decoded coset evaluate the polynomial at their native points. -/
def CosetEvaluates (lay : Rel3Layout) (t j : Nat) (p : Polynomial Fp3Field) (comb : F3x4) : Prop :=
  comb.1.toField = p.eval (fpEmbed (foldDomainPoint lay t j)) ∧
  comb.2.1.toField = p.eval (fpEmbed (foldDomainPoint lay t (j+1*lay.quarterAt t))) ∧
  comb.2.2.1.toField = p.eval (fpEmbed (foldDomainPoint lay t (j+2*lay.quarterAt t))) ∧
  comb.2.2.2.toField = p.eval (fpEmbed (foldDomainPoint lay t (j+3*lay.quarterAt t)))

/-- Every combined coset read at this step evaluates the current polynomial. -/
def FoldStepEvaluates (O : Rel3Oracles) (n q : Nat) (roots : List Bytes) (injects : List Injection)
    (t : Nat) (st : Nat × Fp3) (s : VState) (p : Polynomial Fp3Field) : Prop :=
  let j := st.1 % 2^depth n t
  ∀ base s1, CosetSpec O (roots[t]?.getD []) (depth n t) j s base s1 →
    ∀ comb s2, Iter (InjectCosetSpec O (depth n t) j t) injects base s1 comb s2 →
      CosetEvaluates ⟨n,q⟩ t j p comb

/-- The step on an authenticated codeword returns the next polynomial's evaluation
at the native position. -/
theorem foldStep_codeword {O : Rel3Oracles} {n q : Nat} {roots : List Bytes}
    {injects : List Injection} {rs : List Fp3} {t : Nat} {st st' : Nat × Fp3} {s s' : VState}
    (h : FoldStepSpec O n q roots injects rs t st s st' s')
    (hn : n ≤ 28) (ht : 2*t+2 ≤ n+3) (hj : st'.1 < goldilocks)
    {iotaInv : UInt64} (hi : rel3IotaInv = some iotaInv)
    (p : Polynomial Fp3Field) {m : Nat} (hp : p.natDegree < 4*m)
    (hword : FoldStepEvaluates O n q roots injects t st s p) :
    st'.2.toField =
      (foldPolynomial p m (atF rs (2*t)).toField (atF rs (2*t+1)).toField).eval
        (fpEmbed (foldDomainPoint ⟨n,q⟩ (t+1) st'.1)) := by
  obtain ⟨base, s1, hb, _, comb, s2, hc, hst, _⟩ := h
  obtain ⟨h0,h1,h2,h3⟩ := hword base s1 hb comb s2 hc
  rw [hst] at hj ⊢
  have hget : rel3IotaInv.getD 0 = iotaInv := by rw [hi]; rfl
  rw [hget, fold4_toField _ _ _ _ _ (rel3IotaInv_sq hi), h0, h1, h2, h3]
  exact fold4_codeword ⟨n,q⟩ t _ m hn ht hj hi p hp _ _

/-- Combining an injected codeword with the current one uses exactly the verifier's linear
combination before the coset fold. Each injection resides in the current layer's RS space. -/
theorem injectedPolynomial_degree {m : Nat}
    (base : Polynomial Fp3Field) (groups : List (Fp3Field × Polynomial Fp3Field))
    (hb : base.natDegree < m) (hg : ∀ g ∈ groups, g.2.natDegree < m) :
    (groups.foldl (fun f g => f + C g.1 * g.2) base).natDegree < m := by
  induction groups generalizing base with
  | nil => exact hb
  | cons g groups ih =>
    apply ih
    · exact (natDegree_add_le _ _).trans_lt (max_lt hb
        ((natDegree_C_mul_le _ _).trans_lt (hg g (by simp))))
    · exact fun g' hg' => hg g' (by simp [hg'])

/-- The exact polynomial recurrence of the multi-size chain. Each layer folds the
sum of the current word and the groups injected at that layer. The domain shrinks
by four, and the target dimension shrinks by four. -/
noncomputable def chainPolynomial (n : Nat) (start : Polynomial Fp3Field)
    (groups : Nat → List (Fp3Field × Polynomial Fp3Field)) (rs : List Fp3) :
    Nat → Polynomial Fp3Field
  | 0 => start
  | t+1 => foldPolynomial
      ((groups t).foldl (fun f g => f + C g.1 * g.2) (chainPolynomial n start groups rs t))
      (2^(n-2*(t+1))) (atF rs (2*t)).toField (atF rs (2*t+1)).toField

theorem chainPolynomial_degree (n : Nat) (start : Polynomial Fp3Field)
    (groups : Nat → List (Fp3Field × Polynomial Fp3Field)) (rs : List Fp3)
    (hs : start.natDegree < 2^n) (t : Nat) :
    (chainPolynomial n start groups rs t).natDegree < 2^(n-2*t) := by
  cases t with
  | zero => simpa [chainPolynomial] using hs
  | succ t => exact foldPolynomial_degree _ (by positivity) _ _

/-- In an even-size chain, each honest injected layer folds into the next code
space, including the dimension-one terminal layer. -/
theorem chainPolynomial_terminal_constant (n : Nat) (start : Polynomial Fp3Field)
    (groups : Nat → List (Fp3Field × Polynomial Fp3Field)) (rs : List Fp3)
    (hs : start.natDegree < 2^n) (heven : n % 2 = 0) :
    chainPolynomial n start groups rs (n/2) =
      C ((chainPolynomial n start groups rs (n/2)).coeff 0) := by
  have h := chainPolynomial_degree n start groups rs hs (n/2)
  rw [show n-2*(n/2) = 0 by omega, pow_zero] at h
  exact eq_C_of_natDegree_le_zero (by omega)

private theorem iter_last {α β : Type} {R : α → β → VState → β → VState → Prop}
    (pre : List α) {a : α} {b b' : β} {s s' : VState}
    (h : Iter R (pre ++ [a]) b s b' s') : ∃ c v, R a c v b' s' := by
  induction pre generalizing b s with
  | nil =>
    cases h with
    | cons _ _ _ _ _ _ _ _ first rest =>
      cases rest
      exact ⟨_, _, first⟩
  | cons t pre ih =>
    cases h with
    | cons _ _ _ _ _ _ _ _ _ rest => exact ih rest

/-- For exact codeword layers the terminal value read by a successful path is the
constant of the full injected recurrence. Authentication and equality at an
opened coset enter through `FoldStepEvaluates`. -/
theorem query_final_of_exact_layers {O : Rel3Oracles} {n q : Nat} {roots : List Bytes}
    {injects : List Injection} {rs : List Fp3} {v : Fp3} {pos : Nat} {s s' : VState}
    (hquery : QuerySpec O n q roots injects rs v pos () s () s')
    (hn : n ≤ 28) (hmin : 2 ≤ n) (heven : n % 2 = 0)
    {iotaInv : UInt64} (hi : rel3IotaInv = some iotaInv)
    (start : Polynomial Fp3Field) (groups : Nat → List (Fp3Field × Polynomial Fp3Field))
    (hs : start.natDegree < 2^n)
    (hgroups : ∀ t < n/2, ∀ g ∈ groups t, g.2.natDegree < 2^(n-2*t))
    (hword : ∀ t < n/2, ∀ st cur,
      FoldStepEvaluates O n q roots injects t st cur
        ((groups t).foldl (fun f g => f + C g.1 * g.2) (chainPolynomial n start groups rs t))) :
    v.toField = (chainPolynomial n start groups rs (n/2)).coeff 0 := by
  obtain ⟨last, lastState, hsteps, hv, _⟩ := hquery
  let t := n/2-1
  have ht : n/2 = t+1 := by dsimp [t]; omega
  have hlt : t < n/2 := by omega
  rw [ht, List.range_succ] at hsteps
  obtain ⟨st, cur, hstep⟩ := iter_last _ hsteps
  let p := (groups t).foldl (fun f g => f + C g.1 * g.2) (chainPolynomial n start groups rs t)
  have hdeg : p.natDegree < 4 * 2^(n-2*(t+1)) := by
    have hp : (4 : Nat) * 2^(n-2*(t+1)) = 2^(n-2*t) := by
      calc
        (4 : Nat) * 2^(n-2*(t+1)) = 2^2 * 2^(n-2*(t+1)) := rfl
        _ = (2 : Nat)^(2 + (n-2*(t+1))) := (pow_add _ _ _).symm
        _ = _ := congrArg (fun e : Nat => (2 : Nat)^e) (by omega)
    rw [hp]
    exact injectedPolynomial_degree _ _ (chainPolynomial_degree n start groups rs hs t)
      (hgroups t hlt)
  have hpos : last.1 < goldilocks := by
    obtain ⟨_, _, _, _, _, _, _, hh, _⟩ := hstep
    rw [hh]
    have hd : depth n t ≤ 29 := by unfold depth; omega
    have hp := Nat.pow_le_pow_right (by decide : 0 < 2) hd
    have hmod := Nat.mod_lt st.1 (Nat.two_pow_pos (depth n t))
    rw [goldilocks_eq]
    omega
  rw [← hv, foldStep_codeword hstep hn (by omega) hpos hi p hdeg (hword t hlt st cur)]
  change (chainPolynomial n start groups rs (t+1)).eval _ = _
  rw [← ht, chainPolynomial_terminal_constant n start groups rs hs heven, eval_C]
  simp

/-- Hypotheses for lifting the modular draw equations of `add_canonical_goldilocks_split`
after the unsigned range checks have been interpreted. -/
theorem canonical_draw_remainder
    (w n idx q qlo qhi lo carry hi : Nat)
    (hw : w < goldilocks) (hidx : idx < n) (hn : n ≤ 2^24)
    (hql : qlo < 2^32) (hqh : qhi < 2^32) (hl : lo < 2^32)
    (hc : carry < 2^24)
    (hcap : hi ≤ 2^32-2 ∨ hi = 2^32-1 ∧ lo = 0)
    (hsplit : (q : GoldilocksField) = (qlo : GoldilocksField) + (2^32 : GoldilocksField) * qhi)
    (hlo : (qlo : GoldilocksField) * n + idx = (lo : GoldilocksField) + (2^32 : GoldilocksField) * carry)
    (hhi : (hi : GoldilocksField) = (qhi : GoldilocksField) * n + carry)
    (hout : (w : GoldilocksField) = (lo : GoldilocksField) + (2^32 : GoldilocksField) * hi)
    (hq : q < goldilocks) :
    idx = w % n ∧ q = w / n := by
  have hlo' : qlo*n+idx = lo+2^32*carry := by
    apply Fpn2Gadgets.natCast_inj_small
    · rw [goldilocks_eq]
      have h := Nat.mul_le_mul (show qlo ≤ 2^32-1 by omega) hn
      omega
    · rw [goldilocks_eq]; omega
    · push_cast
      exact hlo
  have hhi' : hi = qhi*n+carry := by
    apply Fpn2Gadgets.natCast_inj_small
    · rw [goldilocks_eq]; omega
    · rw [goldilocks_eq]
      have h := Nat.mul_le_mul (show qhi ≤ 2^32-1 by omega) hn
      omega
    · push_cast
      exact hhi
  have hcanon : lo + 2^32*hi < goldilocks := by
    rw [goldilocks_eq]
    omega
  have hw' : w = lo+2^32*hi :=
    Fpn2Gadgets.natCast_inj_small hw hcanon (by push_cast; exact hout)
  have hprod : w = (qlo+2^32*qhi)*n+idx := by
    calc w = (lo+2^32*carry)+2^32*(qhi*n) := by rw [hw', hhi']; ring
      _ = _ := by rw [← hlo']; ring
  have hquot : qlo+2^32*qhi < goldilocks := by
    have h := Nat.mul_le_mul_left (qlo+2^32*qhi) (show 1 ≤ n by omega)
    rw [mul_one] at h
    omega
  have hq' : q = qlo+2^32*qhi :=
    Fpn2Gadgets.natCast_inj_small hq hquot (by push_cast; exact hsplit)
  rw [← hq'] at hprod
  rw [hprod, Nat.mul_comm q n, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hidx]
  constructor
  · rfl
  · rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt hidx, add_zero]

/-- Reading coefficient `j` of the native Boolean-cell encoding returns the corresponding
Möbius coefficient. -/
theorem groupPolynomial_coeff {n j : Nat} (w : Nat → Fp3) (hj : j < 2^n) :
    (groupPolynomial n w).coeff j = (mobiusCell n w j).toField := by
  rw [groupPolynomial, finset_sum_coeff, sum_eq_single j]
  · simp [coeff_C_mul, coeff_X_pow]
  · intro i _ hij
    simp [coeff_C_mul, coeff_X_pow, Ne.symm hij]
  · exact fun hj' => (hj' (mem_range.mpr hj)).elim

/-- The Boolean-cell encoding is injective on canonical cells within its declared cube. -/
theorem groupPolynomial_binds_cells (n : Nat) (w v : Nat → Fp3)
    (hw : ∀ j < 2^n, (w j).Canonical) (hv : ∀ j < 2^n, (v j).Canonical)
    (heq : groupPolynomial n w = groupPolynomial n v) :
    ∀ j < 2^n, w j = v j := by
  have hcoeff : ∀ i < 2^n, (mobiusCell n w i).toField = (mobiusCell n v i).toField := by
    intro i hi
    rw [← groupPolynomial_coeff w hi, ← groupPolynomial_coeff v hi, heq]
  suffices hfield : ∀ j < 2^n, (w j).toField = (v j).toField by
    exact fun j hj => Fp3.toField_injective (hw j hj) (hv j hj) (hfield j hj)
  clear hw hv heq
  induction n generalizing w v with
  | zero =>
    intro j hj
    have : j = 0 := by simpa using hj
    subst j
    exact hcoeff 0 (by decide)
  | succ n ih =>
    have hd : 2^(n+1) = 2 * 2^n := by rw [pow_succ, Nat.mul_comm]
    rw [hd] at hcoeff ⊢
    have hlow := ih w v (fun i hi => by
      simpa only [mobiusCell, if_pos hi] using hcoeff i (by omega))
    let wΔ := fun i => (w (i+2^n)).sub (w i)
    let vΔ := fun i => (v (i+2^n)).sub (v i)
    have hhigh := ih wΔ vΔ (fun i hi => by
      have h := hcoeff (i+2^n) (by omega)
      simpa only [mobiusCell, if_neg (by omega : ¬ i+2^n < 2^n), Nat.add_sub_cancel,
        wΔ, vΔ] using h)
    intro j hj
    by_cases hl : j < 2^n
    · exact hlow j hl
    · obtain ⟨i, hi, rfl⟩ : ∃ i < 2^n, j = i+2^n := ⟨j-2^n, by omega, by omega⟩
      have h := hhigh i hi
      simp only [wΔ, vΔ, Fp3.toField_sub, hlow i hi] at h
      exact sub_left_injective h

/-- Two decoder certificates for one authenticated word determine the same canonical cells. -/
theorem Opening.decoder_binds_cells {w v : Opening} {O : Rel3Oracles} {d : CircuitDesc}
    {roots : List Bytes} (hw : w.Binds O d roots) (hv : v.Binds O d roots)
    (i : Fin d.groups.length) (hn : d.groups[i] ≤ 28) (hword : w.words i = v.words i) :
    ∀ j < 2^d.groups[i], w.cells i j = v.cells i j :=
  groupPolynomial_binds_cells _ _ _ (hw i).2.1 (hv i).2.1
    (Opening.decoder_unique hw hv i hn hword)


section LookupCompression

/-- The tuple columns as coefficients in their wire order. -/
noncomputable def lookupColumnsPoly : List Fp3Field → Polynomial Fp3Field
  | [] => 0
  | x :: xs => C x + X * lookupColumnsPoly xs

/-- The table ID is the constant coefficient. The tuple columns begin at degree one. -/
noncomputable def lookupTuplePoly (key : LookupKey) : Polynomial Fp3Field :=
  C (key.1 : Fp3Field) + X * lookupColumnsPoly key.2

private theorem lookupColumns_eval_zipIdx (β : Fp3Field) (xs : List Fp3Field) (k : Nat) :
    β^(k+1) * (lookupColumnsPoly xs).eval β =
      ((xs.zipIdx k).map fun (x, i) => β^(i+1) * x).sum := by
  induction xs generalizing k with
  | nil => simp [lookupColumnsPoly]
  | cons x xs ih =>
    simp only [lookupColumnsPoly, List.zipIdx_cons, List.map_cons, List.sum_cons,
      eval_add, eval_C, eval_mul, eval_X, ← ih (k+1), pow_succ β (k+1)]
    ring

theorem lookupTuplePoly_eval (β : Fp3Field) (key : LookupKey) :
    (lookupTuplePoly key).eval β = tupleFingerprint β key := by
  simp only [lookupTuplePoly, tupleFingerprint, eval_add, eval_C, eval_mul, eval_X]
  rw [← lookupColumns_eval_zipIdx, zero_add, pow_one]

theorem lookupTuplePoly_degree (key : LookupKey) :
    (lookupTuplePoly key).natDegree ≤ key.2.length := by
  have hcol (xs : List Fp3Field) : (X * lookupColumnsPoly xs).natDegree ≤ xs.length := by
    induction xs with
    | nil => simp [lookupColumnsPoly]
    | cons x xs ih =>
      simp only [lookupColumnsPoly, List.length_cons]
      exact (natDegree_mul_le).trans (by
        rw [natDegree_X]
        have h := (natDegree_add_le (C x) (X * lookupColumnsPoly xs)).trans (max_le (by simp) ih)
        omega)
  exact (natDegree_add_le _ _).trans (max_le (by simp) (hcol key.2))

private theorem lookupColumnsPoly_eq_of_length {xs ys : List Fp3Field}
    (hlen : xs.length = ys.length) (h : lookupColumnsPoly xs = lookupColumnsPoly ys) :
    xs = ys := by
  induction xs generalizing ys with
  | nil => exact (List.length_eq_zero_iff.mp hlen.symm).symm
  | cons x xs ih =>
    cases ys with
    | nil => simp at hlen
    | cons y ys =>
      have hxy := congrArg (fun p : Polynomial Fp3Field => p.coeff 0) h
      simp [lookupColumnsPoly, coeff_add] at hxy
      subst y
      unfold lookupColumnsPoly at h
      exact congrArg (List.cons x) (ih (by simpa using hlen)
        (mul_left_cancel₀ X_ne_zero (add_left_cancel h)))

/-- Same-table tuples of fixed arity are separated as polynomials. In particular,
trailing zero columns can only be treated as distinct keys if width is enforced. -/
theorem lookupTuplePoly_inj {x y : LookupKey}
    (hx : x.1 < goldilocks) (hy : y.1 < goldilocks)
    (hwidth : x.1 = y.1 → x.2.length = y.2.length)
    (h : lookupTuplePoly x = lookupTuplePoly y) : x = y := by
  have htid := congrArg (fun p : Polynomial Fp3Field => p.coeff 0) h
  simp only [lookupTuplePoly, coeff_add, coeff_C_zero, coeff_X_mul_zero, add_zero] at htid
  have he : x.1 = y.1 := by
    apply Fpn2Gadgets.natCast_inj_small hx hy
    exact fpEmbed.injective (by simpa only [map_natCast] using htid)
  have hcols : lookupColumnsPoly x.2 = lookupColumnsPoly y.2 := by
    simp only [lookupTuplePoly, he] at h
    exact mul_left_cancel₀ X_ne_zero (add_left_cancel h)
  exact Prod.ext he (lookupColumnsPoly_eq_of_length (hwidth he) hcols)

open Classical in
/-- Uniform ordered pair `(γ, β)` in the order squeezed by `checkBatches`. A false
fractional relation can pass only on a tuple-compression collision, a pole, or a
zero of the cleared numerator. The pair count does not condition the earlier
`γ` on any data produced after it. The rows must be fixed before both squeezes. -/
theorem lookup_gamma_beta_escape (rows : List LookupRow) (width : Nat)
    (hw : ∀ key ∈ lookupKeys rows, key.2.length ≤ width)
    (hpoly : Set.InjOn lookupTuplePoly (lookupKeys rows : Set LookupKey))
    (hbad : ¬ LookupHolds rows) :
    (univ.filter fun a : Fp3Field × Fp3Field =>
      ¬ Set.InjOn (tupleFingerprint a.2) (lookupKeys rows : Set LookupKey) ∨
      (∃ key ∈ lookupKeys rows, a.1 = tupleFingerprint a.2 key) ∨
      lookupHarmonic rows (tupleFingerprint a.2) a.1 = 0).card ≤
    (width * (lookupKeys rows).card^2 + 2 * (lookupKeys rows).card) * Fintype.card Fp3Field := by
  let keys := lookupKeys rows
  let roots := fun pair : LookupKey × LookupKey =>
    if pair.1 = pair.2 then ∅ else
      (univ.filter fun β : Fp3Field => (lookupTuplePoly pair.1 - lookupTuplePoly pair.2).eval β = 0)
  let collisions := (keys ×ˢ keys).biUnion roots
  have hc : collisions.card ≤ width * keys.card^2 := by
    apply (card_biUnion_le).trans
    calc
      (∑ p ∈ keys ×ˢ keys, (roots p).card) ≤ ∑ p ∈ keys ×ˢ keys, width := by
        apply sum_le_sum
        intro p hp
        obtain ⟨h1, h2⟩ := mem_product.mp hp
        by_cases he : p.1 = p.2
        · simp [roots, he]
        · simp only [roots, if_neg he]
          exact (fp3_poly_root_card_le _ (sub_ne_zero.mpr
            (fun h => he (hpoly h1 h2 h)))).trans
            ((natDegree_sub_le _ _).trans (max_le ((lookupTuplePoly_degree _).trans (hw _ h1))
              ((lookupTuplePoly_degree _).trans (hw _ h2))))
      _ = _ := by simp [card_product, pow_two, Nat.mul_comm]
  let badγ := fun β : Fp3Field =>
    if Set.InjOn (tupleFingerprint β) (keys : Set LookupKey) then
      (univ.filter fun γ : Fp3Field => (∃ key ∈ keys, γ = tupleFingerprint β key) ∨
        lookupHarmonic rows (tupleFingerprint β) γ = 0) ×ˢ ({β} : Finset Fp3Field)
    else ∅
  have hγ (β : Fp3Field) : (badγ β).card ≤ 2 * keys.card := by
    by_cases he : Set.InjOn (tupleFingerprint β) (keys : Set LookupKey)
    · simpa [badγ, he] using lookup_gamma_escape rows (tupleFingerprint β) he hbad
    · simp [badγ, he]
  have hcoll (β : Fp3Field)
      (h : ¬ Set.InjOn (tupleFingerprint β) (keys : Set LookupKey)) : β ∈ collisions := by
    simp only [Set.InjOn, not_forall] at h
    obtain ⟨x, hx, y, hy, hxy, hne⟩ := h
    refine mem_biUnion.mpr ⟨(x,y), mem_product.mpr ⟨hx,hy⟩, ?_⟩
    simp [roots, hne, eval_sub, lookupTuplePoly_eval, hxy]
  have hc' : ((univ : Finset Fp3Field) ×ˢ collisions).card ≤
      (width * keys.card^2) * Fintype.card Fp3Field := by
    rw [card_product, card_univ, Nat.mul_comm]
    exact Nat.mul_le_mul_right _ hc
  have hγ' : (univ.biUnion badγ).card ≤ (2 * keys.card) * Fintype.card Fp3Field := by
    refine (card_biUnion_le).trans ((sum_le_sum (fun β _ => hγ β)).trans_eq ?_)
    simp [Nat.mul_comm]
  calc
    _ ≤ ((univ ×ˢ collisions) ∪ univ.biUnion badγ).card := by
      apply card_le_card
      intro a ha
      by_cases hinj : Set.InjOn (tupleFingerprint a.2) (keys : Set LookupKey)
      · have h := ((mem_filter.mp ha).2).resolve_left (not_not_intro hinj)
        exact mem_union_right _
          (mem_biUnion.mpr ⟨a.2, mem_univ _, by simpa [badγ, hinj] using h⟩)
      · exact mem_union_left _ (mem_product.mpr ⟨mem_univ _, hcoll a.2 hinj⟩)
    _ ≤ _ := by
      rw [Nat.add_mul]
      exact (card_union_le _ _).trans (Nat.add_le_add hc' hγ')

end LookupCompression


section OracleCounts

/-- A residue has at most `floor(M / n) + 1` preimages under reduction of an
unsigned uniform word in `[0,M)`. The quotient identifies a preimage once its
remainder is fixed. -/
theorem mod_fiber_card_le (M n j : Nat) :
    ((range M).filter fun a => a % n = j).card ≤ M / n + 1 := by
  rw [← card_range (M / n + 1)]
  apply Finset.card_le_card_of_injOn (fun a => a / n)
  · intro a ha
    have ha' := mem_range.mp (mem_filter.mp ha).1
    exact mem_range.mpr (Nat.lt_succ_of_le (Nat.div_le_div_right ha'.le))
  · intro a ha b hb hab
    change a / n = b / n at hab
    have he := (mem_filter.mp ha).2.trans (mem_filter.mp hb).2.symm
    calc a = n * (a / n) + a % n := (Nat.div_add_mod a n).symm
      _ = n * (b / n) + b % n := by rw [hab, he]
      _ = b := Nat.div_add_mod b n

/-- The actual query reduction, from a uniform eight-byte word to a power-of-two
coset position. The fiber has exactly the same size for every valid position. -/
theorem mod_fiber_card_exact (d n j : Nat) (hj : j < n) :
    ((range (n*d)).filter fun a => a % n = j).card = d := by
  let S := (range (n*d)).filter fun a => a % n = j
  let e : ↥S ≃ Fin d :=
    { toFun := fun a => ⟨a.1 / n, (Nat.div_lt_iff_lt_mul (by omega)).mpr
        (by simpa [Nat.mul_comm] using (mem_filter.mp a.2).1)⟩
      invFun := fun x => ⟨n*x+j, mem_filter.mpr
        ⟨mem_range.mpr (by
            have h := Nat.mul_le_mul_left n (Nat.succ_le_of_lt x.isLt)
            rw [Nat.mul_succ] at h
            omega),
          by rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hj]⟩⟩
      left_inv := fun a => Subtype.ext (by dsimp; rw [← (mem_filter.mp a.2).2]; exact Nat.div_add_mod _ _)
      right_inv := fun x => Fin.ext (by
        change (n * x.val + j) / n = x.val
        rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt hj, add_zero]) }
  rw [← Fintype.card_coe]
  simpa using Fintype.card_congr e


/-- Every coset position in the relation-2 query phase has the same number
of eight-byte preimages when `n ≤ 28`. -/
theorem squeeze_position_fiber {n j : Nat} (hn : n ≤ 28) (hj : j < 2^(n+1)) :
    ((range (2^64)).filter fun a => a % 2^(n+1) = j).card = 2^(63-n) := by
  have h : (2 : Nat)^(n+1) * 2^(63-n) = 2^64 := by
    rw [← pow_add, show (n+1)+(63-n) = 64 by omega]
  rw [← h]
  exact mod_fiber_card_exact _ _ _ hj

/-- The reduction of one raw transcript limb to a canonical representative. -/
def reduceChallengeLimb (a : Fin (2^128)) : Fin goldilocks :=
  ⟨a.val % goldilocks, Nat.mod_lt _ (by rw [goldilocks_eq]; decide)⟩

private theorem challenge_limb_fiber_le (b : Fin goldilocks) :
    (univ.filter fun a : Fin (2^128) => reduceChallengeLimb a = b).card ≤
      2^128 / goldilocks + 1 := by
  have h := mod_fiber_card_le (2^128) goldilocks b.val
  refine (Finset.card_le_card_of_injOn Fin.val ?_ ?_).trans h
  · intro a ha
    have he := (mem_filter.mp ha).2
    exact mem_filter.mpr ⟨mem_range.mpr a.isLt, congrArg Fin.val he⟩
  · exact fun _ _ _ _ h => Fin.ext h

open Classical in
/-- Bounding the raw 48-byte mass of any algebraic escape set given as canonical
limb triples. Each residue has at most `floor(2^128/p) + 1` preimages per limb. -/
theorem challenge_raw_escape_card_le (bad : Finset (Fin 3 → Fin goldilocks)) :
    (univ.filter fun a : Fin 3 → Fin (2^128) =>
      (fun i => reduceChallengeLimb (a i)) ∈ bad).card ≤
      bad.card * (2^128 / goldilocks + 1)^3 := by
  let fiber := fun b : Fin 3 → Fin goldilocks =>
    Fintype.piFinset (fun i => univ.filter fun a : Fin (2^128) => reduceChallengeLimb a = b i)
  have he : (univ.filter fun a : Fin 3 → Fin (2^128) =>
      (fun i => reduceChallengeLimb (a i)) ∈ bad) = bad.biUnion fiber := by
    ext a
    simp only [mem_filter, mem_univ, true_and, mem_biUnion, fiber, Fintype.mem_piFinset]
    exact ⟨fun h => ⟨_, h, fun _ => rfl⟩, by
      rintro ⟨b, hb, he⟩
      simpa only [funext he] using hb⟩
  rw [he]
  apply (card_biUnion_le).trans
  calc
    _ ≤ ∑ b ∈ bad, (2^128 / goldilocks + 1)^3 := by
      apply sum_le_sum
      intro b _
      simp only [fiber, Fintype.card_piFinset]
      calc
        _ ≤ ∏ _i : Fin 3, (2^128 / goldilocks + 1) :=
          prod_le_prod' (fun i _ => challenge_limb_fiber_le (b i))
        _ = _ := by simp
    _ = _ := by simp [Nat.mul_comm]

open Classical in
/-- Guessing a fresh hash output from its strict prefix. With at most `B` guesses
per query and `N` fresh responses, the normalized bound is `N · B / |H|`.
For transcript states `|H| = 2^512`. Replayed frames belong to the oracle cache. -/
theorem ideal_state_guess_card_le {H : Type*} [Fintype H] {N : Nat} (B : Nat)
    (guess : (j : Fin N) → ({i : Fin N // i < j} → H) → Finset H)
    (hsize : ∀ j hist, (guess j hist).card ≤ B) :
    (univ.filter fun a : Fin N → H =>
      ∃ j, a j ∈ guess j (fun i => a i.1)).card * Fintype.card H ≤
      N * B * Fintype.card H ^ N := by
  have hlazy (j : Fin N) (a : Fin N → H) (x : H) :
      (fun i : {i : Fin N // i < j} => Function.update a j x i.1) = fun i => a i.1 := by
    funext i
    exact Function.update_of_ne (ne_of_lt i.2) x a
  exact sumcheck_bad_challenges (fun j a => guess j (fun i => a i.1)) B
    (fun j a x => congrArg (guess j) (hlazy j a x)) (fun j a => hsize j _)

/-- A prepared candidate that depends only on earlier fresh responses satisfies the
coordinate replacement condition used by the finite ROM union bound. -/
theorem prepared_prefix_lazy {Ω R : Type*} {N : Nat}
    (prepare : (j : Fin N) → ({i : Fin N // i < j} → Ω) → R)
    (j : Fin N) (a : Fin N → Ω) (x : Ω) :
    prepare j (fun i => Function.update a j x i.1) = prepare j (fun i => a i.1) := by
  congr 1
  funext i
  classical
  exact Function.update_of_ne (ne_of_lt i.2) x a

/-- The production counts give 42 independent slots in each attention and FFN stratum
and 42 slots in the generation pool. For any fixed pool with at least half detectable
blocks, missing that pool bounds the simultaneous all-good event. -/
theorem hash_grade_40_pool_miss {ι : Type*} [Fintype ι] [DecidableEq ι]
    (bad : Finset ι) (hbad : Fintype.card ι ≤ 2 * bad.card) :
    ((missing bad (84 / 2)).card : ℝ) ≤ (2^42)⁻¹ * (Fintype.card ι : ℝ)^42 := by
  have h : (1 / 2 : ℝ) * Fintype.card ι ≤ bad.card := by
    have h' : (Fintype.card ι : ℝ) ≤ 2 * (bad.card : ℝ) := by exact_mod_cast hbad
    linarith
  convert miss_card_le_real bad 42 (1/2) h using 1
  norm_num

open Classical in
/-- For a fixed trace, one half-bad pool suffices to bound simultaneous acceptance.
The sampling space gives each stratum 42 independent draws, and acceptance implies
that every draw satisfies its local block relation. -/
theorem hash_grade_40_bad_accept_card_le {ι : Type*} [Fintype ι]
    (Block : ι → Type*) [∀ i, Fintype (Block i)] [∀ i, DecidableEq (Block i)]
    (bad : (i : ι) → Finset (Block i))
    (accepts : ((i : ι) → Fin 42 → Block i) → Prop)
    (haccept : ∀ a, accepts a → ∀ i j, a i j ∉ bad i) :
    (univ.filter fun a => accepts a ∧
      ∃ i : ι, Fintype.card (Block i) ≤ 2 * (bad i).card).card * 2^42 ≤
      Fintype.card ((i : ι) → Fin 42 → Block i) := by
  by_cases h : ∃ i : ι, Fintype.card (Block i) ≤ 2 * (bad i).card
  · obtain ⟨i, hi⟩ := h
    let A := Fintype.piFinset (fun j => missing (bad j) 42)
    have hsub : (univ.filter fun a => accepts a ∧
        ∃ i : ι, Fintype.card (Block i) ≤ 2 * (bad i).card) ⊆ A := by
      intro a ha
      have ha' := haccept a (mem_filter.mp ha).2.1
      simp only [A, Fintype.mem_piFinset, missing, mem_filter, mem_univ, true_and]
      exact ha'
    refine (Nat.mul_le_mul_right _ (card_le_card hsub)).trans ?_
    simp only [A, Fintype.card_piFinset, Fintype.card_pi, Fintype.card_fin,
      Finset.prod_const, Finset.card_univ]
    rw [← Finset.prod_erase_mul _ _ (mem_univ i), mul_assoc]
    refine (Nat.mul_le_mul_left _ (half_bad_bound (bad i) 42 hi)).trans ?_
    rw [← Finset.prod_erase_mul univ (fun j => Fintype.card (Block j)^42) (mem_univ i)]
    exact Nat.mul_le_mul_right _ (Finset.prod_le_prod' fun j _ => by
      simpa using (card_le_univ (missing (bad j) 42)))
  · simp [h]

end OracleCounts

section TraceDraws

/-- The five strata of the production profile. The generation stratum has one
coordinate per slot. Attention and FFN also use coordinate draws within each slot. -/
inductive TracePool
  | attentionPrefill | attentionDecode | ffnPrefill | ffnDecode | generation

def TracePool.stride (unifiedFFN : Bool) : TracePool → Nat
  | .attentionPrefill | .attentionDecode => 8
  | .ffnPrefill | .ffnDecode => if unifiedFFN then 8 else 4
  | .generation => 1

def TracePool.domain : TracePool → Nat
  | .attentionPrefill | .attentionDecode => 22
  | .ffnPrefill | .ffnDecode => 23
  | .generation => 24

def TracePool.slotOffset : TracePool → Nat
  | .attentionDecode | .ffnDecode => 42
  | _ => 0

/-- The (domain, draw index) put in Poseidon2 lanes 10 and 4 respectively. -/
def traceDrawAddress (unifiedFFN : Bool) (pool : TracePool) (slot : Fin 42)
    (coord : Fin (pool.stride unifiedFFN)) : Nat × Nat :=
  (pool.domain, pool.stride unifiedFFN * (pool.slotOffset + slot.val) + coord.val)

/-- Distinct slots or coordinates within a fixed circuit variant have distinct
Poseidon2 inputs, for a fixed public seed. -/
theorem traceDrawAddress_injective (unifiedFFN : Bool) :
    Function.Injective (fun draw : Σ pool : TracePool, Fin 42 × Fin (pool.stride unifiedFFN) =>
      traceDrawAddress unifiedFFN draw.1 draw.2.1 draw.2.2) := by
  intro ⟨p,s,i⟩ ⟨q,t,j⟩ h
  have hs := s.isLt
  have ht := t.isLt
  have hi := i.isLt
  have hj := j.isLt
  cases unifiedFFN <;> cases p <;> cases q <;>
    simp only [traceDrawAddress, TracePool.domain, TracePool.stride, TracePool.slotOffset,
      Bool.false_eq_true, if_false, if_true, Prod.mk.injEq, zero_add, one_mul] at *
  all_goals
    obtain ⟨_, h⟩ := h
    first
    | omega
    | have hst : s = t := Fin.ext (by omega)
      have hij : i = j := Fin.ext (by omega)
      subst t
      subst j
      rfl

/-- The exact width-12 input to the trace-draw permutation. Public inputs 8 to 11
hold the four seed limbs. This definition is shared by all three draw domains. -/
def traceDrawFrame (seed : Fin 4 → GoldilocksField) (address : Nat × Nat) :
    Fin 12 → GoldilocksField := fun i =>
  if h : i.val < 4 then seed ⟨i.val, h⟩
  else if i.val = 4 then address.2
  else if i.val = 10 then address.1
  else if i.val = 11 then 3
  else 0

theorem traceDrawAddress_bounds (unifiedFFN : Bool) (pool : TracePool) (s : Fin 42)
    (j : Fin (pool.stride unifiedFFN)) :
    (traceDrawAddress unifiedFFN pool s j).1 < goldilocks ∧
    (traceDrawAddress unifiedFFN pool s j).2 < goldilocks := by
  have hs := s.isLt
  have hj := j.isLt
  rw [goldilocks_eq]
  cases unifiedFFN <;> cases pool <;>
    simp only [traceDrawAddress, TracePool.domain, TracePool.stride, TracePool.slotOffset,
      Bool.false_eq_true, if_false, if_true] at * <;> omega

/-- At a fixed public seed, every production slot-coordinate pair gives a distinct
input to Poseidon2. The integers in the address fit within canonical field limbs. -/
theorem traceDrawFrame_injective (unifiedFFN : Bool) (seed : Fin 4 → GoldilocksField) :
    Function.Injective (fun draw : Σ pool : TracePool, Fin 42 × Fin (pool.stride unifiedFFN) =>
      traceDrawFrame seed (traceDrawAddress unifiedFFN draw.1 draw.2.1 draw.2.2)) := by
  intro a b h
  have ha := traceDrawAddress_bounds unifiedFFN a.1 a.2.1 a.2.2
  have hb := traceDrawAddress_bounds unifiedFFN b.1 b.2.1 b.2.2
  have ht (i : Fin 12) := congrFun h i
  apply traceDrawAddress_injective
  apply Prod.ext
  · exact Fpn2Gadgets.natCast_inj_small ha.1 hb.1 (by simpa [traceDrawFrame] using ht 10)
  · exact Fpn2Gadgets.natCast_inj_small ha.2 hb.2 (by simpa [traceDrawFrame] using ht 4)

end TraceDraws

end FlashProveNext.Rel2

#print axioms FlashProveNext.Rel2.foldResidue_degree
#print axioms FlashProveNext.Rel2.foldPolynomial_degree
#print axioms FlashProveNext.Rel2.eval_foldResidues
#print axioms FlashProveNext.Rel2.fold4_codeword
#print axioms FlashProveNext.Rel2.injectedPolynomial_degree
#print axioms FlashProveNext.Rel2.canonical_draw_remainder
#print axioms FlashProveNext.Rel2.mod_fiber_card_le
#print axioms FlashProveNext.Rel2.mod_fiber_card_exact
#print axioms FlashProveNext.Rel2.ideal_state_guess_card_le
#print axioms FlashProveNext.Rel2.prepared_prefix_lazy
#print axioms FlashProveNext.Rel2.hash_grade_40_pool_miss
#print axioms FlashProveNext.Rel2.groupPolynomial_coeff
#print axioms FlashProveNext.Rel2.groupPolynomial_binds_cells
#print axioms FlashProveNext.Rel2.Opening.decoder_binds_cells
#print axioms FlashProveNext.Rel2.lookupTuplePoly_eval
#print axioms FlashProveNext.Rel2.lookupTuplePoly_degree
#print axioms FlashProveNext.Rel2.lookupTuplePoly_inj
#print axioms FlashProveNext.Rel2.lookup_gamma_beta_escape
#print axioms FlashProveNext.Rel2.traceDrawAddress_injective
#print axioms FlashProveNext.Rel2.injectionDomain_eq
#print axioms FlashProveNext.Rel2.foldStep_codeword
#print axioms FlashProveNext.Rel2.challenge_raw_escape_card_le
#print axioms FlashProveNext.Rel2.fold_pair_escape
#print axioms FlashProveNext.Rel2.weighted_fold_agreement
#print axioms FlashProveNext.Rel2.hash_grade_40_bad_accept_card_le
#print axioms FlashProveNext.Rel2.traceDrawAddress_bounds
#print axioms FlashProveNext.Rel2.traceDrawFrame_injective
#print axioms FlashProveNext.Rel2.squeeze_position_fiber
#print axioms FlashProveNext.Rel2.chainPolynomial_degree
#print axioms FlashProveNext.Rel2.chainPolynomial_terminal_constant
#print axioms FlashProveNext.Rel2.query_final_of_exact_layers
