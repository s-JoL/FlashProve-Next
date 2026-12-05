/-
C5: field bridge and round-by-round model for Relation 2 (`LLM_INFERENCE_V2`, descriptor version
`DESC_VERSION_V2 = 2`, `Q ≥ 128` unique-decoding regime).

`Fpn2Rel2` proves that the executable verifier `verifyBytesRel2WithPublic` accepts exactly when the
typed predicate `Rel2TypedVerify` holds. This module says what the typed predicate means in the
field `E = F_p[X]/(X^3 − 2)` and sets up the answer space, the rounds and the per-round escape
bounds that `Fpn2EndToEnd` composes into `fpn2_rel2_v2_soundness`.

1. `rel2_fp_toField`, `hornerPoly`, `rel2_hornerEval_toField`, `hornerPoly_coeff`,
   `hornerPoly_natDegree_le`, `hornerPoly_injective`, `publicHorner_collision_card_le`,
   `publicHorner_collision_prob`, `rel2_publicHorner_binding`: the `PublicHorner` AST node is
   evaluation of the polynomial `Σ_i tok_i X^(L−1−i)` over `E`; two different canonical token
   sequences of the same length `L` agree on at most `L − 1` challenges (`≤ 2^-106` of `E` for
   `L ≤ 2^85`).
2. `rel2_readN_succ`, `rel2_readN_length`, `rel2_readN_forall`, `rel2_field_canonical`,
   `rel2_fields_canonical`, `rel2_atF_canonical`: shape and canonical limbs of the field elements
   an accepting run reads.
3. `rel2_round_field`, `rel2_rounds_field`, `rel2_batch_root_field`, `rel2_foldStep_field`,
   `rel2_chain_final_field`, `rel2_sumcheck_final_field`: one sumcheck round, a run of rounds, the
   GKR root (`num = 0`, `den ≠ 0`), a fold step and the final equations, as statements over `E`.
4. `rel2_unique_decoding_radius`, `rel2_query_miss_q128`, `rel2_query_miss_le`,
   `rel2_query_miss_q72_insufficient`: at rate `1/8` the unique-decoding radius is `7/16`, so a
   query misses a word outside it with probability `≤ 9/16`; `(9/16)^Q ≤ 2^-106` for `Q ≥ 128`, and
   not for `Q = 72` (the version-1 floor).
5. `Rel2Ans`, `Rel2Round`, `Rel2Round.esc`, `Rel2Round.isSpot`, `rel2_alg_lift`,
   `rel2_seed_esc_card_le`, `rel2_query_esc_card_le`, `rel2Round_esc_card_le`: one Fiat–Shamir
   round of the relation-2 argument as an adaptive prover prepares it (sumcheck of degree `≤ 16`,
   lookup of `≤ 2^29` fractions, nonzero polynomial of degree `≤ 2^32`, spot-check sampling, PCS
   query sampling) and the proof that every escape set meets its bound.

Scope (what is NOT proved here).
(a) Items 1–3 transport equalities of the executable `Fp3` arithmetic into `E`. They do not say
    that the claim weights (`shiftWeight`, `sparse`, `blockInd`, `evalLt`, `batchLeaf`,
    `pcsExpect`) are the multilinear extensions the paper assigns to them; those functions are
    only executed, as `rel3Terms` / `rel4Terms` are for relations 3 and 4.
(b) Item 4 establishes the query arithmetic. `Fpn2Rel2Semantics` proves Reed–Solomon uniqueness and
    a terminal constant-layer path bound. The full propagation of weighted agreement through
    folds and injections remains a premise of the lifetime reduction.
(c) Item 5 is a model of a lazily sampled random oracle: one answer is a uniform element of
    `Rel2Ans k q`. The query positions are modelled as `q` uniform elements of `E` together with
    the set of position seeds that hit a corrupted coset; the map from `squeeze_bytes(8)` to a
    position is exactly uniform on `2^(n+1)` cosets (`2^64` is a multiple of `2^(n+1)`), which is
    not stated in Lean.
-/
import Mathlib
import FlashProveNext.Fpn2Soundness
import FlashProveNext.Fpn2Rel2

set_option autoImplicit false

namespace FlashProveNext

open Polynomial Finset

set_option linter.unusedSectionVars false
set_option exponentiation.threshold 2048

/-! ## 1. `PublicHorner` over `E` -/

/-- `Rel2.fp n` is the natural number `n` in `E`. -/
theorem rel2_fp_toField (n : ℕ) : (Rel2.fp n).toField = (n : Fp3Field) := by
  have h : Rel2.fp n = Fp3.ofFp (fpOfNat n) := rfl
  rw [h, Fp3.toField_ofFp, fpToField_ofNat, map_natCast]

/-- The polynomial `Σ_i tok_i X^(L−1−i)` that `PublicHorner` evaluates. -/
noncomputable def hornerPoly (toks : List ℕ) : Fp3Field[X] :=
  toks.foldl (fun acc tok => acc * X + C (tok : Fp3Field)) 0

/-- **`hornerEval` is polynomial evaluation in `E`.** -/
theorem rel2_hornerEval_toField (toks : List ℕ) (r : Fp3) :
    (Rel2.hornerEval toks r).toField = (hornerPoly toks).eval r.toField := by
  have key : ∀ (l : List ℕ) (acc : Fp3) (p : Fp3Field[X]), acc.toField = p.eval r.toField →
      (l.foldl (fun acc tok => (acc.mul r).add (Rel2.fp tok)) acc).toField
        = (l.foldl (fun acc tok => acc * X + C (tok : Fp3Field)) p).eval r.toField := by
    intro l
    induction l with
    | nil => intro acc p h; simpa using h
    | cons t ts ih =>
      intro acc p h
      simp only [List.foldl_cons]
      apply ih
      rw [Fp3.toField_add, Fp3.toField_mul, rel2_fp_toField, h]
      simp
  exact key toks _ _ (by simp [Rel2.zero, Fp3.toField_zero])

theorem hornerPoly_append_singleton (toks : List ℕ) (t : ℕ) :
    hornerPoly (toks ++ [t]) = hornerPoly toks * X + C (t : Fp3Field) := by
  simp [hornerPoly, List.foldl_append]

/-- Coefficient `k` of the Horner polynomial is the `k`-th token from the end. -/
theorem hornerPoly_coeff (toks : List ℕ) (k : ℕ) :
    (hornerPoly toks).coeff k = ((toks.reverse[k]?.getD 0 : ℕ) : Fp3Field) := by
  induction toks using List.reverseRecOn generalizing k with
  | nil => simp [hornerPoly]
  | append_singleton l t ih =>
    rw [hornerPoly_append_singleton, List.reverse_append]
    cases k with
    | zero => simp
    | succ k => simp [ih]

theorem hornerPoly_natDegree_le (toks : List ℕ) : (hornerPoly toks).natDegree ≤ toks.length - 1 := by
  rw [natDegree_le_iff_coeff_eq_zero]
  intro N hN
  rw [hornerPoly_coeff]
  have : toks.reverse[N]? = none := by
    rw [List.getElem?_eq_none_iff, List.length_reverse]
    omega
  simp [this]

/-- Canonical token sequences of the same length with the same Horner polynomial are equal. -/
theorem hornerPoly_injective (s s' : List ℕ) (hlen : s.length = s'.length)
    (hs : ∀ t ∈ s, t < goldilocks) (hs' : ∀ t ∈ s', t < goldilocks)
    (h : hornerPoly s = hornerPoly s') : s = s' := by
  have hlt : ∀ (l : List ℕ), (∀ t ∈ l, t < goldilocks) → ∀ k : ℕ, l.reverse[k]?.getD 0 < goldilocks := by
    intro l hl k
    cases hk : l.reverse[k]? with
    | none => simp [goldilocks_eq]
    | some v =>
      simp only [Option.getD_some]
      exact hl v (List.mem_reverse.mp (List.mem_of_getElem? hk))
  have hrev : s.reverse = s'.reverse := by
    apply List.ext_getElem?
    intro k
    have hc := congrArg (fun p => p.coeff k) h
    simp only [hornerPoly_coeff] at hc
    have hmod := (CharP.natCast_eq_natCast Fp3Field goldilocks).mp hc
    have heq := Nat.ModEq.eq_of_lt_of_lt hmod (hlt s hs k) (hlt s' hs' k)
    by_cases hk : k < s.length
    · have h1 : k < s.reverse.length := by rw [List.length_reverse]; exact hk
      have h2 : k < s'.reverse.length := by rw [List.length_reverse, ← hlen]; exact hk
      rw [List.getElem?_eq_getElem h1, List.getElem?_eq_getElem h2] at heq ⊢
      simpa using heq
    · have h1 : s.reverse[k]? = none := by
        rw [List.getElem?_eq_none_iff, List.length_reverse]; omega
      have h2 : s'.reverse[k]? = none := by
        rw [List.getElem?_eq_none_iff, List.length_reverse, ← hlen]; omega
      rw [h1, h2]
  exact List.reverse_injective hrev

/-- **`PublicHorner` token binding (Schwartz–Zippel).** Two different canonical token sequences of
the same length `L` have equal Horner values on at most `L − 1` challenges of `E`. -/
theorem publicHorner_collision_card_le (s s' : List ℕ) (hlen : s.length = s'.length)
    (hs : ∀ t ∈ s, t < goldilocks) (hs' : ∀ t ∈ s', t < goldilocks) (hne : s ≠ s') :
    (univ.filter fun r : Fp3Field => (hornerPoly s).eval r = (hornerPoly s').eval r).card
      ≤ s.length - 1 := by
  have hq : hornerPoly s - hornerPoly s' ≠ 0 :=
    sub_ne_zero.mpr fun h => hne (hornerPoly_injective s s' hlen hs hs' h)
  have hdeg : (hornerPoly s - hornerPoly s').natDegree ≤ s.length - 1 :=
    (natDegree_sub_le _ _).trans
      (max_le (hornerPoly_natDegree_le s) (hlen ▸ hornerPoly_natDegree_le s'))
  have hset : (univ.filter fun r : Fp3Field => (hornerPoly s).eval r = (hornerPoly s').eval r)
      = univ.filter fun r : Fp3Field => (hornerPoly s - hornerPoly s').eval r = 0 := by
    ext r
    simp [sub_eq_zero]
  rw [hset]
  exact (fp3_poly_root_card_le _ hq).trans hdeg

/-- The same bound as a density: at most `2^-106` of `E` for sequences of up to `2^85` tokens
(the wire format caps a sequence at `2^32` tokens). -/
theorem publicHorner_collision_prob (s s' : List ℕ) (hlen : s.length = s'.length)
    (hs : ∀ t ∈ s, t < goldilocks) (hs' : ∀ t ∈ s', t < goldilocks) (hne : s ≠ s')
    (hL : s.length ≤ 2 ^ 85) :
    ((univ.filter fun r : Fp3Field => (hornerPoly s).eval r = (hornerPoly s').eval r).card : ℝ)
      ≤ (2 ^ 106)⁻¹ * (Fintype.card Fp3Field : ℝ) := by
  have h := publicHorner_collision_card_le s s' hlen hs hs' hne
  have h' : ((univ.filter fun r : Fp3Field =>
      (hornerPoly s).eval r = (hornerPoly s').eval r).card : ℝ) ≤ ((s.length : ℕ) : ℝ) := by
    exact_mod_cast h.trans (Nat.sub_le _ _)
  exact h'.trans (fp3_small_card_le _ hL)

/-- **Binding at the executable verifier.** If the verifier's `PublicHorner` value of the public
sequence `s` equals the Horner value of a different committed sequence `s'` of the same length at
the challenge `r`, then `r` lies in the collision set bounded by
`publicHorner_collision_card_le`. -/
theorem rel2_publicHorner_binding (s s' : List ℕ) (r : Fp3)
    (h : Rel2.hornerEval s r = Rel2.hornerEval s' r) :
    r.toField ∈ univ.filter fun x : Fp3Field => (hornerPoly s).eval x = (hornerPoly s').eval x := by
  simp only [mem_filter, mem_univ, true_and]
  rw [← rel2_hornerEval_toField, ← rel2_hornerEval_toField, h]

/-! ## 2. Shape and canonical limbs of what an accepting run reads -/

theorem rel2_readN_succ {α : Type} (n : ℕ) (r : Rel2.Reader α) (c : Rel2.Cursor) (vs : List α)
    (c' : Rel2.Cursor) :
    Rel2.readN (n + 1) r c = .ok (vs, c') ↔
      ∃ a c1 as, r c = .ok (a, c1) ∧ Rel2.readN n r c1 = .ok (as, c') ∧ vs = a :: as := by
  rw [show Rel2.readN (n + 1) r c
    = (r c).bind (fun p => (Rel2.readN n r p.2).bind (fun q => .ok (p.1 :: q.1, q.2))) from rfl]
  cases hr : r c with
  | error e =>
    constructor
    · intro h; cases h
    · rintro ⟨_, _, _, h, _⟩; cases h
  | ok p =>
    obtain ⟨a, c1⟩ := p
    simp only [Except.bind]
    cases hn : Rel2.readN n r c1 with
    | error e =>
      constructor
      · intro h; cases h
      · rintro ⟨a', c1', as, h1, h2, _⟩
        cases h1
        rw [hn] at h2
        cases h2
    | ok q =>
      obtain ⟨as, c2⟩ := q
      constructor
      · intro h
        cases h
        exact ⟨a, c1, as, rfl, hn, rfl⟩
      · rintro ⟨a', c1', as', h1, h2, rfl⟩
        cases h1
        rw [hn] at h2
        cases h2
        rfl

theorem rel2_readN_zero {α : Type} (r : Rel2.Reader α) (c : Rel2.Cursor) (vs : List α)
    (c' : Rel2.Cursor) : Rel2.readN 0 r c = .ok (vs, c') ↔ vs = [] ∧ c' = c := by
  rw [show Rel2.readN 0 r c = .ok ([], c) from rfl]
  constructor
  · intro h; cases h; exact ⟨rfl, rfl⟩
  · rintro ⟨rfl, rfl⟩; rfl

/-- `readN n` returns exactly `n` values. -/
theorem rel2_readN_length {α : Type} {n : ℕ} {r : Rel2.Reader α} {c : Rel2.Cursor} {vs : List α}
    {c' : Rel2.Cursor} (h : Rel2.readN n r c = .ok (vs, c')) : vs.length = n := by
  induction n generalizing c vs with
  | zero => rw [((rel2_readN_zero r c vs c').mp h).1]; rfl
  | succ n ih =>
    obtain ⟨a, c1, as, _, h2, rfl⟩ := (rel2_readN_succ n r c vs c').mp h
    rw [List.length_cons, ih h2]

/-- Every value returned by `readN` has the property every single read guarantees. -/
theorem rel2_readN_forall {α : Type} {P : α → Prop} {r : Rel2.Reader α}
    (hP : ∀ c a c', r c = .ok (a, c') → P a) {n : ℕ} {c : Rel2.Cursor} {vs : List α}
    {c' : Rel2.Cursor} (h : Rel2.readN n r c = .ok (vs, c')) : ∀ a ∈ vs, P a := by
  induction n generalizing c vs with
  | zero => rw [((rel2_readN_zero r c vs c').mp h).1]; simp
  | succ n ih =>
    obtain ⟨a, c1, as, h1, h2, rfl⟩ := (rel2_readN_succ n r c vs c').mp h
    intro b hb
    rcases List.mem_cons.mp hb with rfl | hb
    · exact hP _ _ _ h1
    · exact ih h2 b hb

/-- A field element read from the body has canonical limbs. -/
theorem rel2_field_canonical {c : Rel2.Cursor} {a : Fp3} {c' : Rel2.Cursor}
    (h : Rel2.field c = .ok (a, c')) : a.Canonical := by
  rw [show Rel2.field c
    = (Rel2.take 24 c).bind (fun p => (decodeFp3LE (ofBytes p.1)).bind (fun a => .ok (a, p.2)))
    from rfl] at h
  cases ht : Rel2.take 24 c with
  | error e => rw [ht] at h; cases h
  | ok p =>
    obtain ⟨b, c1⟩ := p
    rw [ht] at h
    simp only [Except.bind] at h
    cases hd : decodeFp3LE (ofBytes b) with
    | error e => rw [hd] at h; cases h
    | ok a' =>
      rw [hd] at h
      simp only at h
      cases h
      unfold decodeFp3LE at hd
      split at hd
      · cases hc : Codec.fp3.dec (toBytes (ofBytes b)) with
        | error e => rw [hc] at hd; cases hd
        | ok q =>
          obtain ⟨x, rest⟩ := q
          rw [hc] at hd
          simp only at hd
          cases hd
          exact fp3_dec_canonical hc
      · cases hd

theorem rel2_fields_canonical {n : ℕ} {c : Rel2.Cursor} {vs : List Fp3} {c' : Rel2.Cursor}
    (h : Rel2.readN n Rel2.field c = .ok (vs, c')) : ∀ a ∈ vs, a.Canonical :=
  rel2_readN_forall (fun _ _ _ h => rel2_field_canonical h) h

/-- `atF` of a canonical list is canonical (the default is zero). -/
theorem rel2_atF_canonical {vs : List Fp3} (h : ∀ a ∈ vs, a.Canonical) (i : ℕ) :
    (Rel2.atF vs i).Canonical := by
  unfold Rel2.atF
  cases hi : vs[i]? with
  | none => exact Fp3.zero_canonical
  | some v => exact h v (List.mem_of_getElem? hi)

/-! ## 3. What the typed specifications say in `E` -/

/-- **One sumcheck round in `E`.** The `degree + 1` read values interpolate a polynomial `g` of
degree `≤ degree` with `g(0) + g(1) = target`, and the round returns `g(r)` at its challenge. -/
theorem rel2_round_field {O : Rel3Oracles} {degree : ℕ} {target : Fp3} {s : Rel2.VState}
    {out : Fp3 × Fp3} {s' : Rel2.VState} (h : Rel2.RoundSpec O degree target s out s')
    (hd : 1 ≤ degree) (hp : degree + 1 ≤ goldilocks) :
    ∃ vs : List Fp3, vs.length = degree + 1 ∧ (∀ v ∈ vs, v.Canonical) ∧
      (roundPoly vs).natDegree ≤ degree ∧
      (roundPoly vs).eval 0 + (roundPoly vs).eval 1 = target.toField ∧
      out.1.toField = (roundPoly vs).eval out.2.toField := by
  obtain ⟨vs, c, hread, hsum, rfl, _⟩ := h
  have hlen := rel2_readN_length hread
  obtain ⟨h1, h2, h3⟩ := roundPoly_round_shape vs degree hlen hd hp
    ((s.tr.absorbBytes O.hFs (vs.flatMap encodeFp3Bytes)).squeezeFp3 O.hFs).1
  refine ⟨vs, hlen, rel2_fields_canonical hread, h1, ?_, h3⟩
  rw [h2, ← hsum]
  simp [Rel2.atF, List.getD_eq_getElem?_getD]

open Classical in
/-- The false-to-true transition of a wire sumcheck round lies in the roots of the difference
from its honest partial-sum polynomial. The verifier message determines that polynomial
difference before reading the challenge, provided the honest partial sum is fixed. -/
theorem rel2_round_false_to_true {O : Rel3Oracles} {degree : ℕ} {target : Fp3}
    {s : Rel2.VState} {out : Fp3 × Fp3} {s' : Rel2.VState}
    (h : Rel2.RoundSpec O degree target s out s')
    (hd : 1 ≤ degree) (hp : degree + 1 ≤ goldilocks)
    (honest : Polynomial Fp3Field) (hh : honest.natDegree ≤ degree)
    (hfalse : target.toField ≠ honest.eval 0 + honest.eval 1) :
    ∃ vs : List Fp3, Rel2.readN (degree + 1) Rel2.field s.cur =
        .ok (vs, s'.cur) ∧
      let bad := roundPoly vs - honest
      bad ≠ 0 ∧ bad.natDegree ≤ degree ∧
      (Finset.univ.filter fun x : Fp3Field => bad.eval x = 0).card ≤ degree ∧
      (out.1.toField = honest.eval out.2.toField → bad.eval out.2.toField = 0) := by
  obtain ⟨vs, c, hread, hsum, hout, hstate⟩ := h
  have hshape := roundPoly_round_shape vs degree (rel2_readN_length hread) hd hp
    ((s.tr.absorbBytes O.hFs (vs.flatMap encodeFp3Bytes)).squeezeFp3 O.hFs).1
  have hne : roundPoly vs - honest ≠ 0 := by
    intro he
    apply hfalse
    rw [← sub_eq_zero.mp he, hshape.2.1, ← hsum]
    simp [Rel2.atF, List.getD_eq_getElem?_getD]
  have hdeg := (natDegree_sub_le (roundPoly vs) honest).trans (max_le hshape.1 hh)
  refine ⟨vs, ?_, hne, hdeg, (fp3_poly_root_card_le _ hne).trans hdeg, ?_⟩
  · simpa [hstate] using hread
  · intro he
    rw [eval_sub, sub_eq_zero, hout] at ⊢
    exact hshape.2.2.symm.trans (by simpa only [hout] using he)

open Classical in
/-- The same round bound as a fraction of the cubic challenge field. -/
theorem rel2_round_escape_fraction (p : Polynomial Fp3Field) (hp : p ≠ 0)
    {d : ℕ} (hd : p.natDegree ≤ d) :
    ((Finset.univ.filter fun x : Fp3Field => p.eval x = 0).card : ℝ) /
        (goldilocks : ℝ)^3 ≤ (d : ℝ) / (goldilocks : ℝ)^3 := by
  exact div_le_div_of_nonneg_right (by exact_mod_cast (fp3_poly_root_card_le p hp).trans hd)
    (by positivity)

/-- A run of rounds in `E`: every step is a round in the sense of `rel2_round_field`. -/
theorem rel2_rounds_field {O : Rel3Oracles} {n degree : ℕ} {start : Fp3} {s : Rel2.VState}
    {out : Fp3 × List Fp3} {s' : Rel2.VState} (h : Rel2.RoundsSpec O n degree start s out s')
    (hd : 1 ≤ degree) (hp : degree + 1 ≤ goldilocks) :
    Rel2.Iter (fun (_ : ℕ) (acc : Fp3 × List Fp3) (_ : Rel2.VState) (acc' : Fp3 × List Fp3)
        (_ : Rel2.VState) =>
      ∃ (vs : List Fp3) (r : Fp3), vs.length = degree + 1 ∧
        (roundPoly vs).natDegree ≤ degree ∧
        (roundPoly vs).eval 0 + (roundPoly vs).eval 1 = acc.1.toField ∧
        acc'.1.toField = (roundPoly vs).eval r.toField ∧ acc'.2 = acc.2 ++ [r])
      (List.range n) (start, []) s out s' := by
  refine Rel2.Iter.imp (fun a b s b' s' hstep => ?_) h
  obtain ⟨vr, hr, rfl⟩ := hstep
  obtain ⟨vs, hlen, _, hdeg, hsum, hev⟩ := rel2_round_field hr hd hp
  exact ⟨vs, vr.2, hlen, hdeg, hsum, hev, rfl⟩

/-- The fractional GKR gate has individual degree at most three when the four child MLEs
and the equality coordinate have degree at most one and the Libra polynomial has degree at
most three in the round variable. -/
theorem rel2_gkr_gate_degree (eq nL dL nR dR mask : Polynomial Fp3Field) (α libraCoeff : Fp3Field)
    (heq : eq.natDegree ≤ 1) (hnL : nL.natDegree ≤ 1) (hdL : dL.natDegree ≤ 1)
    (hnR : nR.natDegree ≤ 1) (hdR : dR.natDegree ≤ 1) (hm : mask.natDegree ≤ 3) :
    (eq * (nL * dR + nR * dL + C α * (dL * dR)) + C libraCoeff * mask).natDegree ≤ 3 := by
  have pair (a b : Polynomial Fp3Field) (ha : a.natDegree ≤ 1) (hb : b.natDegree ≤ 1) :
      (a * b).natDegree ≤ 2 := natDegree_mul_le.trans (Nat.add_le_add ha hb)
  have addBound (a b : Polynomial Fp3Field) (m : ℕ)
      (ha : a.natDegree ≤ m) (hb : b.natDegree ≤ m) : (a + b).natDegree ≤ m :=
    (natDegree_add_le _ _).trans (max_le ha hb)
  have hinner : (nL * dR + nR * dL + C α * (dL * dR)).natDegree ≤ 2 :=
    addBound _ _ 2 (addBound _ _ 2 (pair _ _ hnL hdR) (pair _ _ hnR hdL))
      ((natDegree_C_mul_le _ _).trans (pair _ _ hdL hdR))
  exact addBound _ _ 3 (natDegree_mul_le.trans (Nat.add_le_add heq hinner))
    ((natDegree_C_mul_le _ _).trans hm)

/-- **The GKR root in `E`**: an accepted batch has `root_num = 0` and `root_den ≠ 0`, and the
layer-0 children satisfy the fraction-sum equation. -/
theorem rel2_batch_root_field {O : Rel3Oracles} {b : Rel2.Batch} {gamma beta : Fp3}
    {ch : List (List Fp3)} {pubIn : Rel2.PublicInputs} {s : Rel2.VState} {out : List Rel2.Claim}
    {s' : Rel2.VState} (h : Rel2.BatchSpec O b gamma beta ch pubIn s out s') :
    ∃ root children : List Fp3, (Rel2.atF root 0).toField = 0 ∧ (Rel2.atF root 1).toField ≠ 0 ∧
      (Rel2.atF children 0).toField * (Rel2.atF children 3).toField
          + (Rel2.atF children 2).toField * (Rel2.atF children 1).toField = 0 ∧
      (Rel2.atF children 1).toField * (Rel2.atF children 3).toField
        = (Rel2.atF root 1).toField := by
  obtain ⟨root, c0, hroot, ⟨hnum, hden⟩, children, c1, _, hfrac, _⟩ := h
  have hcan := rel2_atF_canonical (rel2_fields_canonical hroot) 1
  have h1 := congrArg Prod.fst hfrac
  have h2 := congrArg Prod.snd hfrac
  simp only [Rel2.frac] at h1 h2
  refine ⟨root, children, ?_, Fp3.toField_ne_zero hcan hden, ?_, ?_⟩
  · rw [hnum]; exact Fp3.toField_zero
  · rw [← Fp3.toField_mul, ← Fp3.toField_mul, ← Fp3.toField_add, h1, hnum]
    exact Fp3.toField_zero
  · rw [← Fp3.toField_mul, h2]

/-- **One fold step in `E`.** The next folded value is the coset-4 fold `fold4Field` of the
combined coset (chain coset plus injected group cosets) at the two challenges of the layer, on the
domain point of the opened position. -/
theorem rel2_foldStep_field {O : Rel3Oracles} {n q : ℕ} {roots : List Bytes}
    {injects : List Rel2.Injection} {rs : List Fp3} {t : ℕ} {st : ℕ × Fp3} {s : Rel2.VState}
    {st' : ℕ × Fp3} {s' : Rel2.VState}
    (h : Rel2.FoldStepSpec O n q roots injects rs t st s st' s')
    {iotaInv : UInt64} (hi : rel3IotaInv = some iotaInv) :
    ∃ comb : F3x4, st'.1 = st.1 % 2 ^ Rel2.depth n t ∧
      st'.2.toField = fold4Field comb.1.toField comb.2.1.toField comb.2.2.1.toField
        comb.2.2.2.toField (fpToField (foldXInv ⟨n, q⟩ t st'.1)) (fpToField iotaInv)
        (Rel2.atF rs (2 * t)).toField (Rel2.atF rs (2 * t + 1)).toField := by
  obtain ⟨base, s1, _, _, comb, s2, _, rfl, _⟩ := h
  refine ⟨comb, rfl, ?_⟩
  have hget : rel3IotaInv.getD 0 = iotaInv := by rw [hi]; rfl
  simp only [hget]
  exact fold4_toField comb _ iotaInv _ _ (rel3IotaInv_sq hi)

/-- **The `FINAL` equation of an opening chain in `E`**: `FINAL · weight(rs) = target`. -/
theorem rel2_chain_final_field {O : Rel3Oracles} {n q : ℕ} {root : Bytes} {start : Fp3}
    {injects : List Rel2.Injection} {ip : List Fp3} {weight : List Fp3 → Fp3}
    {s s' : Rel2.VState} (h : Rel2.ChainSpec O n q root start injects ip weight s s') :
    ∃ (a : Rel2.ChainAcc) (final : List Fp3),
      (Rel2.atF final 0).toField * (weight a.rs).toField = a.target.toField := by
  obtain ⟨a, s1, _, final, c, _, hfin, _⟩ := h
  exact ⟨a, final, by rw [← Fp3.toField_mul, hfin]⟩

/-- **The final symbolic equation of a sumcheck in `E`**:
`Σ_j λ_j C_j(r) + ρ · g_r = target` with the batched AST value `scLhs`. -/
theorem rel2_sumcheck_final_field {O : Rel3Oracles} {sc : Rel2.SumcheckDesc}
    {ch : List (List Fp3)} {pubIn : Rel2.PublicInputs} {s : Rel2.VState} {out : List Rel2.Claim}
    {s' : Rel2.VState} (h : Rel2.SumcheckSpec O sc ch pubIn s out s') :
    ∃ (z ls vs : List Fp3) (rho : Fp3) (tr : Fp3 × List Fp3),
      (Rel2.scLhs sc ch pubIn z ls tr.2 vs).toField
          + rho.toField * (Rel2.atF vs sc.views.length).toField = tr.1.toField := by
  obtain ⟨g, c, _, tr, s1, _, vs, c', _, hfin, _⟩ := h
  exact ⟨_, _, vs, _, tr, by rw [← Fp3.toField_mul, ← Fp3.toField_add, hfin]⟩

/-! ## 4. The `Q ≥ 128` unique-decoding query bound -/

/-- At rate `ρ = 1/8` (codeword length `8 · 2^n`) the unique-decoding radius is
`(1 − ρ) / 2 = 7/16`. -/
theorem rel2_unique_decoding_radius : (1 - (1 : ℝ) / 8) / 2 = 7 / 16 := by norm_num

/-- `Q = 128` queries, each missing with probability at most `1 − 7/16 = 9/16`, all miss with
probability at most `2^-106`. -/
theorem rel2_query_miss_q128 : ((9 : ℝ) / 16) ^ 128 ≤ (2 ^ 106)⁻¹ := by
  rw [div_pow, div_le_iff₀ (by positivity), inv_mul_eq_div, le_div_iff₀ (by positivity)]
  norm_num

/-- The same for every `Q ≥ 128`: this is the `MIN_STANDARD_QUERIES_V2` floor. -/
theorem rel2_query_miss_le {q : ℕ} (hq : 128 ≤ q) : ((9 : ℝ) / 16) ^ q ≤ (2 ^ 106)⁻¹ :=
  (pow_le_pow_of_le_one (by norm_num) (by norm_num) hq).trans rel2_query_miss_q128

/-- The version-1 floor `Q = 72` does not reach `2^-106` in the unique-decoding regime (it gives
about `2^-59.8`); descriptor version 2 raises the floor for this reason. -/
theorem rel2_query_miss_q72_insufficient : ¬ ((9 : ℝ) / 16) ^ 72 ≤ (2 ^ 106)⁻¹ := by
  rw [not_le, div_pow, lt_div_iff₀ (by positivity), inv_mul_eq_div, div_lt_iff₀ (by positivity)]
  norm_num

/-! ## 5. The round-by-round model of the relation-2 argument -/

section Rel2Rounds

/-- **The answer space of one Fiat–Shamir round of relation 2**: one algebraic challenge in `E`,
`k` spot-check sampling seeds and `q` PCS query-position seeds. -/
abbrev Rel2Ans (k q : ℕ) : Type := Fp3Field × (Fin k → Fp3Field) × (Fin q → Fp3Field)

/-- **One Fiat–Shamir round of the relation-2 argument, as an adaptive prover prepares it.**

* `sumcheck`: a round polynomial of degree `≤ 16` that differs from the true partial sum (the
  descriptor caps the symbolic sumcheck degree at 16; GKR layers have degree 3, the PCS chains 2);
* `logup`: an invalid fractional lookup of at most `2^29` fractions (a GKR tree has at most `2^28`
  leaves), before its challenge `γ`;
* `poly`: a nonzero polynomial of degree `≤ 2^32` in the challenge: a `PublicHorner` collision
  (`publicHorner_collision_card_le`), a batching power (`β^i`, `μ^g`, `θ^(g+1)`), a linear
  combination (`α`, `λ`, `ρ`, constraint coefficients) or one coordinate of a multilinear point;
* `spot`: a post-commitment spot-check sampling round whose bad seeds have density at least
  `σ = num / den`;
* `query`: the `q` query positions of an opening chain against a committed word outside the
  unique-decoding radius: the position seeds that open a corrupted coset have density at least
  `7/16`. -/
inductive Rel2Round (k q num den : ℕ) : Type
  | sumcheck (n d : ℕ) (hd : d ≤ 16) (P : (Fin n → Fp3Field) → Fp3Field) (hP : RoundDeg d P)
      (g : Fin n → (Fin n → Fp3Field) → Polynomial Fp3Field) (hg : ∀ i r, (g i r).natDegree ≤ d)
      (i : Fin n) (r : Fin n → Fp3Field)
  | logup (nv nt : ℕ) (hsz : nv + nt ≤ 2 ^ 29) (a : Fin nv → Fp3Field)
      (t : Fin nt → Fp3Field) (mult : Fin nt → Fp3Field) (ht : Function.Injective t)
      (hinv : ¬ LookupValid a t mult)
  | poly (p : Polynomial Fp3Field) (hp : p ≠ 0) (hdeg : p.natDegree ≤ 2 ^ 32)
  | spot (badSeed : Finset Fp3Field)
      (hbad : num * Fintype.card Fp3Field ≤ den * badSeed.card)
  | query (badPos : Finset Fp3Field)
      (hbad : 7 * Fintype.card Fp3Field ≤ 16 * badPos.card)

open Classical in
/-- The escape set of a round: the oracle answers on which the false claim survives. -/
noncomputable def Rel2Round.esc {k q num den : ℕ} :
    Rel2Round k q num den → Finset (Rel2Ans k q)
  | .sumcheck _ _ _ P _ g _ i r => badSet P g i r ×ˢ univ
  | .logup _ _ _ a t mult _ _ =>
    (univ.filter fun l => ¬ NonPole a t l ∨ Harmonic a t mult l) ×ˢ univ
  | .poly p _ _ => (univ.filter fun x => p.eval x = 0) ×ˢ univ
  | .spot badSeed _ => univ ×ˢ (missing badSeed k ×ˢ univ)
  | .query badPos _ => univ ×ˢ (univ ×ˢ missing badPos q)

/-- `true` for spot-check sampling rounds, `false` for all others. -/
def Rel2Round.isSpot {k q num den : ℕ} : Rel2Round k q num den → Bool
  | .spot _ _ => true
  | _ => false

/-- A set of challenges of density `≤ ε` in `E` has density `≤ ε` in the answer space. -/
theorem rel2_alg_lift (k q : ℕ) (bad : Finset Fp3Field) (ε : ℝ)
    (h : (bad.card : ℝ) ≤ ε * Fintype.card Fp3Field) :
    (((bad ×ˢ (univ : Finset ((Fin k → Fp3Field) × (Fin q → Fp3Field)))).card : ℕ) : ℝ)
      ≤ ε * Fintype.card (Rel2Ans k q) := by
  simp only [card_product, card_univ, Fintype.card_prod, Nat.cast_mul]
  calc (bad.card : ℝ) * ((Fintype.card (Fin k → Fp3Field) : ℝ)
        * (Fintype.card (Fin q → Fp3Field) : ℝ))
      ≤ (ε * Fintype.card Fp3Field) * ((Fintype.card (Fin k → Fp3Field) : ℝ)
        * (Fintype.card (Fin q → Fp3Field) : ℝ)) :=
        mul_le_mul_of_nonneg_right h (by positivity)
    _ = ε * ((Fintype.card Fp3Field : ℝ) * ((Fintype.card (Fin k → Fp3Field) : ℝ)
        * (Fintype.card (Fin q → Fp3Field) : ℝ))) := by ring

/-- The spot-check escape bound `(1 − σ)^k` on the relation-2 answer space. -/
theorem rel2_seed_esc_card_le (k q num den : ℕ) (hden : 0 < den) (badSeed : Finset Fp3Field)
    (hbad : num * Fintype.card Fp3Field ≤ den * badSeed.card) :
    ((((univ : Finset Fp3Field) ×ˢ
        (missing badSeed k ×ˢ (univ : Finset (Fin q → Fp3Field)))).card : ℕ) : ℝ)
      ≤ rel4Miss k num den * Fintype.card (Rel2Ans k q) := by
  have h := spot_miss_card_le k num den hden badSeed hbad
  rw [card_product, card_product, card_univ, card_univ, Fintype.card_prod, Fintype.card_prod]
  push_cast
  have hE : (0 : ℝ) ≤ (Fintype.card Fp3Field : ℝ) := Nat.cast_nonneg _
  have hQ : (0 : ℝ) ≤ (Fintype.card (Fin q → Fp3Field) : ℝ) := Nat.cast_nonneg _
  calc (Fintype.card Fp3Field : ℝ)
        * (((missing badSeed k).card : ℝ) * (Fintype.card (Fin q → Fp3Field) : ℝ))
      ≤ (Fintype.card Fp3Field : ℝ)
        * ((rel4Miss k num den * (Fintype.card (Fin k → Fp3Field) : ℝ))
          * (Fintype.card (Fin q → Fp3Field) : ℝ)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h hQ) hE
    _ = rel4Miss k num den * ((Fintype.card Fp3Field : ℝ)
        * ((Fintype.card (Fin k → Fp3Field) : ℝ) * (Fintype.card (Fin q → Fp3Field) : ℝ))) := by
        ring

/-- **The query escape bound.** If the position seeds that open a corrupted coset have density at
least `7/16`, the `q`-tuples of seeds that all miss have density at most `(9/16)^q`. -/
theorem rel2_query_esc_card_le (k q : ℕ) (badPos : Finset Fp3Field)
    (hbad : 7 * Fintype.card Fp3Field ≤ 16 * badPos.card) :
    ((((univ : Finset Fp3Field) ×ˢ
        ((univ : Finset (Fin k → Fp3Field)) ×ˢ missing badPos q)).card : ℕ) : ℝ)
      ≤ ((9 : ℝ) / 16) ^ q * Fintype.card (Rel2Ans k q) := by
  have h := spot_miss_card_le q 7 16 (by norm_num) badPos hbad
  have hm : rel4Miss q 7 16 = ((9 : ℝ) / 16) ^ q := by unfold rel4Miss; norm_num
  rw [hm] at h
  rw [card_product, card_product, card_univ, card_univ, Fintype.card_prod, Fintype.card_prod]
  push_cast
  have hE : (0 : ℝ) ≤ (Fintype.card Fp3Field : ℝ) := Nat.cast_nonneg _
  have hK : (0 : ℝ) ≤ (Fintype.card (Fin k → Fp3Field) : ℝ) := Nat.cast_nonneg _
  calc (Fintype.card Fp3Field : ℝ)
        * ((Fintype.card (Fin k → Fp3Field) : ℝ) * ((missing badPos q).card : ℝ))
      ≤ (Fintype.card Fp3Field : ℝ)
        * ((Fintype.card (Fin k → Fp3Field) : ℝ)
          * (((9 : ℝ) / 16) ^ q * (Fintype.card (Fin q → Fp3Field) : ℝ))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h hK) hE
    _ = ((9 : ℝ) / 16) ^ q * ((Fintype.card Fp3Field : ℝ)
        * ((Fintype.card (Fin k → Fp3Field) : ℝ) * (Fintype.card (Fin q → Fp3Field) : ℝ))) := by
        ring

open Classical in
/-- **Every relation-2 escape set meets its bound** (`hEsc` of `ProtocolBridge`), in the
`Q ≥ 128` regime: `2^-106` for the algebraic and the query rounds, `(1 − σ)^k + 2^-106` for a
spot-check sampling round. The query bound is where `q ≥ 128` is used. -/
theorem rel2Round_esc_card_le (k q num den : ℕ) (hden : 0 < den) (hq : 128 ≤ q)
    (s : Rel2Round k q num den) :
    ((s.esc).card : ℝ) ≤ rel4Eps (rel4Miss k num den) s.isSpot * Fintype.card (Rel2Ans k q) := by
  cases s with
  | sumcheck n d hd P hP g hg i r =>
    have h := badSet_card_le P d hP g hg i r
    have h' : ((badSet P g i r).card : ℝ) ≤ ((16 : ℕ) : ℝ) := by exact_mod_cast h.trans hd
    exact rel2_alg_lift k q _ _ (h'.trans (fp3_small_card_le 16 (by norm_num)))
  | logup nv nt hsz a t mult ht hinv =>
    have hnv : nv < goldilocks := by rw [goldilocks_eq]; norm_num at hsz ⊢; omega
    have h := pole_or_harmonic_card_le a t mult ht (natCast_ne_zero_of_lt goldilocks nv hnv) hinv
    have h' : (((univ.filter fun l : Fp3Field => ¬ NonPole a t l ∨ Harmonic a t mult l).card : ℕ) : ℝ)
        ≤ ((2 ^ 30 : ℕ) : ℝ) := by
      refine Nat.cast_le.mpr (h.trans ?_)
      norm_num at hsz ⊢; omega
    exact rel2_alg_lift k q _ _ (h'.trans (fp3_small_card_le _ (by norm_num)))
  | poly p hp hdeg =>
    have h' : (((univ.filter fun x : Fp3Field => p.eval x = 0).card : ℕ) : ℝ)
        ≤ ((2 ^ 32 : ℕ) : ℝ) :=
      Nat.cast_le.mpr ((fp3_poly_root_card_le p hp).trans hdeg)
    exact rel2_alg_lift k q _ _ (h'.trans (fp3_small_card_le _ (by norm_num)))
  | spot badSeed hbad =>
    refine (rel2_seed_esc_card_le k q num den hden badSeed hbad).trans
      (mul_le_mul_of_nonneg_right ?_ (Nat.cast_nonneg _))
    show rel4Miss k num den ≤ rel4Miss k num den + (2 ^ 106)⁻¹
    linarith [show (0 : ℝ) ≤ (2 ^ 106)⁻¹ by positivity]
  | query badPos hbad =>
    refine (rel2_query_esc_card_le k q badPos hbad).trans
      (mul_le_mul_of_nonneg_right ?_ (Nat.cast_nonneg _))
    show ((9 : ℝ) / 16) ^ q ≤ (2 ^ 106)⁻¹
    exact rel2_query_miss_le hq

end Rel2Rounds

end FlashProveNext

#print axioms FlashProveNext.rel2_fp_toField
#print axioms FlashProveNext.rel2_hornerEval_toField
#print axioms FlashProveNext.hornerPoly_append_singleton
#print axioms FlashProveNext.hornerPoly_coeff
#print axioms FlashProveNext.hornerPoly_natDegree_le
#print axioms FlashProveNext.hornerPoly_injective
#print axioms FlashProveNext.publicHorner_collision_card_le
#print axioms FlashProveNext.publicHorner_collision_prob
#print axioms FlashProveNext.rel2_publicHorner_binding
#print axioms FlashProveNext.rel2_readN_succ
#print axioms FlashProveNext.rel2_readN_zero
#print axioms FlashProveNext.rel2_readN_length
#print axioms FlashProveNext.rel2_readN_forall
#print axioms FlashProveNext.rel2_field_canonical
#print axioms FlashProveNext.rel2_fields_canonical
#print axioms FlashProveNext.rel2_atF_canonical
#print axioms FlashProveNext.rel2_round_field
#print axioms FlashProveNext.rel2_round_false_to_true
#print axioms FlashProveNext.rel2_round_escape_fraction
#print axioms FlashProveNext.rel2_rounds_field
#print axioms FlashProveNext.rel2_gkr_gate_degree
#print axioms FlashProveNext.rel2_batch_root_field
#print axioms FlashProveNext.rel2_foldStep_field
#print axioms FlashProveNext.rel2_chain_final_field
#print axioms FlashProveNext.rel2_sumcheck_final_field
#print axioms FlashProveNext.rel2_unique_decoding_radius
#print axioms FlashProveNext.rel2_query_miss_q128
#print axioms FlashProveNext.rel2_query_miss_le
#print axioms FlashProveNext.rel2_query_miss_q72_insufficient
#print axioms FlashProveNext.rel2_alg_lift
#print axioms FlashProveNext.rel2_seed_esc_card_le
#print axioms FlashProveNext.rel2_query_esc_card_le
#print axioms FlashProveNext.rel2Round_esc_card_le
